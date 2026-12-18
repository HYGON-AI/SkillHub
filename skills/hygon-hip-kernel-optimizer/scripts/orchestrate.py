#!/usr/bin/env python3
"""End-to-end orchestrator (roofline-driven, branch-and-select).

Subcommands:
  setup       Steps 0-2: env check, preflight, init state, seed baseline,
              profile best_input + roofline for iter 1.
  open-iter   Prepare iteration N: profile best → hcu_top → roofline → axis budgets.
              (Agent then writes K branch kernels + methods.json + analysis.md.)
  close-iter  Steps 3e-3j: branch explore → champion → xcu/hipprof → ablate →
              HCU ISA check (isa_check.py) → state update.
  finalize    Step 4: emit summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
KERNEL_EXTS = (".hip", ".cu", ".cpp", ".cc", ".cxx", ".py")

# ---------------------------------------------------------------------------
# User script discovery
# ---------------------------------------------------------------------------

# Recognised file names for user-supplied benchmark scripts
_USER_BENCH_NAMES = [
    "bench.py", "benchmark.py", "run_bench.py", "perf.py",
    "run_benchmark.py", "test_perf.py",
]

# Recognised file names for user-supplied UT scripts
_USER_UT_NAMES = [
    "test.py", "ut.py", "unit_test.py", "run_test.py",
    "validate.py", "check.py", "test_op.py", "test_kernel.py",
]

# Recognised file names for user-supplied compile scripts
_USER_COMPILE_NAMES = [
    "compile.sh", "build.sh", "compile.py", "build.py",
    "compile_hip.py", "build_hip.sh", "make.sh", "Makefile",
]

# Markers that suggest a file is a compile/build script
_COMPILE_MARKERS = (
    "hipcc", "aicc", "offload-arch", "hipify", "cmake", "make",
    "compile", "nvcc", "-fPIC", "-shared",
)

# Markers that suggest a file is a pytest/unittest UT rather than a raw runner
_UT_MARKERS = ("def test_", "pytest.mark", "unittest.TestCase", "import pytest", "import unittest")

# Markers that suggest a file is a benchmark script
_BENCH_MARKERS = ("average_ms", "elapsed_time", "benchmark", "warmup", "repeat",
                  "timeit", "perf_counter", "torch.cuda.Event", "hipprof")


def _file_contains(path: str, markers: tuple) -> bool:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        return any(m in text for m in markers)
    except OSError:
        return False


def _discover_user_scripts(case_dir: str) -> dict:
    """Search case_dir (and one level up) for user-provided bench/UT scripts.

    Returns a dict with optional keys:
      "user_benchmark": absolute path to user bench script
      "user_ut":        absolute path to user UT script
      "discovery_notes": list of human-readable notes
    """
    result: dict = {"discovery_notes": []}
    search_dirs = [case_dir]
    parent = str(Path(case_dir).parent)
    if parent != case_dir:
        search_dirs.append(parent)

    found_bench: str | None = None
    found_ut: str | None = None
    found_compile: str | None = None

    for d in search_dirs:
        if not os.path.isdir(d):
            continue

        # Check well-known names first (exact match, case-insensitive)
        for fname in os.listdir(d):
            fpath = os.path.join(d, fname)
            if not os.path.isfile(fpath):
                continue
            lower = fname.lower()
            if found_bench is None and lower in _USER_BENCH_NAMES and fname.endswith(".py"):
                # Do not confuse the bundled benchmark.py inside the skill scripts dir
                if os.path.abspath(fpath) != os.path.abspath(str(SCRIPT_DIR / "benchmark.py")):
                    found_bench = os.path.abspath(fpath)
                    result["discovery_notes"].append(
                        f"Found user benchmark by name: {fpath}"
                    )
            if found_ut is None and lower in _USER_UT_NAMES and fname.endswith(".py"):
                found_ut = os.path.abspath(fpath)
                result["discovery_notes"].append(
                    f"Found user UT by name: {fpath}"
                )
            if found_compile is None and lower in _USER_COMPILE_NAMES:
                found_compile = os.path.abspath(fpath)
                result["discovery_notes"].append(
                    f"Found user compile script by name: {fpath}"
                )

    # If nothing found by name, scan for content markers
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            fpath = os.path.join(d, fname)
            if not os.path.isfile(fpath):
                continue
            abs_path = os.path.abspath(fpath)
            if abs_path == os.path.abspath(str(SCRIPT_DIR / "benchmark.py")):
                continue
            if fname.endswith(".py"):
                if found_bench is None and _file_contains(fpath, _BENCH_MARKERS):
                    found_bench = abs_path
                    result["discovery_notes"].append(
                        f"Found user benchmark by content heuristic: {fpath}"
                    )
                if found_ut is None and _file_contains(fpath, _UT_MARKERS):
                    found_ut = abs_path
                    result["discovery_notes"].append(
                        f"Found user UT by content heuristic: {fpath}"
                    )
            if found_compile is None and (fname.endswith(".py") or fname.endswith(".sh")):
                if _file_contains(fpath, _COMPILE_MARKERS):
                    found_compile = abs_path
                    result["discovery_notes"].append(
                        f"Found user compile script by content heuristic: {fpath}"
                    )
        if found_bench and found_ut and found_compile:
            break

    if found_bench:
        result["user_benchmark"] = found_bench
    else:
        result["discovery_notes"].append(
            "No user benchmark script found — will use built-in benchmark.py"
        )
    if found_ut:
        result["user_ut"] = found_ut
    else:
        result["discovery_notes"].append(
            "No user UT script found — correctness checked via ref.py only"
        )
    if found_compile:
        result["user_compile"] = found_compile
    else:
        result["discovery_notes"].append(
            "No user compile script found — will use built-in compile logic"
        )

    return result


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print(f"[run] {' '.join(str(c) for c in cmd)}", file=sys.stderr)
    return subprocess.run(cmd, text=True, **kw)


def _read(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _script(name: str) -> str:
    return str(SCRIPT_DIR / name)


# ---------------------------------------------------------------------------
# Remote container relay
# When SKILL_DOCKER_CONTAINER is set the entire workflow (benchmark, profiler,
# roofline, etc.) must run inside the container because the local machine has
# no GPU / torch.  Strategy:
#   1. Push skill scripts + case files into the container under a temp dir.
#   2. docker exec python3 orchestrate.py <subcommand> (no SKILL_* env vars
#      inside the container — it runs purely local).
#   3. Pull the run_dir back to local so the agent can inspect results.
# ---------------------------------------------------------------------------

def _relay_to_container(raw_argv: list[str]) -> None:
    """Re-run this exact orchestrate.py invocation inside the docker container."""
    ssh_host  = os.environ.get("SKILL_SSH_HOST", "").strip()
    container = os.environ.get("SKILL_DOCKER_CONTAINER", "").strip()
    if not container:
        return  # not in remote mode — caller should not have called us

    # Directories inside the container
    ctr_skill  = "/tmp/_skill_scripts"
    ctr_refs   = "/tmp/_skill_references"
    ctr_tmpls  = "/tmp/_skill_templates"

    def _ssh(cmd: str) -> None:
        full = f"ssh {ssh_host} {shlex.quote(cmd)}" if ssh_host else cmd
        r = subprocess.run(full, shell=True, check=True)

    def _scp_to_host(local: str, remote: str) -> None:
        if ssh_host:
            subprocess.run(["scp", "-r", local, f"{ssh_host}:{remote}"], check=True)
        else:
            subprocess.run(["cp", "-r", local, remote], check=True)

    def _docker_cp(host_path: str, ctr_path: str) -> None:
        if ssh_host:
            _ssh(f"docker cp {shlex.quote(host_path)} {shlex.quote(container)}:{shlex.quote(ctr_path)}")
        else:
            subprocess.run(["docker", "cp", host_path, f"{container}:{ctr_path}"], check=True)

    def _docker_cp_out(ctr_path: str, host_path: str) -> None:
        if ssh_host:
            _ssh(f"docker cp {shlex.quote(container)}:{shlex.quote(ctr_path)} {shlex.quote(host_path)}")
        else:
            subprocess.run(["docker", "cp", f"{container}:{ctr_path}", host_path], check=True)

    def _scp_from_host(remote: str, local: str) -> None:
        if ssh_host:
            subprocess.run(["scp", "-r", f"{ssh_host}:{remote}", local], check=True)
        else:
            subprocess.run(["cp", "-r", remote, local], check=True)

    # ── 1. Push skill scripts into container ──────────────────────────────
    print("[relay] pushing skill scripts into container ...", file=sys.stderr)
    host_tmp_scripts = "/tmp/_relay_skill_scripts"
    host_tmp_refs    = "/tmp/_relay_skill_references"
    host_tmp_tmpls   = "/tmp/_relay_skill_templates"

    # copy locally first (so we can scp the whole dir in one shot)
    import shutil
    shutil.copytree(str(SCRIPT_DIR), host_tmp_scripts, dirs_exist_ok=True)
    refs_dir = SCRIPT_DIR.parent / "references"
    tmpls_dir = SCRIPT_DIR.parent / "templates"
    if refs_dir.is_dir():
        shutil.copytree(str(refs_dir), host_tmp_refs, dirs_exist_ok=True)
    if tmpls_dir.is_dir():
        shutil.copytree(str(tmpls_dir), host_tmp_tmpls, dirs_exist_ok=True)

    if ssh_host:
        subprocess.run(["scp", "-r", host_tmp_scripts, f"{ssh_host}:{host_tmp_scripts}"], check=True)
        if refs_dir.is_dir():
            subprocess.run(["scp", "-r", host_tmp_refs, f"{ssh_host}:{host_tmp_refs}"], check=True)
        if tmpls_dir.is_dir():
            subprocess.run(["scp", "-r", host_tmp_tmpls, f"{ssh_host}:{host_tmp_tmpls}"], check=True)

    # docker cp src/ dst  copies src INTO dst as a subdirectory unless dst ends with /.
    # Use "dst/." (trailing dot) to copy contents into the already-created directory.
    def _exec(cmd: str) -> None:
        if ssh_host:
            subprocess.run(f"ssh {ssh_host} {shlex.quote(cmd)}", shell=True, check=True)
        else:
            subprocess.run(["bash", "-c", cmd], check=True)

    _exec(f"docker exec {shlex.quote(container)} mkdir -p {ctr_skill} {ctr_refs} {ctr_tmpls}")

    # "docker cp src/. dst"  copies src contents into dst (no extra nesting)
    _docker_cp(f"{host_tmp_scripts}/.", ctr_skill)
    if refs_dir.is_dir():
        _docker_cp(f"{host_tmp_refs}/.", ctr_refs)
    if tmpls_dir.is_dir():
        _docker_cp(f"{host_tmp_tmpls}/.", ctr_tmpls)

    # ── 2. Push case files (baseline + ref) into container ────────────────
    # Parse --baseline and --ref from raw_argv to know which files to push
    baseline_local = ref_local = None
    for i, a in enumerate(raw_argv):
        if a in ("--baseline",) and i + 1 < len(raw_argv):
            baseline_local = raw_argv[i + 1]
        if a in ("--ref",) and i + 1 < len(raw_argv):
            ref_local = raw_argv[i + 1]
        if a.startswith("--baseline="):
            baseline_local = a.split("=", 1)[1]
        if a.startswith("--ref="):
            ref_local = a.split("=", 1)[1]

    ctr_case = "/tmp/_skill_case"
    _ssh(f"docker exec {shlex.quote(container)} mkdir -p {ctr_case}") if ssh_host \
        else subprocess.run(["docker", "exec", container, "mkdir", "-p", ctr_case], check=True)

    def _push_file(local: str | None, ctr_dir: str) -> str | None:
        if not local:
            return None
        local = os.path.abspath(local)
        fname = os.path.basename(local)
        host_tmp = f"/tmp/_relay_case_{fname}"
        if ssh_host:
            subprocess.run(["scp", local, f"{ssh_host}:{host_tmp}"], check=True)
        else:
            import shutil as _sh
            _sh.copy2(local, host_tmp)
        _docker_cp(host_tmp, f"{ctr_dir}/{fname}")
        return f"{ctr_dir}/{fname}"

    ctr_baseline = _push_file(baseline_local, ctr_case)
    ctr_ref      = _push_file(ref_local, ctr_case)

    # ── 3. Rebuild argv for inside the container ───────────────────────────
    new_argv = list(raw_argv)
    if ctr_baseline and baseline_local:
        for flag in ("--baseline",):
            for i, a in enumerate(new_argv):
                if a == flag and i + 1 < len(new_argv):
                    new_argv[i + 1] = ctr_baseline
                elif a.startswith(f"{flag}="):
                    new_argv[i] = f"{flag}={ctr_baseline}"
    if ctr_ref and ref_local:
        for flag in ("--ref",):
            for i, a in enumerate(new_argv):
                if a == flag and i + 1 < len(new_argv):
                    new_argv[i + 1] = ctr_ref
                elif a.startswith(f"{flag}="):
                    new_argv[i] = f"{flag}={ctr_ref}"

    # Replace --benchmark if present (use the one inside the container)
    ctr_bench = f"{ctr_skill}/benchmark.py"
    for i, a in enumerate(new_argv):
        if a == "--benchmark" and i + 1 < len(new_argv):
            new_argv[i + 1] = ctr_bench
        elif a.startswith("--benchmark="):
            new_argv[i] = f"--benchmark={ctr_bench}"

    # ── 4. docker exec orchestrate.py inside the container ────────────────
    ctr_orchestrate = f"{ctr_skill}/orchestrate.py"
    inner_cmd = "python3 " + ctr_orchestrate + " " + " ".join(shlex.quote(a) for a in new_argv)
    print(f"[relay] docker exec: {inner_cmd}", file=sys.stderr)

    if ssh_host:
        full = f"ssh {ssh_host} docker exec {shlex.quote(container)} bash -c {shlex.quote(inner_cmd)}"
        rc = subprocess.run(full, shell=True).returncode
    else:
        rc = subprocess.run(
            ["docker", "exec", container, "bash", "-c", inner_cmd]
        ).returncode

    # ── 5. Pull run_dir back to local ─────────────────────────────────────
    # The run_dir is created under ctr_case (or wherever --baseline lives).
    # We need to find it. For setup, state init prints run_dir to stdout.
    # Simpler: pull everything under ctr_case back.
    local_case_dir = os.path.dirname(os.path.abspath(baseline_local)) if baseline_local else "."
    ctr_case_tar = "/tmp/_relay_case_out.tar.gz"
    if ssh_host:
        _ssh(f"docker exec {shlex.quote(container)} bash -c "
             f"'cd {shlex.quote(ctr_case)} && tar czf {shlex.quote(ctr_case_tar)} .'")
        host_tar = "/tmp/_relay_case_out.tar.gz"
        _ssh(f"docker cp {shlex.quote(container)}:{shlex.quote(ctr_case_tar)} {shlex.quote(host_tar)}")
        subprocess.run(["scp", f"{ssh_host}:{host_tar}", host_tar], check=True)
    else:
        subprocess.run(
            ["docker", "exec", container, "bash", "-c",
             f"cd {shlex.quote(ctr_case)} && tar czf {shlex.quote(ctr_case_tar)} ."],
            check=True,
        )
        subprocess.run(["docker", "cp", f"{container}:{ctr_case_tar}", "/tmp/_relay_case_out.tar.gz"], check=True)

    # Extract into local_case_dir
    os.makedirs(local_case_dir, exist_ok=True)
    subprocess.run(["tar", "xzf", "/tmp/_relay_case_out.tar.gz", "-C", local_case_dir], check=True)
    print(f"[relay] results pulled to {local_case_dir}", file=sys.stderr)
    sys.exit(rc)


def _maybe_relay(argv: list[str]) -> None:
    """If SKILL_DOCKER_CONTAINER is set, relay to container and exit."""
    if os.environ.get("SKILL_DOCKER_CONTAINER", "").strip():
        _relay_to_container(argv)


# ---------------------------------------------------------------------------
# setup  —  steps 0, 1, 2, and open-iter(1)
# ---------------------------------------------------------------------------

def cmd_setup(args: argparse.Namespace) -> None:
    env_json = os.path.abspath(args.env_out or "./env.json")

    # Step 0a: discover user-provided benchmark / UT scripts
    # Explicit --user-benchmark / --user-ut flags override auto-discovery.
    case_dir = os.path.dirname(os.path.abspath(args.baseline))
    user_scripts = _discover_user_scripts(case_dir)

    # Explicit flags win over auto-discovery
    if getattr(args, "user_benchmark", ""):
        user_scripts["user_benchmark"] = os.path.abspath(args.user_benchmark)
        user_scripts["discovery_notes"].append(
            f"User benchmark explicitly specified: {args.user_benchmark}"
        )
    if getattr(args, "user_ut", ""):
        user_scripts["user_ut"] = os.path.abspath(args.user_ut)
        user_scripts["discovery_notes"].append(
            f"User UT explicitly specified: {args.user_ut}"
        )
    if getattr(args, "user_compile", ""):
        user_scripts["user_compile"] = os.path.abspath(args.user_compile)
        user_scripts["discovery_notes"].append(
            f"User compile script explicitly specified: {args.user_compile}"
        )

    for note in user_scripts.get("discovery_notes", []):
        print(f"[discover] {note}", file=sys.stderr)

    # Resolve benchmark to use: user-supplied > args.benchmark > bundled
    effective_benchmark = (
        user_scripts.get("user_benchmark")
        or (os.path.abspath(args.benchmark) if args.benchmark else None)
        or str(SCRIPT_DIR / "benchmark.py")
    )
    if user_scripts.get("user_benchmark"):
        print(
            f"[setup] Using user benchmark: {effective_benchmark}",
            file=sys.stderr,
        )

    # Step 0b: environment check
    rc = _run([sys.executable, _script("check_env.py"), "--out", env_json]).returncode
    if rc != 0:
        sys.exit(f"check_env failed rc={rc}")

    # Step 0c: preflight (baseline + ref contract + dims; run user UT if present)
    preflight_cmd = [
        sys.executable, _script("preflight.py"),
        "--baseline", os.path.abspath(args.baseline),
        "--ref", os.path.abspath(args.ref),
        "--dims", args.dims,
    ]
    if user_scripts.get("user_ut"):
        preflight_cmd += ["--user-ut", user_scripts["user_ut"]]
    rc = _run(preflight_cmd).returncode
    if rc != 0:
        sys.exit("preflight failed — fix baseline/ref/dims above, then retry")

    # Step 1: init run dir + state
    init_cmd = [
        sys.executable, _script("state.py"), "init",
        "--baseline", os.path.abspath(args.baseline),
        "--ref", os.path.abspath(args.ref),
        "--iterations", str(args.iterations),
        "--ncu-num", str(args.ncu_num),
        "--branches", str(args.branches),
        "--dims", args.dims,
        "--env", env_json,
        "--noise-threshold-pct", str(args.noise_threshold_pct),
        "--ptr-size", str(args.ptr_size),
    ]
    if user_scripts.get("user_benchmark"):
        init_cmd += ["--user-benchmark", user_scripts["user_benchmark"]]
    if user_scripts.get("user_ut"):
        init_cmd += ["--user-ut", user_scripts["user_ut"]]
    if user_scripts.get("user_compile"):
        init_cmd += ["--user-compile", user_scripts["user_compile"]]
    init = _run(init_cmd, capture_output=True)
    if init.returncode != 0:
        sys.stderr.write(init.stderr or "")
        sys.exit("state init failed")
    sys.stderr.write(init.stderr or "")

    # Parse run_dir and state_path from state init stdout
    init_info: dict = {}
    try:
        init_info = json.loads(init.stdout or "{}")
    except json.JSONDecodeError:
        for line in reversed((init.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    init_info = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
    run_dir = init_info.get("run_dir")
    state_path = init_info.get("state")
    if not run_dir or not state_path:
        sys.exit(f"could not parse state init output:\n{init.stdout}")

    # Step 2: seed baseline timing
    rc = _run([
        sys.executable, _script("run_iteration.py"), "seed-baseline",
        "--state", state_path,
        "--benchmark", effective_benchmark,
        "--warmup", str(args.warmup),
        "--repeat", str(args.repeat),
    ]).returncode
    if rc != 0:
        sys.exit("baseline seed failed")

    # Step 3a for iter 1: profile best_input (xcu preferred, hipprof fallback)
    rc = _run([
        sys.executable, _script("profile_hcu.py"),
        "--state", state_path,
        "--iter", "1",
        "--which", "best_input",
        "--benchmark", effective_benchmark,
    ]).returncode
    if rc != 0:
        print("[warn] hcu profiling degraded or unavailable", file=sys.stderr)

    # Step 3b for iter 1: roofline gap computation
    _run([
        sys.executable, _script("roofline.py"),
        "--state", state_path,
        "--iter", "1",
    ])

    # Check for early stop
    iter1_roofline = os.path.join(run_dir, "iterv1", "roofline.json")
    early_stop = False
    if os.path.isfile(iter1_roofline):
        early_stop = _read(iter1_roofline).get("near_peak", False)

    # Create branch dirs for iter 1
    state = _read(state_path)
    num_branches = state.get("branches", 4)
    for b in range(1, num_branches + 1):
        os.makedirs(os.path.join(run_dir, "iterv1", "branches", f"b{b}"), exist_ok=True)

    print(json.dumps({
        "run_dir": run_dir,
        "state": state_path,
        "env": env_json,
        "early_stop": early_stop,
        "next_step": (
            "Agent should now read iterv1/roofline.json (axis budgets), "
            "iterv1/hcu_top.json, and state.json, then write "
            f"iterv1/branches/b{{1..{num_branches}}}/kernel.<ext>, "
            "iterv1/methods.json, and iterv1/analysis.md. "
            f"After that, run: orchestrate.py close-iter --run-dir {run_dir} --iter 1"
        ) if not early_stop else "Near roofline peak — consider stopping.",
    }, indent=2))


# ---------------------------------------------------------------------------
# open-iter  —  profile + roofline for iteration N (when not done by setup)
# ---------------------------------------------------------------------------

def cmd_open_iter(args: argparse.Namespace) -> None:
    state_path = os.path.join(args.run_dir, "state.json")
    if not os.path.isfile(state_path):
        sys.exit(f"state.json missing: {state_path}")
    state = _read(state_path)

    effective_benchmark = (
        state.get("user_benchmark")
        or os.path.abspath(args.benchmark)
    )

    # Profile best_input for this iteration (xcu preferred, hipprof fallback)
    rc = _run([
        sys.executable, _script("profile_hcu.py"),
        "--state", state_path,
        "--iter", str(args.iter),
        "--which", "best_input",
        "--benchmark", effective_benchmark,
    ]).returncode
    if rc != 0:
        print("[warn] hcu profiling degraded or unavailable", file=sys.stderr)

    # Roofline gap computation
    _run([
        sys.executable, _script("roofline.py"),
        "--state", state_path,
        "--iter", str(args.iter),
    ])

    # Check early stop
    iter_dir = os.path.join(args.run_dir, f"iterv{args.iter}")
    early_stop = False
    roofline_path = os.path.join(iter_dir, "roofline.json")
    if os.path.isfile(roofline_path):
        early_stop = _read(roofline_path).get("near_peak", False)

    # Create branch dirs
    num_branches = state.get("branches", 4)
    for b in range(1, num_branches + 1):
        os.makedirs(os.path.join(iter_dir, "branches", f"b{b}"), exist_ok=True)

    print(json.dumps({
        "iter": args.iter,
        "early_stop": early_stop,
        "branches_dir": os.path.join(iter_dir, "branches"),
        "num_branches": num_branches,
        "next_step": (
            f"Agent should read iterv{args.iter}/roofline.json and hcu_top.json, "
            f"write {num_branches} branch kernels under "
            f"iterv{args.iter}/branches/b{{1..{num_branches}}}/kernel.<ext>, "
            f"plus iterv{args.iter}/methods.json and iterv{args.iter}/analysis.md. "
            f"Then run: orchestrate.py close-iter --run-dir {args.run_dir} --iter {args.iter}"
        ) if not early_stop else "Near roofline peak — consider stopping.",
    }, indent=2))


# ---------------------------------------------------------------------------
# close-iter  —  branch explore → hipprof → ablate → ISA check → update
# ---------------------------------------------------------------------------

def cmd_close_iter(args: argparse.Namespace) -> None:
    state_path = os.path.join(args.run_dir, "state.json")
    if not os.path.isfile(state_path):
        sys.exit(f"state.json missing: {state_path}")
    state = _read(state_path)

    effective_benchmark = (
        state.get("user_benchmark")
        or os.path.abspath(args.benchmark)
    )
    user_ut = state.get("user_ut")

    iter_dir = os.path.join(args.run_dir, f"iterv{args.iter}")
    methods_json = os.path.join(iter_dir, "methods.json")
    if not os.path.isfile(methods_json):
        sys.exit(f"methods.json missing at {methods_json}")

    # Step 3e: validate methods before branching
    _run([
        sys.executable, _script("validate_methods.py"),
        "--methods", methods_json,
        "--state", state_path,
    ])

    # Step 3f: branch explore — compile + benchmark all branches, pick champion
    branch_result = _run([
        sys.executable, _script("branch_explore.py"),
        "--state", state_path,
        "--iter", str(args.iter),
        "--benchmark", effective_benchmark,
        "--warmup", str(args.warmup),
        "--repeat", str(args.repeat),
    ], capture_output=True)
    sys.stderr.write(branch_result.stderr or "")

    if branch_result.returncode == 2:
        print(json.dumps({
            "iter": args.iter,
            "status": "all_branches_failed",
            "guidance": "Agent should fix the kernels and retry close-iter.",
        }, indent=2))
        sys.exit(2)
    if branch_result.returncode != 0:
        sys.exit(f"branch_explore failed rc={branch_result.returncode}")

    # Find champion kernel written by branch_explore
    kernel = next(
        (os.path.join(iter_dir, f"kernel{ext}") for ext in KERNEL_EXTS
         if os.path.isfile(os.path.join(iter_dir, f"kernel{ext}"))),
        None,
    )
    if not kernel:
        sys.exit("No champion kernel found after branch_explore")

    bench_json = os.path.join(iter_dir, "bench.json")
    if not os.path.isfile(bench_json):
        sys.exit("bench.json missing for champion kernel")

    bench = _read(bench_json)
    passed = bool(bench.get("correctness", {}).get("passed", False))
    if not passed:
        print(json.dumps({
            "iter": args.iter,
            "status": "validation_failed",
            "bench_json": bench_json,
            "guidance": "Agent should fix the kernel and re-run close-iter.",
        }, indent=2))
        sys.exit(2)

    # Step 3g-pre: run user UT against champion kernel (if user UT present)
    if user_ut:
        print(f"[close-iter] Running user UT: {user_ut}", file=sys.stderr)
        ut_log = os.path.join(iter_dir, "user_ut.log")
        ut_result = _run(
            [sys.executable, "-m", "pytest", user_ut, "-v", "--tb=short"],
            capture_output=True,
        )
        with open(ut_log, "w", encoding="utf-8") as f:
            f.write(ut_result.stdout or "")
            f.write(ut_result.stderr or "")
        if ut_result.returncode != 0:
            print(json.dumps({
                "iter": args.iter,
                "status": "user_ut_failed",
                "user_ut": user_ut,
                "ut_log": ut_log,
                "guidance": (
                    "Champion kernel passed ref.py correctness but failed user UT. "
                    "Fix the kernel and re-run close-iter."
                ),
            }, indent=2))
            sys.exit(2)
        print(f"[close-iter] User UT passed. Log: {ut_log}", file=sys.stderr)

    # Step 3g: HCU profile on champion kernel (xcu preferred, hipprof fallback)
    rc = _run([
        sys.executable, _script("profile_hcu.py"),
        "--state", state_path,
        "--iter", str(args.iter),
        "--which", "kernel",
        "--benchmark", effective_benchmark,
        "--promote-if-best",
    ]).returncode
    if rc != 0:
        print("[warn] hcu profiling of champion kernel failed", file=sys.stderr)

    # Step 3h: ablation attribution (only if ablation kernels exist)
    attribution_path = os.path.join(iter_dir, "attribution.json")
    ablation_dir = os.path.join(iter_dir, "ablations")
    if os.path.isdir(ablation_dir):
        _run([
            sys.executable, _script("ablate.py"),
            "--state", state_path,
            "--iter", str(args.iter),
            "--benchmark", effective_benchmark,
        ])

    # Step 3i: HCU ISA verification (isa_check.py — NOT sass_check.py)
    isa_check_path = os.path.join(iter_dir, "isa_check.json")
    _run([
        sys.executable, _script("isa_check.py"),
        "--state", state_path,
        "--iter", str(args.iter),
    ])

    # Step 3j: state update — classify methods, update frontier, etc.
    update_cmd = [
        sys.executable, _script("state.py"), "update",
        "--state", state_path,
        "--iter", str(args.iter),
        "--kernel", kernel,
        "--bench", bench_json,
        "--methods-json", methods_json,
        "--retries", str(args.retries),
    ]
    if os.path.isfile(attribution_path):
        update_cmd.extend(["--attribution", attribution_path])
    if os.path.isfile(isa_check_path):
        update_cmd.extend(["--isa-check", isa_check_path])

    rc = _run(update_cmd).returncode
    if rc != 0:
        sys.exit("state update failed")

    # Propagate best profile output if champion is new best
    state = _read(state_path)
    if os.path.abspath(state.get("best_file", "")) == os.path.abspath(kernel):
        profile_output = os.path.join(iter_dir, "kernel.xcu")
        if not os.path.isdir(profile_output):
            profile_output = os.path.join(iter_dir, "kernel.hipprof")
        _run([
            sys.executable, _script("state.py"), "set-best-hipprof-output",
            "--state", state_path,
            "--hipprof-output", profile_output,
        ])

    # Pre-open next iteration: profile + roofline
    next_iter = args.iter + 1
    state = _read(state_path)
    early_stop = False
    if next_iter <= state.get("iterations_total", 0):
        _run([
            sys.executable, _script("profile_hcu.py"),
            "--state", state_path,
            "--iter", str(next_iter),
            "--which", "best_input",
            "--benchmark", effective_benchmark,
        ])
        _run([
            sys.executable, _script("roofline.py"),
            "--state", state_path,
            "--iter", str(next_iter),
        ])
        roofline_path = os.path.join(state["run_dir"], f"iterv{next_iter}", "roofline.json")
        if os.path.isfile(roofline_path):
            early_stop = _read(roofline_path).get("near_peak", False)

        # Create branch dirs for next iter
        for b in range(1, state.get("branches", 4) + 1):
            os.makedirs(
                os.path.join(state["run_dir"], f"iterv{next_iter}", "branches", f"b{b}"),
                exist_ok=True,
            )

    print(json.dumps({
        "iter": args.iter,
        "status": "closed",
        "best_ms": state.get("best_metric_ms"),
        "next_iter": next_iter if next_iter <= state.get("iterations_total", 0) else None,
        "early_stop": early_stop,
        "state": state_path,
    }, indent=2))


# ---------------------------------------------------------------------------
# finalize  —  step 4
# ---------------------------------------------------------------------------

def cmd_finalize(args: argparse.Namespace) -> None:
    state_path = os.path.join(args.run_dir, "state.json")
    summary_path = os.path.join(args.run_dir, "summary.md")
    rc = _run([
        sys.executable, _script("summarize.py"),
        "--state", state_path,
        "--out", summary_path,
    ]).returncode
    if rc != 0:
        sys.exit("summarize failed")
    print(json.dumps({"summary": summary_path}, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    _default_bench = str(SCRIPT_DIR / "benchmark.py")

    # setup
    ps = sub.add_parser("setup", help="Initialize run, seed baseline, open iter 1")
    ps.add_argument("--baseline", required=True, help="Baseline kernel file path")
    ps.add_argument("--ref", required=True, help="Reference kernel file path")
    ps.add_argument("--benchmark", default=_default_bench)
    ps.add_argument(
        "--user-benchmark", default="",
        help="Explicit path to user-provided benchmark script (overrides auto-discovery)",
    )
    ps.add_argument(
        "--user-ut", default="",
        help="Explicit path to user-provided UT script (overrides auto-discovery)",
    )
    ps.add_argument(
        "--user-compile", default="",
        help="Explicit path to user-provided compile script or command file (overrides auto-discovery)",
    )
    ps.add_argument("--iterations", type=int, default=3)
    ps.add_argument("--ncu-num", type=int, default=5, help="Top-N metrics per axis in hcu_top.json")
    ps.add_argument("--branches", type=int, default=4, help="K branches per iteration")
    ps.add_argument("--dims", required=True, help='JSON dict of name->int, e.g. \'{"B":1,"N":1024}\'')
    ps.add_argument("--noise-threshold-pct", type=float, default=2.0)
    ps.add_argument("--ptr-size", type=int, default=0)
    ps.add_argument("--env-out", default="", help="Path to write env.json")
    ps.add_argument("--warmup", type=int, default=10)
    ps.add_argument("--repeat", type=int, default=20)
    ps.set_defaults(func=cmd_setup)

    # open-iter
    po = sub.add_parser("open-iter", help="Profile + roofline for iteration N")
    po.add_argument("--run-dir", required=True)
    po.add_argument("--iter", type=int, required=True)
    po.add_argument("--benchmark", default=_default_bench)
    po.set_defaults(func=cmd_open_iter)

    # close-iter
    pc = sub.add_parser(
        "close-iter",
        help="Branch-explore → champion → xcu/hipprof → ablate → ISA check → state update",
    )
    pc.add_argument("--run-dir", required=True)
    pc.add_argument("--iter", type=int, required=True)
    pc.add_argument("--benchmark", default=_default_bench)
    pc.add_argument("--warmup", type=int, default=10)
    pc.add_argument("--repeat", type=int, default=20)
    pc.add_argument("--retries", type=int, default=0)
    pc.set_defaults(func=cmd_close_iter)

    # finalize
    pf = sub.add_parser("finalize", help="Emit summary.md from state.json")
    pf.add_argument("--run-dir", required=True)
    pf.set_defaults(func=cmd_finalize)

    # Relay to container before parsing — exits here if remote mode
    _maybe_relay(sys.argv[1:])

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
