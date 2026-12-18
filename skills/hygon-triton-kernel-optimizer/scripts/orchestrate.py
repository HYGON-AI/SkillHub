#!/usr/bin/env python3
"""End-to-end orchestrator (v2 — roofline-driven, branch-and-select).

Subcommands:
  setup       Steps 0-1 plus 2a/2b for iter 1:
              check_env, preflight, init, seed baseline, profile+roofline
  open-iter   Steps 2a/2b: profile best_input → hcu_top → roofline → axis budgets
  close-iter  Steps 2f-2k: memory-audit gate → branch explore → champion → profile+IRs → ablate → ISA check → update
  finalize    Step 3: emit final_kernel.py, final_config.json, final manifest,
              summary.md

Agent-side SKILL.md steps 2c-2e/2g happen outside this script:
query KB, choose methods, write branch kernels/adapters, and repair failed branches.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
KERNEL_EXTS = (".hip", ".cu", ".cpp", ".cc", ".cxx", ".py")


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    """Add config-related CLI arguments to a subparser."""
    parser.add_argument("--config-json", type=str, default="",
                        help="Inline JSON config for benchmark overrides")
    parser.add_argument("--config-path", type=str, default="",
                        help="Path to a JSON config file for benchmark overrides")
    parser.add_argument("--config-key", type=str, default="",
                        help="Dot-separated key to select a sub-config within --config-path")
    parser.add_argument("--disable-autotune", action="store_true", default=False,
                        help="Disable triton.autotune in benchmark runs")
    parser.add_argument("--target-arch", type=str, default="",
                        help="Target architecture (e.g. gfx90a) for compilation")


def _config_args_to_cmd(args) -> list[str]:
    """Return a list of command-line flag strings for the config args."""
    cmd: list[str] = []
    if getattr(args, "config_json", ""):
        cmd += ["--config-json", args.config_json]
    if getattr(args, "config_path", ""):
        cmd += ["--config-path", args.config_path]
    if getattr(args, "config_key", ""):
        cmd += ["--config-key", args.config_key]
    if getattr(args, "disable_autotune", False):
        cmd += ["--disable-autotune"]
    if getattr(args, "target_arch", ""):
        cmd += ["--target-arch", args.target_arch]
    return cmd


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print(f"[run] {' '.join(cmd)}", file=sys.stderr)
    return subprocess.run(cmd, text=True, **kw)


def _read(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _profile_cmd(state_path: str, iteration: int, which: str, benchmark: str, args) -> list[str]:
    return [
        sys.executable, str(SCRIPT_DIR / "profile_hcu.py"),
        "--state", state_path,
        "--iter", str(iteration),
        "--which", which,
        "--benchmark", os.path.abspath(benchmark),
    ] + _config_args_to_cmd(args)


def _profile_artifact_from_top(iter_dir: str, default_path: str) -> str:
    top_path = os.path.join(iter_dir, "hcu_top.json")
    if not os.path.isfile(top_path):
        return default_path
    try:
        top = _read(top_path)
    except Exception:
        return default_path
    return top.get("profiler_output") or top.get("xcu_output") or top.get("hipprof_output") or default_path


def _dims_to_cmd(dims: dict) -> list[str]:
    return [f"--{k}={v}" for k, v in (dims or {}).items()]


def _best_history_entry(state: dict) -> dict:
    best = os.path.abspath(state.get("best_file") or "")
    best_ms = state.get("best_metric_ms")
    for item in reversed(state.get("history", [])):
        item_file = os.path.abspath(item.get("kernel_file") or "")
        if best and item_file == best:
            return item
        if best_ms is not None and item.get("ms") == best_ms:
            return item
    return {}


def _copytree_replace(src: str, dst: str) -> bool:
    if not os.path.exists(src):
        return False
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return True


def _copyfile_if_exists(src: str, dst: str) -> bool:
    if not os.path.isfile(src):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _aggregate_attempt_timeline(run_dir: str) -> str:
    events: list[dict] = []
    for iter_dir in sorted(Path(run_dir).glob("iterv*")):
        path = iter_dir / "attempt_timeline.json"
        if not path.is_file():
            continue
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(loaded, dict):
            loaded = [loaded]
        if isinstance(loaded, list):
            events.extend(item for item in loaded if isinstance(item, dict))
    out = os.path.join(run_dir, "attempt_timeline.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(events, f, indent=2, ensure_ascii=False)
    return out


def _stage_final_artifacts(run_dir: str, state: dict) -> dict:
    entry = _best_history_entry(state)
    best_iter = entry.get("iter")
    staged: dict[str, str | bool | None] = {"best_iter": best_iter}
    final_cache = os.path.join(run_dir, "irs", "final_cache")

    if best_iter is not None:
        cache_candidates = [
            os.path.join(run_dir, f"iterv{best_iter}", "irs", "kernel"),
            os.path.join(run_dir, f"iterv{best_iter}", "irs", "best_input"),
        ]
    else:
        cache_candidates = []
    cache_candidates.append(os.path.join(run_dir, "iterv1", "irs", "best_input"))

    final_cache_source = ""
    for candidate in cache_candidates:
        if os.path.isdir(candidate):
            final_cache_source = candidate
            break
    staged["run_final_cache"] = _copytree_replace(final_cache_source, final_cache) if final_cache_source else False
    staged["run_final_cache_source"] = final_cache_source or None

    case_dir = os.path.dirname(os.path.abspath(run_dir))
    for src_name, dst_name in (
        ("final_kernel.py", "optimized_kernel.py"),
        ("final_config.json", "optimized_config.json"),
        ("summary.md", "optimization_summary.md"),
        ("final_bench.json", "final_bench.json"),
        ("final_kernel_manifest.json", "final_kernel_manifest.json"),
        ("attempt_timeline.json", "attempt_timeline.json"),
        ("attempt_timeline.svg", "attempt_timeline.svg"),
    ):
        _copyfile_if_exists(
            os.path.join(run_dir, src_name),
            os.path.join(case_dir, dst_name),
        )
    if os.path.isdir(final_cache):
        _copytree_replace(final_cache, os.path.join(case_dir, "irs", "final_cache"))
    if best_iter is not None:
        iter_kernel_irs = os.path.join(run_dir, f"iterv{best_iter}", "irs", "kernel")
        if os.path.isdir(iter_kernel_irs):
            _copytree_replace(iter_kernel_irs, os.path.join(case_dir, "irs", f"iterv{best_iter}_kernel"))
    staged["case_dir"] = case_dir
    return staged


# ---------------------------------------------------------------------------
# setup  —  SKILL.md steps 0-1, then 2a/2b for iter 1
# ---------------------------------------------------------------------------

def cmd_setup(args):
    env_json = os.path.abspath(args.env_out or "./env.json")

    # Step 0: check_env
    rc = _run([sys.executable, str(SCRIPT_DIR / "check_env.py"),
               "--out", env_json]).returncode
    if rc != 0:
        sys.exit(f"check_env failed rc={rc}")

    # Step 0: preflight validates the setup()/run_kernel() and ref contracts
    rc = _run([
        sys.executable, str(SCRIPT_DIR / "preflight.py"),
        "--baseline", os.path.abspath(args.baseline),
        "--ref", os.path.abspath(args.ref),
        "--dims", args.dims,
    ]).returncode
    if rc != 0:
        sys.exit("preflight failed — fix baseline/ref/dims above, then retry")

    # Step 1: init run dir + state
    init_cmd = [
        sys.executable, str(SCRIPT_DIR / "state.py"), "init",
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
    if args.allow_nested_run_baseline:
        init_cmd.append("--allow-nested-run-baseline")
    if args.allow_duplicate_dims:
        init_cmd.append("--allow-duplicate-dims")
    init = _run(init_cmd, capture_output=True)
    if init.returncode != 0:
        sys.stderr.write(init.stderr or "")
        sys.exit("state init failed")
    sys.stderr.write(init.stderr or "")

    init_info = {}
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

    # Step 1: seed baseline
    rc = _run([
        sys.executable, str(SCRIPT_DIR / "run_iteration.py"), "seed-baseline",
        "--state", state_path,
        "--benchmark", os.path.abspath(args.benchmark),
        "--warmup", str(args.warmup),
        "--repeat", str(args.repeat),
    ] + _config_args_to_cmd(args)).returncode
    if rc != 0:
        sys.exit("baseline seed failed")

    # Step 2a for iter 1: profile best_input
    rc = _run(_profile_cmd(state_path, 1, "best_input", args.benchmark, args)).returncode
    if rc != 0:
        print("[warn] HCU profiling failed or degraded", file=sys.stderr)

    # Step 2b for iter 1: roofline
    rc = _run([
        sys.executable, str(SCRIPT_DIR / "roofline.py"),
        "--state", state_path,
        "--iter", "1",
    ]).returncode

    # Step 2b: check for near-peak early stop
    iter_dir = os.path.join(run_dir, "iterv1")
    roofline_path = os.path.join(iter_dir, "roofline.json")
    early_stop = False
    if os.path.isfile(roofline_path):
        roofline = _read(roofline_path)
        early_stop = roofline.get("near_peak", False)

    print(json.dumps({
        "run_dir": run_dir,
        "state": state_path,
        "env": env_json,
        "early_stop": early_stop,
        "next_step": (
            "Agent host: follow references/stage_cards/01_semantic.md → write iterv1/analysis.md "
            "from templates/analysis_min.md; then query_kb.py --out-dir iterv1; "
            "if memory budget/symptoms, follow stage_cards/02_memory_audit.md; "
            "then stage_cards/03_method_pick.md → methods.json + branches; "
            "run validate_methods.py and analyze_memory_access.py --scan-only; "
            "then: orchestrate.py close-iter --run-dir <run_dir> --iter 1"
        ) if not early_stop else "Near roofline — consider stopping.",
    }, indent=2))


# ---------------------------------------------------------------------------
# open-iter  —  SKILL.md steps 2a/2b for iteration N
# ---------------------------------------------------------------------------

def cmd_open_iter(args):
    state_path = os.path.join(args.run_dir, "state.json")
    if not os.path.isfile(state_path):
        sys.exit(f"state.json missing: {state_path}")

    state = _read(state_path)

    # Step 2a: profile best_input for this iter
    rc = _run(_profile_cmd(state_path, args.iter, "best_input", args.benchmark, args)).returncode
    if rc != 0:
        print("[warn] HCU profiling failed or degraded", file=sys.stderr)

    # Step 2b: roofline + axis budgets
    rc = _run([
        sys.executable, str(SCRIPT_DIR / "roofline.py"),
        "--state", state_path,
        "--iter", str(args.iter),
    ]).returncode

    # Step 2b: check for near-peak early stop
    iter_dir = os.path.join(args.run_dir, f"iterv{args.iter}")
    roofline_path = os.path.join(iter_dir, "roofline.json")
    early_stop = False
    if os.path.isfile(roofline_path):
        roofline = _read(roofline_path)
        early_stop = roofline.get("near_peak", False)

    # Prepare branch dirs for agent-side step 2e
    num_branches = state.get("branches", 4)
    branches_dir = os.path.join(iter_dir, "branches")
    for b in range(1, num_branches + 1):
        os.makedirs(os.path.join(branches_dir, f"b{b}"), exist_ok=True)

    print(json.dumps({
        "iter": args.iter,
        "early_stop": early_stop,
        "branches_dir": branches_dir,
        "num_branches": num_branches,
        "next_step": (
            f"Agent host: carry Logic in iterv{args.iter}/analysis.md (templates/analysis_min.md); "
            f"query_kb.py --out-dir iterv{args.iter}; "
            f"if memory budget/symptoms → stage_cards/02_memory_audit.md; "
            f"then stage_cards/03_method_pick.md → methods.json + "
            f"branches/b{{1..{num_branches}}}/kernel.<ext>; "
            f"validate_methods.py + analyze_memory_access.py --scan-only; "
            f"then: orchestrate.py close-iter --run-dir {args.run_dir} --iter {args.iter}"
        ) if not early_stop else "Near roofline — consider stopping.",
    }, indent=2))


# ---------------------------------------------------------------------------
# close-iter  —  SKILL.md steps 2f-2k
# ---------------------------------------------------------------------------

def cmd_close_iter(args):
    state_path = os.path.join(args.run_dir, "state.json")
    if not os.path.isfile(state_path):
        sys.exit(f"state.json missing: {state_path}")

    state = _read(state_path)
    iter_dir = os.path.join(args.run_dir, f"iterv{args.iter}")
    methods_json = os.path.join(iter_dir, "methods.json")
    if not os.path.isfile(methods_json):
        sys.exit(f"methods.json missing at {methods_json}")

    # Validate agent-side step 2d output before exploring branches.
    analysis_path = os.path.join(iter_dir, "analysis.md")
    analysis_check = _run([
        sys.executable, str(SCRIPT_DIR / "validate_methods.py"),
        "--analysis", analysis_path,
    ], capture_output=True)
    if analysis_check.returncode != 0:
        try:
            payload = json.loads(analysis_check.stdout or "{}")
            errors = payload.get("errors", [analysis_check.stdout or "analysis.md invalid"])
        except json.JSONDecodeError:
            errors = [analysis_check.stdout or analysis_check.stderr or "analysis.md invalid"]
        print(json.dumps({
            "iter": args.iter,
            "status": "analysis_invalid",
            "errors": errors,
            "guidance": (
                "Write a non-placeholder ## Kernel Computation Logic section in "
                f"{analysis_path} before close-iter."
            ),
        }, indent=2))
        sys.exit(3)

    memory_audit_check = _run([
        sys.executable, str(SCRIPT_DIR / "analyze_memory_access.py"),
        "--state", state_path,
        "--iter", str(args.iter),
    ], capture_output=True)
    if memory_audit_check.returncode != 0:
        try:
            payload = json.loads(memory_audit_check.stdout or "{}")
            errors = payload.get("analysis", {}).get("errors", [])
            trigger_reasons = payload.get("trigger_reasons", [])
            out_path = payload.get("out")
        except json.JSONDecodeError:
            errors = [memory_audit_check.stdout or memory_audit_check.stderr or "memory audit invalid"]
            trigger_reasons = []
            out_path = None
        print(json.dumps({
            "iter": args.iter,
            "status": "memory_audit_invalid",
            "trigger_reasons": trigger_reasons,
            "errors": errors,
            "memory_access_audit": out_path or os.path.join(iter_dir, "memory_access_audit.json"),
            "guidance": (
                "Complete ## Memory Vectorization Audit in analysis.md with canonical "
                "blocked ids and source/TTGIR/ISA evidence before close-iter."
            ),
        }, indent=2))
        sys.exit(4)

    # Step 2f: branch explore — compile + benchmark all branches
    branch_result = _run([
        sys.executable, str(SCRIPT_DIR / "branch_explore.py"),
        "--state", state_path,
        "--iter", str(args.iter),
        "--benchmark", os.path.abspath(args.benchmark),
        "--warmup", str(args.warmup),
        "--repeat", str(args.repeat),
    ] + _config_args_to_cmd(args), capture_output=True)
    sys.stderr.write(branch_result.stderr or "")

    if branch_result.returncode == 2:
        # Step 2g: agent repairs failed/invalid branches, then retries close-iter.
        print(json.dumps({
            "iter": args.iter,
            "status": "all_branches_failed",
            "guidance": "The agent should fix the kernels/adapters and retry close-iter.",
        }, indent=2))
        sys.exit(2)
    if branch_result.returncode != 0:
        sys.exit(f"branch_explore failed rc={branch_result.returncode}")

    # Find champion kernel
    kernel = None
    for ext in KERNEL_EXTS:
        candidate = os.path.join(iter_dir, f"kernel{ext}")
        if os.path.isfile(candidate):
            kernel = candidate
            break
    if not kernel:
        sys.exit(f"No champion kernel found after branch_explore")

    bench_json = os.path.join(iter_dir, "bench.json")
    if not os.path.isfile(bench_json):
        sys.exit(f"bench.json missing for champion")

    bench = _read(bench_json)
    passed = bool(bench.get("correctness", {}).get("passed", False))

    if not passed:
        # Step 2g: agent repairs validation failures, then retries close-iter.
        print(json.dumps({
            "iter": args.iter,
            "status": "validation_failed",
            "bench_json": bench_json,
            "guidance": "The agent should fix the kernel and re-run close-iter.",
        }, indent=2))
        sys.exit(2)

    # Step 2h: profile champion and capture Triton IR/cache artifacts.
    profile_cmd = _profile_cmd(state_path, args.iter, "kernel", args.benchmark, args)
    profile_cmd.append("--promote-if-best")
    rc = _run(profile_cmd).returncode
    if rc != 0:
        print("[warn] HCU profiling of champion failed", file=sys.stderr)

    # Step 2i: ablation attribution (optional — runs if ablation kernels exist)
    attribution_path = os.path.join(iter_dir, "attribution.json")
    ablation_dir = os.path.join(iter_dir, "ablations")
    if os.path.isdir(ablation_dir):
        _run([
            sys.executable, str(SCRIPT_DIR / "ablate.py"),
            "--state", state_path,
            "--iter", str(args.iter),
            "--benchmark", os.path.abspath(args.benchmark),
        ] + _config_args_to_cmd(args))

    # Step 2j: HCU ISA verification
    isa_check_path = os.path.join(iter_dir, "isa_check.json")
    _run([
        sys.executable, str(SCRIPT_DIR / "isa_check.py"),
        "--state", state_path,
        "--iter", str(args.iter),
    ])

    # Step 2k: update state
    update_cmd = [
        sys.executable, str(SCRIPT_DIR / "state.py"), "update",
        "--state", state_path,
        "--iter", str(args.iter),
        "--kernel", kernel,
        "--bench", bench_json,
        "--methods-json", methods_json,
        "--retries", str(args.retries),
    ] + _config_args_to_cmd(args)
    if os.path.isfile(attribution_path):
        update_cmd.extend(["--attribution", attribution_path])
    if os.path.isfile(isa_check_path):
        update_cmd.extend(["--isa-check", isa_check_path])

    rc = _run(update_cmd).returncode
    if rc != 0:
        sys.exit("state update failed")

    state = _read(state_path)
    hipprof_output = _profile_artifact_from_top(iter_dir, os.path.join(iter_dir, "kernel.hipprof"))
    if os.path.abspath(state.get("best_file", "")) == os.path.abspath(kernel):
        _run([
            sys.executable, str(SCRIPT_DIR / "state.py"), "set-best-hipprof-output",
            "--state", state_path,
            "--hipprof-output", hipprof_output,
        ])

    # Open next iteration with steps 2a/2b if needed.
    state = _read(state_path)
    next_iter = args.iter + 1
    if next_iter <= state["iterations_total"]:
        # Steps 2a/2b for next iter: profile best_input + roofline
        _run(_profile_cmd(state_path, next_iter, "best_input", args.benchmark, args))
        _run([
            sys.executable, str(SCRIPT_DIR / "roofline.py"),
            "--state", state_path,
            "--iter", str(next_iter),
        ])

        # Step 2b: check for near-peak early stop
        roofline_path = os.path.join(state["run_dir"], f"iterv{next_iter}", "roofline.json")
        early_stop = False
        if os.path.isfile(roofline_path):
            roofline = _read(roofline_path)
            early_stop = roofline.get("near_peak", False)
    else:
        early_stop = False

    print(json.dumps({
        "iter": args.iter,
        "status": "closed",
        "best_ms": state.get("best_metric_ms"),
        "next_iter": next_iter if next_iter <= state["iterations_total"] else None,
        "early_stop": early_stop,
        "state": state_path,
    }, indent=2))


# ---------------------------------------------------------------------------
# finalize  —  SKILL.md step 3
# ---------------------------------------------------------------------------

def cmd_finalize(args):
    state_path = os.path.join(args.run_dir, "state.json")
    summary_path = os.path.join(args.run_dir, "summary.md")
    final_kernel_path = os.path.join(args.run_dir, "final_kernel.py")
    final_config_path = os.path.join(args.run_dir, "final_config.json")
    final_manifest_path = os.path.join(args.run_dir, "final_kernel_manifest.json")
    final_bench_path = os.path.join(args.run_dir, "final_bench.json")
    rc = _run([
        sys.executable, str(SCRIPT_DIR / "finalize_kernel.py"),
        "--state", state_path,
        "--out", final_kernel_path,
        "--config-out", final_config_path,
        "--manifest-out", final_manifest_path,
    ]).returncode
    if rc != 0:
        sys.exit("final kernel generation failed")

    state = _read(state_path)
    bench_cmd = [
        sys.executable, str(SCRIPT_DIR / "benchmark.py"),
        final_kernel_path,
        "--ref", state["ref_file"],
        "--warmup", "10",
        "--repeat", "20",
        "--json-out", final_bench_path,
        "--config-path", final_config_path,
        "--disable-autotune",
    ] + _dims_to_cmd(state.get("dims", {}))
    target_arch = state.get("target_arch")
    if target_arch:
        bench_cmd.extend(["--target-arch", str(target_arch)])
    rc = _run(bench_cmd).returncode
    if rc != 0:
        sys.exit("final benchmark failed")

    _aggregate_attempt_timeline(args.run_dir)
    _stage_final_artifacts(args.run_dir, state)

    rc = _run([
        sys.executable, str(SCRIPT_DIR / "summarize.py"),
        "--state", state_path,
        "--out", summary_path,
    ]).returncode
    if rc != 0:
        sys.exit("summarize failed")

    # Re-copy files that summarize.py creates or refreshes.
    state = _read(state_path)
    staged = _stage_final_artifacts(args.run_dir, state)
    print(json.dumps({
        "summary": summary_path,
        "final_kernel": final_kernel_path,
        "final_config": final_config_path,
        "final_manifest": final_manifest_path,
        "final_bench": final_bench_path,
        "attempt_timeline": os.path.join(args.run_dir, "attempt_timeline.json"),
        "attempt_timeline_svg": os.path.join(args.run_dir, "attempt_timeline.svg"),
        "case_dir": staged.get("case_dir"),
    }, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    _default_bench = str(SCRIPT_DIR / "benchmark.py")

    ps = sub.add_parser("setup")
    ps.add_argument("--baseline", required=True)
    ps.add_argument("--ref", required=True)
    ps.add_argument("--benchmark", default=_default_bench)
    ps.add_argument("--iterations", type=int, default=3)
    ps.add_argument("--ncu-num", type=int, default=5)
    ps.add_argument("--branches", type=int, default=4)
    ps.add_argument("--dims", required=True, help="JSON dict of name->int")
    ps.add_argument("--noise-threshold-pct", type=float, default=2.0)
    ps.add_argument("--ptr-size", type=int, default=0)
    ps.add_argument("--env-out", type=str, default="")
    ps.add_argument("--warmup", type=int, default=10)
    ps.add_argument("--repeat", type=int, default=20)
    ps.add_argument("--allow-nested-run-baseline", action="store_true",
                    help="Allow setup from a baseline under an existing run_* directory.")
    ps.add_argument("--allow-duplicate-dims", action="store_true",
                    help="Allow creating another run_* with dims matching an existing sibling run.")
    _add_config_args(ps)
    ps.set_defaults(func=cmd_setup)

    po = sub.add_parser("open-iter")
    po.add_argument("--run-dir", required=True)
    po.add_argument("--iter", type=int, required=True)
    po.add_argument("--benchmark", default=_default_bench)
    _add_config_args(po)
    po.set_defaults(func=cmd_open_iter)

    pc = sub.add_parser("close-iter")
    pc.add_argument("--run-dir", required=True)
    pc.add_argument("--iter", type=int, required=True)
    pc.add_argument("--benchmark", default=_default_bench)
    pc.add_argument("--warmup", type=int, default=10)
    pc.add_argument("--repeat", type=int, default=20)
    pc.add_argument("--retries", type=int, default=0)
    _add_config_args(pc)
    pc.set_defaults(func=cmd_close_iter)

    pf = sub.add_parser("finalize")
    pf.add_argument("--run-dir", required=True)
    pf.set_defaults(func=cmd_finalize)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
