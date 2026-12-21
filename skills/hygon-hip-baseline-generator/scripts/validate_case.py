#!/usr/bin/env python3
"""Gate validation: run preflight + benchmark on the generated case.

Calls:
  <optimizer-skill>/scripts/preflight.py
  <optimizer-skill>/scripts/benchmark.py

Writes <case-dir>/baseline_bench.json on success.
Exits 0 only when benchmark reports correctness.passed = true.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

KERNEL_EXTS = (".hip", ".cu", ".cpp", ".cc", ".cxx", ".py")


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print(f"[validate] {' '.join(str(c) for c in cmd)}", file=sys.stderr)
    return subprocess.run(cmd, text=True, **kw)


def _read(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _optimizer_dir(optimizer_skill: str, case_dir: str) -> Path:
    if optimizer_skill:
        return Path(optimizer_skill)
    skill_dir = Path(__file__).resolve().parents[1]
    candidate = skill_dir.parent / "hygon-hip-kernel-optimizer"
    if candidate.is_dir():
        return candidate
    raise SystemExit(
        "Cannot find hygon-hip-kernel-optimizer sibling directory. "
        "Pass --optimizer-skill explicitly."
    )


def validate(
    case_dir: str,
    optimizer_skill: str,
    dims: str,
    warmup: int,
    repeat: int,
    ptr_size: int,
    device: str,
) -> dict:
    opt_dir = _optimizer_dir(optimizer_skill, case_dir)
    case = Path(case_dir).resolve()

    # Locate kernel file
    kernel = next(
        (str(case / f"kernel{ext}") for ext in KERNEL_EXTS if (case / f"kernel{ext}").is_file()),
        None,
    )
    if not kernel:
        sys.exit(f"No kernel file found in {case_dir}")

    ref = str(case / "ref.py")
    if not os.path.isfile(ref):
        sys.exit(f"ref.py not found in {case_dir}")

    out_dir = str(case)
    preflight_out = str(case / "preflight.json")
    bench_out = str(case / "baseline_bench.json")

    # Step 1: preflight
    rc = _run([
        sys.executable, str(opt_dir / "scripts" / "preflight.py"),
        "--baseline", kernel,
        "--ref", ref,
        "--dims", dims,
        "--out", preflight_out,
    ]).returncode
    if rc != 0:
        sys.exit(f"preflight failed rc={rc}. Fix baseline/ref/dims then retry.")

    # Step 2: benchmark
    env = os.environ.copy()
    if device:
        env["HIP_VISIBLE_DEVICES"] = device

    dim_argv = [f"--{k}={v}" for k, v in (json.loads(dims) if dims else {}).items()]
    bench_cmd = [
        sys.executable, str(opt_dir / "scripts" / "benchmark.py"),
        kernel,
        "--ref", ref,
        "--json-out", bench_out,
        "--warmup", str(warmup),
        "--repeat", str(repeat),
    ]
    if ptr_size > 0:
        bench_cmd.extend(["--ptr-size", str(ptr_size)])
    bench_cmd.extend(dim_argv)

    r = _run(bench_cmd, env=env)
    if not os.path.isfile(bench_out):
        sys.exit(f"benchmark did not produce {bench_out}. rc={r.returncode}")

    bench = _read(bench_out)
    passed = bool(bench.get("correctness", {}).get("passed", False))
    if not passed:
        msg = bench.get("error") or bench.get("correctness", {}).get("message", "")
        print(json.dumps({
            "status": "FAIL",
            "correctness_passed": False,
            "bench_json": bench_out,
            "message": str(msg),
            "guidance": (
                "Baseline correctness failed. "
                "Read baseline_bench.json and inspect benchmark stderr. "
                "Common fixes: check solve() arg order, output pointer alignment, "
                "flat view sizes, and dtype. See references/ref_to_hip_baseline_patterns.md."
            ),
        }, indent=2))
        sys.exit(1)

    ms = (bench.get("kernel") or {}).get("average_ms")
    print(json.dumps({
        "status": "PASS",
        "correctness_passed": True,
        "kernel": kernel,
        "ref": ref,
        "baseline_ms": ms,
        "bench_json": bench_out,
        "next_step": (
            f"python {opt_dir / 'scripts' / 'orchestrate.py'} setup "
            f"--baseline {kernel} --ref {ref} --dims '{dims}' "
            f"--ptr-size {ptr_size} --iterations <N> --branches <K>"
        ),
    }, indent=2))
    return bench


def main() -> None:
    p = argparse.ArgumentParser(description="Validate generated HIP baseline case")
    p.add_argument("--case-dir", required=True)
    p.add_argument("--optimizer-skill", default="", help="Path to hygon-hip-kernel-optimizer directory")
    p.add_argument("--dims", default="{}", help="JSON shape dict")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--ptr-size", type=int, default=0)
    p.add_argument("--device", default="", help="HIP_VISIBLE_DEVICES value")
    args = p.parse_args()
    validate(
        case_dir=args.case_dir,
        optimizer_skill=args.optimizer_skill,
        dims=args.dims,
        warmup=args.warmup,
        repeat=args.repeat,
        ptr_size=args.ptr_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
