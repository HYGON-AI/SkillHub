#!/usr/bin/env python3
"""Unified HCU profiler entrypoint: xcu → hipprof → timing-only (auto cascade).

Usage:
    python profile_hcu.py --state state.json --iter 1 --which kernel [options]

Probe order (auto mode):
  1. xcu      — preferred; richer memory_workload/speed_of_light/compute_workload sections
  2. hipprof  — fallback when xcu absent or non-zero exit
  3. timing   — last-resort when both profilers unavailable; runs benchmark for wall-clock
                timing only and writes a degraded hcu_top.json so the loop can continue

The output file is always iterv{N}/hcu_top.json regardless of which backend ran.

Key flags:
  --profiler auto|xcu|hipprof|timing  Force a specific backend (default: auto)
  --quick                       xcu: collect memory_workload section only
  --sections SECTIONS           xcu: override section list
  --no-kernel-filter            xcu: profile all dispatches
  --kernel-name NAME            xcu -K filter; hipprof -K filter
  --no-auto-select              Do not auto-pick longest kernel dispatch
  --timeout N                   Subprocess timeout in seconds (default 900)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from remote_ctx import rctx  # noqa: E402
_PROFILE_XCU = os.path.join(_HERE, "profile_xcu.py")
_PROFILE_HIPPROF = os.path.join(_HERE, "profile_hipprof.py")

# Flags accepted by profile_xcu.py but NOT by profile_hipprof.py.
_XCU_ONLY_FLAGS: set[str] = {
    "--quick",
    "--sections",
    "--no-auto-select",
    "--no-kernel-filter",
    "--xcu-bin",
}


def _find_xcu() -> str | None:
    from profile_xcu import _find_xcu as _xcu_find  # local import to avoid circular deps
    return _xcu_find()


def _filter_passthrough_for_hipprof(argv: list[str]) -> list[str]:
    """Drop xcu-only flags from argv before re-invoking hipprof."""
    out: list[str] = []
    skip_next = False
    for tok in argv:
        if skip_next:
            skip_next = False
            continue
        flag = tok.split("=")[0] if "=" in tok else tok
        if flag in _XCU_ONLY_FLAGS:
            if "=" not in tok:
                skip_next = True
            continue
        out.append(tok)
    return out


def _read(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _annotate_top(iter_dir: str, profiler_selection: str) -> None:
    """Stamp hcu_top.json with which backend was actually used."""
    top_path = os.path.join(iter_dir, "hcu_top.json")
    if not os.path.isfile(top_path):
        return
    try:
        with open(top_path, "r", encoding="utf-8") as f:
            top = json.load(f)
        top["profiler_selection"] = profiler_selection
        with open(top_path, "w", encoding="utf-8") as f:
            json.dump(top, f, indent=2, ensure_ascii=False)
    except OSError:
        pass


def _write_degraded_top(iter_dir: str, reason: str, extra: dict | None = None) -> None:
    top = {
        "degraded": True,
        "reason": reason,
        "profiler_selection": "none",
        "profiler": "none",
        "compute": [],
        "memory": [],
        "latency": [],
    }
    if extra:
        top.update(extra)
    out = os.path.join(iter_dir, "hcu_top.json")
    os.makedirs(iter_dir, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(top, f, indent=2, ensure_ascii=False)
    print(json.dumps(top, indent=2, ensure_ascii=False))


def _run_script(script: str, argv: list[str]) -> int:
    cmd = [sys.executable, script] + argv
    print(f"[profile_hcu] {' '.join(cmd)}", file=sys.stderr)
    result = subprocess.run(cmd)
    return result.returncode


def main() -> None:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--profiler", default="auto", choices=["auto", "xcu", "hipprof", "timing"])
    p.add_argument("--state", required=True)
    p.add_argument("--iter", required=True, type=int)
    p.add_argument("--which", required=True)
    known, remainder = p.parse_known_args()

    state = _read(known.state)
    run_dir = state["run_dir"]
    iter_dir = os.path.join(run_dir, f"iterv{known.iter}")

    # Reconstruct stable argv that both sub-scripts understand plus the passthrough args.
    base_argv = [
        "--state", known.state,
        "--iter", str(known.iter),
        "--which", known.which,
    ] + remainder

    profiler = known.profiler

    # -------------------------------------------------------------------------
    # xcu path
    # -------------------------------------------------------------------------
    if profiler in ("auto", "xcu"):
        xcu_bin = None
        try:
            sys.path.insert(0, _HERE)
            from profile_xcu import _find_xcu as _xcu_finder  # noqa: F401
            xcu_bin = _xcu_finder()
        except ImportError:
            pass

        if xcu_bin:
            rc = _run_script(_PROFILE_XCU, base_argv)
            if rc == 0:
                _annotate_top(iter_dir, "xcu")
                sys.exit(0)
            elif rc == 2:
                # rc=2 is "xcu absent" from profile_xcu.py — skip to hipprof immediately
                print("[profile_hcu] xcu absent (rc=2); falling back to hipprof", file=sys.stderr)
            else:
                print(f"[profile_hcu] xcu failed rc={rc}; falling back to hipprof", file=sys.stderr)
        elif profiler == "xcu":
            _write_degraded_top(
                iter_dir,
                "xcu forced (--profiler xcu) but xcu binary not found",
                extra={"install_hint": "Install XCompute and set XCU_BIN_PATH or place xcu in PATH."},
            )
            sys.exit(1)
        else:
            print("[profile_hcu] xcu not found; using hipprof", file=sys.stderr)

    # -------------------------------------------------------------------------
    # hipprof fallback (or explicit --profiler hipprof)
    # -------------------------------------------------------------------------
    if profiler in ("auto", "hipprof"):
        hipprof_bin = rctx.find_hipprof()
        if not hipprof_bin and profiler == "hipprof":
            _write_degraded_top(
                iter_dir,
                "hipprof forced (--profiler hipprof) but hipprof binary not found",
                extra={"install_hint": "Install DTK and ensure hipprof is in PATH."},
            )
            sys.exit(1)
        elif not hipprof_bin:
            print("[profile_hcu] hipprof not found; falling back to timing-only", file=sys.stderr)
        else:
            hipprof_argv = _filter_passthrough_for_hipprof(base_argv)
            rc = _run_script(_PROFILE_HIPPROF, hipprof_argv)
            if rc == 0:
                _annotate_top(iter_dir, "hipprof")
                sys.exit(0)
            elif profiler == "hipprof":
                print(f"[profile_hcu] hipprof failed rc={rc}", file=sys.stderr)
                _annotate_top(iter_dir, f"hipprof_failed_rc{rc}")
                sys.exit(rc)
            else:
                print(f"[profile_hcu] hipprof failed rc={rc}; falling back to timing-only", file=sys.stderr)

    # -------------------------------------------------------------------------
    # timing-only last resort (or explicit --profiler timing)
    # Both xcu and hipprof unavailable/failed — run benchmark for wall-clock
    # timing only and write a degraded hcu_top.json so the loop can continue.
    # Method selection will fall back to equal 0.5 axis budgets (bound: unknown).
    # -------------------------------------------------------------------------
    if profiler in ("auto", "timing"):
        print("[profile_hcu] running timing-only fallback (no profiler available)", file=sys.stderr)
        _BENCHMARK = os.path.join(_HERE, "benchmark.py")
        bench_argv = [_BENCHMARK] + _filter_passthrough_for_hipprof(base_argv)
        # benchmark.py writes bench.json; we harvest elapsed_ms from it if present.
        rc = _run_script(_BENCHMARK, _filter_passthrough_for_hipprof(base_argv))
        bench_ms = None
        bench_path = os.path.join(iter_dir, "bench.json")
        if os.path.isfile(bench_path):
            try:
                with open(bench_path) as _f:
                    _b = json.load(_f)
                bench_ms = _b.get("elapsed_ms") or _b.get("latency_ms") or _b.get("time_ms")
            except Exception:
                pass
        _write_degraded_top(
            iter_dir,
            "timing-only: no profiler available (xcu and hipprof both absent/failed)",
            extra={
                "profiler_selection": "timing",
                "timing_only": True,
                "bench_ms": bench_ms,
                "note": (
                    "Only wall-clock timing is available. "
                    "Roofline will use equal 0.5 axis budgets (bound: unknown). "
                    "Install xcu or hipprof for PMC-guided optimization."
                ),
            },
        )
        # Exit 0 so the loop continues with degraded (but non-fatal) profiling.
        sys.exit(0)

    # Should be unreachable.
    _write_degraded_top(iter_dir, "no profiler available (tried xcu, hipprof, and timing)")
    sys.exit(1)


if __name__ == "__main__":
    main()
