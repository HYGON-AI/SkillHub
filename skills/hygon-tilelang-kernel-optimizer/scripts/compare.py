#!/usr/bin/env python3
"""Rank benchmark artifacts from a comparable TileLang branch trial."""

import argparse
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_latency(result):
    if result.get("error") or not result.get("correctness", {}).get("passed"):
        raise ValueError("correctness failed or unavailable")
    kernel = result.get("kernel") or {}
    latency = kernel.get("median_ms")
    if not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency <= 0:
        raise ValueError("missing positive median kernel time")
    return latency


def check_comparable(baseline, candidate):
    for key in ("backend", "arch", "dims", "seed", "input_signature", "ref_sha256", "environment"):
        if key not in baseline or key not in candidate or baseline[key] != candidate[key]:
            raise ValueError(f"different or missing {key}")
    for key in ("atol", "rtol"):
        if baseline["correctness"].get(key) != candidate["correctness"].get(key):
            raise ValueError(f"different {key}")
    if baseline["kernel"]["timing_backend"] != candidate["kernel"]["timing_backend"]:
        raise ValueError("different timing backend")


def compare(baseline_path, candidate_paths, minimum_speedup):
    baseline = load(baseline_path)
    baseline_ms = checked_latency(baseline)
    results = []
    for path in candidate_paths:
        entry = {"bench": str(path), "median_ms": None, "speedup": None}
        try:
            candidate = load(path)
            latency = checked_latency(candidate)
            check_comparable(baseline, candidate)
            entry.update(
                median_ms=latency,
                speedup=baseline_ms / latency,
                active_config=candidate["active_config"],
                status="comparable",
            )
        except (KeyError, ValueError, OSError) as exc:
            entry.update(status="rejected", reason=str(exc))
        results.append(entry)
    ranked = sorted(
        (entry for entry in results if entry["status"] == "comparable"),
        key=lambda entry: entry["median_ms"],
    )
    best = ranked[0] if ranked and ranked[0]["speedup"] > minimum_speedup else None
    return {
        "baseline": str(baseline_path),
        "baseline_median_ms": baseline_ms,
        "minimum_speedup": minimum_speedup,
        "timing_winner": best,
        "candidates": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--min-speedup", type=float, default=1.0)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.min_speedup) or args.min_speedup < 1:
        parser.error("min-speedup must be finite and >= 1")
    try:
        result = compare(args.baseline, args.candidate, args.min_speedup)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    args.json_out.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
