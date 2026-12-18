# Hygon Triton Baseline Generator

Generates a correctness-first Python/Triton case from a reference plus shape hints.

Output:

```text
kernel.py
ref.py
ref_analysis.json
baseline_manifest.json
baseline_bench.json
```

Use:

```bash
python skills/hygon-triton-baseline-generator/scripts/inspect_ref.py --ref ./ref_source.py --dims '{"N":1048576}' --out ./case/ref_analysis.json
python skills/hygon-triton-baseline-generator/scripts/generate_baseline.py --analysis ./case/ref_analysis.json --out-dir ./case
python skills/hygon-triton-baseline-generator/scripts/validate_case.py --case-dir ./case
```

The generated `kernel.py` exposes `setup(**kwargs)` and `run_kernel(**kwargs)` so it can be passed directly to `hygon-triton-kernel-optimizer`.
