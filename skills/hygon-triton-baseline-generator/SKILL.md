---
name: hygon-triton-baseline-generator
description: Explicit-use-only generator for correctness-first Hygon HCU Python/Triton baseline cases and manifests. Use this skill only when the user's current message explicitly names `hygon-triton-baseline-generator` or `$hygon-triton-baseline-generator`. Do not infer or automatically trigger it from requests involving Triton kernels, Hygon HCU, baseline generation, references, shape hints, benchmarking, profiling, autotuning, performance analysis, or kernel optimization.
---

# Hygon Triton Baseline Generator

## Activation Gate

Proceed only when the user's current message explicitly names
`hygon-triton-baseline-generator` or `$hygon-triton-baseline-generator`.

If this skill was selected merely because the request concerns Triton, Hygon
HCU, baseline generation, benchmarking, profiling, or optimization, do not
execute this workflow. Handle the request normally without this skill.

## Purpose

Create the missing baseline stage before `hygon-triton-kernel-optimizer`. Turn a reference plus shape hints into a case directory with benchmark-compatible `kernel.py`, `ref.py`, manifests, and a validated `baseline_bench.json`.

Only start the iterative optimizer after `validate_case.py` passes on the target HCU.

## Path resolution

- `<baseline-skill>`: directory containing this `SKILL.md`.
- `<optimizer-skill>`: sibling `<baseline-skill>/../hygon-triton-kernel-optimizer`.
- Verify before running: `inspect_ref.py`, `generate_baseline.py`, `validate_case.py`, and optimizer `preflight.py` / `benchmark.py`.

When used from another project, use that project's `hygon_tmp/` for probes and smoke cases. Do not treat `hygon_tmp/` paths as committed interfaces.

## Outputs

```text
kernel.py
ref.py
ref_analysis.json
baseline_manifest.json
baseline_bench.json   # after validate_case.py
```

`kernel.py` exposes `setup(**kwargs)` and `run_kernel(**kwargs)` (no `@triton.autotune`). Generated or hand-authored `setup()` must embed the target shape defaults; `--dims` / `--dims-file` are generation hints, not required output files.
`ref.py` exposes `reference(**kwargs)`.

## The loop at a glance

```
0. inspect_ref.py     → ref_analysis.json (op_kind, signature_hint, unsupported_assumptions)
1. generate_baseline.py → kernel.py, ref.py, baseline_manifest.json
   if op_kind ∉ {matmul, elementwise*} → stop; hand-author kernel.py, then validate
2. validate_case.py   → preflight + benchmark --disable-autotune → baseline_bench.json
3. hand off to hygon-triton-kernel-optimizer orchestrate.py setup
```

Step **0–2** are **deterministic scripts**. Step **1** may require **agent-authored** `kernel.py` when `unsupported_assumptions` is non-empty or `op_kind` is `reduction` / `unknown`.

Auto-generated families today:

- **matmul / GEMM** (`M,N,K` dims or `tl.dot` / `torch.matmul` in ref)
- **elementwise** copy / add / mul on 1D `N` vectors (compute- or memory-style smoke baselines)

Attention, paged attention, unified attention, MoE, and other layout-heavy operators are **handoff families**: generate the manifest/reference wrapper, then hand-author `kernel.py` and a finite config seed list. Do not pretend these are safe auto-generated baselines.

## Workflow

### 1. Inspect the reference

```bash
python <baseline-skill>/scripts/inspect_ref.py \
  --ref <ref-file> \
  --dims '{"N":1048576}' \
  --out <case-dir>/ref_analysis.json
```

`--dims` / `--dims-file` are generation hints. The generated `kernel.py.setup()` uses them as default target shapes.

Read `ref_analysis.json` before generating. Check `classification.op_kind`, `signature_hint`, and `unsupported_assumptions`.

Operation families:

- `matmul`: dims contain `M,N,K`, or `matmul` / `tl.dot` in ref
- `elementwise` / `elementwise_add` / `elementwise_mul` / `elementwise_copy`: 1D `N` vector maps
- `reduction` / `unknown`: **not** auto-generated — agent writes `kernel.py`

HIPC/CUDA `.hip` / `.cu` inputs: `inspect_ref.py` parses `__global__` kernels. Auto-supported today:

- GEMM-shaped dims (`M,N,K`) → Triton `tl.dot` matmul baseline
- `atomicAdd` / single-input reduction patterns → Triton block-sum + `atomic_add` baseline
- simple 1D elementwise add/mul/copy

For other HIPC/CUDA cases, hand-author `kernel.py` or create a project-specific baseline outside this skill.

### 2. Generate the baseline case

```bash
python <baseline-skill>/scripts/generate_baseline.py \
  --analysis <case-dir>/ref_analysis.json \
  --out-dir <case-dir>
```

Optional: `--op matmul` or `--output-name out` to override auto classification.

If the script exits non-zero with “requires agent-authored kernel.py”, read `baseline_manifest.json` / `unsupported_assumptions`, write `kernel.py` manually, then go to step 3.

### 3. Validate on HCU (required gate)

Run the command in the target HCU environment. For remote validation, first connect to the user-specified SSH target (for example, `user@host.example.com`) and enter the selected container (for example, `your-container`) if needed. Use paths available in that environment.

```bash
python <baseline-skill>/scripts/validate_case.py \
  --case-dir <case-dir> \
  --optimizer-skill <optimizer-skill>
```

This runs optimizer `preflight.py` and `benchmark.py --disable-autotune`. Do not start `orchestrate.py setup` until this passes.

### 4. Hand off to optimizer

```bash
python <optimizer-skill>/scripts/orchestrate.py setup \
  --baseline <case-dir>/kernel.py \
  --ref <case-dir>/ref.py \
  --iterations 1 \
  --branches 2 \
  --disable-autotune
```

Optional: pass `--dims '<json>'` only when the optimizer run should select/override a supported shape.

## Rules

- Keep baselines conservative; fixed `DEFAULT_CONFIG` only (no `@triton.autotune`).
- Record `active_config` / `config_source` in `setup()` return dict for fixed-config profiling.
- Do not copy aiter MoE/attention business kernels; use manifests + hand-authored wrappers when semantics are unclear.
- PyTorch tensors use `device="cuda"` (ROCm/HIP stack on HCU).

## References

- `references/ref_to_triton_baseline_patterns.md`
