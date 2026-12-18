# Agent Execution Guide

### methods.json Format

```json
{
  "iter": 1,
  "methods": [
    {
      "id": "memory.vectorized_global_access",
      "name": "Vectorized Global Load/Store",
      "axis": "memory",
      "priority": 2,
      "description": "Use float4/dwordx4 loads for contiguous aligned data",
      "skipped_higher": [
        {"id": "memory.coalesced_access", "priority": 1, "reason": "already_selected"}
      ]
    }
  ]
}
```

- `id` must exist in `references/method_registry.json`.
- `axis` is `compute`, `memory`, or `latency`.
- `priority` must match registry.
- `skipped_higher[].reason` one of: `already_selected`, `arch_incompatible`, `feature_unavailable`, `skip_condition`, `no_trigger`. **`ineffective_methods` is NOT a valid reason** — use `no_trigger` or `skip_condition` instead.
- Total methods 1–6, **exactly `axis_budget[axis]` methods per axis** (from `roofline.json`). validate_methods.py enforces this; over-selecting one axis or under-selecting another causes a hard error.
- A method id already in `state.json → selected_methods` (across all prior iters) **cannot be re-used** even if the implementation changes. Choose a different method id that better describes the new approach (e.g. `compute.fast_math_intrinsics` for an algorithmic RNG path replacement, not `compute.thread_coarsening` again).

### Branch Writing

All K branches share the same method combination, differ in implementation details:

```
iterv{i}/branches/
  b1/
    kernel.hip          # REQUIRED — same solve() contract
    config.json         # OPTIONAL — launch param override
  b2/
    kernel.hip
```

- Agent writes `kernel.hip` (or `.cu`/`.py`) and optional `config.json`.
- Scripts generate `bench.json` and `bench.stderr.txt` — do NOT write these.
- Branches vary in: tile sizes, vector width, LDS layout, wavefront count, pipeline staging, CK Tile policy.
- For CK Tile branches: vary named pipeline type (TLS/MLS/WASP/cshuffle/wavelet/persistent), template parameters, or epilogue policy.

### analysis.md Prerequisite

`close-iter` validates that `iterv{i}/analysis.md` contains a non-placeholder `## Kernel Computation Logic` section. Without it, `close-iter` exits with code 3. Minimum required:

- **Tensor roles and shapes**: inputs, outputs, dtype, memory layout.
- **Mathematical formula**: e.g. `C[m,n] = sum_k A[m,k] * B[k,n]`.
- **Thread/block mapping**: how indices map to GPU threads.

### Pre-close-iter Read Checklist

Before writing `methods.json` and branch kernels, read in order:

1. `state.json` — current best, history, method lists.
2. `iterv{i}/roofline.json` — axis budgets, `bound`, `near_peak`.
3. `iterv{i}/hcu_top.json` — profiler metrics, degradation flags.
4. `iterv{i}/isa_check.json` — previous ISA verification status (if exists).

**Verify profiling is not degraded before writing methods**: check `hcu_top.json` field `"degraded"`. If `true` or `metric_count_collected == 0`, roofline falls back to equal 0.5 budgets and `bound: unknown` — method selection is blind. Re-run profiling first:
- Check `hcu_top.json → "xcu_kernel_filter"`: if it starts with `__` or is `launch_bounds`, xcu used a wrong filter. Re-run with `--kernel-name <correct_kernel_fn_name>`.
- Correct kernel name can be found by: `grep '__global__' <kernel.cu>`, then take the function name (not `__launch_bounds__`).
- If xcu is confirmed installed but still degraded, fall back explicitly: `python profile_hcu.py --profiler hipprof ...`

Then read reference files as needed:

| Step | Read | Why |
|------|------|-----|
| Structural pre-pass | `hip_optimization_memory.md` | Historical reusable patterns |
| Method selection | `optimization_catalog.md`, `method_registry.json` | Pick bottleneck-driven methods |
| Method validation | `method_registry.json` | Confirm id/priority/axis |
| ISA check | `hcu_isa_signatures.json`, `hcu_arch_and_hip_notes.md` | Verify lowering and arch rules |
| Metrics interpretation | `hcu_metrics_guide.md` | hipprof PMC/SQTT metric reading |

### SQTT Triage

After 3 consecutive no-improvement iterations:

1. Run `profile_hipprof.py` with `--sqtt-type 1 --sqtt-output-type 0 --sqtt-data-dir iterv{N}/sqtt_json/`.
2. Analyze with `scripts/analyze_sqtt.py`.
3. If `perfetto` available, also run `scripts/analyze_perfetto_trace.py`.
4. Use SQTT/Perfetto evidence to select next methods targeting waitcnt, issue stalls, LDS behavior, or cache pressure.

Run SQTT earlier for ambiguous hardware errors or unexplained regressions — do not make it mandatory every iteration.

### close-iter Failure Repair

| Exit code | Meaning | Repair steps |
|-----------|---------|-------------|
| 2 | No valid branch produced | Inspect `branches/b*/bench.json`, `bench.stderr.txt`; fix compile errors, correctness failures, or config issues; retry `close-iter` |
| 3 | analysis.md missing Kernel Computation Logic | Write complete `## Kernel Computation Logic` section; retry `close-iter` |

After fixing, re-run `close-iter` only — do NOT re-run `setup` or `open-iter`.
