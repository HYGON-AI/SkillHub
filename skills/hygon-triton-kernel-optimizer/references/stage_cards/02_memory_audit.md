# Stage Card: Memory Vectorization Audit Gate

Run immediately after roofline when memory budget is positive **or** any symptom: `global_load/store_efficiency_pct < 30`, low effective BW, high cache request pressure, many scalar mem ops, or missing vector forms in ISA.

Before skipping `triton.coalesced_load_store` / `triton.vectorized_load_store` or moving to latency/split (e.g. `triton.split_k_streamk`), complete this gate.

## Script first

```bash
python <skill>/scripts/analyze_memory_access.py \
  --state ./run_YYYYMMDD_HHMMSS/state.json --iter N --scan-only
```

Writes `iterv{N}/memory_access_audit.json` and may report `"status": "failed"` while returning 0, because the manual audit is not filled yet. `close-iter` re-runs the same script without `--scan-only` and exits **4** if the gate is required but `analysis.md` is incomplete.

## Fill `## Memory Vectorization Audit`

Use `templates/memory_audit.md`. For every material profiled kernel/path, tie **source ↔ TTGIR ↔ ISA** (no global `dwordx4` regex as proof).

Record per path:

```text
kernel/path | source loc | pointer expression | fastest contiguous dim
            | semantic mask/tail | contiguity/divisibility/constancy
            | hints/rewrites tried | TTGIR | ISA | blocked class | guidance
```

### Canonical blocked ids (use exactly)

| id | Meaning | Typical fix |
|----|---------|-------------|
| `verified` | Coalesced/vectorized as intended | — |
| `verified_impossible` | True gather/scatter, validity/ragged/causal mask, layout contract | Optimize nearby; do not force vectorization |
| `blocked_missing_contract` | Fact is true but not stated | Truthful `tl.multiple_of` / `tl.max_contiguous` / `tl.max_constancy`, `tt.divisibility`, `tt.pointer_range=32`, heuristics, main/tail + fallback |
| `blocked_axisinfo_analysis` | Fact true; AxisInfo cannot prove it | Rewrite pointer form: contiguous `tl.arange` on fastest dim at load/store; hoist mod/div; non-negative/constant loaded indices; avoid rank-changing/non-uniform offsets that drop attrs → see `hcu_arch_and_triton_notes.md` §4.6 |
| `blocked_pointer_canonicalization` | Not `tt.addptr(tt.splat(base), i32 offset)` / range unproven | Preserve fat-pointer form; range attrs only with real contract |
| `blocked_codegen_or_resources` | TTGIR OK, ISA still scalar/spill | Tile/live-range/register pressure; not unsafe vector forcing |
| `not_applicable` / `no_trigger` | Path not relevant or gate not required | — |

Also write **AxisInfo / lowering diagnosis**, **Source rewrite guidance**, and **Audit conclusion**.

Deep dive only when blocked: `references/hcu_arch_and_triton_notes.md` §4–4.6.
