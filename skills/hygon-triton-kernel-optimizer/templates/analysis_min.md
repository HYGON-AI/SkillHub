# Iteration {{iter}} - Analysis

**Profiled input**: `{{best_file_before}}`
**Baseline / optimized**: `{{baseline_symbol}}` / `{{optimized_symbol}}`
**Time before**: {{best_ms_before}} ms · **GPU/arch**: {{gpu_name}} / {{gfx_arch}}

## Local KB Evidence

- Status: {{kb_status}} · File: `{{kb_evidence_path}}`
- Adopted claims / gaps: {{kb_claims_adopted}} / {{kb_unresolved_gaps}}

## Kernel Computation Logic

### Tensor Roles And Shapes

_Inputs/outputs, dtype, stride/layout, reduction axes._

### Mathematical Definition

_e.g. `C[m,n] = sum_k A[m,k] * B[k,n]`._

### Shape-Class / Generality Guard

_Evidence shape is measurement-only. State which dims may still vary; keep tails/masks unless fallback exists; no `if dim == evidence_value`. Divisibility/alignment fast paths need fallback or explicit user-approved narrowing._

## Formula-First Analysis

_iterv1 required. Later iters: `unchanged` or short delta. 1–2 candidates + rejects; memory-file match if any._

## Loop / Candidate Inventory

_iterv1: loops that change the algorithm. Later: `unchanged` or delta._

## Semantic Pre-Pass Result

- Promoted: _name or `none`_
- Historical review: _matched / analogy / rejected / none_
- Deferred: _short_
- Timeline: _record_attempt path/status or n/a_

## Roofline

| Axis | delta | util | budget |
|------|-------|------|--------|
| Compute | {{delta_compute}} | {{compute_util_pct}}% | {{budget_compute}} |
| Memory | {{delta_memory}} | {{memory_util_pct}}% | {{budget_memory}} |
| Latency | {{delta_latency}} | stall {{max_stall_pct}}% | {{budget_latency}} |

**Bound**: {{bound}} · If degraded/`n/a`, do not claim peak util progress.

## Diagnosis

_Dominant axis + 1–2 metric citations. If memory gate triggers, complete `## Memory Vectorization Audit` from `templates/memory_audit.md` before latency/split methods._

## Chosen Methods

### `{{method_1_id}}` ({{axis_1}}, P{{P_level_1}})

- Skip higher: _
- Evidence: _
- Delta vs best: _
- Expected shift: _

### `{{method_2_id}}` ({{axis_2}}, P{{P_level_2}})

_(omit if unused)_

## Branches

| Branch | Diff (tile/warps/stages/source) |
|--------|----------------------------------|
| b1 | |
| b2 | |

## Result (after close-iter)

- Champion: b{{champion_idx}} · {{new_ms}} ms · vs best {{speedup_vs_best_before}} · {{outcome}}
- Attribution note: _
