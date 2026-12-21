# Iteration {{iter}} - Analysis

**Kernel profiled (input)**: `{{best_file_before}}`
**Time before**: {{best_ms_before}} ms
**GPU / arch**: {{gpu_name}} / {{gfx_arch}}

---

## Kernel Computation Logic

_For `iterv1`, write this during analysis before generating branch kernels. In later iterations, carry it forward from the current champion or write a delta when semantics, shape family, or layout contract changes. Define tensor roles and shapes, then write the mathematical formula for each output._

### Tensor Roles and Shapes

_List inputs, outputs, dtype/stride/layout assumptions, and the reduction or contracting axes._

### Mathematical Definition

_Use explicit formulas, e.g.:_
- _`output[n, c_out, h, w] = sum_{r,s,c_in} weight[c_out, c_in, r, s] * input[n, c_in, h+r, w+s]`_
- _`x_scaled[b, n] = x[b, n] / max(abs(x[b, :]))`_

---

## Roofline Analysis (from `roofline.json`)

| Axis | delta (gap) | Utilization | Budget |
|------|-------------|-------------|--------|
| Compute | {{delta_compute}} | {{compute_util_pct}}% | {{budget_compute}} |
| Memory | {{delta_memory}} | {{memory_util_pct}}% | {{budget_memory}} |
| Latency | {{delta_latency}} | max stall {{max_stall_pct}}% | {{budget_latency}} |

**Primary bound**: {{bound}}

If any utilization field is `n/a` or `roofline.json.degraded=true`, do not
claim peak-utilization progress from this table. Cite raw hipprof PMC counters
as raw counters only, not as percentages.

---

## Top HCU Metrics (from `hcu_top.json`)

### Compute
{{compute_metrics_table}}

### Memory
{{memory_metrics_table}}

### Latency / Stalls
{{latency_metrics_table}}

---

## Diagnosis

_Which axis is the dominant bottleneck right now? Cite specific hipprof PMC / SQTT values. Explain how the roofline budget allocation reflects this diagnosis. If profiler evidence is degraded, say so explicitly._

_HCU-specific notes:_
- _Wave64: 64 threads per wavefront (not 32). Occupancy and reduction patterns differ from CUDA._
- _LDS: 32 banks (not 16). Padding for bank-conflict avoidance is `[N][32+1]`, not `[N][16+1]`._
- _MMAC: 16×16 tile (`v_mmac_*` / `MMOP`; gfx938/gfx92a FP8-BF8 paths require compile-probe)._
- _gfx92a co-issue: MMAC and VALU can co-issue across different waves on the same SIMD only when ≥2 waves/SIMD are resident and VGPR groups are split with `VGPR_used < Size`._
- _No FP4 path confirmed on any current Hygon HCU._

---

## Chosen Methods

For each method: (a) priority level from the catalog, (b) hipprof PMC / SQTT / dccobjdump evidence, (c) exact implementation delta vs current best, (d) expected metric shift.

### {{axis_1}} - `{{method_1_id}}` (Priority: {{P_level_1}})
- **Budget for this axis**: {{budget_axis_1}}
- **Priority scan**: _List higher-priority methods on this axis that were scanned, and why each was skipped._
- **Trigger evidence**: _(cite specific hipprof PMC counter / SQTT data / dccobjdump ISA evidence)_
- **Method**:
- **Delta vs current best**:
- **Expected metric shift**:
- **Risks / coupling**:

### {{axis_2}} - `{{method_2_id}}` (Priority: {{P_level_2}})
- **Budget for this axis**: {{budget_axis_2}}
- **Priority scan**:
- **Trigger evidence**:
- **Method**:
- **Delta vs current best**:
- **Expected metric shift**:
- **Risks / coupling**:

### {{axis_3}} - `{{method_3_id}}` (Priority: {{P_level_3}})
_(Only if a third method is selected; omit if the relevant axis budget is 0.)_
- **Budget for this axis**: {{budget_axis_3}}
- **Priority scan**:
- **Trigger evidence**:
- **Method**:
- **Delta vs current best**:
- **Expected metric shift**:
- **Risks / coupling**:

## Orthogonality Check

_Verify: (1) no pair is the same optimization under two names, (2) coupled pairs counted once when code delta is identical, (3) all methods are arch-compatible (check `min_gfx` and `required_features` in method_registry.json), (4) axis distribution matches roofline budget, (5) Wave64/LDS-32bank/MMAC assumptions used correctly, (6) gfx92a co-issue is only selected on gfx92a with adequate waves/SIMD and VGPR group size._

## Excluded Candidates

_List every higher-priority method on each axis that was not selected, with the exact reason._

- `compute.mmac_v_mmac` (P1) — skipped: kernel has no GEMM or matrix operation semantics

## Branch Variants

_Describe the K hyperparameter variants generated for branch-and-select. Same optimization methods, different tuning params._

| Branch | Block shape | Threads/block | Other tuning diff |
|--------|-------------|---------------|-------------------|
| b1     | 128 threads | 1 wave        | default           |
| b2     | 256 threads | 4 waves       | n/a               |
| b3     | 512 threads | 8 waves       | n/a               |
| b4     | 256 threads | 4 waves       | +vectorized load  |

---

## Result (filled after benchmarking)

- **Champion branch**: b{{champion_idx}}
- **New ms**: {{new_ms}}
- **Speedup vs previous best**: {{speedup_vs_best_before}}
- **Speedup vs reference**: {{speedup_vs_ref}}
- **Validation**: {{validation_status}}
- **Retries needed**: {{retries}}
- **Outcome**: {{outcome}} (improved / regressed / failed_validation)

### Attribution (from ablation)

| Method | Ablated ms | Attribution ms | Contributed? | HCU ISA verified? |
|--------|------------|----------------|--------------|-------------------|
| {{m1_id}} | {{m1_ablated_ms}} | {{m1_attr_ms}} | {{m1_contributed}} | {{m1_isa}} |
| {{m2_id}} | {{m2_ablated_ms}} | {{m2_attr_ms}} | {{m2_contributed}} | {{m2_isa}} |
| {{m3_id}} | {{m3_ablated_ms}} | {{m3_attr_ms}} | {{m3_contributed}} | {{m3_isa}} |

### Post-Hoc vs Expected

_Did the metric shift match the prediction? If not, why?_

_Did ablation attribution confirm the methods expected to be effective?_

_Did HCU ISA verification (dccobjdump) confirm the claimed instructions were emitted?_

_This note becomes part of the final retrospective._
