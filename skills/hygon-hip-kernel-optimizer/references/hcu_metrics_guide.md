# HCU Metrics Guide — hipprof / PMC Interpretation

`profile_hipprof.py` parses `hipprof --pmc`, `--pmc-read`, and `--pmc-write` CSV files when available and writes `hcu_top.json`. It can also run `hipprof --codeobj-analyze <elf>` and optional SQTT JSON analysis. Counter availability varies by DTK version, kernel filtering, and concurrent kernel traffic. When `hcu_top.json` has `degraded: true`, treat roofline budgets as a starting heuristic and rely more heavily on benchmark timing, source inspection, SQTT, code-object analysis, and `dccobjdump`.

This guide maps profiler evidence to method IDs from `method_registry.json`. AMD ROCm performance guidance is useful for general GPU behavior: profile first, maximize coalescing, use LDS for reuse, balance registers/LDS/occupancy, minimize divergence. Hygon-specific HCU/MMAC decisions must be verified with Hygon ISA and target-compiled code, not AMD MFMA naming alone.

**Builtin evidence note**: a generic `__has_builtin` probe may not recognize HCU names even when HCU KB source projects contain real call sites. Treat source-backed builtins as implementation candidates only when copied with exact signature and target guard, then confirmed by target compilation and `dccobjdump`.

---

## hcu_top.json Structure (XCU profiler)

When profiler=xcu, `hcu_top.json` has the following top-level structure. **Do NOT treat `latency`/`compute`/`memory` as dicts** — they are **lists of `{name, value, unit, ...}` objects**. `derived_metrics` is the only dict.

```python
d = json.load(open("hcu_top.json"))
if isinstance(d, list): d = d[0]   # xcu may wrap in list

# WRONG — KeyError:
td_stall = d["latency"]["TD_TC-Stall"]

# CORRECT — iterate the list:
lat_map = {item["name"]: item["value"] for item in d.get("latency", [])}
td_stall = lat_map.get("TD_TC-Stall")   # e.g. 98.96 (%)

# derived_metrics IS a dict — safe to subscript directly:
hbm = d["derived_metrics"]["hbm_bandwidth_gbs"]
```

Key XCU metric names and their sections:

| Section | Metric name | Unit | Notes |
|---------|------------|------|-------|
| `latency` | `TD_TC-Stall` | % | Texture-data unit waiting for L2/device memory each cycle; near 100% is NORMAL for memory-saturated kernels |
| `latency` | `TA_TC-Data Stall` | % | Texture-addr unit data stall; rises when L2 prefetch depth is insufficient |
| `latency` | `TCA-latency` | Cycles | Average L2→device-memory round-trip; hardware constant ~35-37 cycles on observed HBM targets, not reducible by SW |
| `compute` | `compute_utilization_pct` | % | Same as `derived_metrics.compute_util_pct` |
| `compute` | `VALU Util` | % | VALU pipe utilization; low (<50%) is expected for memory-bound scatter/gather kernels |
| `compute` | `IPC(Executed)` | inst/cycle | Executed IPC; lower than `IPC(Issued)` when stalls dominate |
| `memory` | `memory_utilization_pct` | % | Same as `derived_metrics.memory_util_pct` |
| `memory` | `hbm_bandwidth_gbs` | GB/s | Same as `derived_metrics.hbm_bandwidth_gbs` |

### TD_TC-Stall Interpretation

**TD_TC-Stall near 100% does NOT indicate an additional problem to fix.** It simply means every cycle the texture-data unit is serving data requests, it is waiting on L2/device memory — which is the expected steady-state for any kernel already saturating external memory bandwidth (HBM on gfx936/gfx938, GDDR6 on gfx92a). Treat it as a confirmation that the kernel is memory-bandwidth-bound, not as a stall to eliminate. The actionable metric is `memory_util_pct` (how close to peak memory bandwidth) and `TA_TC-Data Stall` (L2 prefetch depth). If TD_TC-Stall is high and `memory_util_pct` is also high (>80%), the kernel is near its memory ceiling and further gains require reducing bytes accessed or restructuring memory streams.

**When TD_TC-Stall is high but memory_util_pct is LOW (<50%)**: that indicates a prefetch or issue-rate problem (too few concurrent wavefronts, uncoalesced access, or insufficient blocks to saturate the L2 pipeline). In that case, address occupancy (`compute.launch_config_wave64`, `latency.persistent_scheduler`) or access pattern (`memory.coalesced_access`) first.

---

## First Read: Bound Type

| Evidence | Meaning | First methods to consider |
|----------|---------|--------------------------|
| High arithmetic intensity, low memory pressure, low `SQ_INSTS_MMOP` on matrix work | compute path is weak or matrix core missing | `compute.mmac_tensor_core`, `compute.mixed_precision_fp8_bf8` |
| Low arithmetic intensity, high global/cache request pressure | memory bandwidth or access pattern bound | `memory.coalesced_access`, `memory.vectorized_global_access`, `memory.aligned_layout_transform` |
| Stalls/waits dominate despite reasonable compute and memory metrics | latency/scheduling bound | `latency.waitcnt_pipeline`, `latency.reduce_barrier`, `latency.ilp_unroll` |
| CU activity or wave count is low | launch geometry, occupancy, or scheduling underfills hardware | `compute.launch_config_wave64`, `latency.persistent_scheduler`, `latency.split_k_streamk` |
| atomicAdd contention + membar stall high | parallel granularity mismatch or scatter pattern | `compute.parallel_granularity_restructure`, `compute.block_per_output_serial_accum` |
| Metrics sparse or degraded | profiler evidence insufficient | `latency.sqtt_stall_triage`, then benchmark and ISA inspection |

---

## Compute Signals

| Signal | Interpretation | Try |
|--------|---------------|-----|
| `SQ_INSTS_MMOP` near zero on GEMM/conv/attention/MoE | HCU MMAC path is missing | `compute.mmac_tensor_core` |
| `SQ_INSTS_VALU_F32` or VALU arithmetic dominates matrix-like code | scalar FP32 path is doing matrix work | `compute.mmac_tensor_core`, `compute.mixed_precision_fp8_bf8` |
| `SQ_INSTS_VALU_F16/BF16` high but no matrix-core instructions | low precision not reaching MMOP | `compute.mmac_tensor_core` |
| FP32 storage or conversion dominates + gfx938/gfx92a target | explicit FP8/BF8 path may help | `compute.mixed_precision_fp8_bf8` |
| gfx92a target + MMAC latency exposed + independent VALU work + ≥2 waves/SIMD possible | co-issue may hide VALU under MMAC | `latency.co_issue_mmac_valu` |
| Low `SQ_WAVES`, low CU activity, tiny grid | not enough wave64 work | `compute.launch_config_wave64` |
| High register use in resource dump, low occupancy | register pressure limits wave residency | `compute.register_pressure_control` |
| Local arrays, spills, long live ranges in source | compiler may spill or over-allocate VGPRs | `compute.register_pressure_control`, `compute.thread_coarsening` |
| Division, sqrt, transcendental functions dominate | special function path may be slow | `compute.fast_math_intrinsics` |
| Many atomicAdd to same address + high membar stall | scatter-accumulate granularity issue | `compute.parallel_granularity_restructure`, `compute.block_per_output_serial_accum` |
| Source uses builtin/asm but ISA not intended | compiler lowering is wrong | `compute.inline_asm_builtin` |

**Hygon tensorcore note**: for `gfx936/gfx938/gfx92a`, search `dccobjdump` for `v_mmac_*` or `MMOP`. Do not require AMD `mfma` strings as proof. On gfx92a, exposed MMAC latency can additionally be targeted with the co-issue path when independent VALU work from other waves can be placed in a different VGPR group.

---

## Memory Signals

| Signal | Interpretation | Try |
|--------|---------------|-----|
| High `TCC_EA_RDREQ*`, `TCC_EA_WRREQ*`, or `TCP_TCC_READ_REQ*` | too many global/cache requests | `memory.coalesced_access`, `memory.vectorized_global_access` |
| Effective bandwidth low while memory requests are high | uncoalesced, strided, or scalar ops | `memory.coalesced_access`, `memory.aligned_layout_transform` |
| Scalar contiguous loads/stores in ISA | vectorization did not survive lowering | `memory.vectorized_global_access` |
| Layout conversion kernels appear around hot op | layout does not match consumer | `memory.aligned_layout_transform`, `memory.epilogue_fusion` |
| Reuse exists but no `ds_read`/`ds_write` in ISA | data not staged through LDS | `memory.lds_tiling` |
| Matrix tile data staged through VGPRs before LDS | global-to-LDS or MLS path may be better | `memory.global_to_lds_async`, `memory.matrix_load_mls` |
| `buffer_load_* ... lds` absent in a CK Tile loader | async/direct LDS load path missing | `memory.global_to_lds_async` |
| Matrix core uses scalar LDS reads | matrix-read layout contract missing | `memory.ds_read_matrix_layout` |
| `SQ_LDS_BANK_CONFLICT` high | LDS layout conflict | `memory.lds_bank_conflict` |
| Single LDS buffer + `long_scoreboard` dominant | software pipelining opportunity | `memory.software_pipelining` |
| Streaming loads evict useful data | cache policy issue | `memory.restrict_and_const` |
| CK Tile family has TLS/MLS/WASP/cshuffle/wavelet/persistent variants | named path may encode a better data movement policy | `memory.ck_tile_named_pipeline` |
| Bias/add/activation/quant follows immediately after store | avoid extra global round trip | `memory.epilogue_fusion` |

---

## Latency and Scheduling Signals

| Signal | Interpretation | Try |
|--------|---------------|-----|
| `long_scoreboard` dominant | waiting for global/MIO load | `memory.software_pipelining`, `memory.global_to_lds_async` |
| `short_scoreboard`/`wait` dominant | waiting for smem/fast math or dependency chains | `latency.ilp_unroll`, `compute.thread_coarsening` |
| `barrier`/`membar` dominant on `blockDim ≤ 64` | intra-wavefront reduction using LDS | `latency.wavefront_shuffle_reduction` |
| `barrier`/`membar` dominant on `blockDim > 64` | cross-wavefront reduction using LDS | `latency.block_reduction` |
| group_size power-of-2 ≤ 64 + barrier high | per-group reduction optimization | `latency.sub_warp_shuffle` |
| Many `s_waitcnt` close to each load | pipeline is serialized | `latency.waitcnt_pipeline` |
| Wait stalls high in SQTT | memory/compute overlap poor | `latency.waitcnt_pipeline`, `latency.ilp_unroll` |
| Many `s_barrier` or barrier stalls | synchronization scope too broad | `latency.reduce_barrier` |
| Fixed small loops or repeated address arithmetic | unroll/fill pipeline gaps | `latency.ilp_unroll` |
| MMAC latency exposed, global loads serial | MMAC/load overlap opportunity | `latency.mfma_pipeline_overlap` |
| gfx92a target + MMAC and independent VALU both present + ≥2 waves/SIMD resident | MMAC/VALU co-issue opportunity via VGPR group split | `latency.co_issue_mmac_valu` |
| Small/irregular grids or grouped GEMM tails | underfills CUs | `latency.persistent_scheduler` |
| Skinny GEMM, decode attention, large K few M/N blocks | more K-parallelism may help | `latency.split_k_streamk` |
| PMC cannot explain regression | need instruction stream view | `latency.sqtt_stall_triage` |

---

## Roofline Analysis Parameters

BW1000 series reference values (prefer from `env.json` if available):

| Parameter | gfx936 reference | gfx938 reference | gfx92a reference |
|-----------|-----------------|-----------------|------------------|
| Device memory | HBM2e | HBM2e | GDDR6 |
| Memory bandwidth | ~1.6 TB/s | ~2.0 TB/s | use measured/env value when available; gfx938-like 2.0 TB/s fallback is heuristic only |
| FP32 peak TFLOPS | ~180 TFLOPS | ~240 TFLOPS | **20 TFLOPS** |
| FP16 peak TFLOPS | ~360 TFLOPS | ~480 TFLOPS | **160 TFLOPS** |
| BF16 peak TFLOPS | ~360 TFLOPS | ~480 TFLOPS | **160 TFLOPS** |
| FP8 peak TFLOPS | — | ~960 TFLOPS | **320 TFLOPS** |
| Roofline ridge (FP32) | ~112 FLOP/Byte | ~120 FLOP/Byte | depends on measured/env GDDR6 bandwidth; with 2.0 TB/s fallback, ~10 FLOP/Byte |
| CU count | 88 (full chip) | 88 | 128 |
| SE count | n/a | n/a | 8 |
| Wavefront size | 64 | 64 | 64 |
| LDS per CU | 64 KB | 64 KB | 64 KB |
| VGPR budget | 192 KB per SIMD | 192 KB per SIMD | 512 KB per CU |
| L1 vector cache | ~32 KB/CU | ~32 KB/CU | 16 KB/CU |
| L2 cache | ~8 MB | ~8 MB | 8 MB |

**Decision rule**:
- Arithmetic intensity < ridge → memory-bound, prioritize memory methods.
- Arithmetic intensity > ridge → compute-bound, prioritize compute methods.
- Both utilizations < 30% → latency-bound, prioritize occupancy/latency methods.

---

## Tooling Notes

- `hipprof --pmc --pmc-type 3`: regular PMC collection.
- `hipprof --pmc-read --pmc-type 3` and `hipprof --pmc-write --pmc-type 3`: memory-side PMC passes.
- `profile_hipprof.py --pmc-mode all`: runs all three passes and merges CSV output into `hcu_top.json`.
- `hipprof --sqtt --sqtt-type stat_stall`: narrow stall data.
- `hipprof --sqtt --sqtt-type 1`: full trace (`stat,wave,issue,stat_stall,stat_valu`).
- `hipprof --codeobj-analyze <elf>`: inspect VGPR/SGPR/LDS pressure post-compilation.
- `dccobjdump --inputs=<binary> --show-sass --show-instruction-encoding --separate-functions`: ISA verification.
- `hipcc --resource-usage`: cross-check VGPR/SGPR/LDS pressure at compile time.
- Avoid concurrent kernels during PMC/SQTT; concurrent traffic makes counters misleading.
- SQTT export may require `llvm-objdump` in PATH for `hipprof` internal calls.
- For large SQTT traces, use `-d <tmp-dir>/` (trailing slash) to avoid filling /tmp.

## Recommended Collection Commands

```bash
# Regular PMC (all three passes):
python <skill>/scripts/profile_hipprof.py \
  --state ./run_*/state.json \
  --iter 1 \
  --which best_input \
  --pmc-mode all

# Code-object resource analysis (automatic when ELF available):
hipprof --codeobj-analyze <elf-or-so-file>

# SQTT when PMC cannot explain regression:
python <skill>/scripts/profile_hipprof.py \
  --state ./run_*/state.json \
  --iter 1 \
  --which kernel \
  --sqtt-type 1 \
  --sqtt-output-type 0 \
  --sqtt-data-dir ./run_*/iterv1/sqtt_json/
```

## SQTT JSON Analysis

```bash
python <skill>/scripts/analyze_sqtt.py <sqtt-output-dir> --out ./sqtt_analysis.json

# If perfetto package available:
python <skill>/scripts/analyze_perfetto_trace.py <sqtt-output-dir> --max-files 4 --out ./perfetto_analysis.json
```

| SQTT field | Meaning | Optimization signal |
|-----------|---------|-------------------|
| `top_mnemonics` | Most frequent instruction mnemonics | Confirm `s_waitcnt`, `ds_*`, `v_mmac`, branch families |
| `category_counts.vmem` | Global/buffer/flat memory | High count + stalls → memory path or coalescing |
| `category_counts.lds` | LDS/DS instructions | High count + stalls → LDS layout/bank work |
| `category_counts.matrix` | Matrix/MMAC instructions | Low count on matrix work → `compute.mmac_tensor_core` |
| `waitcnt_count` | Count of `s_waitcnt` | High or clustered → `latency.waitcnt_pipeline` |
| `stall_like_hits` | Stall/bubble/idle/wait terms | Select `latency.waitcnt_pipeline`, `latency.ilp_unroll`, or `latency.sqtt_stall_triage` |

## ISA Evidence Cheat Sheet

| Expected evidence | What it supports |
|------------------|-----------------|
| `v_mmac_*` or `MMOP` | `compute.mmac_tensor_core` |
| `fp8`, `bf8`, `tf32`, `cvt_pk`, `cvt_sr` | `compute.mixed_precision_fp8_bf8` |
| `global_load_dwordx4`, `buffer_load_dwordx4`, `flat_load_*` | `memory.vectorized_global_access` |
| `buffer_load_* ... lds` or direct-to-LDS staging | `memory.global_to_lds_async` |
| `matrix_load*`, MLS, or compiled CK Tile MLS-like | `memory.matrix_load_mls` |
| `ds_read_m32x16_b16`, `ds_read_m32x16_b16_alt`, `ds_read_m32x32_b8` | `memory.ds_read_matrix_layout` |
| `ds_read`, `ds_write` + lower bank conflicts | `memory.lds_tiling`, `memory.lds_bank_conflict` |
| `s_barrier` count reduced | `latency.reduce_barrier` |
| `ds_bpermute`, `ds_permute`, HIP shuffle lowering | `latency.wavefront_shuffle_reduction`, `latency.sub_warp_shuffle` |
| Better-placed `s_waitcnt vmcnt(0)` / `lgkmcnt(0)` | `latency.waitcnt_pipeline` |
| `hcu_co_issue_vgpr_size(Size)` attribute in source, `-co-issue-vgpr-size=<Size>` compile flag, ≥2 waves/SIMD, and resource usage showing `VGPR_used < Size` | `latency.co_issue_mmac_valu` on gfx92a only |
| `global_atomic_add_f32`, `global_atomic_fadd` | `compute.inline_asm_builtin` (hardware atomic) |
