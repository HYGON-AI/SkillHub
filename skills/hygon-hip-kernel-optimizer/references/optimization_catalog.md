# Hygon HIP Optimization Catalog

Use this catalog with `hcu_top.json`, `roofline.json`, `state.json`, `isa_check.json`, and the current best kernel source. Scan each axis from P1 downward. Do not skip a higher-priority method unless its skip condition applies, the method was already tried, the architecture is incompatible, a required feature is unavailable, or profiler/ISA evidence does not trigger it.

**Hygon HCU-specific boundary**: AMD ROCm and CK Tile guidance is useful because Hygon HCU is close to AMD-style HIP/GPU programming, but Hygon tensorcore paths have diverged. For matrix-core methods, treat Hygon `MMOP`/`v_mmac_*` and compiled HCU/CK Tile examples as authoritative. AMD `MFMA` names are only analogies unless `dccobjdump` confirms the matching Hygon ISA.

Evidence levels:
- Final proof is target ISA from `dccobjdump`: `v_mmac_*`, `ds_read_m32x*`, `buffer/global ... lds`, wait counters, resource usage.
- Source-backed HCU builtins are implementation candidates only with exact signatures from HCU KB and target compilation.
- Do not invent builtin names from AMD docs or guesses. Start from cited source, compile minimal kernel, inspect emitted ISA.
- No FP4 strategies for current Hygon HCU targets.

## Global Selection Rules

1. Prefer CK Tile or HCU example paths before writing custom low-level code.
2. Change one tuning dimension per branch: geometry, vector width, LDS layout, pipeline, scheduler, epilogue, or precision.
3. Wavefront size = 64. Re-check every CUDA warp-32 heuristic.
4. For HCU/MMAC paths, validate the full data path: global load → LDS staging → matrix read → MMAC → epilogue.
5. Source builtin is not proof. Confirm final ISA with `dccobjdump`, then speed with benchmark and `hipprof`.
6. A method with incomplete dump should be marked inconclusive, not failed, if correctness and timing support the branch.

---

## Compute Axis

### P1: `compute.mmac_tensor_core` — HCU MMOP / MMAC Matrix Core

- **Trigger**: GEMM, convolution, attention, MoE, or batched matmul semantics exist but `SQ_INSTS_MMOP` is low, runtime is compute-bound, or `dccobjdump` shows only VALU/FMA instead of `v_mmac_*`.
- **Skip**: elementwise/reduction-only kernels without matrix semantics; unsupported dtype; current best already uses the right HCU MMAC path with high `SQ_INSTS_MMOP`.
- **Implement**:
  - Prefer CK Tile/HCU examples for GEMM, conv, grouped GEMM, fused conv, MoE.
  - Source-backed MMAC candidates: `__builtin_amdgcn_mmac_f32_16x16x8f32`, `__builtin_amdgcn_mmac_f32_16x16x16f16`, `__builtin_amdgcn_mmac_i32_16x16x32i8` (gfx936); gfx938 HCU forms from `paged_attention_938.cu`.
  - Compile-probe before use; do not assume AMD MFMA ≡ Hygon MMAC.
- **Verify**: `dccobjdump` shows `v_mmac_*` or HCU MMOP form; compute utilization improves; timing drops.

### P2: `compute.mixed_precision_fp8_bf8` — FP8/BF8/TF32 (gfx938/gfx92a)

- **Trigger**: `gfx938` or `gfx92a` target, tolerant accuracy, FP32/VALU dominates, or FP16/BF16 tensors could use FP8/BF8 storage.
- **Skip**: strict FP32/FP64 accuracy; unsupported target; no scale metadata; `gfx936` target.
- **Implement**: compiled CK Tile low-precision path, or exact `__builtin_hcu_*` forms from HCU KB. Validate atol/rtol explicitly.
- **Verify**: `dccobjdump` shows `fp8`/`bf8`/`tf32` conversion or MMAC forms; accuracy within stated tolerance.

### P3: `compute.launch_config_wave64` — Wave64 Launch Geometry

- **Trigger**: low `SQ_WAVES`, low CU activity, block size not a multiple of 64, or uneven tail work.
- **Skip**: occupancy is adequate and kernel is limited by memory traffic or a specialized pipeline.
- **Implement**:
  - Block size must be a multiple of 64 (wavefront size). Recommended default: **256** (4 wavefronts/block).

  | Block size | Wavefronts/block | Notes |
  |------------|-----------------|-------|
  | 64 | 1 | Min unit; flexible but occupancy may be limited |
  | 128 | 2 | Good for small workgroups |
  | **256** | **4** | **Recommended default; balances occupancy and resources** |
  | 512 | 8 | High register/LDS pressure; use only when computation requires |
  | 1024 | 16 | Rarely needed; CU may hold only 1–2 blocks |

  - Grid size: `gridDim = ceil(N / blockDim)`. Target ≥ 3200 total waves per CU batch (88 CU × 40 waves = 3520 minimum; rule of thumb: `grid × blockDim / 64 ≥ 3200`).
  - Add `__launch_bounds__(maxThreads, minBlocks)` to hint compiler VGPR allocation toward higher occupancy.
- **Verify**: benchmark improves; profiler shows better waves/CU activity without VGPR/LDS regression.

### P4: `compute.thread_coarsening` — Thread Coarsening / Register Tile

- **Trigger**: one element per thread, repeated address arithmetic, low arithmetic per byte, or small per-thread work.
- **Skip**: VGPR spills, occupancy collapse, or coalescing would break.
- **Implement**: process 2–8 elements per thread; register tiles; `#pragma unroll` for fixed loops; grid-stride loop.
- **Verify**: instruction count or global requests drop; no new spill; benchmark improves.

### P5: `compute.register_pressure_control` — VGPR/SGPR Pressure Control

- **Trigger**: low occupancy from registers; `hipcc --resource-usage` or `dccobjdump` resource dump shows high VGPR; local arrays spill.
- **Skip**: kernel is pipeline-saturated at low occupancy (e.g., healthy MMAC kernel); spill = 0.
- **Implement**: scalarize arrays; reduce live ranges; `__launch_bounds__`; move infrequent temps to LDS; split long expressions.
- **Verify**: VGPR count or scratch memory drops; occupancy improves without extra traffic.

### P6: `compute.fast_math_intrinsics` — Fast Math / Special Function

- **Trigger**: transcendental/division/sqrt dominates and tolerance allows approximate forms.
- **Skip**: strict numerical requirements; no SFU instructions.
- **Implement**: HIP fast math intrinsics (`__logf`, `__expf`, `__rsqrtf`, etc.) or reciprocal-multiply replacements.
- **Verify**: correctness tolerance explicit; profiler shows lower SFU pressure or runtime.

### P7: `compute.parallel_granularity_restructure` — Block-per-Sample-Point Mapping

- **Trigger**: many threads writing to same output address with `atomicAdd`; one-thread-per-finest-element pattern; massive atomic contention; redundant coordinate computation per thread.
- **Skip**: already using block-per-sample-point mapping; no atomic contention; pure elementwise.
- **Implement**: map `blockIdx.x` to shared context dimensions (batch, anchor, pts, cam, scale); compute shared context once per block; threads cooperatively process channels.
- **Verify**: atomic transaction count drops; redundant load count drops; block count changes.

### P8: `compute.block_per_output_serial_accum` — Block-per-Output Serial Accumulation

- **Trigger**: multiple input dimensions contribute to same output position; atomic contention; `membar` stall high; output dimension ≤ 1024.
- **Skip**: output dimension > 1024; input dimensions too few to benefit; compute-bound kernel where serialization worsens latency hiding.
- **Implement**: block = (batch, anchor), thread = channel; serialize multi-dim loops inside each thread with register accumulator; single `atomicAdd` at end.
- **Verify**: `atomicAdd` count drops by loop-iteration factor; intermediate atomics eliminated.

### P9: `compute.inline_asm_builtin` — Inline ASM / Low-Level Escape Hatch

- **Trigger**: source-level HIP/CK Tile change cannot express the intended path; `dccobjdump` proves compiler emits weak sequence.
- **Skip**: existing CK Tile/HCU path or already-proven low-level path can express the same optimization.
- **Implement**: small `asm volatile` block after compile-probe. Keep constraints/clobbers minimal.
- **Verify**: `dccobjdump` shows intended mnemonic; waitcnt correct; small correctness test passes.

### P10: `compute.backward_coarse_parallel` — Backward Block-per-Output Serial Traversal

- **Trigger**: backward kernel with block-per-sample-point mapping; atomicAdd to (batch, anchor, channel) from many blocks; block count ≫ output element count; `membar` stall or atomic contention in profiler.
- **Skip**: channel count > 1024 (exceeds blockDim.x); inner loop count (pts×cams×scales) > 200 causing VGPR pressure; output is not indexed by (batch, anchor, channel).
- **Implement**: map block = (batch, anchor), thread = channel; serialize pts/cams/scales with register accumulator; single `atomicAdd` per thread at end. Block count reduces from `batch×anchors×pts×cams×scales` to `batch×anchors`.
- **Verify**: block count drops by pts×cams×scales factor; `membar` stall counter drops; benchmark improves 2–5×.

### P11: `compute.scatter_to_gather_refactor` — Backward Scatter-to-Gather Restructure

- **Trigger**: backward kernel with output-pixel-driven scatter pattern; each thread atomically writes to multiple input positions; `atomicAdd` count scales with output dimension.
- **Skip**: inverse mapping from input to output is not analytically computable; each input referenced by many outputs (> 16); input index space is irregular or sparse.
- **Implement**: reverse loop order: assign thread to input position; compute which output positions reference that input; accumulate gradient in register; single direct store. Eliminates all `atomicAdd`.
- **Verify**: `atomicAdd` count drops to zero (direct store); output is deterministic; timing improves 1.2–1.5×.

### P12: `compute.double_accumulation` — FP64 Register Accumulator for Long Reduction Chains

- **Trigger**: correctness regression at `atol ≤ 1e-4` when loop count > 50 FP32 multiply-adds; `atomicAdd` or register accumulation with large fanout.
- **Skip**: loop count ≤ 20 (FP32 adequate); VGPR count already near spill threshold; FP64 not available on target.
- **Implement**: replace `float acc` with `double acc`; cast back to `float` at final store only. FP64 adds ≤2 VGPRs on gfx936.
- **Verify**: correctness check passes at original tolerance; `hipcc --resource-usage` confirms no new spill; timing regression < 2%.

### P13: `compute.hardware_atomic_fadd` — Hardware-Native Global Float Atomic

- **Trigger**: `atomicAdd` on global float arrays; `dccobjdump` shows CAS loop (`global_atomic_cmpswap`); gfx936 or gfx938 target; profiler shows high global atomic contention.
- **Skip**: deterministic accumulation required; LDS atomics (different hardware path); gfx arch < gfx936.
- **Implement**: gate on `__gfx936__` / `__gfx938__` macro; replace with `__builtin_amdgcn_global_atomic_fadd_f32(ptr + idx, val)`. Keep `atomicAdd` fallback for other targets.
- **Verify**: `dccobjdump` shows `global_atomic_add_f32`; atomic contention drops; timing 1.1–1.2× improvement.

### P14: `compute.dynamic_block_size` — Adaptive Block Size by Runtime Dimension

- **Trigger**: fixed block size mismatches actual dimension at runtime; some shapes leave half the wavefront idle; `SQ_WAVES` low for common shapes.
- **Skip**: dimension is always a constant; compile-time specialization covers all production shapes (use P16 instead).
- **Implement**: compute `block_size = next_power_of_2(dim)` at launch; cap at 1024; `if (threadIdx.x >= dim) return;` inside kernel.
- **Verify**: wave occupancy improves for small and large dims; benchmark shows no regression on any shape.

### P15: `compute.overprovision_block_size` — Double Block Size for Latency Hiding

- **Trigger**: memory-bound kernel with irregular access (bilinear, hash lookup, scatter); occupancy below 4 waves/CU; HBM latency causes idle cycles; block_size ≤ num_embeds.
- **Skip**: compute-bound kernel (extra threads waste arithmetic); VGPR budget near spill; block_size already ≥ 2×num_embeds.
- **Implement**: set `block_size = next_power_of_2(num_embeds) * 2`; early-exit `if (threadIdx.x >= num_embeds) return;`. Extra threads overlap in-flight memory requests from active threads.
- **Verify**: CU activity increases; HBM latency better hidden; timing 1.1–1.3× for irregular access patterns.

### P16: `compute.shape_specialization` — Template + Dispatch for Known Production Shapes

- **Trigger**: kernel has inner loops over dimensions known at compile time for production workloads; compiler cannot unroll variable-length loops; profiler shows loop-overhead instruction waste.
- **Skip**: dimension varies at every invocation; only 1–2 hot shapes (manual if-dispatch sufficient); template instantiation exceeds binary size budget.
- **Implement**: `template<int NUM_PTS, int NUM_CAMS, int NUM_SCALES>` kernel; dispatch table maps runtime shapes to template instances; `#pragma unroll` on fixed-size loops inside template.
- **Verify**: `dccobjdump` shows fully unrolled inner loops; no loop counter registers; timing 1.05–1.2× for hot shapes with no regression on unsupported fallback.

---

## Memory Axis

### P1: `memory.coalesced_access` — Coalesced Global Memory Access

- **Trigger**: adjacent lanes access strided/scattered memory; TCC/TCP request counters high; effective bandwidth low.
- **Skip**: lane-to-address mapping already contiguous and aligned.
- **Implement**: remap thread indices; SoA layout; align fastest-changing dimension with adjacent wavefront lanes.
- **Verify**: lower request pressure; faster benchmark.

### P2: `memory.vectorized_global_access` — Vectorized Global Load/Store

- **Trigger**: bandwidth-bound streaming kernel emits scalar loads/stores for contiguous aligned data.
- **Skip**: alignment unsafe; vector tails dominate; compiler already emits packed ops.
- **Implement**: `float2`/`float4`/packed integer types; keep scalar tail for misaligned remainder.
- **Verify**: `dccobjdump` shows `global_load_dwordx4`, `buffer_load_dwordx4`, or equivalent.

### P3: `memory.aligned_layout_transform` — Layout / Stride Transform

- **Trigger**: logical layout forces poor memory order; AoS vs SoA mismatch; extra transpose kernels appear.
- **Skip**: single-use tensor where transform cost exceeds savings; already optimal layout.
- **Implement**: AoS→SoA; NCHW→NHWC for conv; aligned strides; write in target layout directly.
- **Verify**: fewer layout conversions; better coalescing; end-to-end timing improves.

### P4: `memory.lds_tiling` — LDS Tiling and Data Reuse

- **Trigger**: reusable data loaded repeatedly from global; arithmetic intensity can rise with LDS staging; L2 hit rate low.
- **Skip**: pure streaming elementwise with little reuse; LDS capacity insufficient.
- **Implement**: stage tiles into `__shared__`/LDS; cooperative loads; compute from LDS.
- **Verify**: `ds_read`/`ds_write` appears; global request count drops; L2 hit rate rises.

### P5: `memory.global_to_lds_async` — Direct Global-to-LDS / Buffer-Load-LDS

- **Trigger**: matrix/tile kernels stage global data through VGPRs before LDS; VGPR pressure high.
- **Skip**: simple scalar kernel; compiler already emits `buffer_load_* lds`; alignment prevents.
- **Implement**: CK Tile TLS/MLS/WASP loaders; or `__builtin_amdgcn_raw_buffer_load_lds` wrapper from HCU KB source (address_space(3) LDS destination). Compile-probe before use.
- **Verify**: `dccobjdump` shows `buffer_load_* ... lds` or direct LDS staging form; VGPR pressure does not increase.

### P6: `memory.matrix_load_mls` — CK Tile MLS / Tile Staging

- **Trigger**: GEMM/attention/conv tile wants matrix-formatted data; scalar LDS/global staging is expensive.
- **Skip**: non-matrix layout; unsupported header/toolchain path.
- **Implement**: CK Tile/HCU MLS examples; source-backed `__builtin_hcu_matrix_load_32x16_b16(...)` forms. Compile-probe before use.
- **Verify**: `matrix_load*`, MLS, or equivalent compiled staging appears; correctness on edge tiles.

### P7: `memory.ds_read_matrix_layout` — DS Matrix Read Layout Contract

- **Trigger**: MMAC operands in LDS but loaded with scalar LDS ops or wrong matrix layout.
- **Skip**: no matrix core use; CK Tile already emits correct matrix-read path.
- **Implement**: compiled inline-asm forms `ds_read_m32x16_b16`, `ds_read_m32x16_b16_alt`, or `ds_read_m32x32_b8`. Source-probe `ds_read_m32x64_b4`/`ds_read_m32x8_b32` before use.
- **Verify**: `ds_read_m*` appears; numerical mapping validates on unique-value tensors.

### P8: `memory.lds_bank_conflict` — LDS Bank Conflict Reduction

- **Trigger**: `SQ_LDS_BANK_CONFLICT` > 0; SQTT stalls; matrix-read layout conflict-heavy.
- **Skip**: no LDS; conflicts already zero.
- **Implement**: pad LDS arrays (`tile[N][32+1]` for 32-bank HCU); XOR/Morton swizzle; align with selected matrix-read form.
- **Verify**: bank-conflict counter drops; `ds_read*`/`ds_write*` pattern valid; benchmark improves.

### P9: `memory.software_pipelining` — Software Pipelining / Double Buffering

- **Trigger**: `long_scoreboard` dominant; single LDS buffer; compute waits for global load.
- **Skip**: already double-buffering; LDS capacity insufficient; pure streaming with no reuse.
- **Implement**: double-buffer LDS tiles; prefetch next tile during compute; `s_waitcnt vmcnt` for global consumers, `lgkmcnt` for LDS consumers.
- **Verify**: `long_scoreboard` drops; compute/load overlap visible; timing improves.

### P10: `memory.restrict_and_const` — __restrict__ + const Cache Path

- **Trigger**: pointer parameters lack `__restrict__`; compiler assumes aliasing.
- **Skip**: all pointers already `__restrict__`; aliasing intentional.
- **Implement**: add `__restrict__` to all pointer params; `const __restrict__` for read-only data.
- **Verify**: compiler can reorder loads more aggressively; schedule improves.

### P11: `memory.epilogue_fusion` — Epilogue / Post-Op Fusion

- **Trigger**: GEMM/conv/norm output immediately followed by bias, add, activation, cast, or quant.
- **Skip**: fusion increases register pressure enough to regress; output reused by multiple consumers.
- **Implement**: fuse post-op into CK Tile epilogue or custom store path; avoid extra global round trip.
- **Verify**: one fewer kernel launch; less global traffic; same final result; faster end-to-end.

### P12: `memory.ck_tile_named_pipeline` — CK Tile Named Pipeline Selection

- **Trigger**: operator maps to CK Tile/HCU examples and named paths exist: TLS, MLS, WASP, cshuffle, wavelet, persistent, split-k, preshuffle.
- **Skip**: CK Tile headers unavailable; operator shape unsupported; named path already proven best.
- **Implement**: instantiate one named variant per branch.
- **Verify**: `IsSupportedArgument` passes; benchmark selects winner; ISA evidence matches path.

---

## Latency Axis

### P1: `latency.wavefront_shuffle_reduction` — Wavefront Shuffle Reduction

- **Trigger**: barrier stall significant; intra-wavefront reduction uses LDS + `__syncthreads`; `blockDim ≤ 64`.
- **Skip**: reduction must span wavefronts; already using shuffle.
- **Implement**: 6-step `__shfl_down` reduction (offsets 32, 16, 8, 4, 2, 1); zero LDS for intra-wavefront.
- **Verify**: barrier stall drops; LDS usage for reduction eliminated.

### P2: `latency.block_reduction` — Block-Level Two-Stage Reduction

- **Trigger**: `blockDim > 64`; multiple wavefronts reduce to same scalar; `atomicAdd` contention.
- **Skip**: `blockDim ≤ 64` (use pure shuffle); already using blockReduceSum.
- **Implement**: first level wavefront shuffle; lane 0 writes to `shared[wid]`; `__syncthreads`; first wavefront reads and reduces.
- **Verify**: `atomicAdd` per block drops to 1; `membar` stall drops.

### P3: `latency.sub_warp_shuffle` — Sub-Wavefront Group Shuffle Reduction

- **Trigger**: `group_size` is power-of-2 ≤ 64; multiple groups per wavefront; per-group reduction using LDS.
- **Skip**: `group_size` not power-of-2 or > 64; threads not contiguous.
- **Implement**: `group_size=32`: 5-step `__shfl_down` (16,8,4,2,1); `group_size=16`: 4-step. Zero `__syncthreads`, zero LDS.
- **Verify**: all `__syncthreads` for group reduction eliminated; timing drops.

### P4: `latency.waitcnt_pipeline` — Waitcnt-Aware Software Pipeline

- **Trigger**: load/compute serialization; SQTT wait bubbles; many `s_waitcnt` before each small operation.
- **Skip**: no independent work to overlap.
- **Implement**: overlap global/LDS loads with compute; `s_waitcnt vmcnt(0)` for global consumers; `s_waitcnt lgkmcnt(0)` for LDS/scalar consumers; move waits closer to consumers.
- **Verify**: `s_waitcnt` better placed; runtime improves.

### P5: `latency.reduce_barrier` — Reduce Barriers

- **Trigger**: many `__syncthreads()`/`s_barrier` instructions; barrier stalls.
- **Skip**: each barrier protects true cross-wave LDS dependency.
- **Implement**: remove redundant block-wide barriers; use wave-local paths; use `s_waitcnt` where legal.
- **Verify**: barrier count/stall drops; correctness stable.

### P6: `latency.ilp_unroll` — ILP, Loop Unrolling, Schedule Fill

- **Trigger**: fixed small loops; instruction pipeline has idle gaps; address arithmetic dominates.
- **Skip**: unroll increases VGPR pressure or code size too much; compiler already fully unrolled.
- **Implement**: `#pragma unroll`; manual unroll for fixed sizes; interleave independent arithmetic/address ops with loads.
- **Verify**: runtime improves; resource usage acceptable.

### P7: `latency.mfma_pipeline_overlap` — MMAC Pipeline Overlap with Global Loads

- **Trigger**: MMAC latency exposed; global load stalls during MMAC execution; GEMM/conv kernel.
- **Skip**: non-matrix kernel; all data in LDS (no global loads during compute); already interleaving.
- **Implement**: issue global load for next tile immediately after MMAC; MMAC 8-cycle non-pipelined latency hides load latency.
- **Verify**: global load latency hidden; MMAC utilization rises; total kernel time drops.

### P8: `latency.co_issue_mmac_valu` — gfx92a MMAC/VALU Co-Issue

- **Trigger**: `gfx92a` target; MMAC latency is exposed; ISA/profile shows both MMAC and independent VALU work; at least 2 waves can be resident on the same SIMD; resource usage shows `VGPR_used < Size` for the chosen co-issue group size.
- **Skip**: `gfx936` or `gfx938` target; only 1 wave/SIMD can be resident; VALU work depends on the MMAC result; VGPR usage is ≥ selected `Size`; occupancy loss outweighs the overlap.
- **Implement**:
  - Choose a co-issue VGPR group size `Size` such that the kernel's actual register usage `N < Size`.
  - Use either compile flag:
    ```bash
    hipcc -mllvm -co-issue-vgpr-size=<Size> ...
    ```
    or a per-kernel attribute:
    ```cpp
    __attribute__(((hcu_co_issue_vgpr_size(Size)))))
    __global__ void kernel(...) { /* ... */ }
    ```
  - Keep enough occupancy for 2, 3, or 4 waves/SIMD so waves can be split across VGPR groups. One resident wave cannot benefit.
  - Schedule independent ordinary add/sub/mul/div work from other waves to overlap the MMAC window. A 32-cycle MMAC can hide about eight 4-cycle ordinary VALU operations when dependencies allow.
- **Verify**: target is gfx92a; source or compile command contains the co-issue setting; `hipcc --resource-usage` / `dccobjdump --show-resource-usage` confirms `VGPR_used < Size`; profiler shows sufficient waves/SIMD; timing improves without correctness regression.

### P9: `latency.persistent_scheduler` — Persistent Scheduler / Work Queue

- **Trigger**: small or irregular grids; grouped GEMM/MoE tail effects; CU underfilled.
- **Skip**: grid already saturates CUs evenly; persistent loop harms fairness.
- **Implement**: CK Tile persistent/grouped GEMM scheduler or work-queue loop.
- **Verify**: CU activity improves; no atomic overhead dominates.

### P10: `latency.split_k_streamk` — Split-K / Stream-K Parallelism

- **Trigger**: K dimension large; M/N skinny; blocks too few; decode/prefill underutilizes CUs.
- **Skip**: atomic/reduction cost dominates; accumulation order too sensitive.
- **Implement**: split K into partial sums; tree or counting-based reduction; tune split factor vs CU count.
- **Verify**: more CUs active; total time improves including combine/reduction.

### P11: `latency.branch_divergence_elimination` — Branch Divergence Elimination

- **Trigger**: data-dependent branches inside wavefront; low execution efficiency.
- **Skip**: branches uniform across wavefront; branchless already used.
- **Implement**: conditional select (`v_cndmask_b32`); mask multiplication; sort data so adjacent threads share path.
- **Verify**: execution efficiency rises; branch instructions decrease.

### P12: `latency.sqtt_stall_triage` — SQTT Stall Triage

- **Trigger**: PMC/timing cannot explain regression; `hcu_top.json` degraded.
- **Skip**: PMC evidence already identifies bottleneck.
- **Run**: `hipprof --sqtt --sqtt-type stat_stall` for narrow stall data, or `--sqtt-type 1` for full trace. Analyze with `scripts/analyze_sqtt.py`.
- **Verify**: `sqtt_analysis.json` identifies stall type; next method chosen from observed evidence.

### P13: `latency.invariant_hoisting` — Invariant Computation Hoisting

- **Trigger**: profiler or ISA shows redundant address arithmetic, coordinate decode, or interpolation weight computation repeated per thread inside a channel loop; all threads in a block compute the same value.
- **Skip**: computation is already outside the loop; per-thread values genuinely differ across threads.
- **Implement**: move any computation that depends only on `blockIdx` (not `threadIdx`) outside the channel loop — coordinate decode, boundary checks, interpolation weights, base pointer arithmetic. Add an early-exit guard at block level for invalid positions so the entire channel loop is skipped.
  ```cpp
  // Outside channel loop (block-invariant):
  int loc_offset = (anchor * num_pts + pt) * num_cams * 2 + cam * 2;
  float loc_w = sample_location[loc_offset];
  float loc_h = sample_location[loc_offset + 1];
  if (!(loc_w > 0.f && loc_w < 1.f && loc_h > 0.f && loc_h < 1.f)) return;
  float h_im = loc_h * H - 0.5f;
  float w_im = loc_w * W - 0.5f;
  // ... all 4 bilinear weights computed once ...

  // Inside channel loop (per-thread only):
  for (int c = threadIdx.x; c < num_embeds; c += blockDim.x) {
      float val = w1 * feat[p1 + c] + w2 * feat[p2 + c]
                + w3 * feat[p3 + c] + w4 * feat[p4 + c];
      atomicAdd(output + out_base + c, val * weight);
  }
  ```
- **Verify**: address/arithmetic instruction count in ISA drops by `num_embeds / blockDim.x` factor; invalid-position blocks exit early with zero memory traffic.

### P14: `latency.early_exit_hoisting` — Multi-Level Loop Early Exit

- **Trigger**: validity check (boundary, mask, zero-weight) placed at innermost loop level; outer loops still execute when inner loop would skip all iterations; outer-loop address arithmetic wasted on invalid positions.
- **Skip**: check is already at the outermost loop that covers it; check result varies across inner-loop iterations (cannot hoist).
- **Implement**: analyze which loop dimension the check is invariant over; move it to that level. For spatial coordinate validity checks shared across a scale dimension, hoist outside the scale loop. For per-(pts, cam) checks, hoist outside the scale loop entirely.
  ```cpp
  // Before: check at innermost — outer loop overhead paid for all invalid pts
  for (int p = 0; p < num_pts; p++)
    for (int cam = 0; cam < num_cams; cam++)
      for (int s = 0; s < num_scale; s++) {
          float loc_w = sample_location[...];  // reloaded every s
          if (loc_w <= 0 || loc_w >= 1) continue;
          // ...
      }

  // After: check hoisted to cam level — entire scale loop skipped on invalid
  for (int p = 0; p < num_pts; p++)
    for (int cam = 0; cam < num_cams; cam++) {
        float loc_w = sample_location[...];   // loaded once per (p, cam)
        float loc_h = sample_location[...];
        if (!(loc_w > 0.f && loc_w < 1.f && loc_h > 0.f && loc_h < 1.f)) continue;
        for (int s = 0; s < num_scale; s++) { /* ... */ }
    }
  ```
- **Verify**: when invalid-position rate is significant, global load count drops (skipped bilinear fetches); loop instruction overhead drops; timing improves roughly proportional to invalid-position fraction × num_scale.

### P15: `latency.grouped_local_reduction` — Per-Group Local Array Reduction

- **Trigger**: kernel has `num_groups` independent reduction targets (e.g., group weight gradients); naive path does `num_groups` separate `blockReduceSum` calls each with two `__syncthreads`; `group_size` is small (≤ 64) and is a power-of-2.
- **Skip**: `num_groups` is large (> 32) making local register arrays impractical; group_size > 64 (cannot use sub-wavefront shuffle); groups not contiguous in thread index space.
- **Implement**: two sub-strategies by group_size:
  - **group_size > 64** (spans multiple wavefronts): use per-group local `float` accumulator array in registers; accumulate per-group contribution in channel loop; call `blockReduceSum` once per group with a single `__syncthreads`.
    ```cpp
    float local_grad[MAX_GROUPS] = {0.f};
    for (int c = threadIdx.x; c < num_embeds; c += blockDim.x)
        local_grad[c / group_size] += grad_out * sampled[c];
    for (int g = 0; g < num_groups; g++) {
        __syncthreads();
        float total = blockReduceSum(local_grad[g], shared);
        if (threadIdx.x == 0) atomicAdd(grad_w + g, total);
    }
    ```
  - **group_size ≤ 64, power-of-2** (sub-wavefront shuffle): each group fits within or below a wavefront; use `__shfl_down` with `log2(group_size)` steps; zero `__syncthreads`, zero LDS.
    ```cpp
    // group_size=32: 5-step shuffle (offsets 16,8,4,2,1)
    float wei = grad_out * val;
    for (int offset = group_size >> 1; offset >= 1; offset >>= 1)
        wei += __shfl_down(wei, offset);
    if (threadIdx.x % group_size == 0)
        atomicAdd(grad_w + threadIdx.x / group_size, wei);
    ```
- **Verify**: `__syncthreads` count drops from `2 × num_groups` to `2` (local-array path) or `0` (shuffle path); `atomicAdd` count = `num_groups` in both cases; timing improves 1.3–2× for small-group kernels.

---

## Operator-Specific Shortcuts

- **GEMM / batched / grouped GEMM**: start with CK Tile/HCU examples; tune tile geometry, cshuffle/wavelet, persistent, split-k, epilogue fusion, MMAC path.
- **Attention / paged attention**: KV/cache layout, vectorized cache ops, split-K for decode, online softmax reduction, LDS/matrix-load staging, FP8/BF8 (gfx938/gfx92a) with explicit scaling.
- **Convolution**: CK Tile/HCU conv descriptors; layout, filter/spatial mapping, MLS/WASP/TLS loader, cshuffle/wavelet, fused bias/add/activation.
- **Norm/reduction**: vector width, wave64 reductions, one-pass vs multi-pass, hidden-size specialization, dynamic quant epilogue.
- **MoE**: sorting/routing, block_m, grouped GEMM shape, local-token filtering, quant path, split-k or atomic accumulation, epilogue fusion.
- **Deformable Aggregation / custom scatter-gather**: `compute.parallel_granularity_restructure` → `compute.block_per_output_serial_accum` → `latency.wavefront_shuffle_reduction`/`latency.sub_warp_shuffle` → `compute.scatter_to_gather_refactor` (backward).
