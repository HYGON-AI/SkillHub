# HIP Kernel Optimization Memory

This file records reusable optimization patterns from past HIP kernel optimization cases on Hygon HCU. The Agent reads this during the structural pre-pass step to find direct matches, analogous patterns, and rejected entries.

Before appending a new entry: the pattern must be compact, reusable across kernels beyond the source case, provably equivalent, and backed by correctness and timing evidence.

---

## Entry Format

```
## [CASE-ID] Pattern Name
- **Source case**: brief description
- **Problem**: what the original code did wrong
- **Solution**: concrete code-level change
- **Evidence**: timing improvement + ISA proof
- **Applicability**: when to apply; anti-patterns (when NOT to apply)
- **Methods**: which method registry IDs this pattern satisfies
```

---

## [HIP-001] Wavefront Shuffle Reduction Replacing LDS Reduction

- **Source case**: Deformable Aggregation backward kernel (bw1000-hygon-optimizer case)
- **Problem**: per-wavefront accumulation used `__shared__` memory + `__syncthreads()`, causing barrier stalls even for intra-wavefront sums.
- **Solution**:
  ```cpp
  // 6-step wave64 shuffle reduction (correct for Hygon HCU wavefront=64):
  float sum = val;
  sum += __shfl_down(sum, 32);
  sum += __shfl_down(sum, 16);
  sum += __shfl_down(sum, 8);
  sum += __shfl_down(sum, 4);
  sum += __shfl_down(sum, 2);
  sum += __shfl_down(sum, 1);
  // Lane 0 holds result — DO NOT call with initial offset 16 (CUDA warp32 error)
  ```
- **Evidence**: barrier stall counter → 0; timing improved ~1.25× vs LDS-based reduction.
- **Applicability**: any kernel where reduction scope is ≤ one wavefront (64 threads). Do NOT use when reduction must span multiple wavefronts (use `latency.block_reduction` pattern instead).
- **Methods**: `latency.wavefront_shuffle_reduction`

---

## [HIP-002] Sub-Wavefront Group Shuffle Reduction

- **Source case**: Deformable Aggregation backward kernel, group-based weight gradient accumulation
- **Problem**: per-group reductions (group_size=32) used full `blockReduceSum` with LDS and multiple `__syncthreads()`, but each group fits in half a wave64.
- **Solution**:
  ```cpp
  // For group_size=32 (groups contained within wave64):
  float x = local_val;
  // 5-step shuffle — no LDS, no __syncthreads:
  x += __shfl_down(x, 16);
  x += __shfl_down(x, 8);
  x += __shfl_down(x, 4);
  x += __shfl_down(x, 2);
  x += __shfl_down(x, 1);
  // Head thread of each group (threadIdx.x % group_size == 0) has result
  if (threadIdx.x % group_size == 0) {
      atomicAdd(&output[group_id], x);
  }
  // For group_size=16: 4 steps; group_size=64: use full HIP-001 pattern
  ```
- **Evidence**: all `__syncthreads()` for group reduction eliminated; timing improved ~1.4× vs blockReduceSum.
- **Applicability**: group_size is power-of-2 AND ≤ 64 AND all group threads are contiguous in the block. Do NOT use when group_size > 64 or non-power-of-2.
- **Methods**: `latency.sub_warp_shuffle`

---

## [HIP-003] Block-per-Sample-Point Parallel Granularity Restructure

- **Source case**: Deformable Aggregation forward kernel
- **Problem**: original kernel launched one thread per (batch, anchor, pts, cam, scale, channel) producing massive atomic contention. Each thread recomputed the same interpolation weights redundantly.
- **Solution**: map `blockIdx.x` to (batch, anchor, pts, cam, scale); compute shared context once per block (interpolation weights, boundary checks); threads within block cooperatively process channels.
  ```cpp
  // BEFORE: one thread per finest element
  // kernel<<<batch*anchors*pts*cams*scale*channels, 1>>>

  // AFTER: one block per sample point
  // kernel<<<batch*anchors*pts*cams*scale, threads_per_block>>>
  __shared__ float weight[4][4];  // precomputed once per block
  if (threadIdx.x < 16) {
      int l = threadIdx.x / 4, k = threadIdx.x % 4;
      weight[l][k] = bilinear_weight(pts_coord, l, k, cam_id);
  }
  __syncthreads();
  // All threads use shared weight[]
  for (int c = threadIdx.x; c < num_channels; c += blockDim.x) {
      output[...] += weight[l][k] * input[...];
  }
  ```
- **Evidence**: atomicAdd count dropped by pts×cams×scale factor; redundant interpolation weight computations eliminated; timing ~3× improvement.
- **Applicability**: kernel has multi-dimensional loop over a shared context that maps to the same output address. Multiple threads compute and accumulate into the same location. Do NOT use when context dimensions are absent or output dimension is not small enough to fit in shared memory.
- **Methods**: `compute.parallel_granularity_restructure`

---

## [HIP-004] Block-per-Output Serial Accumulation

- **Source case**: Deformable Aggregation forward kernel, embed dim ≤ 1024
- **Problem**: atomic contention across pts×cams×scale dimensions. After restructuring to block-per-sample-point, still had multiple threads atomically writing to same output.
- **Solution**: map block=(batch, anchor), thread=channel; serialize pts/cams/scale loops inside each thread with register accumulator; single `atomicAdd` per channel at end.
  ```cpp
  // Block covers one (batch, anchor) pair
  // Each thread handles one channel
  float acc = 0.0f;
  for (int p = 0; p < num_pts; p++) {
    for (int c = 0; c < num_cams; c++) {
      for (int s = 0; s < num_scales; s++) {
          acc += weight[p][c][s] * input[p][c][s][channel];
      }
    }
  }
  atomicAdd(&output[batch][anchor][channel], acc);
  // atomicAdd count: num_channels (not num_channels × pts × cams × scales)
  ```
- **Evidence**: atomicAdd count reduced by pts×cams×scale factor; timing ~5× improvement over original.
- **Applicability**: output dimension ≤ 1024 (fits in one block); input multi-dim maps to same output positions. Do NOT use when output dimension > 1024 or loop iterations are too many causing VGPR pressure (guideline: pts×cams×scale < 500).
- **Methods**: `compute.block_per_output_serial_accum`

---

## [HIP-005] Vectorized float4 Global Load

- **Source case**: General bandwidth-bound elementwise kernels
- **Problem**: scalar `float` loads underutilize bandwidth; compiler emits `global_load_dword` (4 bytes) instead of packed ops.
- **Solution**:
  ```cpp
  // Ensure pointer is 16-byte aligned
  const float4 *src4 = reinterpret_cast<const float4*>(src);
  float4 *dst4 = reinterpret_cast<float4*>(dst);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N / 4) {
      float4 val = src4[idx];
      // process val.x, val.y, val.z, val.w
      dst4[idx] = val;
  }
  // Handle tail elements: idx in [N/4*4, N)
  ```
- **Evidence**: `dccobjdump` shows `global_load_dwordx4`; throughput improved ~1.7× on memcpy-bound kernel.
- **Applicability**: contiguous aligned float data, N divisible by 4 (or tail handled separately). Do NOT use when alignment is uncertain or access is strided.
- **Methods**: `memory.vectorized_global_access`

---

## [HIP-006] LDS Bank-Conflict Padding for 32-Bank HCU

- **Source case**: GEMM-style tiled kernel with column access to LDS
- **Problem**: LDS array `float tile[M][32]` causes 32-bank conflict when all 32 columns are accessed simultaneously (bank = column % 32).
- **Solution**:
  ```cpp
  // WRONG for 32-bank HCU:
  __shared__ float tile[TILE_M][TILE_N];  // TILE_N=32 → conflict

  // CORRECT:
  __shared__ float tile[TILE_M][TILE_N + 1];  // +1 padding eliminates conflict
  // Each row is 33 floats → bank(col) = (row*33 + col) % 32 = different bank per column
  ```
- **Evidence**: `SQ_LDS_BANK_CONFLICT` → 0; LDS access latency dropped; timing ~1.25×.
- **Applicability**: any LDS array where column-major access pattern hits same banks. Note: HCU has **32 banks** not 16 — use padding = 1 (for 4-byte elements) not 2.
- **Methods**: `memory.lds_bank_conflict`

---

## [HIP-007] __restrict__ Pointer Annotation

- **Source case**: General multi-pointer kernels
- **Problem**: compiler assumes any two pointer parameters may alias, limiting instruction scheduling and load-store reordering.
- **Solution**:
  ```cpp
  // BEFORE:
  __global__ void kernel(float* A, float* B, float* C, int N) { ... }

  // AFTER:
  __global__ void kernel(float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C, int N) { ... }
  ```
- **Evidence**: compiler-generated schedule improvement; no performance counter needed; observable in instruction order.
- **Applicability**: any kernel where pointers are known not to alias. Do NOT use when aliasing is intentional (e.g., in-place operations where input == output).
- **Methods**: `memory.restrict_and_const`

---

## [HIP-008] Backward Scatter-to-Gather Restructure

- **Source case**: Deformable Aggregation backward kernel for weights/value gradients
- **Problem**: backward kernel used output-pixel-driven scatter: for each output position, atomically scatter gradient contributions to multiple input positions. Massive atomicAdd contention.
- **Solution**: reverse to input-pixel-driven gather: each thread owns one input position; computes which output pixels reference it; accumulates in register; single direct store (zero atomicAdd).
  ```cpp
  // BEFORE (scatter): thread per output, atomicAdd to input
  // int out_pos = blockIdx.x * blockDim.x + threadIdx.x;
  // for each input that out_pos references:
  //     atomicAdd(&grad_input[in_pos], grad_out[out_pos] * weight);

  // AFTER (gather): thread per input, accumulate in register
  int in_pos = blockIdx.x * blockDim.x + threadIdx.x;
  float grad_acc = 0.0f;
  // compute all output positions that reference this input:
  for (int k = 0; k < num_refs; k++) {
      int out_pos = inverse_mapping(in_pos, k);
      grad_acc += grad_out[out_pos] * weight[in_pos][k];
  }
  grad_input[in_pos] = grad_acc;  // direct store, no atomicAdd
  ```
- **Evidence**: all atomicAdd eliminated; output is deterministic; timing ~1.35× improvement.
- **Applicability**: backward kernel with scatter+atomicAdd where inverse mapping is analytically computable AND each input is referenced by a bounded small number of outputs (guideline: ≤ 16). Do NOT use when inverse mapping is expensive or each input is referenced by many outputs (gather overhead exceeds savings).
- **Methods**: `compute.scatter_to_gather_refactor`

### Upsample Backward: Inverse Mapping Reference

For `upsample_bilinear2d` backward, the forward mapping is:

```
// Forward: output pixel (oh, ow) samples from input at (ih_real, iw_real)
// align_corners=false:
ih_real = (oh + 0.5) * (H_in / H_out) - 0.5
iw_real = (ow + 0.5) * (W_in / W_out) - 0.5

// align_corners=true:
ih_real = oh * (H_in - 1) / (H_out - 1)
iw_real = ow * (W_in - 1) / (W_out - 1)
```

Each output pixel touches 4 input pixels via bilinear interpolation:
`ih_low = floor(ih_real)`, `ih_high = ih_low + 1` (clamped to [0, H_in-1]), similarly for w.

**Inverse mapping** — given input pixel `(ih, iw)`, find all output pixels `(oh, ow)` whose bilinear footprint includes it:

```
// align_corners=false  (scale_h = H_out / H_in)
oh_low  = max(0,       ceil( (ih - 1 + 0.5) * scale_h - 0.5 ))
oh_high = min(H_out-1, floor( (ih     + 0.5) * scale_h - 0.5 ))
// i.e.: oh such that floor((oh+0.5)/scale_h - 0.5) == ih  OR  == ih-1
// Conservative safe range: [ceil((ih-1)*scale_h), floor((ih+1)*scale_h)]

// align_corners=true  (scale_h = (H_out-1) / (H_in-1))
oh_low  = max(0,       ceil( (ih - 1) * scale_h ))
oh_high = min(H_out-1, floor( (ih + 1) * scale_h ))
```

**Full upsample backward gather kernel skeleton**:

```cpp
__global__ void upsample_bilinear2d_backward_gather(
    float* __restrict__ grad_input,          // [N, C, H_in, W_in]
    const float* __restrict__ grad_output,   // [N, C, H_out, W_out]
    int N, int C, int H_in, int W_in, int H_out, int W_out,
    bool align_corners)
{
    // thread = one input pixel
    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y;
    int c  = blockIdx.z % C;
    int n  = blockIdx.z / C;
    if (iw >= W_in || ih >= H_in) return;

    float scale_h = align_corners
        ? (float)(H_out - 1) / (H_in - 1)
        : (float)H_out / H_in;
    float scale_w = align_corners
        ? (float)(W_out - 1) / (W_in - 1)
        : (float)W_out / W_in;

    // Inverse mapping: which output rows/cols touch this input pixel?
    int oh_low, oh_high, ow_low, ow_high;
    if (align_corners) {
        oh_low  = max(0,        (int)ceilf((ih - 1) * scale_h));
        oh_high = min(H_out-1,  (int)floorf((ih + 1) * scale_h));
        ow_low  = max(0,        (int)ceilf((iw - 1) * scale_w));
        ow_high = min(W_out-1,  (int)floorf((iw + 1) * scale_w));
    } else {
        oh_low  = max(0,        (int)ceilf( (ih + 0.5f) / scale_h - 1.0f));
        oh_high = min(H_out-1,  (int)floorf((ih + 1.5f) / scale_h - 0.5f));
        ow_low  = max(0,        (int)ceilf( (iw + 0.5f) / scale_w - 1.0f));
        ow_high = min(W_out-1,  (int)floorf((iw + 1.5f) / scale_w - 0.5f));
    }

    float grad_acc = 0.0f;
    for (int oh = oh_low; oh <= oh_high; oh++) {
        // Recompute forward mapping for this output row
        float ih_real = align_corners
            ? oh * (float)(H_in - 1) / (H_out - 1)
            : (oh + 0.5f) * (float)H_in / H_out - 0.5f;
        int ih_low_f  = max(0,      (int)floorf(ih_real));
        int ih_high_f = min(H_in-1, ih_low_f + 1);
        float h_lambda = ih_real - ih_low_f;  // weight for ih_high_f
        // Does this output row touch our input row ih?
        float h_w = (ih == ih_high_f) ? h_lambda
                  : (ih == ih_low_f)  ? (1.0f - h_lambda)
                  : 0.0f;
        if (h_w == 0.0f) continue;

        for (int ow = ow_low; ow <= ow_high; ow++) {
            float iw_real = align_corners
                ? ow * (float)(W_in - 1) / (W_out - 1)
                : (ow + 0.5f) * (float)W_in / W_out - 0.5f;
            int iw_low_f  = max(0,      (int)floorf(iw_real));
            int iw_high_f = min(W_in-1, iw_low_f + 1);
            float w_lambda = iw_real - iw_low_f;
            float w_w = (iw == iw_high_f) ? w_lambda
                      : (iw == iw_low_f)  ? (1.0f - w_lambda)
                      : 0.0f;
            if (w_w == 0.0f) continue;

            int out_idx = ((n * C + c) * H_out + oh) * W_out + ow;
            grad_acc += grad_output[out_idx] * h_w * w_w;
        }
    }

    int in_idx = ((n * C + c) * H_in + ih) * W_in + iw;
    grad_input[in_idx] = grad_acc;  // direct store, zero atomicAdd
}
```

**Key correctness rules**:
1. The conservative range `[oh_low, oh_high]` may include output pixels that don't actually touch `ih` — the `h_w == 0.0f` guard filters them without correctness risk.
2. Use `ceilf`/`floorf` carefully: off-by-one at boundaries is the most common bug. Test with `H_in=2, H_out=3` (align_corners=true) and `H_in=2, H_out=4` (align_corners=false) as edge cases.
3. For integer scale factors (H_out = k × H_in, align_corners=false), each input pixel is referenced by exactly k² output pixels — the gather loop runs exactly k² times, zero wasted iterations.

---

## [HIP-009] Over-Provisioned Block Size for Memory-Bound Kernels

- **Source case**: Deformable Aggregation forward kernel with irregular bilinear sampling
- **Problem**: block size = num_embeds underutilizes wavefronts because irregular memory access latency leaves many threads idle.
- **Solution**: double the block size; extra threads early-exit; more wavefronts hide HBM latency.
  ```cpp
  // BEFORE: threads = num_embeds (exact fit)
  dim3 block(num_embeds);

  // AFTER: threads = next_power_of_2(num_embeds) * 2
  int block_size = next_power_of_2(num_embeds) * 2;
  dim3 block(block_size);

  // In kernel: early exit for extra threads
  int channel = threadIdx.x;
  if (channel >= num_embeds) return;
  ```
- **Evidence**: occupancy improved; CU activity increased; timing ~1.15× improvement for irregular access kernels.
- **Applicability**: memory-bound kernels with irregular access patterns (bilinear sampling, hash lookups). Do NOT use for compute-bound kernels (wastes compute resources) or when extra threads would cause VGPR spill.
- **Methods**: `compute.launch_config_wave64`

---

## [HIP-010] Backward Block-per-(batch,anchor) Serial Traversal

- **Source case**: Deformable Aggregation backward kernel (bw1000-hygon-optimizer)
- **Problem**: block-per-sample-point mapping produced ~345K blocks all writing to the same (batch, anchor, channel) output addresses, causing massive atomicAdd contention.
- **Solution**: reassign block = (batch, anchor), thread = channel; each thread serially traverses pts×cams×scale loops with a register accumulator; single `atomicAdd` per channel at the end.
  ```cpp
  // block = (batch_idx, anchor_idx), thread = channel_idx
  int batch = blockIdx.y, anchor = blockIdx.x;
  int ch = threadIdx.x;
  float acc = 0.0f;
  for (int p = 0; p < num_pts; p++) {
    for (int c = 0; c < num_cams; c++) {
      for (int s = 0; s < num_scales; s++) {
          acc += grad_out[batch][anchor][p][c][s][ch] * attn_weight[...];
      }
    }
  }
  atomicAdd(&grad_value[batch][anchor][ch], acc);
  // Block count: batch*anchors (~1.8K) vs batch*anchors*pts*cams*scales (~345K)
  ```
- **Evidence**: block count 345K → 1.8K; atomic contention eliminated for inner loops; timing 2–5× improvement.
- **Applicability**: backward kernels where block_count ≫ output_count and inner loops are bounded (guideline: pts×cams×scales < 200 to avoid VGPR pressure). Do NOT use when channel count exceeds blockDim.x limit (1024).
- **Methods**: `compute.backward_coarse_parallel`

---

## [HIP-011] Double Accumulation (FP64 Register for Long Reduction Chains)

- **Source case**: Deformable Aggregation forward kernel summing pts×cams×scales contributions per channel
- **Problem**: accumulating >50 FP32 values in a register accumulator produced visible correctness errors due to round-off. Failed `atol=1e-4` validation against reference.
- **Solution**: use a `double` register accumulator for the inner sum; cast back to `float` only at the final write.
  ```cpp
  double acc = 0.0;
  for (int p = 0; p < num_pts; p++)
    for (int c = 0; c < num_cams; c++)
      for (int s = 0; s < num_scales; s++)
          acc += (double)(weight[p][c][s] * input[p][c][s][ch]);
  output[batch][anchor][ch] = (float)acc;
  ```
- **Evidence**: correctness restored (atol check passed); FP64 register adds ≤2 extra VGPRs on gfx936; timing delta < 2%.
- **Applicability**: when loop count > 50 AND correctness fails at atol ≤ 1e-4 with pure FP32. Do NOT use when VGPR budget is already near spill threshold (`hipcc --resource-usage`).
- **Methods**: `compute.double_accumulation`

---

## [HIP-012] Hardware-Native Atomic Float Add on gfx936+

- **Source case**: Deformable Aggregation backward kernel, atomicAdd to grad_value global array
- **Problem**: `atomicAdd(&ptr[i], val)` on gfx936 compiles to a CAS loop: `global_load_dword` + compare + `global_atomic_cmpswap`. Throughput throttled by CAS retry contention.
- **Solution**: use the hardware-native `global_atomic_add_f32` via HIP builtin, gated by architecture macro.
  ```cpp
  #if defined(__gfx936__) || defined(__gfx938__)
      __builtin_amdgcn_global_atomic_fadd_f32(ptr + idx, val);
  #else
      atomicAdd(ptr + idx, val);
  #endif
  ```
- **Evidence**: `dccobjdump` shows `global_atomic_add_f32` replacing CAS loop; observed 1.1–1.2× speedup on atomicAdd-dominated kernels.
- **Applicability**: gfx936/gfx938 only; global float arrays only (LDS atomics use a different path). Do NOT use when deterministic accumulation is required (hardware atomic order remains non-deterministic).
- **Methods**: `compute.hardware_atomic_fadd`

---

## [HIP-013] VALU:VMEM Ratio Diagnosis (Compute vs Memory Misclassification)

- **Source case**: Dropout FWD kernel — classified as memory-bound by roofline but memory-axis methods all failed
- **Problem**: roofline placed kernel below the memory-bandwidth line, implying memory-bound. Multiple memory-axis iterations produced no improvement. Actual bottleneck was VALU (RNG mask generation is compute-heavy despite low arithmetic intensity).
- **Solution**: inspect VALU:VMEM instruction ratio from `hcu_top.json` before committing to an axis. Ratio > 30:1 reliably indicates compute-bound regardless of roofline position.
  ```
  # Diagnostic rule (from hcu_top.json metrics):
  # VALU_insts / VMEM_insts > 30 → compute-bound (switch to compute axis)
  # VALU_insts / VMEM_insts < 5  → memory-bound (stay on memory axis)
  # 5 – 30                       → latency-bound or mixed (use SQTT stall triage)
  ```
- **Evidence**: Dropout FWD VALU:VMEM ratio was ~40:1 despite roofline memory-bound classification. After switching to compute axis (fast-math RNG path), timing improved 1.3×.
- **Applicability**: use as a diagnostic gate before spending iterations on memory-axis methods for kernels with unusual compute patterns (RNG, transcendental, hash). This is a classifier, not an optimization — follow it with the correct axis method.
- **Methods**: `latency.sqtt_stall_triage` (as diagnostic); next method from compute axis

---

## [HIP-014] Half-Wavefront Bug: threads=32 on Hygon HCU (wavefront=64)

- **Source case**: TransformerEngine `moe_unpermute_bwd` / `permute_bwd_with_probs` kernel (`permutation.cu`)
- **Problem**: Launch with `int threads = 32` on Hygon HCU where wavefront size = 64. Each dispatched wavefront has 32 active lanes and 32 idle lanes (50% SIMD utilization). Effects:
  1. HBM ILP is halved — only 32 float4 loads in flight per wavefront per cycle instead of 64.
  2. Warp reduction written as `for (int mask = 16; mask > 0; mask /= 2) __shfl_xor(val, mask, 32)` only reduces lanes 0-31; lanes 32-63 are never accumulated, producing **wrong numerical results** that are not caught by all-ones or all-zeros test inputs.
- **Solution**:
  ```cpp
  // AMD path: one full wavefront minimum, scale with num_cols
  #ifdef __HIP_PLATFORM_AMD__
  int threads = std::max(64, std::min(num_cols / kElementsPerAccess, 1024));
  #else
  int threads = std::min(num_cols / kElementsPerAccess, 1024);
  #endif

  // Reduction: start mask=32, width=64 to cover all 64 lanes
  for (int mask = 32; mask > 0; mask /= 2)
  #ifdef __HIP_PLATFORM_AMD__
      accum += __shfl_xor(accum, mask, 64);
  #else
      accum += __shfl_xor_sync(0xffffffff, accum, mask, 32);
  #endif
  ```
  **CAUTION**: if `threads > 64` (multiple wavefronts per block) and the kernel only has intra-wavefront reduction, lanes from wavefront 1+ are not accumulated into wavefront 0. Either cap threads at 64, or add a cross-wavefront smem reduction stage. For kernels with per-k accumulators (like `accum[topKTile]`), the safest correct fix is `threads = 64`.
- **Evidence**: XCU `TD_TC-Stall=98.96%`, `VALU Util=46.3%` after fix vs near-zero before. HBM 622→1615 GB/s (+2.6×). Correctness verified via TE UT (177 passed). Speedup 2.46× on shape (4096 rows, topK=6, num_cols=7168).
- **Applicability**: any CUDA kernel ported to HIP that hard-codes `threads = 32` or uses warpSize=32 assumptions. Also check any `__shfl_xor_sync(..., mask, 32)` calls — the width=32 argument is NVIDIA-specific; AMD requires width=64 for full wavefront coverage.
- **Methods**: `latency.wavefront_shuffle_reduction`, `compute.launch_config_wave64`

---

## [HIP-015] TD_TC-Stall Always High on HBM-Saturated Kernels (Not a Bug)

- **Source case**: TransformerEngine permutation kernel optimization (3 iterations, gfx938)
- **Problem**: XCU profiler reported `TD_TC-Stall` = 98.96% (iter1), 86.01% (iter2), 91.19% (iter3) across all iterations, including the best champion. A previous incorrect retrospective noted "TD_TC-Stall dropped from 93%→53%" — this was a misreading of `derived_metrics.vl1_stalled_l2_data_pct` (a different field with different meaning).
- **Correct interpretation**:
  - `TD_TC-Stall` near 100% on an HBM-bound kernel is **expected and normal**. It means the texture-data unit is spending nearly every cycle waiting for data from L2/HBM — which is exactly what happens when the kernel saturates HBM bandwidth.
  - The actionable metrics are `memory_util_pct` (how close to HBM peak) and `TA_TC-Data Stall` (L2 prefetch effectiveness).
  - `TCA-latency` (35-37 cycles across all iters) is the hardware L2→HBM round-trip constant — it does not change with software optimizations and should not be used as an optimization target.
- **Distinguishing cases**:
  | TD_TC-Stall | memory_util_pct | Meaning | Action |
  |-------------|----------------|---------|--------|
  | High (>80%) | High (>70%) | HBM-saturated, near ceiling | Reduce bytes accessed or increase stream concurrency |
  | High (>80%) | Low (<50%) | Prefetch starved / too few wavefronts | Increase occupancy, fix access pattern |
  | Low (<30%) | Low (<50%) | Compute-bound or latency-bound | Check VALU util, TCA-latency, IPC |
- **`vl1_stalled_l2_data_pct`** (`derived_metrics` field): fraction of cycles the vL1 buffer stalled waiting for L2 data. Different from TD_TC-Stall. Can be non-zero even when TD_TC-Stall is high; reflects vL1→L2 pipeline pressure rather than TD unit occupation.
- **Methods**: diagnostic knowledge only — not tied to a specific optimization method. Prevents misattribution of TD_TC-Stall as a problem to solve.
