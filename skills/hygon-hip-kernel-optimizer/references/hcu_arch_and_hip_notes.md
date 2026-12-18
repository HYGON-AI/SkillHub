# HCU Architecture and HIP Programming Notes

This file is the authoritative reference for Hygon HCU architecture constraints, HIP programming rules, CK Tile path guidance, and known ISA/toolchain behavior. Read on demand when architecture-specific decisions arise.

---

## §1 Hygon HCU Architecture (BW1000 / gfx936, gfx938, gfx92a)

### §1.1 Core Topology

| Parameter | gfx936 (BW1000A/L) | gfx938 (BW1100 / HCU2) | gfx92a |
|-----------|-------------------|------------------------|--------|
| CU count (full chip) | 88 | 88 | **128** |
| Shader Engines (SE) | not specified | not specified | **8** |
| Wavefront size | **64** (not 32) | **64** | **64** |
| SIMD units per CU | 4 | 4 | 4 |
| Max waves per SIMD | 10 | 10 | 10 |
| Max waves per CU | 40 | 40 | 40 |
| VGPR budget | 192 KB per SIMD (512 × 32-bit registers × 4 threads × 64-lane) | 192 KB per SIMD | **512 KB per CU** |
| Co-issue VGPR groups | unavailable | unavailable | **available**; each wave has two VGPR groups, 256 VGPR per group |
| LDS per CU | **64 KB** | **64 KB** | **64 KB** |
| LDS banks | **32** (not 16 like CUDA) | **32** | **32** |
| L1 vector cache (TCP) per CU | ~32 KB | ~32 KB | **16 KB** |
| L2 cache | ~8 MB | ~8 MB | **8 MB** |
| Device memory / bandwidth reference | HBM2e, ~1.6 TB/s (gfx936) | HBM2e, ~2.0 TB/s (gfx938) | **GDDR6**; use measured/env bandwidth when available, otherwise inherit gfx938 fallback for roofline only |

### §1.2 Critical Differences from CUDA and Across HCU Targets

- **Wavefront = 64**: every CUDA warp-32 heuristic must be rechecked.
  - `__shfl` works on 64 lanes (full wavefront).
  - Reduction starting offset is 32 (not 16 as in CUDA warp).
  - One wavefront = 64 threads; `blockDim.x` should be a multiple of 64.
- **LDS banks = 32**: conflict padding is `tile[N][32+1]` not `tile[N][16+1]`.
- **MMAC tile = 16×16**: all MFMA/MMAC operations work on 16×16 input tiles.
- **Coherency**: HIP memory model requires explicit `__syncthreads()` / `s_barrier` for cross-wave LDS visibility.
- **gfx92a co-issue**: unlike gfx936/gfx938, gfx92a can co-issue MMAC and VALU work from different waves on the same SIMD when their data is placed in different VGPR groups. See §4.7 before selecting co-issue methods.

### §1.3 Peak Performance Reference

| Metric | gfx936 | gfx938 | gfx92a |
|--------|--------|--------|--------|
| FP32 peak | ~180 TFLOPS | ~240 TFLOPS | **20 TFLOPS** |
| FP16 peak | ~360 TFLOPS | ~480 TFLOPS | **160 TFLOPS** |
| BF16 peak | ~360 TFLOPS | ~480 TFLOPS | **160 TFLOPS** |
| FP8 peak (gfx938+) | — | ~960 TFLOPS | **320 TFLOPS** |
| Device memory | HBM2e | HBM2e | GDDR6 |
| Memory bandwidth reference | ~1.6 TB/s | ~2.0 TB/s | use measured/env bandwidth when available; fallback uses gfx938-like 2.0 TB/s only as a roofline heuristic |
| Roofline ridge (FP32) | ~112 FLOP/Byte | ~120 FLOP/Byte | gfx938-like fallback unless env/profile overrides |

---

## §2 Wavefront Programming Rules

### §2.1 Correct Wave64 Patterns

```cpp
// CORRECT wave64 shuffle reduction — start offset 32, not 16
float sum = val;
sum += __shfl_down(sum, 32);
sum += __shfl_down(sum, 16);
sum += __shfl_down(sum, 8);
sum += __shfl_down(sum, 4);
sum += __shfl_down(sum, 2);
sum += __shfl_down(sum, 1);
// lane 0 has the final result

// WRONG — CUDA warp32 pattern
// sum += __shfl_down(sum, 16);  // starts at 16, wrong for wave64
```

### §2.2 Block-Level Reduction (blockDim > 64)

```cpp
// Stage 1: wavefront shuffle within each wave
float wave_sum = warp_reduce_wave64(val);  // as above

// Stage 2: wave leaders write to LDS
__shared__ float shared[MAX_WAVES];  // MAX_WAVES = blockDim / 64
if (threadIdx.x % 64 == 0)
    shared[threadIdx.x / 64] = wave_sum;
__syncthreads();

// Stage 3: first wave reduces from LDS
if (threadIdx.x < blockDim.x / 64) {
    float x = shared[threadIdx.x];
    // reduce over remaining waves
}
```

### §2.3 Sub-Wavefront Group Shuffle (group_size ≤ 64)

```cpp
// For group_size=32 (groups of 32 lanes within a wave64)
float x = per_thread_val;
int mask = group_size - 1;
x += __shfl_down(x, 16) /* ... */;
// Only threads where (threadIdx.x % group_size == 0) hold valid result
```

---

## §3 Memory Access Rules

### §3.1 Coalescing

- 128-byte cache line for global memory.
- Adjacent lanes should access adjacent addresses: lane `n` → `base + n * sizeof(dtype)`.
- Strided access causes cache line replays. Profile with `TCC_EA_RDREQ` and `TD_COALESCABLE_WAVEFRONT`.

### §3.2 Vectorized Access

Use `float4`/`int4`/`double2` for aligned contiguous data:
```cpp
float4 *src4 = reinterpret_cast<float4*>(src);
float4 val = src4[blockIdx.x * blockDim.x + threadIdx.x];
```
Keep a scalar tail for remainders. Align pointers to 16 bytes.

`dccobjdump` should show `global_load_dwordx4` or `buffer_load_dwordx4`.

### §3.3 LDS Layout (HCU-specific)

- 32 banks, 4 bytes per bank per cycle.
- Bank index = (byte_address / 4) % 32.
- Conflict-free: all 64 lanes access different banks.
- Standard safe padding: `__shared__ float tile[N][32+1]` breaks 32-column conflict.
- Matrix column access: transpose before writing to LDS or use `ds_read_m32x16_b16` read pattern.

### §3.4 Direct Global-to-LDS (Buffer Load LDS)

Source-backed wrapper for bypassing VGPR staging:
```cpp
// From HCU KB ds_read_m32x16_b16_buffer_load_dword.cpp
__builtin_amdgcn_raw_buffer_load_lds(
    v4i32 rsrc,
    address_space(3) int* dst,  // LDS destination
    size_t size,
    uint voffset,
    uint soffset,
    uint imm,
    uint auxiliary
);
```
Compile-probe before use. Verify `buffer_load_* ... lds` in `dccobjdump`.

---

## §4 HCU / MMAC / Matrix Core

### §4.1 Hygon MMAC vs AMD MFMA

Hygon HCU uses `v_mmac_*` and `MMOP` instructions. AMD `v_mfma_*` names are **not** equivalent; do not assume source-level AMD MFMA will emit correct Hygon MMAC ISA without `dccobjdump` confirmation.

### §4.2 MMAC Tile Size

All Hygon MMAC operations use 16×16 tiles (gfx936 base config):
- `v_mmac_f32_16x16x16_f16`: C[16×16] += A[16×16] × B[16×16] (FP16 inputs, FP32 accumulators)
- `v_mmac_f32_16x16x8_f32`: TF32 path
- `v_mmac_i32_16x16x32_i8`: INT8 path

### §4.3 Source-Backed MMAC Builtins (gfx936)

From HCU KB microbenchmarks:
```cpp
// AMD-named but compile on gfx936:
__builtin_amdgcn_mmac_f32_16x16x8f32(v4f32 A, v4f32 B, v16f32 C)
__builtin_amdgcn_mmac_f32_16x16x8tf32(v4f32 A, v4f32 B, v16f32 C)
__builtin_amdgcn_mmac_f32_16x16x16f16(v4f16 A, v4f16 B, v16f32 C)
__builtin_amdgcn_mmac_i32_16x16x32i8(v4i32 A, v4i32 B, v16i32 C)
```
Compile-probe with `hipcc --offload-arch=gfx936` before using in production.

### §4.4 gfx938 HCU FP8/BF8 Builtins

From `paged_attention_938.cu`:
```cpp
// Conversion:
__builtin_hcu_cvt_f32_fp8(val, false, 0, lane)
__builtin_hcu_cvt_f32_bf8(val, false, 0, lane)
__builtin_hcu_cvt_pk_fp8_f32(v1, v2, val, high)
__builtin_hcu_cvt_pk_bf8_f32(v1, v2, val, high)

// MMAC:
__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(reg_a, reg_b, reg_c, false, false)
__builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(reg_a, reg_b, reg_c, false, false)
```

### §4.5 Matrix Load (MLS) Builtins (gfx936+)

```cpp
// Source-backed from HCU matrix_load examples:
__builtin_hcu_matrix_load_32x16_b16(
    v8i32 rscr,
    address_space(3) short* dst,  // LDS
    uint offset, uint t, uint r, uint sw, uint flags
)
__builtin_hcu_matrix_load_b8(addr, 128, 0, 1, 0, 0, 0, 0)
__builtin_hcu_ds_read_matrix_trans_format_u16(address_space(3) short* src, lds_offset, row, col, alt)
```

### §4.6 DS Matrix Read ISA

These are the verified ISA forms for loading MMAC operands from LDS:

| Instruction | Tile | Data |
|-------------|------|------|
| `ds_read_m32x16_b16` | 32×16 | 16-bit |
| `ds_read_m32x16_b16_alt` | 32×16 | 16-bit (alt layout) |
| `ds_read_m32x32_b8` | 32×32 | 8-bit |
| `ds_read_m32x64_b4` | 32×64 | 4-bit (source-probe before use) |
| `ds_read_m32x8_b32` | 32×8 | 32-bit (source-probe before use) |

### §4.7 gfx92a MMAC/VALU Co-Issue

gfx92a adds a co-issue path that is **not available on gfx936 or gfx938**: different waves resident on the same SIMD can issue MMAC and VALU operations at the same time when their working data is allocated into different VGPR groups.

- Each wave has two VGPR groups; each group contains **256 VGPR**.
- Co-issue requires at least **2 resident waves on the SIMD**. With 2, 3, or 4 waves on a SIMD, the VGPR groups can be split across waves; with only 1 wave, there is no other wave to co-issue with and no split benefit.
- The kernel's actual register usage `N` must satisfy `N < Size`, where `Size` is the selected co-issue VGPR group size.
- Compiler flag form:
  ```bash
  hipcc -mllvm -co-issue-vgpr-size=<Size> ...
  ```
- Per-kernel attribute form:
  ```cpp
  __attribute__(((hcu_co_issue_vgpr_size(Size)))))
  __global__ void kernel(...) { ... }
  ```
- Scheduling model: one MMAC instruction has about **32 cycles** latency; ordinary add/sub/mul/div VALU instructions have about **4 cycles** latency. One MMAC can therefore hide roughly **8 independent ordinary VALU operations** when there is enough independent work in other waves and the register groups are split correctly.
- Use this only when profiling/ISA shows exposed MMAC latency plus independent VALU work. Verify with timing, resource usage, and `dccobjdump`; do not use the co-issue attribute on gfx936/gfx938.

---

## §5 CK Tile Integration

### §5.1 When to Use CK Tile

Always prefer CK Tile for:
- Standard GEMM, batched GEMM, grouped GEMM
- Convolution (forward, backward data, backward filter)
- Attention / multi-head attention / paged attention
- Norm (LayerNorm, GroupNorm, RMSNorm)
- MoE (grouped GEMM, token routing)

Do not assume CUTLASS naming or layout conventions carry over to CK Tile.

### §5.2 Named Pipeline Variants

| Name | Description |
|------|-------------|
| TLS | Tile-load-store; basic global→LDS→compute pipeline |
| MLS | Matrix-load-store; uses HCU matrix load for LDS staging |
| WASP | Wave-associated software pipelining |
| cshuffle | Column-shuffle epilogue for optimal store layout |
| wavelet | Small-tile wavelet scheduling |
| persistent | Persistent kernel / work-queue scheduler |
| split-k | K-dimension parallelism with reduction |
| preshuffle | Pre-shuffle layout transform |
| dsreadm | DS matrix-read optimized path |

### §5.3 Header Discovery

```bash
# Search for CK Tile headers in common locations:
find /opt/dtk /opt/rocm /usr/local -name "ck_tile" -type d 2>/dev/null

# Or use environment variables:
# CK_TILE_PATH, CK_TILE_INCLUDE_DIR, CK_PATH, COMPOSABLE_KERNEL_PATH
```

### §5.4 Compile Flags for CK Tile

```bash
hipcc -fPIC -shared -std=c++17 -O3 \
  --offload-arch=gfx938 \
  -I /opt/dtk/include \
  -o kernel.so kernel.hip
```

---

## §6 ISA Verification Workflow

### §6.1 dccobjdump Usage

```bash
# Full ISA + resource dump:
dccobjdump \
  --inputs=<binary_or_so> \
  --show-sass \
  --show-instruction-encoding \
  --separate-functions

# Resource usage only:
dccobjdump --inputs=<binary> --show-resource-usage

# Code object analysis via hipprof:
hipprof --codeobj-analyze <elf-or-so>
```

### §6.2 Fallback When dccobjdump Fails

If `dccobjdump` produces no output or fails to find relevant symbols:
```bash
# Save temp files and read device assembly:
hipcc -save-temps=obj --offload-arch=gfx938 -O3 kernel.hip -o kernel.out
# Look for *.s files in current directory:
find . -name "*.s" | xargs grep -l "v_mmac\|ds_read_m\|buffer_load"
```

Treat device `.s` files as recovery-path ISA evidence, not as a replacement for successful `dccobjdump`.

### §6.3 SQTT Export Requirements

`hipprof --sqtt` calls `llvm-objdump` internally for instruction decoding. If SQTT JSON is missing:
1. Check `*.hipprof.log` for `llvm-objdump` errors.
2. Ensure DTK `llvm-objdump` is in the hipprof subprocess `PATH`.
3. This is not a replacement for `dccobjdump`; use `dccobjdump` for final ISA verification.

---

## §7 Waitcnt and Hazard Rules

### §7.1 s_waitcnt Placement

- `s_waitcnt vmcnt(0)`: wait for all in-flight **global** memory loads before consuming results.
- `s_waitcnt lgkmcnt(0)`: wait for all in-flight **LDS/scalar** (DS/SMEM) operations.
- `s_waitcnt expcnt(0)`: wait for export operations.

Wrong placement of `s_waitcnt` is a common source of data races and incorrect output in hand-written asm kernels.

### §7.2 Software Pipeline Waitcnt Pattern

```
// Double buffer pattern:
global_load_dwordx4  v[0:3],  addr0   // prefetch tile A
global_load_dwordx4  v[4:7],  addr1   // prefetch tile B

loop:
  s_waitcnt vmcnt(1)       // wait for tile A, not B
  process(v[0:3])          // compute on tile A
  global_load_dwordx4 v[0:3], addr_next  // reload tile A slot
  s_waitcnt vmcnt(1)       // wait for tile B
  process(v[4:7])
  global_load_dwordx4 v[4:7], addr_next2
  s_waitcnt vmcnt(0)       // flush all at loop end
```

### §7.3 LDS Consumer Waitcnt

After loading data to LDS with `buffer_load_*_lds`:
```asm
s_waitcnt vmcnt(0)     // wait for buffer_load_*_lds to complete
s_barrier              // ensure all threads see the LDS update
ds_read_b32 v0, s[lds_addr]  // now safe to read
```

---

## §8 Multi-Stream / Multi-CE Concurrency

### §8.1 Compute Engine Topology

BW1000/gfx936 has **8 Compute Engines (CE)**, supporting 4 independent ACE pipelines. A single kernel occupies one CE; multiple concurrent kernels can use separate CEs for true hardware parallelism. gfx92a has **8 Shader Engines (SE)** and **128 CUs**; use the detected CU/SE topology from `env.json` when applying stream-concurrency heuristics instead of hard-coding the gfx936/gfx938 88-CU assumption.

### §8.2 Multi-Stream Launch Pattern

```cpp
// Create independent streams — each maps to a separate CE
hipStream_t streams[4];
for (int i = 0; i < 4; i++)
    hipStreamCreate(&streams[i]);

// Dispatch independent workloads concurrently
for (int i = 0; i < 4; i++)
    kernel<<<grid, block, 0, streams[i]>>>(data[i], result[i], N);

// Synchronize all streams
for (int i = 0; i < 4; i++)
    hipStreamSynchronize(streams[i]);

for (int i = 0; i < 4; i++)
    hipStreamDestroy(streams[i]);
```

### §8.3 When to Use Multi-Stream

- **Useful**: multiple independent small kernels that individually underutilize the CU array (e.g., batch size = 1, each stream handles a different request).
- **Not useful**: a single kernel already saturates all 88 CUs — adding streams adds scheduling overhead without CU gain.
- **Diagnostic**: if `SQ_WAVES` per CE is < 40 × wavefronts_per_wave and multiple independent workloads exist, multi-stream concurrency helps.

### §8.4 Overlap Compute and Memory Copy

```cpp
// Overlap H→D copy with compute on already-transferred data
hipMemcpyAsync(d_buf[next], h_buf[next], size, hipMemcpyHostToDevice, copy_stream);
kernel<<<grid, block, 0, compute_stream>>>(d_buf[cur], result, N);
hipStreamSynchronize(copy_stream);   // wait for next buf before swapping
```

Use `hipEventRecord` / `hipStreamWaitEvent` to create fine-grained dependencies between streams without global synchronization.

---

## §10 Common Pitfalls

1. **CUDA warp32 shuffle start offset**: use 32 as first offset, not 16.
2. **LDS bank conflict**: padding `[32+1]`, not `[16+1]`.
3. **`__has_builtin` inconclusive**: does not reliably reflect HCU builtin presence; compile the exact call shape instead.
4. **AMD MFMA names as ISA proof**: `dccobjdump` must show `v_mmac_*` or `MMOP`; AMD mnemonic names are not sufficient.
5. **Concurrent PMC collection**: disable concurrent kernels during hipprof collection or counters will be unreliable.
6. **SQTT path trailing slash**: use `-d <dir>/` (with trailing slash) for SQTT output directory; missing trailing slash observed to cause file naming issues in DTK 25.04.4.
7. **No FP4**: Hygon HCU has no confirmed FP4 hardware path in the current target environment; do not add FP4 strategies.
8. **blockDim must be multiple of 64**: incorrect block sizes cause partial wavefronts and tail work waste.
9. **gfx92a co-issue is not portable to gfx936/gfx938**: only use `-mllvm -co-issue-vgpr-size=<Size>` or `hcu_co_issue_vgpr_size(Size)` on gfx92a, and only when at least 2 waves/SIMD can be resident with `VGPR_used < Size`.
