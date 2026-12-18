# Ref-to-HIP Baseline Patterns

Practical conversion and debugging guidance for Torch, Triton, TileLang, and CUDA references when generating a conservative Hygon HCU HIP baseline.

---

## Contract Target

The downstream optimizer expects:

```cpp
// kernel.hip
extern "C" void solve(const float* x, float* out, int N);
```

Rules:
- `const float*` parameters → read-only inputs.
- `float*` parameters → writeable outputs (zeroed by benchmark before launch).
- Scalar dim parameters must match `--dims` JSON keys.

The benchmark-compatible `ref.py` must expose:

```python
def reference(x, out, N):
    ...  # writes output in-place, does NOT return a tensor
```

---

## Torch References

Prefer a function named `reference`, `torch_ref`, `ref`, `golden`, `forward`, or `model_forward`.

**Return-style Torch ref:**
```python
def reference(x, z, N):
    return x + 2.0 * z
```

Adapter:
```python
def reference(x, z, out, N):
    out.copy_(_orig.reference(x, z, N))
```

**In-place Torch ref:**
```python
def reference(x, z, out, N):
    out.copy_(x + 2.0 * z)
```

**Matmul return-style:**
```python
def reference(a, b, M, N, K):
    return torch.matmul(a.view(M, K), b.view(K, N))
```

Adapter:
```python
def reference(a, b, out, M, N, K):
    out[:M * N].view(M, N).copy_(_orig.reference(a, b, M, N, K).view(M, N))
```

---

## Triton References

Treat `@triton.jit` functions as implementation clues. They cannot be used directly by the benchmark.

Search the same file for:
- A Torch oracle (`reference`, `torch_ref`, `forward`, etc.);
- A wrapper that launches Triton and returns a result;
- Block sizes and masks that reveal layout and boundary behavior.

If only a Triton kernel exists, write a Torch oracle from the Triton math first, then generate the HIP baseline against that oracle.

| Triton idiom | Meaning for HIP baseline |
|---|---|
| `tl.arange(0, BLOCK)` | 1D flat tile |
| `tl.load(ptr + offsets, mask=...)` | guarded global load |
| `tl.store(out + offsets, value, mask=...)` | guarded output write |
| `tl.dot(a, b)` | matmul-like contraction |
| `tl.sum`, `tl.max` | reduction axis |
| `tl.constexpr` | compile-time constant → HIP template param |

---

## TileLang References

Extract from TileLang kernels:
- Tensor shapes from `T.Buffer` annotations or launch parameters;
- Loop nests and accumulation axes;
- Block/thread binding;
- Output write indices.

For GEMM-like TileLang code, generate a naive HIP matmul first:
```cpp
C[m * N + n] = sum_k A[m * K + k] * B[k * N + n];
```

---

## CUDA-to-HIP Patterns

### Headers
```cpp
// CUDA                      // HIP
#include <cuda_runtime.h>  → #include <hip/hip_runtime.h>
#include <cuda_fp16.h>     → #include <hip/hip_fp16.h>
#include <cuda_bf16.h>     → #include <hip/hip_bfloat16.h>  // verify in DTK
```

### API Renames (commonly safe)
```
cudaMalloc    → hipMalloc
cudaFree      → hipFree
cudaMemcpy    → hipMemcpy
cudaStream_t  → hipStream_t
cudaError_t   → hipError_t
cudaSuccess   → hipSuccess
```

### Library Mappings
```
cublas*    → hipblas* (preferred) or rocblas*
cusparse*  → hipsparse*
curand*    → hiprand*
cufft*     → hipfft*
cusolver*  → hipsolver*
cub::      → hipcub::
```

### Warp/Wavefront Intrinsics

**Critical**: Hygon HCU wavefront is **64 threads**, not 32.

```cpp
// CUDA (warp=32)
__shfl_down_sync(0xFFFFFFFF, val, 16);  // first reduction step

// HIP/HCU (wavefront=64)
__shfl_down(val, 32);   // first reduction step starts at offset 32
__shfl_down(val, 16);
__shfl_down(val, 8);
__shfl_down(val, 4);
__shfl_down(val, 2);
__shfl_down(val, 1);
```

Sub-wavefront group shuffle (group_size ≤ 64):
```cpp
// For groups of 32 within wave64:
__shfl_down(val, 16);  // step 1 (not 8)
__shfl_down(val, 8);   // step 2
__shfl_down(val, 4);
__shfl_down(val, 2);
__shfl_down(val, 1);
```

### LDS / Shared Memory

Hygon HCU has **32 LDS banks** (not 16 as on NVIDIA). Padding for bank-conflict avoidance:

```cpp
// NVIDIA (16 banks)
__shared__ float smem[N][16 + 1];   // 16+1 padding

// Hygon HCU (32 banks)
__shared__ float smem[N][32 + 1];   // 32+1 padding
```

### MMAC (Matrix Multiply-Accumulate)

For correctness-first baselines, use scalar multiply-accumulate only:
```cpp
acc += A[row * K + k] * B[k * N + col];  // naive, always correct
```

MMAC builtins (for optimizer skill only):
```cpp
// gfx936 (BW1000)
__builtin_amdgcn_mmac_f32_16x16x16f16(a_frag, b_frag, c_frag)

// gfx938 (BW1100)
__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(...)
__builtin_hcu_cvt_f32_fp8(...)
```

Do not put MMAC builtins in the baseline. Use them only in the optimizer skill.

### No FP4

Hygon HCU has no confirmed FP4 hardware path. Do not generate FP4 code.

---

## Baseline Templates

### Elementwise (1D)

```cpp
#include <hip/hip_runtime.h>

__global__ void baseline_kernel(const float* x, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = x[i];  // replace with actual expression
}

extern "C" void solve(const float* x, float* out, int N) {
    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);
    baseline_kernel<<<grid, block>>>(x, out, N);
}
```

### Matmul (M×K × K×N → M×N)

```cpp
#include <hip/hip_runtime.h>

__global__ void baseline_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k)
            acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    baseline_matmul<<<grid, block>>>(A, B, C, M, N, K);
}
```

Do not optimize these templates before handing off to the optimizer skill.

---

## Correctness Debug Checklist

1. Run the smallest shape that exercises all boundary conditions (e.g., N=17 to test tail).
2. Make sure every input tensor is `const` in `solve(...)`.
3. Make sure every output tensor is non-const and is zeroed by the benchmark before launch.
4. Align wrapper views with flat allocation size:
   - elementwise: tensor is flat `[N]`
   - matmul: `A` is `[M*K]`, `B` is `[K*N]`, `C` is `[M*N]`
5. For broadcasting, explicitly expand in `ref.py` and write the equivalent flat indexing in HIP.
6. Set `atol` and `rtol` in generated `ref.py` appropriate to the dtype.
7. For dtype-sensitive refs, record unsupported dtype assumptions in `baseline_manifest.json`.
8. If the generated baseline is a placeholder, say so in the manifest and final answer.
9. Check `preflight.json` — it reports signature parse errors before any compilation.
10. Check benchmark stderr for `hipcc` compile errors or HIP runtime errors.

---

## Common Failure Modes

| Symptom | Likely Cause |
|---------|-------------|
| `correctness.passed = false` with small diff | Wrong expression or missing transpose |
| `correctness.passed = false` with all-zero output | Output pointer not written; kernel did not launch |
| `hipcc: error: no such file` | `hipcc` not in PATH; check DTK install at `/opt/dtk` |
| `hipErrorNoBinaryForGpu` | `--offload-arch=gfx936` missing from hipcc flags |
| `GLIBCXX_3.4.30 not found` | Conda/venv libc++ mismatch; use system GCC |
| Correctness fails only for large N | Off-by-one in grid dim formula |
| Correctness fails on matmul | Row-major vs column-major confusion in indexing |

---

## Dim and ptr-size Mapping

| Op | `--ptr-size` hint | `--dims` keys |
|----|-------------------|---------------|
| elementwise `x[N]` | `N` | `N` |
| matmul `C[M,N] = A[M,K] × B[K,N]` | `max(M*K, K*N, M*N)` | `M, N, K` |
| batched elementwise `x[B,N]` | `B*N` | `B, N` |

Pass `--ptr-size` as the **number of elements** for the largest flat tensor, not byte size. The benchmark allocates `ptr_size` elements of the inferred dtype for each pointer argument.
