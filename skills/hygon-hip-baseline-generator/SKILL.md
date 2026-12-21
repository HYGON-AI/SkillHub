---
name: hygon-hip-baseline-generator
description: Generate a Hygon HCU HIP/C++ baseline kernel and correctness harness from a Torch, Triton, TileLang, Python, or CUDA/C++ reference plus shape JSON. Handles CUDA-to-HIP/HCU conversion with evidence-backed porting. Use when no benchmark-compatible HIP kernel exists yet — hand the validated baseline to hygon-hip-kernel-optimizer.
---

# Hygon HIP Baseline Generator

## Purpose

Create the missing baseline stage before `hygon-hip-kernel-optimizer` runs. Turn a reference implementation plus shape into a case directory containing:

- `kernel.hip` — conservative HIP/C++ baseline exposing `extern "C" void solve(...)`;
- `ref.py` — benchmark-compatible reference wrapper exposing `reference(...)`;
- `baseline_manifest.json` — detected operation, signature, assumptions, and next commands;
- optional debug logs from compile/correctness repair.

Also handles CUDA-to-HIP/HCU conversion when the user provides CUDA `.cu`, `.cuh`, or C++ extension code. Output is still a correctness-first HIP baseline plus benchmark-compatible reference; conversion must be evidence-backed, not a blind rename pass.

Only start the iterative performance optimizer after this baseline passes correctness against the reference.

## Path Resolution

- `<baseline-skill>`: directory containing this `SKILL.md`.
- `<optimizer-skill>`: sibling `<baseline-skill>/../hygon-hip-kernel-optimizer`.
- Before running any commands, verify these files exist:
  - `<baseline-skill>/scripts/inspect_ref.py`
  - `<baseline-skill>/scripts/generate_baseline.py`
  - `<baseline-skill>/scripts/validate_case.py`
  - `<optimizer-skill>/scripts/preflight.py`
  - `<optimizer-skill>/scripts/benchmark.py`
  - `<optimizer-skill>/scripts/orchestrate.py`

## Outputs

```text
kernel.hip               # conservative HIP/C++ baseline
ref.py                   # benchmark-compatible reference wrapper
ref_original.py          # copy of user-provided reference (preserved)
ref_analysis.json        # inspect_ref.py output
baseline_manifest.json   # operation kind, signature, commands, assumptions
baseline_bench.json      # after validate_case.py passes
```

`kernel.hip` exposes `extern "C" void solve(...)` with:
- `const float*` for each read-only input tensor;
- `float*` for each output tensor;
- `int` for each shape dimension.

`ref.py` exposes `def reference(...)` writing results in-place into output tensors.

## The Loop at a Glance

```
0. inspect_ref.py     → ref_analysis.json
   (op_kind, signature_hint, unsupported_assumptions)
1. [CUDA-to-HIP conversion if source is CUDA/C++]
2. generate_baseline.py → kernel.hip, ref.py, baseline_manifest.json
   if op_kind ∉ {matmul, elementwise} → stop; hand-author kernel.hip, then validate
3. validate_case.py   → preflight + benchmark → baseline_bench.json
4. hand off to hygon-hip-kernel-optimizer orchestrate.py setup
```

Steps **0, 2, 3** are deterministic scripts. Step **1** (CUDA conversion) requires agent judgment. Step **2** may require **agent-authored** `kernel.hip` when `unsupported_assumptions` is non-empty or `op_kind` is `reduction`/`unknown`.

Auto-generated families today:
- **matmul / GEMM** — naive one-thread-per-output baseline
- **elementwise** — one-thread-per-output with expression translation

All other operators (attention, MoE, sparse, custom reductions, etc.) are **handoff families**: generate the manifest/reference wrapper, then hand-author `kernel.hip` from the analysis. Do not pretend these are safe auto-generated baselines.

## Workflow

### Step 1: Inspect the Reference

```bash
python <baseline-skill>/scripts/inspect_ref.py \
  --ref <ref-file> \
  --dims '{"N":1048576}' \
  --out <case-dir>/ref_analysis.json
```

Read `ref_analysis.json` before writing any kernel code. Check:
- `classification.op_kind` — `matmul`, `elementwise`, `reduction`, or `unknown`
- `signature_hint` — tensor arg names, output args, return style
- `unsupported_assumptions` — issues requiring manual repair

For CUDA/C++ inputs, `inspect_ref.py` parses `__global__` kernels. Auto-detected today:
- GEMM-shaped dims (`M,N,K`) → naive matmul baseline
- Simple 1D elementwise patterns

For other CUDA patterns, agent writes `kernel.hip` using HIPIFY + manual review.

### Step 2: Convert CUDA Inputs (when source is CUDA/C++)

When the input is CUDA source, apply this evidence order before generating:

1. Search the local KB for CUDA-to-HIP mapping tables (`comparisons/hip-cuda-programming-comparison.md`, `cuda-to-hip-porting.md`, library-specific tables for cublas, cusparse, curand, cufft, cub, etc.).
2. Use ROCm HIPIFY documentation as the upstream rule source. Prefer `hipify-clang` for production code; `hipify-perl` only for simple cases.
3. Run an automatic hipify pass when tools are available:
   ```bash
   hipify-clang <file.cu> --cuda-path=<cuda-path> --print-stats -- <includes-and-defines>
   ```
4. Review every unconverted symbol manually. HIPIFY is a starting point, not proof.

Trusted substitution table:
- `cuda*` → `hip*`, CUDA constants → HIP constants
- `cublas*` → `hipblas*` first, then `rocblas*`
- `cusparse*` → `hipsparse*`, `curand*` → `hiprand*`, `cufft*` → `hipfft*`
- `cub::` → `hipcub::`, then `rocprim::`
- `cuda_runtime.h` → `hip/hip_runtime.h`, `cuda_fp16.h` → `hip/hip_fp16.h`
- **Hygon HCU specific**: prefer `/opt/dtk` headers over `/opt/rocm`

Do not invent mappings from naming symmetry alone. A mapping is trusted only when:
- The KB or ROCm/HIPIFY table documents it;
- `hipify-clang` converts it without contradiction;
- The DTK install contains a matching declaration;
- A minimal `hipcc` compile probe succeeds on the target HCU.

Record evidence for each non-obvious mapping in `baseline_manifest.json` or a `hipify_report.md`.

Keep the original CUDA file (`kernel_original.cu`); do not overwrite user sources.

### Step 3: Scaffold the Baseline Case

```bash
python <baseline-skill>/scripts/generate_baseline.py \
  --analysis <case-dir>/ref_analysis.json \
  --out-dir <case-dir> \
  --op auto
```

Generated code is deliberately simple: correct and easy to debug, not fast.

If the script exits non-zero with "requires agent-authored kernel.hip", read `baseline_manifest.json` and `unsupported_assumptions`, write `kernel.hip` manually, then proceed to validation.

### Step 4: Validate on HCU

```bash
# Step 4a: preflight check
python <optimizer-skill>/scripts/preflight.py \
  --baseline <case-dir>/kernel.hip \
  --ref <case-dir>/ref.py \
  --dims '<shape-json>'

# Step 4b: full baseline validation
HIP_VISIBLE_DEVICES=<device> python <baseline-skill>/scripts/validate_case.py \
  --case-dir <case-dir> \
  --optimizer-skill <optimizer-skill> \
  --dims '<shape-json>'
```

Or call benchmark directly:

```bash
HIP_VISIBLE_DEVICES=<device> python <optimizer-skill>/scripts/benchmark.py \
  <case-dir>/kernel.hip \
  --ref <case-dir>/ref.py \
  --ptr-size <num-elements> \
  --warmup 2 --repeat 5 \
  --json-out <case-dir>/baseline_bench.json \
  --N=<N>
```

Do not start `orchestrate.py setup` until `baseline_bench.json` reports `correctness.passed = true`.

### Step 5: Debug Correctness Before Optimization

Repair order:
1. Inspect `preflight.json`, `baseline_bench.json`, and benchmark stderr.
2. Confirm `solve(...)` argument names match `ref.py reference(...)` parameter order.
3. Confirm output parameters are non-const pointer args; reference writes them in-place.
4. Confirm flat tensor views match shape: elementwise `N`, matmul `A[M,K]`, `B[K,N]`, `C[M,N]`.
5. Reduce to a tiny shape and add temporary debug prints.
6. Only after correctness passes, remove debug code and continue.

See `references/ref_to_hip_baseline_patterns.md` for common failure patterns and fixes.

### Step 6: Hand Off to the Optimizer

After `baseline_bench.json` reports correctness passed:

```bash
python <optimizer-skill>/scripts/orchestrate.py setup \
  --baseline <case-dir>/kernel.hip \
  --ref <case-dir>/ref.py \
  --dims '<shape-json>' \
  --ptr-size <num-elements> \
  --iterations <user-selected-iterations> \
  --branches <branches-per-iteration>
```

The iteration count is **not** chosen by this skill. Ask the user if not supplied.

## Hygon HCU Baseline Notes

- **Wave64**: 64 threads per wavefront. All HIP HCU code runs on wave64 unless explicitly annotated. This affects occupancy and reduction patterns but should not affect a correctness-first baseline.
- **LDS**: 32 banks (not 16 as in NVIDIA). `__shared__` arrays — for naive baselines, LDS layout usually does not matter.
- **No FP4**: Do not generate FP4 baseline code. Use FP16 or FP32.
- **MMAC**: Hygon MMAC is `v_mmac_*` (gfx936) or `__builtin_hcu_mmac_*` (gfx938). For a naive matmul baseline, use scalar multiply-accumulate (`acc += A[...] * B[...]`), not MMAC builtins.
- **hipcc**: Use `hipcc -std=c++17 --offload-arch=<gfx_arch>` for compilation. The `gfx_arch` is in `check_env.py` output. For non-HCU targets, omit `--offload-arch`.
- **device="cuda"**: PyTorch tensors use `device="cuda"` on the ROCm/HIP stack (same string as CUDA PyTorch).
- **CK Tile**: Do not use CK Tile in baselines. CK Tile is for the optimizer skill, not for the baseline generator.

## Rules

- Treat reference semantics as source of truth; baseline speed is secondary.
- Keep generated HIP baseline boring: one thread per output element, no tiling, no inline asm, no CK Tile.
- Preserve the original reference file; generate an adapter `ref.py` instead of rewriting the user file.
- If the original reference returns a tensor, `ref.py` must copy it into an output tensor for in-place benchmark comparison.
- For CUDA inputs, use HIPIFY/KB/DTK evidence. Keep CUDA files, record mapping evidence, compile-probe uncertain conversions.
- Record unsupported assumptions in `baseline_manifest.json`. Do not silently invent dtype, layout, or reduction semantics.
- Generated `kernel.hip` must compile with `hipcc -std=c++17`.

## Resources

- `scripts/inspect_ref.py`: AST-based reference inspection and operation classification.
- `scripts/generate_baseline.py`: Scaffold wrapper and conservative HIP baseline.
- `scripts/validate_case.py`: Preflight + benchmark gate for the generated case.
- `references/ref_to_hip_baseline_patterns.md`: Conversion patterns, debugging checklist, HCU-specific notes.
