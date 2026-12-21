# Packed VALU and target instruction discovery

When an epilogue, scaling loop or elementwise calculation processes independent register pairs, packed VALU can improve issue throughput. Inspect the generated HIP and ISA first. The HCU frontend exposes `T.add2`, `T.sub2`, `T.mul2`, `T.fma2` and vectorized expressions in supported revisions. They can lower through helpers in `src/tl_templates/hcu/common.h`. Some helpers implement pair operations as scalar C++ expressions, so check the actual instruction sequence. A vectorized load/store also does not guarantee a packed arithmetic instruction.

## Confirmed compile/disassembly examples

The following probes were compiled and disassembled with HIP 6.3 / HCU clang 22 (build `3b284e8c`). Use a fresh probe for the active compiler and options. These results establish device code generation, while runtime correctness and performance require tests of the real kernel.

| HIP C builtin | Expected ISA | gfx936 | gfx938 |
| --- | --- | --- | --- |
| `__builtin_hcu_pk_add_f32(a, b)` | `v_pk_add_f32` | emitted | emitted |
| `__builtin_hcu_pk_mul_f32(a, b)` | `v_pk_mul_f32` | emitted | emitted |
| `__builtin_hcu_pk_fma_f32(a, b, c)` | `v_pk_fma_f32` | emitted | emitted |
| `__builtin_hcu_cvt_pk_bf16_f32(x, y, false)` | `v_cvt_pk_bf16_f32` | compiler rejected target feature | emitted |

The F32 arithmetic takes `float __attribute__((ext_vector_type(2)))` operands. The optional selectors described in the compiler intrinsic definitions control which low/high halves participate. For independent pairs, the default selectors use corresponding halves. Probe explicit selectors if attempting scalar broadcast or mixed-pair arithmetic.

The packed FP32→BF16 conversion returns a packed pair of 16-bit values. Use the correct storage representation and confirm rounding and low/high ordering. On gfx936, even if a frontend revision generates a packed BF16 conversion call, inspect target compiler acceptance and retain a compatible conversion path.

Other packed variants (FP16 arithmetic, conversions, min/max, integer pairs and instruction modifiers) require target-specific discovery and probes. The FP32 results do not establish native packed BF16 arithmetic support.

## Discover an instruction in the runtime toolchain

1. Locate the compiler used by the measured TileLang kernel (e.g. `hipcc`, active clang path, include roots, target, compiler version, flags). Inspect the installed headers and target feature predicates. If source is available, examine the matching compiler repository.
2. Look up exact C builtin signatures and intrinsic definitions, including argument types, constant modifiers, return type, and target feature flags. Typical DTK paths contain `clang/Basic/BuiltinsHCU.def`, `clang/Basic/BuiltinsAMDGPU.def` and `llvm/IR/IntrinsicsHCU.td`. The target instruction descriptions and lowering patterns in the compiler source can clarify how the builtin maps to ISA.

```bash
DTK_ROOT="${ROCM_PATH:-/opt/rocm}"
rg -n 'pk_(add|mul|fma)_f32|cvt_pk_bf16_f32' \
  "$DTK_ROOT/llvm/include/clang/Basic/BuiltinsHCU.def" \
  "$DTK_ROOT/llvm/include/clang/Basic/BuiltinsAMDGPU.def" \
  "$DTK_ROOT/llvm/include/llvm/IR/IntrinsicsHCU.td"
```

3. Compile the exact call in a minimal device kernel with runtime inputs and observable output. Use the actual target and optimization flags. For a bare builtin probe, use `__attribute__((global))`, `__builtin_amdgcn_workitem_id_x()` and `-nogpuinc` to avoid an unrelated runtime-header mismatch. For a real HIP helper, include the necessary headers and use the real runtime/toolchain flags.
4. Inspect both generated assembly and disassembly of the actual target ELF. `hipcc --genco` may emit an offload bundle. Identify its target with `clang-offload-bundler --list --type=o --input=...` and unbundle the matching device object before using the DTK `llvm-objdump -d --mcpu=<arch>` or `dccobjdump`. An accepted builtin name or `__has_builtin` alone is insufficient.
5. Keep the compile command, compiler version, diagnostics, assembly, device object and ISA output. A compiler setup error leaves the support question unresolved. A target-feature diagnostic is evidence for the exact rejected call on that toolchain. If the C builtin is unavailable but the ISA and operands are documented, a second probe can test the explicit inline-asm form.

## Bundled probe tool

`scripts/probe_instruction.py` accepts a small HIP source and a list of expected mnemonics, compiles for one requested arch, extracts the device ELF if necessary, and checks the mnemonic in its disassembly. It stores the command logs and structured result. It performs compile/disassembly only.

```bash
python <skill>/scripts/probe_instruction.py --arch gfx936 \
  --source <skill>/scripts/probes/pk_f32.hip --bare \
  --expect v_pk_add_f32 --expect v_pk_mul_f32 --expect v_pk_fma_f32 \
  --out-dir run/probe/gfx936-pk-f32

python <skill>/scripts/probe_instruction.py --arch gfx938 \
  --source <skill>/scripts/probes/cvt_bf16.hip --bare \
  --expect v_cvt_pk_bf16_f32 --out-dir run/probe/gfx938-cvt-bf16
```

Use `--compiler`, `--bundler`, `--objdump` and repeated `--flag=...` to select the installed toolchain and additional compiler flags. Run probes separately for gfx936 and gfx938. Author a new minimal source for a newly discovered builtin. Retain the scalar or other validated fallback when an expected native instruction is unavailable.

## Inline HIP C when TileLang lowering misses the instruction

Keep the computation and data mapping in TileLang and import a focused device helper that calls the verified builtin. For example, use a two-element per-thread local buffer for independent F32 values:

```python
PK_MUL_HIP = r"""
__device__ __forceinline__ void pk_mul_pair(
    float* out, const float* lhs, const float* rhs) {
    using pair_t = float __attribute__((ext_vector_type(2)));
    pair_t a = {lhs[0], lhs[1]};
    pair_t b = {rhs[0], rhs[1]};
    pair_t c = __builtin_hcu_pk_mul_f32(a, b);
    out[0] = c[0];
    out[1] = c[1];
}
"""
# Inside the intended thread scope of a T.Kernel:
T.import_source(PK_MUL_HIP)
# a_local / b_local / c_local are T.alloc_local((2,), "float32") buffers.
T.call_extern("handle", "pk_mul_pair",
              T.access_ptr(c_local, "w"),
              T.access_ptr(a_local, "r"),
              T.access_ptr(b_local, "r"))
```

This local pair example avoids assuming arbitrary fragment-layout adjacency. For the real tile, first verify that values map to the same lane, that both vector elements are valid and that the helper inlines without register spills. Handle an odd/tail element separately. Avoid introducing extra LDS or global staging simply to create pairs.

Validate with distinct low/high operands and edge cases (negative values, zeros, NaN/Inf if relevant, masks and tails). FMA changes rounding relative to separate multiply and add, so preserve the operator's precision contract. After integration, inspect the same hot kernel's final code object for packed versus scalar VALU counts, extra moves, scratch, and VGPR allocation. Benchmark the native lowering and builtin-helper variant with the same shape/config. A compile probe confirms that the instruction can be emitted. Runtime tests establish equivalence and determine whether the helper improves latency.
