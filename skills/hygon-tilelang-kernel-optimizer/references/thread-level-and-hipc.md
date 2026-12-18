# Thread-level TileLang and inline HIP C

Tile-level and explicit thread-level code can coexist in one `T.prim_func`. Use the latter for small reductions, specialized coalesced epilogues, per-lane register packing, layout-sensitive transfers and other paths where profiling shows that tile lowering needs finer control. Keep GEMM in the tile DSL when the existing MMAC layout is suitable.

## Explicit thread mapping

- `T.get_thread_binding()` gets the CTA thread index. For a one-dimensional wave64 CTA, `tx // 64` is the wave and `tx % 64` the lane. `T.get_warp_idx()` / `T.get_lane_idx()` also expose them.
- `T.alloc_local((size,), dtype)` is private to a thread. `T.alloc_fragment` is a logical tile distributed over the inferred active thread range. Do not conflate the two layouts when accessing data.
- `T.Serial` (or `T.serial`), `T.unroll`, `T.vectorized` express per-thread sequential work, unrolling and contiguous elements per thread. `T.Parallel` describes the logical parallel tile and delegates mapping to the compiler.
- Use wave shuffles/reductions when compatible with the active lanes. If exchanging across waves, use correctly laid-out shared memory and full-workgroup synchronization.
- Prefer separate full and boundary paths for vectorization only when the full path has a real alignment and divisibility guarantee. Bounds checks apply to every element of a vector.

### Thread scope in conditional branches

In the current TileLang HCU lowering, the branch expression determines how tile operators infer their active thread domain. For a 512-thread CTA:

| Branch condition | Runtime execution | TileLang lowering domain |
| --- | --- | --- |
| `tx = T.get_thread_binding(); if tx < 256:` | First four waves | The compiler can narrow the thread range to 256 threads, so copy, fragment and GEMM layouts are inferred for that subgroup. |
| `warp = T.get_warp_idx(); if warp < 4:` | First four waves | This builtin predicate is opaque to thread-range inference. Tile operators retain the enclosing 512-thread domain, while only the selected waves execute their assigned portion at runtime. |

Use explicit thread-binding bounds when producer and consumer groups own separate tile operations. Use builtin wave predicates when deliberately staggering complementary parts of a single full-CTA tile operation. Both runtime branches must collectively cover each logical element/accumulator exactly once and complete all required partial writes before shared consumers read them. An equivalent runtime predicate can change fragment ownership, GEMM warp partition and async-copy mapping when written in the other form. Inspect the lowered thread bounds and tile layouts before replacing either branch style. The same distinction applies to other opaque thread/wave builtins in the active frontend.

Example of explicit vectorized interior loads/stores with a guarded tail, for both architectures:

```python
import tilelang as tl
import tilelang.hcu.language as T

def make_scale(N, threads=128, vec=4):
    @T.prim_func
    def main(X: T.Tensor((N,), "float32"),
             Y: T.Tensor((N,), "float32")):
        with T.Kernel(T.ceildiv(N, threads * vec), threads=threads) as bx:
            tx = T.get_thread_binding()
            base = (bx * threads + tx) * vec
            reg = T.alloc_local((vec,), "float32")
            if (bx + 1) * threads * vec <= N:
                for v in T.vectorized(vec):
                    reg[v] = X[base + v]
                for v in T.vectorized(vec):
                    Y[base + v] = reg[v] * 2.0
            else:
                for v in T.serial(vec):
                    if base + v < N:
                        Y[base + v] = X[base + v] * 2.0
    return main

# On a correctly configured gfx936 or gfx938 runtime:
# kernel = tl.compile(make_scale(N), target={"kind": "hcu", "mcpu": arch}, out_idx=[1])
```

This example assumes contiguous, suitably aligned tensors. Check generated vector loads/stores and spill if changing the vector length. `T.vectorized` is a lowering request, not proof of ISA width.

## Inline HIP C

TileLang supports importing device C++ source into its generated HIP translation unit using `T.import_source(source)` and calling it via `T.call_extern`. Prefer a small device helper with an explicit typed interface, then inspect the generated HIP and final ISA. This allows using HIP builtins, packed vector types, and small per-thread calculations without replacing a whole TileLang GEMM.

```python
SCALE_HIP = r"""
__device__ __forceinline__ float scale_lane(float value, float factor) {
    return value * factor;
}
"""

@T.prim_func
def scale_with_helper(X: T.Tensor((N,), "float32"),
                      Y: T.Tensor((N,), "float32")):
    with T.Kernel(T.ceildiv(N, 128), threads=128) as bx:
        T.import_source(SCALE_HIP)
        i = bx * 128 + T.get_thread_binding()
        if i < N:
            Y[i] = T.call_extern("float32", "scale_lane", X[i], T.float32(2))
```

Here `N` is an enclosing compile-time shape parameter, as in `make_scale`. For a pointer helper, e.g. a `void hcu_copy_tile(const float* src, float* dst, int count)`, call `T.call_extern("handle", "hcu_copy_tile", T.access_ptr(X, "r"), T.access_ptr(Y, "w"), count)` in the intended thread scope. Use the actual view/element offset and access region. Some legacy Hygon versions also accept `T.call_extern("symbol", ..., dtype="void")`. Verify the signature against the installed frontend.

For HCU instruction-specific code:

- Include the appropriate installed `tl_templates/hcu` header where using template helpers. Keep inline HIP limited to the supported arch, with compile-time guards and an ordinary fallback. Check address spaces (LDS pointer vs global pointer vs register/local pointer), pointer width and vector alignment before reinterpret casts.
- Make each helper's reads, writes and live regions visible through correct access pointers or explicit dependencies. The compiler may not see internals of an external call. Manually prove wait/ordering and synchronization around hidden async copies or LDS reads.
- Inline asm or builtins may require immediate operands, wave-uniform resource descriptors or fixed register packing. Inspect the HCU template and compiler builtins for the target. Do not assume an instruction is common between architectures. Keep `s_barrier` participation workgroup-uniform even when embedded in HIP C.
- Use a reproducible lane-mapping probe before employing a packed format. Test ascending sentinel data, both orientations, odd/tail cases and numerical equivalence, then use the actual ISA for width/packing evidence.

## Mixed tile and thread-level scheduling

- Use tile-level reductions and GEMM to derive small coefficients or accumulator fragments. Assign contiguous per-thread output ranges with explicit lane indices for the fused epilogue. Consider local ping/pong buffers to prefetch operands for the next iteration while computing the current vector.
- Use a register-pair operation when two independent values belong to the same lane and a compatible packed VALU instruction exists. For missing or inefficient packed lowering, follow [packed VALU and instruction probes](packed-valu-and-probes.md) for builtin discovery, compile probes and inline HIP C.
- TileLang's `testing/python/hcu/test_hcu_ds_read_vector_alternate.py` illustrates comparing an imported device helper against a gfx938 alternate-format LDS read in the DSL. Use the actual target-specific packing and access regions.
