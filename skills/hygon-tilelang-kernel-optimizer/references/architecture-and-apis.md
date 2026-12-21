# gfx936 and gfx938 architecture and TileLang APIs

Capability evidence below is from the Hygon TileLang checkout at `bf6c6bad` (local checkout named `tilelang_1` during distillation). Check the installed revision and the device code before relying on a specific lowering. Paths are relative to the TileLang repository.

## Target capabilities

| Capability | gfx936 | gfx938 |
| --- | --- | --- |
| Wave size | 64 | 64 |
| LDS layout | 32 banks, 4 B/bank | 32 banks, 4 B/bank |
| LDS wrap encoding | 4 dword granularity | hybrid 4/1 dword encoding |
| FP16/BF16 GEMM | ordinary LDS path | ordinary LDS or MLS |
| Global→LDS async copy | supported by target/compiler, verify width | supported by target/compiler, verify width |
| MatrixLoad B16/B8 | no MLS path in inspected backend | supported atom/layout combinations |
| FP8 native MMAC | outside inspected FP8 MMAC allowlist | supported for validated dtype combinations |
| Packed FP32 VALU add/mul/fma | verified by target compile/disassembly probe | verified by target compile/disassembly probe |
| Packed FP32→BF16 conversion builtin | rejected by the inspected compiler | verified by target compile/disassembly probe |
| Format-specific MLS DS reads | use ordinary shared→fragment copy | supported. Layout/alt must match producer and GEMM |
| Workgroup synchronization | `s_barrier` | `s_barrier` |

The packed instruction entries use the exact compiler probe results in [packed VALU and instruction discovery](packed-valu-and-probes.md). Recheck the active toolchain for other operations.

Keep native MatrixLoad, nontrivial DS read formats and FP8 MMAC behind a gfx938 dispatch. Use explicit FP16/BF16 conversion or a compatible fallback on gfx936 if required by the operator. Preserve the original numerical contract. Use `T.copy` to store output on these targets.

Source checks:

- `src/hcu/target_utils.cc`: `TargetHcuHasAsyncCopy`, `LookupHcuMatrixCapabilities`, `TargetHcuGetLdsBankCount`, `TargetHcuGetLdsWrapConfig`.
- `testing/python/hcu/hcu_test_utils.py`: MLS and FP8 MMAC test allowlists.
- `src/tl_templates/hcu/mls/tl_mls_atom_gfx938.hpp` and `tl_mls_atom_dispatcher.hpp`: available MLS atoms. `src/hcu/op/mls.cc`: legality and layout.
- `src/tl_templates/hcu/copy.h`: async copy templates and commit/wait lowering.
- `src/tl_templates/hcu/common.h`: wave indexing and synchronization implementation.

Use `import tilelang.hcu.language as T` on dialect-aware versions. Older Hygon versions and many existing kernels use `import tilelang.language as T`. Consult the actual exports when porting. Compile with an explicit `target={"kind": "hcu", "mcpu": arch}` where the installed API accepts a target dict (or use `tvm.target.Target`). Record the actual `torch.cuda.get_device_properties(device).gcnArchName` without feature suffixes.

## Tile-level building blocks

| DSL | Purpose and tuning considerations |
| --- | --- |
| `T.Kernel(grid..., threads=128/256/...)` | CTA launch. Select the number of wave64 groups, account for occupancy and grid tail |
| `T.alloc_shared`, `T.alloc_fragment`, `T.alloc_local` | LDS, distributed register tile, or per-thread local storage. Inspect actual resource usage |
| `T.copy(src, dst, coalesced_width=...)` | Logical copy, compiler-selected layout/vectorization. Keep bounds and alignment valid |
| `T.async_copy(src, dst)` | Explicit Global→LDS copy, group completion and layout requirements in the [async reference](async-copy-and-wasp.md) |
| `T.Pipelined(..., num_stages=...)` | Software pipelining. Tune stages and verify wait placement/LDS usage |
| `T.gemm(A, B, C, transpose_A=..., transpose_B=..., policy=..., k_pack=..., clear_accum=...)` | HCU MMAC lowering. Shared or fragment operands, FP32 accumulation as appropriate |
| `T.GemmWarpPolicy.Square/FullRow/FullCol` | MMAC wave partition, chosen for tile shape and consumer wave count |
| `T.annotate_layout({buf: layout})` | Layout override, only if producer/consumer indices and compiler mapping agree |
| `T.use_swizzle(panel_size=..., order=..., enable=...)` | CTA traversal for L2 locality. Separate from LDS layout swizzling |
| `T.cache_warmup(*regions)` | In-kernel global-memory address translation/cache warmup. See [address translation warmup](kernel-patterns.md#address-translation-warmup) |
| `T.Parallel`, `T.reduce_sum/max/min`, `T.reshape` | Fuse elementwise/reduction epilogues and avoid unnecessary scratch traffic |
| `T.dynamic`, `T.ceildiv`, `T.assume` | Dynamic shapes and tiling. Assumptions must follow from the real dispatched contract |

The baseline should normally use `T.copy -> T.gemm -> T.copy` or a direct tile-level reduction. Test ordinary copy with `num_stages=0,1,2,3` as appropriate. For manual synchronization, use `T.Serial` or `T.Pipelined(..., num_stages=0)` with explicit dependency tracking.

## gfx938 MatrixLoad and matching reads

The API is `T.matrix_load(src, dst, boundary=(mn_check, k_check))`. The last two logical dimensions describe the matrix tile, and its shared destination is MLS-formatted. The boundary flags are `None` (compiler infers), `True` (checked), `False` (proved in range). Retain or explicitly handle the M/N/K tail.

For a shared-operand GEMM, the compiler can infer the MLS read format from the producer. For explicit fragment prefetch, use `T.ds_read_format(shared, fragment, alt=1)`, followed by `T.gemm(fragment_a, fragment_b, accumulator, ...)`. For example, in a gfx938 aligned, FP16 K-major GEMM:

```python
T.matrix_load(A[by * BM, ki * BK], A_shared)
T.matrix_load(B[bx * BN, ki * BK], B_shared)
T.ptx_wait_group(0)
T.sync_threads()
T.ds_read_format(A_shared, A_frag)
T.ds_read_format(B_shared, B_frag)
T.s_waitcnt(0, "lgkmcnt")
T.gemm(A_frag, B_frag, C_frag, transpose_B=True, k_pack=1)
```

Here A/B are logical [M,K]/[N,K] matrices. Allocate matching shared/fragment shapes and clear C before accumulation. Choose valid atoms/wave partitions via the installed backend. The sequence shows explicit dependency completion. With compiler-managed pipelining check the lowered waits rather than adding redundant ones.

- B16 atoms are based on 32x16, 32x32 and 64x16, with supported transposed variants. B8 atoms are based on 64x16, 64x32 and 128x16, with supported transposed variants. These are instruction atoms, not a required CTA tile size.
- B16 Alt2 can be supported for both orientations. B8 Alt2 is available in the capability table, while B8 Alt4 is restricted to non-transposed cases and requires a compatible physical layout. Default Alt1 is the straightforward starting point. Check the actual atom, packing, `k_pack`, consumer fragment layout, and ISA before choosing an alternate format.
- For ordinary shared layouts, use `T.copy(shared, fragment)`. Explicit ordinary-LDS DS vector reads have separate constraints. Do not treat arbitrary LDS storage as an MLS buffer, or reuse an MLS arena with a different logical layout while it is still live.
- Check real LDS allocation bytes including padding and buffers, not only logical tensor bytes. Q/K or ping/pong buffers must fit the target launch resource limits.
- Avoid assuming native MatrixLoad on gfx936. A portable alternative is `T.async_copy` (or `T.copy` if the requested vector copy cannot lower) followed by ordinary shared/fragment GEMM.
