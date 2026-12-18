# Async data movement and warp specialization (gfx936/gfx938)

## Ordinary Global→LDS pipeline

Start with a correct synchronous copy/GEMM baseline. Use `T.async_copy` for a compatible global→shared region. Inspect global coalescing, contiguous per-lane bytes, base alignment, LDS swizzle and the actual async instruction. Both target backends expose async copy, including 4/8/16 B per-thread forms under the appropriate lowering constraints. An API call may lower to a different width or fallback. Verify the generated ISA.

### GEMM layout selection and wave-contiguous LDS writes

- Whether the async path comes from explicit `T.async_copy`, compiler-lowered `T.copy`, or `T.Parallel(..., prefer_async=True)`, TileLang can search for a producer/consumer layout that avoids GEMM LDS read bank conflicts. If no suitable strategy is selected, it may fall back to a linear layout. The async copy may still succeed while the downstream LDS reads suffer bank conflicts. Before comparing performance, inspect the actual inferred LDS layout and selected strategy in the lowered IR, then confirm the resulting read instructions and bank-conflict metrics. Account for any strategy change when attributing the performance difference.
- **Correctness invariant:** each direct async Global→LDS transaction must write a contiguous, lane-ordered LDS segment within a wave. For a transaction of W bytes per lane, the ordinary physical destination is wave_base + lane * W. A supported hardware wrap may rotate destinations within that segment. An arbitrary scattered or strided per-lane LDS destination is invalid for this instruction path and can produce incorrect data. Check the physical layout after lowering, including explicit layout overrides and thread-level/HIP C copies. If the mapping is incompatible, remap the producer to the legal physical layout or use a synchronous copy. Verify with distinct per-element sentinel data.

An explicit standalone copy normally commits one async group. In the inspected HCU templates the group maps to `__builtin_amdgcn_asyncmark()`, and `T.ptx_wait_group(n)` maps to `__builtin_amdgcn_wait_asyncmark(n)`. The Python API name is historical. `n` is the number of recent committed groups allowed to remain outstanding, not the number of instructions issued or the number of waves. The default with ThreadSync enabled in the inspected version can insert standalone waits. Managed software pipelines can insert paired commits/waits. Inspect the lowered program to find the actual grouping. When using `T.async_copy` explicitly with synchronization disabled, the schedule must provide its waits and barriers.

Example of an explicit safe handoff with ordinary LDS:

```python
T.async_copy(A[by * BM, ki * BK], A_shared)
T.async_copy(B[bx * BN, ki * BK], B_shared)
T.ptx_wait_group(0)
T.sync_threads()
T.copy(A_shared, A_frag)
T.copy(B_shared, B_frag)
T.s_waitcnt(0, "lgkmcnt")
# All writers must wait until readers finish capturing LDS before reuse.
T.sync_threads()
T.gemm(A_frag, B_frag, C_frag, transpose_B=True, k_pack=2)
```

The exact tile layout, packing and GPU instructions depend on the dtype and selected compiler. This example uses complete waits. For ordinary ping/pong with two A/B copies per stage, after committing both stages a `T.ptx_wait_group(2)` can permit the newest A/B stage to remain outstanding while using the older one. Prove this from the lowered group order, including compiler-generated copies. Drain at the end and handle fewer than two stages and K tails.

## Three separate dependencies

| Operation | Meaning |
| --- | --- |
| `T.ptx_wait_group(n)` | Wait for async-copy group completion while retaining up to n recent groups |
| `T.s_waitcnt(n, "vmcnt")` | Wait on outstanding vector-memory operations, including explicit MLS producer schedules |
| `T.s_waitcnt(n, "lgkmcnt")` | Wait on outstanding LDS/scalar-memory operations. Use 0 before dependent MMAC/store or before permitting overwrite |
| `T.sync_threads()` / HCU `T.sync_warp()` | Workgroup-wide rendezvous via `s_barrier`. Publish ready data and coordinate reuse |
| `T.sched_barrier(mask=0)` | Constrain instruction scheduling. Does not complete memory or synchronize waves |

For explicit gfx938 MLS producer scheduling, `T.s_waitcnt(0)` (default vmcnt) completes global-memory operations before publishing the tile. A nonzero threshold can allow newer requests to remain outstanding, for example a streamed tile loaded behind an invariant operand. Derive it from the actual emitted instruction count/order independently of async-group depth. Start with full waits and tighten after inspecting the generated code and code object. A producer's wait applies to that wave's outstanding operations. Consumers need the workgroup rendezvous after producer waits before reading shared data. An LDS read must complete in the consuming wave before publishing that the slot is reusable.

## Role specialization with one workgroup barrier

Use wave-uniform thread bounds such as `tx = T.get_thread_binding(); if tx < 256: ...` for dedicated producer waves, with consumer ranges expressed in multiples of 64. Explicit thread-binding conditions narrow the lowering domain. Builtin wave conditions such as `T.get_warp_idx() < 4` keep the enclosing domain in the current compiler, which is useful for complementary full-CTA tile operations. See [thread scope in conditional branches](thread-level-and-hipc.md#thread-scope-in-conditional-branches).

Simplified single-buffer phase skeleton (all wave groups execute the same `tiles` count):

```python
tx = T.get_thread_binding()
for ki in T.Serial(tiles):
    if tx < producer_threads:
        T.async_copy(A[ki, :, :], S)
        T.ptx_wait_group(0)
        T.sync_warp()  # READY(ki)
        T.sync_warp()  # FREE(ki)
    else:
        T.sync_warp()  # READY(ki)
        T.copy(S, frag)
        T.s_waitcnt(0, "lgkmcnt")
        T.sync_warp()  # FREE(ki)
        # Compute on frag with the consumer's inferred register layout.
```

This is a dependency skeleton. A full kernel must supply its allocations, valid tile mapping, output computation and tail handling. For gfx938 formatted MLS, substitute the paired MLS load/read path and completion wait described in [architecture and APIs](architecture-and-apis.md).

Ping/pong and two consumer groups can overlap math, copies, LDS reads and epilogue:

| Phase | Producer | Consumers | Workgroup rendezvous |
| --- | --- | --- | --- |
| Prime | Load tile 0 into ping and wait | Wait | READY(0) |
| Steady | Prefetch tile i+1 into the free slot | Read tile i then compute on its fragments | Publish READY(i+1) and FREE(i) in the agreed phase sequence |
| Drain | Skip nonexistent next tile. Participate in final phases | Consume last tile and finish output | Last matching rendezvous |

The steady-state schedule may require more than one barrier per tile. Before editing such a schedule, make a phase table per role for the actual schedule and simulate it for zero, one, two, three and an odd number of tiles. At each barrier ordinal, verify that all waves arrive, data that becomes ready has completed, and no slot is reused before every reader finishes. Apply the same reasoning to initial Q loads, LDS overlays, skipped tails and persistent transitions.

- Never put a workgroup barrier in a lane-divergent conditional or let one role return early while another still expects a barrier. Distinct wave branches with matching dynamic barrier order are a common HCU WASP implementation.
- Avoid simultaneous compiler-generated and hand-written sync protocols in the same loop. Existing manual kernels use pass configs including `TL_DISABLE_WARP_SPECIALIZED`, `TL_DISABLE_THREAD_STORAGE_SYNC` and sometimes `TL_DISABLE_SHARED_MEMORY_REUSE`. Enable them selectively if the generated schedule needs explicit ownership. Keep bounds/data-race checks enabled unless the exact invariant is manually proven and tested. With thread storage sync disabled, audit even the epilogue and initialization.
- Tune producer/consumer wave ratios (e.g. 4+4, 4+4+4), LDS buffers, output splitting, and wave priorities only within launch limits. More waves/buffers consume LDS/VGPR and may lower resident workgroups. Prefer `T.sched_barrier()` only at an observed scheduler issue. Priority helpers such as `tl::set_prio<3>` / `<0>` or promote/restore require the version's template support and timing evidence.

## MMAC and VALU timing on gfx936/gfx938

These targets do not support MMAC/VALU co-issue across waves on the same SIMD. Even when separate consumers execute MMAC and VALU epilogues, they compete for compute execution time on that SIMD. Estimate the steady-state compute lower bound as `max_s(C_MMAC[s] + C_VALU[s])` across SIMDs, with each term expressed in cycles using its effective per-SIMD instruction throughput. Memory transfer can overlap compute where dependencies and hardware resources permit. An optimistic iteration bound is therefore the maximum of the combined compute time and memory service time, with additional costs from uncovered waits, barriers, dependencies, prologue/drain and resource pressure. Use this model when selecting a WASP schedule and when interpreting measured MMAC utilization.

## Eight-wave alternating producer/consumer schedule

An alternative to dedicated producer waves uses two groups of four waves (512 threads total). Both groups perform Global→LDS transfers, LDS→VGPR reads and MMAC on their assigned portions of the tile. Stagger their instruction sequences so that the two groups alternate memory and compute roles during each phase. This is useful when a GEMM's operand copy and MMAC can be partitioned across the same eight waves.

| Phase | First four waves | Last four waves |
| --- | --- | --- |
| 1 | Issue async copies and/or prefetch next fragments for their portion | MMAC on current fragments |
| 2 | MMAC on current fragments | Issue corresponding async copies and/or prefetch next fragments for their portion |

Use matching `s_barrier` rendezvous and the correct per-wave completion waits between the actual subphases. Ping/pong LDS and register buffers allow subsequent tiles to be prefetched while the current tile is computed. Each group must finish its assigned memory work before a dependent full-tile read, and the producer may reuse a slot only after the relevant readers finish.

In `perf/gemm/async_copy_gemm.py` and `perf/gemm/async_copy_gemm_pp.py`, `warp_idx = T.get_warp_idx()` followed by `if warp_idx < 4` preserves full-CTA lowering of the tile operations. The two runtime branches execute complementary wave portions of the same logical GEMM tile, at different phases. Changing the split to `if T.get_thread_binding() < 256` would change the lowering domain to four waves, including fragment layout and async-copy ownership. Preserve the full-tile distribution and inspect both branches' lowered operations. Keep residency limited to the scheduled two wave groups so additional waves do not disrupt the overlap.

## Staggered dual-consumer scheduling

Compute-intensive matrix loops with high steady-state compute/memory ratio are good candidates for dual-consumer WASP. LDS-to-VGPR loads followed by MMAC can cause all consumer waves to stall together on LDS and then issue MMAC together. When two groups compute independent output subtiles, give them different instruction orders within each workgroup barrier interval. The goal is to issue one group's LDS reads while the other group keeps MMAC busy.

Consider a workgroup with one four-wave producer and two four-wave consumers A/B. Each consumer owns its output subtile, retains any invariant operand in registers and uses separate current/next register fragments. The producer streams a shared operand through two LDS slots. Begin a steady iteration with tile i already in both consumers' registers, tile i+1 ready in LDS, and the LDS slot for tile i released by both readers.

**Controlled residency:** arrange the actual resident waves so the scheduled SIMDs have exactly the two intended consumer groups plus the planned producer waves. Extra resident workgroups or consumer waves can compete for MMAC, VALU and LDS issue and disrupt the staggered schedule. A typical 4+4+4 configuration uses one resident workgroup per CU. Choose LDS/VGPR resource usage and launch geometry accordingly, verify actual residency, and fill the intended CU slots without introducing additional competing waves. Recheck occupancy after changes to LDS reuse, register allocation or tile size.

| Phase within iteration i | Producer | Consumer A | Consumer B |
| --- | --- | --- | --- |
| First overlap window | Issue tile i+2 into the released LDS slot | Issue LDS→VGPR read of tile i+1 into next fragment | MMAC on current fragment i |
| Second overlap window | Continue async transfer | MMAC on current fragment i | Issue LDS→VGPR read of tile i+1 into next fragment |
| Epilogue | Complete producer writes | Fuse reduction/elementwise/store for output i | Fuse reduction/elementwise/store for output i |
| Handoff | Wait for the published tile i+2 | Wait until LDS reads of tile i+1 complete | Wait until LDS reads of tile i+1 complete |
| Shared rendezvous | Arrive at `s_barrier` | Arrive at the same dynamic barrier ordinal | Arrive at the same dynamic barrier ordinal |

The first and second windows describe intended instruction overlap. Use `T.sched_barrier()` at the relevant issue boundaries and inspect the generated instruction ordering. The hardware scheduler determines actual cross-wave timing. Finish each iteration with a shared barrier that publishes tile i+2 and releases the LDS slot holding tile i+1. Swap current/next register roles and repeat. There is no need for an additional workgroup barrier between the overlap windows when the two output subtiles and register operands are independent.

Implementation choices and dependencies:

- Consumer A issues `T.copy(shared_next, frag_next)` on ordinary LDS or `T.ds_read_format(shared_next, frag_next)` on a compatible gfx938 MLS layout, followed by `T.sched_barrier()` and `T.gemm(...frag_current...)`. Consumer B reverses those two operations. The current MMAC reads only registers that are already ready.
- Place the epilogue on the current output before waiting for the next fragment when its data dependencies permit. Use `T.s_waitcnt(0, "lgkmcnt")` before the next fragment is consumed or the source LDS slot is released. Inspect codegen to make sure the compiler did not wait for the next read before the independent current MMAC.
- The producer waits for Global→LDS completion before the shared `T.sync_warp()` rendezvous. Use ordinary `T.async_copy` and group waits on gfx936, or compatible MatrixLoad and the corresponding completion wait on gfx938. The producer may overwrite an LDS slot only after both consumers release it.
- Wave priorities can favor the current MMAC group and the corresponding LDS issue window, with a lower-priority epilogue as a trial. Choose priority levels from measured wave scheduling and avoid starving producer/read waves. Keep a same-priority variant for comparison.
- If using an LDS arena for the invariant operand and streamed ping/pong slots, insert the release rendezvous after both consumers have completed capture of the invariant operand into registers. Include this in the common prologue barrier sequence.
- Prime the current register fragment and next LDS tile before the steady loop. Handle zero, one and two tiles, odd tile counts and the final drained iteration explicitly. When the producer has no further valid tile, it still participates in the required consumer release barrier.

### Isolate the scheduling benefit

Compare a lockstep variant (both consumers issue the next read before MMAC) against the staggered variant using the same tile shapes, waves per group, LDS buffers, register fragments and wait contract. Then evaluate priority and accumulator-split changes separately. Prefer the staggered schedule when profiling and timing show reduced LDS-dependent MMAC gaps, better MMAC utilization and lower overall latency. Inspect VGPR/LDS usage, LDS conflict and scheduler wait metrics, and wave/instruction traces when available. A higher utilization percentage alone is insufficient if latency increases.

## Evidence to collect

- TIR: wave ranges, physical layout, async groups, stage allocation, barriers, and data dependencies.
- Generated HIP + ISA: async buffer LDS writes or MatrixLoad, LDS read form/width, `s_waitcnt` and `s_barrier` sequence, MMAC, VGPR/SGPR/LDS, spilling. Generated source alone does not prove which instruction survived compiler scheduling.
- Runtime: independent reference, short and long K/sequence lengths, odd/tail tiles, repeated launch, and profiler memory/compute/latency deltas. Compare with the full-wait/synchronous implementation before claiming overlap.

TileLang source anchors include `perf/gemm/async_copy_gemm.py`, `perf/gemm/async_copy_gemm_pp.py`, `src/tl_templates/hcu/copy.h`, `src/tl_templates/hcu/common.h` and `tilelang/hcu/language/intrinsics.py`.
