# Reusable TileLang kernel optimization patterns

These are reusable techniques for gfx936 and gfx938. The TileLang perf source anchors below were inspected at commit `bf6c6bad`. Choose patterns according to the operator, target capabilities and measured bottleneck, then validate them on the active compiler and device.

## GEMM: TileLang perf

| Pattern and source | Applicability and technique | What to check |
| --- | --- | --- |
| `perf/gemm/vanilla_gemm.py` | Both targets: ordinary FP16/BF16 `T.copy` with `coalesced_width`, `T.Pipelined`, shared→MMAC tile, group-swizzled grid. gfx938 can also select the MLS variant. | Layout of B ([N,K] versus [K,N]), K pack, tail and vector width, LDS footprint per stage. |
| `perf/gemm/async_copy_gemm.py` | N-major B, four LDS stages, two register buffers. Eight waves split into two alternating groups to stagger async issue, LDS reads and math. Explicit waits and priority changes. Candidate on both targets using ordinary copies. | Shape assumptions (groups of four K tiles), actual async instruction, live buffers, group accounting and final drain. |
| `perf/gemm/async_copy_gemm_pp.py` | K-major B, BK=32, split B along N, two LDS stages and loop-carried register prefetch. Groups of four waves alternate copy/read and MMAC subphases. Retain the opposite stage's two async-copy groups while reading the current one. | Odd K-tile tail, wait depth, priority and bank conflicts, B transpose and `k_pack=2`. Validate each target independently. |
| `perf/gemm/persistent_gemm.py`, `perf/gemm/utils.py` | Use fixed-size CTA grid/workgroup rounds, map logical M/N tiles cyclically/grouped for L2 reuse. Heuristic for gfx938 considers number of rounds and working set. Use ordinary copy for both. | Actual CU count, balanced tile mapping, ragged final round, L2 reuse vs occupancy. Do not reuse hard-coded CU counts from a sample. |
| `perf/gemm/splitk_gemm.py`, `streamk_gemm.py` | Increase parallelism for low M/N and large K. Select partition count, reduction or atomic epilogue cost. | Output initialization, tail K, accumulation precision, repeat correctness and whole-operator timing including partial reduction. |

The perf registry and `perf/gemm/benchmark.py` hold fixed configs and reference comparisons. The async-copy implementations are useful schedules to investigate. They still require codegen and target runtime verification for a new shape or compiler. The existing gfx938 persistent heuristics are shape-dependent evidence for that implementation, not universal launch defaults.

### Block swizzle for large GEMM

For large GEMMs with many output tiles, tune CTA traversal so neighboring CTAs reuse overlapping A or B operand tiles while they are resident in L2. Use `T.use_swizzle(panel_size=panel_size, order=order, enable=enable)` in the kernel scope. Compare a disabled baseline with a small candidate set of panel sizes (e.g. 4, 8, 10) and directions (`"row"` or `"column"`). The useful direction and panel size depend on the M/N tile grid, operand layout and L2 working set. Keep tile dimensions, pipeline and wave configuration fixed for this tuning step, and compare L2 hit rate, HBM traffic, CU balance and latency. For a persistent kernel with its own tile traversal, tune the corresponding grouping size and preserve complete tile coverage including partial groups. TileLang's `perf/gemm/kernel_registry.py` and `perf/gemm/tune_async_copy_swizzle.py` illustrate shape-dependent swizzle selection.

## Tile size, CU slot utilization and steady-state intensity

- Calculate the available CTA slots using the real CU count and intended resident workgroups per CU, checked against the candidate's LDS/VGPR/thread usage. For equal-cost scheduled workgroups, estimate slot utilization as `N / (ceil(N / S) * S)`, where N is the number of workgroups and S the available slots. The last round occupies `((N - 1) % S + 1) / S` for N > 0. For variable-cost sequence tiles or persistent work, examine the distribution of work across CUs as well. A one-workgroup-per-CU WASP schedule has S equal to the CU count.
- For compute-intensive kernels with high CU slot utilization, use the available LDS budget to increase the useful compute per byte transferred in the steady loop. Try larger output tiles and more operand reuse across MMAC consumers, accounting for every live LDS stage, accumulator and VGPR allocation. Estimate steady-state FLOPs/bytes separately for Global→LDS and LDS→VGPR traffic, then confirm that the larger tile retains sufficient slot utilization and avoids spills.
- Decode commonly has less work per query and more variable sequence lengths. Tune tile dimensions, consumer/producer wave counts, pipeline depth and partition count for representative batch and context lengths. Choose the configurations using end-to-end latency and the actual resource budget.
- If CU slots are underfilled or the final round is sparse, try a smaller output tile, Split-K/Stream-K or an equivalent sequence-partition strategy to balance work. Compare the resulting slot utilization and tail latency together with the additional partial-result reduction, duplicated operand traffic and launch costs.

## Operand reuse, fusion and resource management

| Technique | Applicability | What to check |
| --- | --- | --- |
| Loop-invariant operand in registers | Prefill or tiled GEMM where an operand remains unchanged while iterating another dimension. Load the invariant tile once, partition it across consumers, and retain it in VGPR. | Register pressure, operand lifetime, exact GEMM layout and semantics. |
| Fused epilogue | Compute elementwise transforms, reduction or output conversion on the accumulator fragment before storing. Use tile-level reductions or per-thread vectorization as appropriate. | Avoid unnecessary LDS/global materialization, preserve reduction axis, scale placement and precision. |
| Accumulator tile splitting | Split an output tile into smaller subtiles when accumulators or epilogue temporaries dominate VGPR usage. | Extra instruction and synchronization cost, spills, occupancy and overall MMAC utilization. |
| LDS overlay | Reuse an LDS arena across disjoint live ranges, such as an invariant tile and later ping/pong streaming tiles. | Every consumer must complete its LDS reads before release. Account for physical layout and padding. |
| Bounded tile traversal | Use valid sequence or row-window bounds to skip unnecessary iterations. Replace modulo with a conditional wrap when at most one wrap is possible. | True mask semantics, zero-length cases, mapping coverage and uniform loop bounds across all participating waves. |
| Guarded interior and tail | Select vectorized or unchecked copies only for proven aligned/in-range regions, keeping a checked boundary path. | Partial tiles, arbitrary valid strides, dtype and target support. |

## Warp specialization with staggered consumers

For compute-intensive tiled kernels with good steady-state arithmetic intensity, staggered WASP is a strong optimization candidate. Choose between an [eight-wave alternating producer/consumer schedule](async-copy-and-wasp.md#eight-wave-alternating-producerconsumer-schedule), where both four-wave groups alternate memory and MMAC on one tile, and a dedicated producer with two consumer groups that own independent output subtiles (e.g. 4+4+4 waves).

Use independent current/next register fragments and stagger each group's next-tile LDS read relative to its current-tile MMAC. This gives the LDS issue and completion windows of one group a chance to overlap the other group's MMAC, reducing synchronized compute idle periods. Keep residency limited to the intended groups as described in [the staggered dual-consumer schedule](async-copy-and-wasp.md#staggered-dual-consumer-scheduling).

Use ordinary asynchronous copies and ordinary shared→fragment reads on gfx936. On gfx938, compare the same techniques with B8/B16 MatrixLoad and matching formatted reads when applicable. Derive wave counts, buffer counts and the MMAC partition from the actual resource usage and shape.

## Address translation warmup

When the first Global→LDS transfers or accesses to new memory regions stall on address translation, consider sampling the upcoming operand pages before the main compute loop. This can move translation/cache misses into the prologue and reduce the latency of dependent loads when the translations remain resident.

On TileLang HCU versions exposing `T.cache_warmup(*regions)`, use it once at kernel scope before the loop and role branches. It accepts contiguous regions of compact two-dimensional global buffers. For example, in a GEMM with K-major A/B, warm the valid operand row spans assigned to the current CTA with `T.cache_warmup(A[by * BM : (by + 1) * BM, :], B[bx * BN : (bx + 1) * BN, :])`. Verify the installed implementation's sampling interval, coverage and edge handling. The current helper issues sparse `buffer_load_dword` probes at a 2 MiB interval with bounded coverage.

For custom regions or persistent-loop transitions, an inline HIP C helper can pre-touch valid pages of the next working set ahead of the first dependent transfer. Confirm the actual page granularity, alignment and in-bounds sample addresses. Keep probes observable in the generated ISA so the compiler cannot remove them. Avoid redundant or excessive probes, register pressure and translation/cache eviction.

Compare enabled/disabled variants at fixed tile and wave configuration under the same cache/translation state. Inspect the generated probe loads, first-load or startup stalls, translation-related counters such as `VL1_UTCL1-Hit Ratio` when available, and total latency including warmup overhead. Host benchmark warmup can mask cold-start effects, so measure representative cold and steady-state accesses. Validate on the actual gfx936/gfx938 runtime.

## Choose and test a pattern

Inspect the full producer/consumer loop, prologue, epilogue, pass configs, architecture dispatch, tests and fixed-config benchmark. Change the scheduling or data movement of the current operator and retain its mathematical reference. Record the method, applicability and evidence in `methods.json`. For a pipeline change, compare variants with matched tiles and workgroup resources to isolate the scheduling effect.
