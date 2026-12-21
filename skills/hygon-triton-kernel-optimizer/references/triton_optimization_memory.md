# Triton Optimization Memory

This file is the local, human-editable memory for historical optimized kernels
and useful Triton code idioms from previous Hygon Triton runs. Use it during the
Semantic Pre-Pass, after `orchestrate.py setup` and before method selection.
During final report writing, append a new entry only when the current run
produced a reusable pattern or semantic rewrite with correctness and timing
evidence.

The entries here are hints, not proof. The current kernel does not need to have
the same name, op kind, or exact shape as an entry. Inspect this memory for
similar implementation patterns or semantic rewrites: indexing styles, masking
idioms, launch structures, fusion layouts, equivalent formulas, source rewrites,
or other Triton code shapes that may be worth referencing. The agent must still
prove equivalence with `ref.py`, benchmark the candidate, and record the result
in `analysis.md` and `attempt_timeline.json`.

When adding an entry after `orchestrate.py finalize`, prefer a pattern that can
help a future kernel with similar code or semantics. Do not add failed guesses,
one-off run notes, or tricks without a clear reuse guard.

## How To Inspect This Memory

For the current kernel, look for similar patterns or semantic rewrites rather
than exact kernel identity. Useful entries include:

- program id mapping, block traversal, vectorized loads/stores, mask handling,
  accumulation order, reductions, and epilogues;
- equivalent formulas, fused forms, eliminated intermediates, removable masks,
  or alternate parenthesizations;
- op kind and formula, when relevant, for example matmul, reduction, softmax, layernorm,
  transpose, scatter/gather, or elementwise fusion;
- target shape, dtype, layout, strides, masks, and broadcast behavior;
- target architecture, for example gfx936 or gfx938;
- constraints such as aliasing, output order, numerical tolerance, and upstream
  fusion availability.

It is valid to reference an entry from a differently named kernel, or even a
different op family, whenever the implementation pattern or semantic rewrite is
similar enough to be useful.

## Historical Case Review Contract

This file owns concrete historical cases. During the Semantic Pre-Pass, use the
current kernel's `## Kernel Computation Logic`, `## Formula-First Analysis`, and
loop/candidate inventory to find:

- direct pattern matches that can become candidate rewrites;
- analogous cases that inspire a different but related rewrite;
- negative examples or reuse guards that explain why a tempting rewrite should
  be rejected or deferred.

Search entries by:

- formula shape: matmul-like reduction, scan, map, quantization, normalization,
  transpose/materialization, scatter/gather, or fused elementwise form;
- loop and program mapping: per-row, per-token, per-block, j-first/k-first
  traversal, repeated global loads, causal/triangular loop bounds;
- memory/index/mask idioms: strides, broadcasts, mask simplification,
  contiguous vs transposed access, invariant loads, duplicate stores;
- shape/dtype/arch constraints: fixed vs variable length, reduction size,
  bf16/fp32/int8/fp8, gfx936/gfx938, register/LDS pressure;
- proof guard: why the historical rewrite should or should not apply to the
  current kernel contract.

Record the result in `iterv*/analysis.md` under `## Semantic Pre-Pass Result`:

```markdown
- Memory entries checked: `2. KDA per-sub-chunk rewrite: load reuse and separable-gate tl.dot`
- Historical case review: matched repeated causal sub-chunk loads; used the case
  to inspire per-sub-chunk program mapping; kept separable-gate head-wise
  `tl.dot` as a candidate to test or explicitly reject with layout/mask/timing
  evidence.
- Reuse guard: only apply when sub-chunk bounds, dtype tolerance, and program
  mapping preserve `ref.py`.
```

Do not copy an entry into a candidate by name alone. A historical case is useful
only when it helps explain the current formula, loop structure, candidate
decision, or correctness/timing guard.

## Entry Template

Keep each entry compact, ideally under 1000 tokens. Prefer one focused pattern
or semantic rewrite per entry; move long derivations, full reports, and raw logs
to the source case artifacts.

```markdown
### <N>. <short name>

- Key / keywords:
- Similar pattern / semantic rewrite:
- Why equivalent:
- Evidence:
- Reuse guard:
- Source case / kernel:
- Op / formula:
- Shapes / dtype / layout:
- Target arch / Triton version:
```

## Entries

### 1. Quantized store value narrowing before `tl.store`

- Key / keywords:
  `quantized-store`, `store-type-narrowing`, `explicit-cast-before-store`,
  `int8-output`, `fp8-output`, `quant-epilogue`
- Similar pattern / semantic rewrite:
  In quantization-style kernels, the arithmetic path often computes the output
  value in fp32 and then stores into an int8/fp8 output pointer. If the math
  contract already says the result is a quantized value, make that dtype
  transition explicit before `tl.store` instead of relying on store-time
  implicit casting through the pointer dtype. This gives Triton lowering a
  narrower store value and can shorten the live range of the fp32 temporary.

  ```python
  # Before: q remains fp32 until tl.store sees q_ptr's dtype.
  q = x * inv_scale[:, None]
  tl.store(q_ptr + offsets, q)

  # After: q has the intended narrow dtype before the store.
  q = (x * inv_scale[:, None]).to(tl.int8)
  tl.store(q_ptr + offsets, q)
  ```
- Why equivalent:
  The contract already stores `q = cast_to_quant_dtype(x / scale)`. Making the
  cast explicit preserves int8 semantics when checked against `ref.py`.
- Evidence:
  `per_token_quant` correctness passed (`atol=1e-2`, `rtol=1e-2`). Timing moved
  from `0.1456 ms` baseline to `0.09431 ms` final (`1.54x`). Final config stayed
  `BLOCK_M=32, BLOCK_N=512, num_warps=4, num_stages=1`, so the gain was
  attributed to the source rewrite, not tile geometry.
- Reuse guard:
  Use this as a similar pattern, not a name-based rule. Re-check for the target
  output dtype (`tl.int8`, fp8, or another narrow dtype), rounding/saturation
  expectations, scale-zero handling, and pointer dtype. Do not force `tl.int8`
  when the actual output dtype is fp8 or another quantized format.
- Source case / kernel:
  `per_token_quant`
- Op / formula:
  Per-token dynamic quantization:
  `q[row, col] = cast_to_quant_dtype(x[row, col] / scale[row])`.
- Shapes / dtype / layout:
  Observed on flattened `[M, topK, N]` rows,
  `M=4096, topK=8, N=512, bf16 -> int8`.
- Target arch / Triton version:
  Hygon BW1000B, gfx938, Triton 3.5.0.

### 2. Grid-axis loop interchange for outer gather and inner streaming copy

- Key / keywords:
  `grid-axis-order`, `program-id-remap`, `loop-interchange`, `block-first`,
  `gather-scatter`, `streaming-copy`, `inter-workgroup-locality`
- Similar pattern / semantic rewrite:
  For a memory-bound kernel that selects rows through irregular outer indices
  but copies a large contiguous inner payload, map the contiguous element block
  to grid X (`tl.program_id(0)`) and move the irregular request/index dimension
  to a slower-varying grid axis:

  ```python
  # Before: logically adjacent programs select unrelated rows at the same block.
  grid = (requests, outer_groups, n_blocks)
  pid_req, pid_outer, pid_block = tl.program_id(0), tl.program_id(1), tl.program_id(2)

  # After: logically adjacent programs traverse consecutive blocks of one row.
  grid = (n_blocks, outer_groups, requests)
  pid_block, pid_outer, pid_req = tl.program_id(0), tl.program_id(1), tl.program_id(2)
  ```

  Keep each program's lane offsets contiguous, for example
  `pid_block * BLOCK + tl.arange(0, BLOCK)`. This does not improve lane-level
  coalescing by itself; it changes the address order presented across programs,
  biasing concurrently dispatched workgroups toward adjacent source and
  destination regions instead of many far-apart row streams.
- Why equivalent:
  The old and new grids enumerate the same Cartesian product
  `(request, outer_group, block)`. Only the program-id-to-axis mapping changes;
  each program computes the same source base, destination base, mask, and
  contiguous block. This is valid when program tuples are independent and the
  operation has no execution-order-dependent synchronization or write conflict.
- Evidence:
  In the Mamba state scatter case, the original request-first grid with
  `BLOCK_SIZE=1024` and the final block-first grid with the tuned
  `BLOCK_SIZE=4096, num_warps=16` moved the captured FP32 SSM shape from about
  `5.48 ms` to `1.4764 ms` (`3.71x`, `1363.65 GB/s`) with correctness preserved.
  The final result is a combined grid-order and config win; it is not isolated
  proof that grid order alone accounts for the full speedup.
- Reuse guard:
  Apply when the outer/request dimension selects distant or irregular rows,
  both source and destination are contiguous along the block dimension, and
  each selected row contains enough blocks for a useful stream. GPU workgroup
  execution order is not guaranteed, so prove the benefit with a fixed-config
  A/B that changes only the grid mapping. Tune `BLOCK_SIZE` and `num_warps`
  separately, and do not report their combined gain as a grid-only gain. Reject
  the rewrite when programs communicate, writes collide with order-dependent
  semantics, or the proposed X dimension is not contiguous in both bulk paths.
- Source case / kernel:
  `aic-ops` commit `b61d42e672e70ab2f5e999653eff3d7d658b95f2`,
  `_fused_mamba_state_scatter_with_mask_kernel`.
- Op / formula:
  Masked row gather-scatter:
  `dst[layer, dst_index[request], :] = src[layer, request, step[request], :]`.
- Shapes / dtype / layout:
  Captured SSM shape: `dst=[30,287,16,128,128]`,
  `src=[30,49,4,16,128,128]`, FP32, contiguous trailing state,
  `requests=32`; each selected `(layer, request)` row is `1 MiB`.
- Target arch / Triton version:
  Hygon BW1000_H, Triton 3.5.0.


## Applying Memory Entries

- Prefer source rewrites that remove work before changing low-level parameters.
- Keep config-only wins separate from semantic or algorithmic wins.
- Do not copy a previous tactic blindly when its proof depends on a different
  layout, mask, aliasing contract, dtype, precision tolerance, or target shape.
- If the tactic is promising but needs upstream graph, allocator, layout, or
  dispatch changes, record it as deferred instead of forcing it into the final
  kernel.
