# Stage Card: Semantic Pre-Pass (iterv1 only)

Run once after `orchestrate.py setup`, before method selection. Later iters: carry forward `## Kernel Computation Logic` or write a short delta only if semantics/layout changed.

## Read

1. `references/triton_semantic_prepass.md` (thinking loop)
2. Skim `references/triton_optimization_memory.md` for direct/analogous/rejected patterns (do not re-read whole file every iter)

## Write into `iterv1/analysis.md`

Start from `templates/analysis_min.md`. Fill at least:

- `## Kernel Computation Logic` — tensor roles/shapes + mathematical formulas (operator meaning, not tile dump)
- `## Formula-First Analysis` — 1–2 serious rewrite candidates + rejects
- `## Loop / Candidate Inventory` — only loops that change the algorithm decision
- `## Semantic Pre-Pass Result` — promoted / historical review / deferred
- `### Shape-Class / Generality Guard` — which dims still vary; masks/tails kept; any divisibility fast path + fallback; **reject** sample-only plans (`if N == evidence_N`, drop mask because sample divides)

Evidence dims in `shape.json` prove direction; they do not authorize specializing `xxx_optimized` to those sizes.

No forced tables. Promote only `ref.py`-equivalent rewrites with timing evidence. Record source rewrites with:

```bash
python <skill>/scripts/record_attempt.py --run-dir ./run_YYYYMMDD_HHMMSS --iter 1 \
  --kind semantic_rewrite --candidate "<name>" --status pending \
  --outcome "candidate_created_before_validation"
```

Then append success/failure after correctness + recorded-config timing.
