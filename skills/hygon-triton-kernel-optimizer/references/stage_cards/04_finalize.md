# Stage Card: Finalization

Read full detail only if needed: `references/finalization_and_reporting.md`.

## Must produce

- `final_kernel.py` and/or documented `xxx_optimized` integration (baseline `xxx` still callable)
- `summary.md`, final config/manifest, `attempt_timeline.*`
- Final correctness/timing; profiler or degraded note; IR/cache or failed attempt; ISA or failed attempt

## Shape-class check (before user-facing answer)

Scan champion / `xxx_optimized` for unauthorized specialization:

- exact-dim branches tied only to the evidence shape (e.g. `if N == 4096`)
- removed mask/tail/generic bounds without fallback
- undocumented divisibility/alignment/topk contract narrowing

If found and the user did not request a specialized kernel: fix or demote; do not ship as the general champion. Size-aware config alone is fine. Note the remaining shape class in `summary.md`.

## summary.md style

- Human-first: compact headline metrics table first
- Formulas for computation; no Python Reference Form dumps
- Link/embed `attempt_timeline.svg` with hoverable attempt points
- Append to `triton_optimization_memory.md` only for compact, reusable, proven patterns

## Optional

- Inductor/AOT kernels only: `references/torch_inductor_aot_feedback.md` → `## Torch Inductor AOT Feedback`
- Run `final_validate.py` after `orchestrate.py finalize`

Do not send the user-facing final answer until this gate passes or degradation is explicit.
