## Memory Vectorization Audit

_Only when memory budget/symptoms trigger the gate. See `references/stage_cards/02_memory_audit.md`. Canonical blocked ids only._

| Kernel / path | Source loc | Pointer expr | Fastest dim | Mask/tail | Contig / div / const | Hints tried | TTGIR | ISA | Blocked class | Guidance |
|---------------|------------|--------------|-------------|-----------|----------------------|-------------|-------|-----|---------------|----------|
| | | | | | | | | | verified / verified_impossible / blocked_missing_contract / blocked_axisinfo_analysis / blocked_pointer_canonicalization / blocked_codegen_or_resources / not_applicable | |

**AxisInfo / lowering diagnosis**: _

**Source rewrite guidance**: _

**Audit conclusion**: _P1/P3 verified / blocked (cite rows) before any latency/split move._
