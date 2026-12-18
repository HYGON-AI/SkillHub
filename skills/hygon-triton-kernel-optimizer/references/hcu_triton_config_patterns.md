# HCU Triton Config Notes

This skill optimizes one concrete shape per run and assumes the user-provided
kernel carries a reasonable starting config for that shape. Do not use this
file to create multi-shape buckets, registries, dispatch packaging, or broad
config searches during the normal workflow.

Use these notes when a branch or final kernel needs to preserve, vary, or
explain config provenance.

## General Rules

- Treat `bench.json.active_config` as evidence for the config actually measured.
- Preserve the final active config in `final_config.json` and
  `final_kernel_manifest.json`.
- If a branch needs a `config.json`, keep it small and hypothesis-driven. Do not
  turn branch directories into a broad config search.
- Keep config-only observations separate from algorithmic method attribution.
  A faster config is valid evidence, but do not attribute it to MMAC, MLS,
  split-K, fusion, or memory coalescing unless source/IR/ISA evidence proves the
  semantic or codegen change.
- If a config toggles HCU-sensitive behavior, for example low precision, matrix
  load, buffer ops, or direct LDS paths, require Triton IR/LLIR/ISA evidence
  before making a hardware-path claim.

## Minimal Record Shape

When you need to describe the active config in `analysis.md` or `summary.md`, use
a compact record:

```json
{
  "shape": {"M": 4096, "N": 1536},
  "active_config": {
    "BLOCK_M": 16,
    "BLOCK_N": 512,
    "num_warps": 4,
    "num_stages": 1
  },
  "source": "bench.json.active_config",
  "evidence": {
    "correctness": "passed",
    "benchmark": "recorded-config timing",
    "triton_cache": "captured when available"
  }
}
```

Use exact dimensions because this skill is intentionally single-shape.
