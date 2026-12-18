---
schema_version: 1
owner: 内核计算优化部team
license: Apache-2.0
lifecycle: published
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-triton-baseline-generator
---
# Skill Card


## Summary

Explicit-use-only generator for correctness-first Hygon HCU Python/Triton baseline cases and manifests. Use this skill only when the user's current message explicitly names `hygon-triton-baseline-generator` or `$hygon-triton-baseline-generator`. Do not infer or automatically trigger it from requests involving Triton kernels, Hygon HCU, baseline generation, references, shape hints, benchmarking, profiling, autotuning, performance analysis, or kernel optimization.


## Owner

内核计算优化部team


## Source

Locally maintained at `HYGON-AI/SkillHub`, path `skills/hygon-triton-baseline-generator`.


## License

Declared as `Apache-2.0`; see original source licensing and any preserved LICENSE/NOTICE material. Import does not relicense this content.


## Runtime and permissions

Python 3 to generate case files. Validation executes supplied code with hygon-triton-kernel-optimizer, PyTorch, Triton and an HCU. Writes kernels, manifests and timings. Only use an authorized target.


## Local catalog import

This copy is maintained in `HYGON-AI/SkillHub` at `skills/hygon-triton-baseline-generator`, not synchronized upstream. Existing instructions, attribution and validation statements describe the imported source; review their applicability before publishing this copy. No skill code was executed by the importer.
