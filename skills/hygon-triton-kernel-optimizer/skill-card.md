---
schema_version: 1
owner: 内核计算优化部team
license: Apache-2.0
lifecycle: published
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-triton-kernel-optimizer
---
# Skill Card


## Summary

Explicit-use-only optimizer for Hygon HCU Python/Triton kernels. Use this skill only when the user's current message explicitly names `hygon-triton-kernel-optimizer` or `$hygon-triton-kernel-optimizer`. Do not infer or automatically trigger it from requests involving Triton kernels, Hygon HCU, config selection, benchmarking, profiling, autotuning, roofline analysis, performance analysis, or kernel optimization.


## Owner

内核计算优化部team


## Source

Locally maintained at `HYGON-AI/SkillHub`, path `skills/hygon-triton-kernel-optimizer`.


## License

Declared as `Apache-2.0`; see original source licensing and any preserved LICENSE/NOTICE material. Import does not relicense this content.


## Runtime and permissions

Python 3, PyTorch, Triton, DTK, HCU and xcu or hipprof. Executes kernels and writes profiles and compiler artifacts. Only configure trusted local knowledge base commands. Use an authorized environment.


## Local catalog import

This copy is maintained in `HYGON-AI/SkillHub` at `skills/hygon-triton-kernel-optimizer`, not synchronized upstream. Existing instructions, attribution and validation statements describe the imported source; review their applicability before publishing this copy. No skill code was executed by the importer.
