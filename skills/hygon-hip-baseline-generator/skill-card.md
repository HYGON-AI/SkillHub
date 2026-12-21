---
schema_version: 1
owner: 内核计算优化部team
license: Apache-2.0
lifecycle: published
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-hip-baseline-generator
---
# Skill Card


## Summary

Generate a Hygon HCU HIP/C++ baseline kernel and correctness harness from a Torch, Triton, TileLang, Python, or CUDA/C++ reference plus shape JSON. Handles CUDA-to-HIP/HCU conversion with evidence-backed porting. Use when no benchmark-compatible HIP kernel exists yet — hand the validated baseline to hygon-hip-kernel-optimizer.


## Owner

内核计算优化部team


## Source

Locally maintained at `HYGON-AI/SkillHub`, path `skills/hygon-hip-baseline-generator`.


## License

Declared as `Apache-2.0`; see original source licensing and any preserved LICENSE/NOTICE material. Import does not relicense this content.


## Runtime and permissions

Python 3 to generate case files. Validation executes supplied code using hygon-hip-kernel-optimizer, PyTorch, DTK and an HCU. Writes generated kernels, manifests and benchmark results.


## Local catalog import

This copy is maintained in `HYGON-AI/SkillHub` at `skills/hygon-hip-baseline-generator`, not synchronized upstream. Existing instructions, attribution and validation statements describe the imported source; review their applicability before publishing this copy. No skill code was executed by the importer.
