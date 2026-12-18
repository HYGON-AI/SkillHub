---
schema_version: 1
owner: 内核计算优化部team
license: Apache-2.0
lifecycle: published
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-tilelang-kernel-optimizer
---
# Skill Card


## Summary

Optimize TileLang kernels on Hygon gfx936 and gfx938 using correctness-first baselines, profiling, roofline analysis, targeted branches, ISA verification and ablation. Covers tile-level and thread-level TileLang, async Global-to-LDS copies, gfx938 MatrixLoad, warp specialization with s_barrier, and inline HIP C.


## Owner

内核计算优化部team


## Source

Locally maintained at `HYGON-AI/SkillHub`, path `skills/hygon-tilelang-kernel-optimizer`.


## License

Declared as `Apache-2.0`; see original source licensing and any preserved LICENSE/NOTICE material. Import does not relicense this content.


## Runtime and permissions

Python 3, TileLang, PyTorch, DTK and an HCU with gfx936 or gfx938. Compiles and runs kernels and instruction probes, profiles with xcu or hipprof and writes local measurements.


## Local catalog import

This copy is maintained in `HYGON-AI/SkillHub` at `skills/hygon-tilelang-kernel-optimizer`, not synchronized upstream. Existing instructions, attribution and validation statements describe the imported source; review their applicability before publishing this copy. No skill code was executed by the importer.
