---
schema_version: 1
owner: 内核计算优化部team
license: Apache-2.0
lifecycle: published
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-hip-kernel-optimizer
---
# Skill Card


## Summary

Iteratively optimize Hygon HCU HIP/C++ and CK Tile kernels through roofline-guided branch-and-select tuning with hipprof PMC/SQTT profiling, fixed-baseline benchmarking, dccobjdump ISA verification, ablation attribution, local KB evidence, and gfx936/gfx938/gfx92a-aware optimization references. Use when the user asks to optimize a HIP kernel, speed up a Hygon HCU C++ operator, improve a CK Tile kernel, profile a .hip/.cu file, or run iterative kernel tuning with hipprof evidence.


## Owner

内核计算优化部team


## Source

Locally maintained at `HYGON-AI/SkillHub`, path `skills/hygon-hip-kernel-optimizer`.


## License

Declared as `Apache-2.0`; see original source licensing and any preserved LICENSE/NOTICE material. Import does not relicense this content.


## Runtime and permissions

Python 3, DTK, PyTorch, HCU and xcu or hipprof. Compiles and runs supplied code and writes profiling artifacts. SSH, Docker and file transfers require user-specified targets.


## Local catalog import

This copy is maintained in `HYGON-AI/SkillHub` at `skills/hygon-hip-kernel-optimizer`, not synchronized upstream. Existing instructions, attribution and validation statements describe the imported source; review their applicability before publishing this copy. No skill code was executed by the importer.
