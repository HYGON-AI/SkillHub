---
schema_version: 1
owner: yuguo-jack
source:
  repo: HYGON-AI/SkillHub
  path: skills/cuda-kernel-optimizer
license: MIT
lifecycle: published
---

# Skill Card

## Summary

Iteratively optimize a CUDA/CUTLASS/Triton kernel only when strict on-device compilation, correctness, timing, and NCU evidence gates pass.

## Owner

yuguo-jack

## Source

This package is maintained in SkillHub. The original package is pinned at [yuguo-Jack/cuda-optimized-skill](https://github.com/yuguo-Jack/cuda-optimized-skill/tree/5e4d1a787cfa67e9109e8825664489b62419caaf/skills/cuda-kernel-optimizer).

## License

MIT. The original copyright and permission notice are in [LICENSE](LICENSE).

## Runtime and permissions

Device validation uses an NVIDIA GPU, the matching CUDA or Triton toolchain, and Nsight Compute. The workflow compiles and runs candidate kernels and writes builds, measurements, and iteration reports to the working directory.
