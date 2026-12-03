---
schema_version: 1
owner: yuguo-jack
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-hip-kernel-optimizer
license: MIT
lifecycle: published
---

# Skill Card

## Summary

在海光 HCU 上开发和优化 HIP/C++、CK Tile 算子，通过明确的数值/布局契约、正确性与多规模性能回归、XProf/XCompute 或 DTK hipprof 和目标 ISA 证据推进迭代。适用于已有 HIP 基线、CUDA 移植和 HCU kernel 调优；只有 Python/Triton reference 时先生成可验证基线。

## Owner

yuguo-jack

## Source

This package is maintained in SkillHub. The original package is pinned at [yuguo-Jack/cuda-optimized-skill](https://github.com/yuguo-Jack/cuda-optimized-skill/tree/5e4d1a787cfa67e9109e8825664489b62419caaf/skills/hygon-hip-kernel-optimizer). The SkillHub edition uses HCU terminology. When reusing upstream runs with the former platform prefix, migrate summary filenames, registry keys and saved state fields to the HCU names before resuming.

## License

MIT. The original copyright and permission notice are in [LICENSE](LICENSE).

## Runtime and permissions

On-device validation requires access to the target HCU and its HIP toolchain. Profiling steps use XProf/XCompute or DTK hipprof as available. The workflow builds and runs kernels and writes benchmark, profile, and ISA artifacts in the experiment workspace.

## Install the HCU tools together

```sh
npx skills add HYGON-AI/SkillHub --skill hygon-hip-baseline-generator hygon-hip-kernel-optimizer hygon-triton-kernel-optimizer
```
