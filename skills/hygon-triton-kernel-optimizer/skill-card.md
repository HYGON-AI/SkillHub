---
schema_version: 1
owner: yuguo-jack
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-triton-kernel-optimizer
license: MIT
lifecycle: published
---

# Skill Card

## Summary

分析和优化海光 HCU 上手写 Triton 或 TorchInductor 生成算子，结合热点追踪、autotune 输入捕获、目标 ISA、数值与多规模回归以及端到端验证。适用于 Triton kernel 调优、编译器 lowering 排查、attention/MoE 与模型局部优化。

## Owner

yuguo-jack

## Source

This package is maintained in SkillHub. The original package is pinned at [yuguo-Jack/cuda-optimized-skill](https://github.com/yuguo-Jack/cuda-optimized-skill/tree/5e4d1a787cfa67e9109e8825664489b62419caaf/skills/hygon-triton-kernel-optimizer). The SkillHub edition uses HCU terminology.

## License

MIT. The original copyright and permission notice are in [LICENSE](LICENSE).

## Runtime and permissions

On-device investigation uses the target HCU and the applicable Triton or PyTorch/TorchInductor environment. The scripts read compiler artifacts and write captures, timing results, and reports. Install the three Hygon skills side by side so the analysis scripts can import the HIP optimizer modules.

## Install the HCU tools together

```sh
npx skills add HYGON-AI/SkillHub --skill hygon-hip-baseline-generator hygon-hip-kernel-optimizer hygon-triton-kernel-optimizer
```
