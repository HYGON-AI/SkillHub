---
schema_version: 1
owner: yuguo-jack
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-hip-baseline-generator
license: MIT
lifecycle: published
---

# Skill Card

## Summary

从 Torch、Triton、TileLang、Python 或 CUDA 参考实现建立海光 HCU HIP 算子的独立正确性基线，梳理数值、布局和输入输出契约，生成保守脚手架并移交 HIP 优化流程。用于缺少可运行 HIP 基线、CUDA 到 HCU 移植和算子测试准备。

## Owner

yuguo-jack

## Source

This package is maintained in SkillHub. The original package is pinned at [yuguo-Jack/cuda-optimized-skill](https://github.com/yuguo-Jack/cuda-optimized-skill/tree/5e4d1a787cfa67e9109e8825664489b62419caaf/skills/hygon-hip-baseline-generator). The SkillHub edition uses HCU terminology.

## License

MIT. The original copyright and permission notice are in [LICENSE](LICENSE).

## Runtime and permissions

The Python scripts read reference implementations and write generated HIP baseline files. Building and validating the baseline requires the target HCU and HIP toolchain. Install the three Hygon skills side by side as described in the repository README so the generator can find the HIP optimizer resources.

## Install the HCU tools together

```sh
npx skills add HYGON-AI/SkillHub --skill hygon-hip-baseline-generator hygon-hip-kernel-optimizer hygon-triton-kernel-optimizer
```
