---
schema_version: 1
owner: Hygon CK Team
source:
  repo: HYGON-AI/SkillHub
  path: skills/hygon-ck-operator-dev
license: Apache-2.0
lifecycle: published
---

# Skill Card

## Summary

在海光 HCU 上使用 Composable Kernel（CK）开发、移植和优化高性能算子。从 PyTorch 参考实现或已有 CK 代码出发，组合 CK Tile 的数据布局、计算流水线与尾处理，或扩展传统 CK Device Operator 实例。通过独立参考检查数值，在框架的正常调用路径中确认实际执行的内核，并比较优化前后的端到端耗时。

## When to use

| 开发任务 | 可以直接提出的需求 |
| --- | --- |
| 开发融合算子 | 将矩阵乘和两次逐元素乘法融合到 CK Tile 的尾处理中。保留 FP32 累加，最后转为 FP16，逐元素对照参考结果。 |
| 排查精度问题 | 第一个 N 方向分块结果正确，第二个分块出现错位。请从 MMAC 累加器的元素坐标查到写回地址，定位首次出错的位置。 |
| 接入框架并调优 | 为 Grouped GEMM 增加小矩阵实例。用相同输入验证 PyTorch 默认调用能否选中新实例，检查其他尺寸的回退路径，并比较 P50 和 P95 延迟。 |

针对通用 HIP 内核或纯 Triton 实现的调优，可分别使用 `hygon-hip-kernel-optimizer` 或 `hygon-triton-kernel-optimizer`。本技能可独立使用。

## Quick start

安装技能后，向智能体提供目标 HCU 架构、CK 工程路径，以及参考实现或一组实际输入。

```bash
npx skills add HYGON-AI/SkillHub --skill hygon-ck-operator-dev
```

首次使用可从[融合 GEMM 实验](references/lab.md)开始。实验使用 `M=128、N=256、K=32`，通过两个相邻的 N 方向分块检查写回是否错位。需要支持动态尺寸时，可参考 [PyTorch 扩展示例](references/integration.md)。

在技能根目录运行以下命令，可在 CPU 上分别自测数值参考、MMAC 布局映射和计时统计。

```bash
python3 scripts/multi_d.py --self-test
python3 scripts/mmac_layout.py --self-test
python3 scripts/compare.py --self-test
```

## Runtime and permissions

- **源码分析与离线自测**　读取指定的源码、测试和日志。仅分析时不修改工程。自测只需 Python 3.8 或更高版本的标准库，无需联网或 HCU。生成测试用例时会向指定目录写入输入和参考结果。
- **编译与集成**　示例使用 Linux、海光 CK 源码、DTK 和 HIP 编译器。按构建方式准备 Git、CMake，或 HIP 版 PyTorch 和 setuptools。开发时在授权目录内修改源码和测试，写入构建产物及日志。
- **设备验证与性能分析**　数值验证、框架派发和性能测量需要访问目标 HCU。按需使用 hipprof、xcu 或 dccobjdump，并将计时、剖析和反汇编结果保存在工作目录。采集硬件计数器需要相应设备权限。

## Owner

Hygon CK Team 负责维护，联系人为 `longbisheng`。问题反馈和改进建议请提交至 `HYGON-AI/SkillHub` 的 Issues 或 Pull Requests。

## Source

本技能在 `HYGON-AI/SkillHub` 的 `skills/hygon-ck-operator-dev/` 目录维护。[技能入口](SKILL.md)、开发手册、示例代码和辅助脚本随包提供。

## License

本技能的原创内容采用 Apache-2.0，详见 `HYGON-AI/SkillHub` 仓库根目录的 `LICENSE`。两个 GEMM 示例所参考的 CK 代码采用 MIT 许可，出处、版权声明和许可全文见 [NOTICE](NOTICE)。
