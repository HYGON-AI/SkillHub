# 算子契约与框架集成

## 公共接口

从应用的一次真实调用逆向定位到框架注册、绑定、构建清单、实际实例与当前设备。使用客户原有调用脚本作为基线。不能仅凭函数名中包含 CK 就认定命中了 CK。

1. 用具名参数表固定每个张量的逻辑尺寸、存储尺寸、dtype、stride、storage offset、所有权、是否别名和原地写。对动态形状记录实际分布和空值约定。
2. 包装层验证设备、维度、类型、布局、步长、对齐、工作区与整数范围。把原调用方的设备和当前流传给实现。异步参数、工作区及输出至少存活到最后一个消费者完成。多流缓存验证完成事件或按流隔离，图捕获验证地址稳定性。
3. 先通过支持性检查，再分派。保留既有 fallback。若需要注册 PyTorch 扩展，声明 schema、别名和可变参数。按需实现 Meta/Fake、反向或图编译支持。对每一种要求的模式都用原调用复测。
4. 在公开路径记录选择原因、实例 ID 或符号、加载的模块与实际 launch。单测指定实例、自动派发、完整模型分开报告。留出关闭新路径的方式。不把实验环境变量作为生产命中条件。

## Grouped GEMM 和专家路由

设 `Xg[m_g,K]`、`Wg[K,N]`。前向 `Yg=Xg·Wg`，输入梯度 `dXg=dYg·Wgᵀ`，权重梯度 `dWg=Xgᵀ·dYg`。后者沿 token 数归约，m_g 在这里是每组 GEMM 的 K。如果原权重按 `[N,K]` 保存，还需变换权重梯度的输出方向。

- 长度 `[3,0,5]` 的前缀偏移可为 `[0,3,3,8]`，某些接口只接收末端偏移 `[3,3,8]`。明确每个 API 的约定，空组按合同处理。逻辑长度、补齐后存储容量和选择器看到的尺寸需分别记录。空组的 dW 置零与累加到已有梯度有不同语义。
- 采用 Device Args v1 时，在 `include/ck_tile/ops/gemm/grouped_gemm_device_args.h` 核实精确结构。结构清零后设置 `struct_size` 和 `abi_version`，填入类型、布局、组数、维度种类和 extent。不把设备中不可见的每组长度推断为固定公共长度。
- 依次使用同一 `ck_tile_hcu_grouped_gemm_` 前缀下的 `select_device_args_v1`、`query_instance_v1` 和 `run_device_args_v1`。检查每个返回码、候选 contract_flags、参数结构和架构条件。按选定实例需要的格式在设备侧构造每组指针和步长。launch 传 device_args、stream 及符合契约的 num_cu，可用 expected_instance_id 检测意外重选。不要将主机描述符的地址充当设备参数。
- 在 AITER 一类消费端，先查看进入 v1 分支的实际条件。例如某些适配器要求 FP16/BF16、紧凑步长、统一 N、无附加 D 张量和单份 K，其他条件可能走旧路径。CK 独立测试通过后仍需检查框架调用。实例已编译不保证被注册和选中。对照 provider 源文件清单、编译宏、selector 条件和框架实际选型。在选择阈值前后、对齐与非对齐、极端偏斜、单组和多组下回归。FWD、dX、dW、完整 backward 单列。
- MoE 区分 token、top-k 分配、有效分配与填充槽。核验专家 ID 的全局与本地域、屏蔽、哨兵、稳定性要求、排序逆映射、路由权重生效位置与合并顺序。用微型样例逐 token 对照朴素专家循环。

## 归一化、量化与卷积

- 融合残差时先决定输出是否保留 `U=X+R`，再计算 `Y=U·rsqrt(mean(U²)+eps)·gamma`。明确 U 是否先按输入 dtype 舍入，均方累加精度，epsilon 位置和尾列掩码。逐行比较残差、归一化结果、尺度、量化值和反量化结果。
- 明确量化是每张量、每行、每通道还是每块。区分 scale 与 inverse scale、饱和上限、零行规则、舍入和 FP8 格式。INT4 明确符号扩展、高低半字节顺序、每组尺度和物理 K。没有对应格式证据时避免直接 reinterpret。
- 卷积核对 NCHW/NHWC、分组、filter 的通道次序、左右 padding、stride、dilation 与输出尺寸。用单位滤波器、边角脉冲和带偏置的负值检查空间映射和激活顺序。将布局转换与权重预打包成本按实际执行频率计入。

## 注意力与递推状态

- FMHA 先固定 batch、序列、头维、Q/KV 头数及映射，确认 Q/K/V stride、mask、因果对齐、缩放、dropout 和 LSE 定义。逐级检查 QKᵀ、masked softmax、P 的分布转换、PV、O。采用 exp2 时确认 log2(e) 只折入一次。覆盖全遮挡行、跨页、短尾和不同 Q/K 长度，按参考定义处理特殊值。
- 以无 dropout 的 `S=sQKᵀ`、`P=softmax(S)`、`O=PV` 为例，反向先得 `dV=PᵀdO`、`dP=dOVᵀ`，再得 `dS=P⊙(dP−rowsum(dP⊙P))`，最后 `dQ=s·dS·K`、`dK=s·dSᵀ·Q`。有掩码时需恢复相同有效位置，共享 KV 头的梯度合并到对应 KV 头。存在 dropout 时还原随机状态和缩放。
- GDN 等递推算子记录初始状态、读写槽、门控定义、指数底、转置、更新时刻和输出状态 dtype。用同一参考比较整段与分段执行，核对每步输出、最终状态和重排后不同请求的隔离性。训练支持需要独立的反向实现与验证。

### 复核分块尺度的参考计算

对 W8A8 的一种常见接口，X 为 [M,K]，W 为 [N,K]，激活尺度 SX 为 [M,ceil(K/128)]，权重尺度 SW 为 [ceil(N/128),ceil(K/128)]。若两侧均提供反量化乘数，参考值可按下式求得。尾块只累计有效位置。

```text
Y[i,j] = sum_b (SX[i,b] * SW[j//128,b] *
                sum_{k in block b} float(X[i,k]) * float(W[j,k]))
```

先用相邻 K 块取不同倍率，检查尺度应用的位置，再让第 127 和 128 号输出通道不同，捕捉 SW 的索引错误。逐行 INT8、其他 FP8 编码或 32 元素分组需要独立参考。若接口要求整块，对不足一个块的输入验证拒绝或回退。单独核对物理权重是否已转置、预排或打包。

## PyTorch 扩展实验

包内 [setup.py](../assets/torch_rr/setup.py) 通过 `CUDAExtension` 走 HIP 版 PyTorch 的扩展构建流程。包含目录指向目标 CK 的 `include` 和 `library/include`。[rr_gemm.cu](../assets/torch_rr/rr_gemm.cu) 实现 `forward(A, B) → C`，[test_rr.py](../assets/torch_rr/test_rr.py) 在非默认流调用，使用 CPU FP32 矩阵乘再转 FP16 作参考。输入为小整数，三组测试的结果可以精确表示。

从技能根目录运行以下脚本。使用配套 HIP 版 PyTorch、Python 开发头、setuptools、C++ 编译器和 DTK。`GFX` 取实际设备的基础架构名。示例按海光 Universal GEMM 的注册范围选单目标 gfx928、gfx92a、gfx936 或 gfx938。复制到新目录构建，避免 HIP 源转换在技能目录生成文件。

```bash
set -euo pipefail
export SKILL_DIR="$PWD"
export CK_ROOT="$(cd "$CK_ROOT" && pwd -P)"
export PYTORCH_ROCM_ARCH="$GFX"
work=$(mktemp -d)
echo "$work"
cp "$SKILL_DIR/assets/torch_rr/"{setup.py,rr_gemm.cu,test_rr.py} "$work/"
cd "$work"
python3 -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0))'
python3 setup.py build_ext --inplace 2>&1 | tee build.log
python3 test_rr.py
```

- 输入为同设备、连续且紧密排列的 FP16 A[M,K]、B[K,N]，首地址 16 字节对齐，K 和 N 为 8 的倍数。输出为 FP16 C[M,N]。拒绝大地址范围、空矩阵、错误步长、需梯度张量及不满足实例约束的参数。包装层不会自动转置 B 或调用 `contiguous()`。
- `c10::DeviceGuard` 切到输入设备，`c10::hip::getCurrentHIPStream(a.get_device()).stream()` 取得调用方 HIP 流，交给 `ck_tile::stream_config`。测试端同步后回读。框架算子保持异步。首次构建核对编译器、实际包含头文件、目标架构和 C++ ABI。
- 实验覆盖整块、两个带尾块的尺寸，以及错误列数和非连续 B。需观察到三个数值通过和两条拒绝路径。进一步测试多卡、地址偏移、非默认流生产者与消费者事件。通过时间线确认内核在预期流上。
- 该 pybind11 示例用于 eager 推理。需要训练或图编译时，根据框架版本补 dispatcher schema、别名与变更说明、Fake/Meta 推导、反向和相应的算子检查。需要 CUDA Graph 兼容时还要核对捕获期分配、工作区生命周期与重放结果。

## 通过 ck4inductor 进入编译器候选

这个入口独立于上述扩展和 ATen 的预编译算子。使用目标 PyTorch 所匹配的 `rocm-composable-kernel` 分发包。若需本地构建，在隔离的构建环境用相同版本 CK 生成 wheel，安装到测试环境，离开源码目录再检查导入。以下只读探针针对含 Universal GEMM 生成器的版本。

```bash
python3 - <<'PY'
from importlib.metadata import version
from pathlib import Path
import torch
import ck4inductor
from ck4inductor.universal_gemm.gen_instances import gen_ops_library, gen_ops_preselected
from torch._inductor import config
root = Path(ck4inductor.__file__).resolve().parent
print("CK package", version("rocm-composable-kernel"), root)
for rel in ("include/ck/config.h", "include/ck_tile/ops/gemm.hpp", "library"):
    print(rel, (root / rel).exists())
print("instances", len(gen_ops_library()), len(gen_ops_preselected()))
print("torch / HIP", torch.__version__, torch.version.hip)
print("autotune", config.max_autotune, config.max_autotune_gemm)
print("backends", config.max_autotune_gemm_backends)
for key in ("arch", "ck_supported_arch"):
    print(key, getattr(config.rocm, key, None))
if torch.version.hip and torch.cuda.is_available():
    print("HCU", torch.cuda.get_device_properties(torch.cuda.current_device()))
PY
```

1. **发现**　`import ck4inductor` 只证明模块可导入。逐一检查 `try_import_ck_lib` 所需的生成器、实例描述文件以及 `include`、`library` 的实际内容。候选数量也可能受过滤规则影响。用实际生成的最小编译单元验证头文件可独立编译。
2. **宏和包含顺序**　部分海光源码在 `include/ck/config.h` 提供 `CK_EXPERIMENTAL_BIT_INT_EXTENSION` 和 INT8、FP8、BF8、FP16、BF16、FP32、FP64 的默认宏。CMake 生成版可能不同。用 JIT 日志中的真实 include 和宏参数预处理，查看 `-H` 与 `-E -dM` 输出，避免混入其他版本的头文件。宏存在只表示类型可见，另查设备代码守卫。
3. **筛选**　沿目标版本的 `use_ck_template` 查 HIP、HCU 张量、自动调优、设备架构与 `ck_supported_arch` 交集、dtype 和包导入。所查 PyTorch 分支默认仅列 gfx90a、gfx942、gfx950。若目标未进入名单，安装包或把 `CK`、`CKTILE` 加入后端列表均不足以启用该路径。先用独立扩展核验算子，框架适配必须包含实际目标的模板、构建和回归验证。
4. **入选与执行**　对 `mm` 等具体操作查看后端名称、布局和尺寸过滤、生成源码、编译日志、候选耗时和最终符号。保留通用回退。分别报告冷启动、缓存复用与常规模型调用，验证去除强制选择后确实命中。
