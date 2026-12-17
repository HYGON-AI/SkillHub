# 从参考实现到 CK 算子

需要具体的分块公式、Dispatcher 特化、双缓冲选择、FMHA 布局转换或小矩阵路由时查 [CK Tile 手册](tile.md)。架构开关和资源估算见 [海光硬件速查](hardware.md)。

## 选择入口

先找到应用实际使用的 CK。子模块、已安装头文件、构建时指定的外部源码和缓存产物可能对应不同版本。记录 Git 提交、本地补丁、编译命令中的 include 顺序和运行时库路径。没有工程时，先把数学参考与接口规范独立写好，下列符号作为定位线索，按目标版本核对。

| 需求 | 建议入口 | 最小改动 |
|---|---|---|
| 算法已有，主流形状未覆盖 | 查实例、工厂、生成规则和 selector | 新增单个实例，注册并限制其适用范围 |
| GEMM 后接逐元素运算 | CK Tile 的 `03_gemm`、`19_gemm_multi_d` 或传统 `06_gemm_bias_activation` | 保留主循环，增加旁路和尾处理 |
| 卷积融合 | `14_conv`、`15_fused_conv` 或传统分组卷积 | 明确滤波器布局、分组和融合顺序 |
| 行归约或变换 | `05_reduce`、`10_rmsnorm2d`、`11_add_rmsnorm2d_rdquant` | 复用窗口、行内归约和写回 |
| 动态专家或注意力 | `19_grouped_gemm`、`17_fused_moe`、`01_fmha` | 保留元数据与工作区接口，分阶段验证 |
| 移植 CUDA、CUTLASS 或其他 CK 分支 | 先写算子方程和独立参考，列出必需类型及指令 | 仅带入所需 device、block、warp、utility、实例和测试 |

数字目录以 `example_hcu/ck_tile/` 为起点，传统算子以 `example_hcu/` 为起点。检查父级 CMake 是否真的注册目标。不同版本可能拆分或移除示例，优先按实际类型与调用点搜索。

## 组合 CK Tile

1. **定义张量**。把逻辑坐标写成元素地址。行主序 A 为 `baseA + m*lda + k`，列主序 B 为 `baseB + n*ldb + k`。以实际存储 stride 构造 view，view 描述内存，window 选择当前块，distribution 指定每个线程的寄存器元素。D 张量广播必须有明确的索引规则。
2. **Shape 和 Partitioner**。确定每个 block 的输出范围、K 步长和 wave 网格。用字节、tile 数、group 长度和尾块比例初筛形状。检查 wave 分解和实际 MMAC 指令规格，warp tile 可能组合多条指令。
3. **Traits、Problem 和 Policy**。把 dtype、布局、padding、向量宽度、LDS 描述与片段排列绑定。对每次向量访问检查有效指针（含切片偏移）、相邻行起点和最末元素。对齐不足时降低宽度或回退。
4. **Pipeline**。画出加载、写 LDS、读 LDS、MMAC、写回的依赖。部分实现绕过某段搬运，按实际代码画。双缓冲逐次列出生产者、消费者和缓冲槽，分别验证首轮、稳态和收尾。跨线程可见性与单线程指令完成是两个检查点。
5. **Epilogue**。由输出逻辑坐标读取偏置、残差或尺度。明确类型转换前后顺序。跨块归约、Split-K、原子累加时，确定何时完成归约，再应用偏置、非线性或量化。不要对每个部分和重复应用。
6. **Kernel 与包装层**。组合上述类型，构建参数、网格与 block。按具体接口检查 `IsSupportedArgument`。若类型未提供该函数，包装层须显式检查支持范围。根据内核区分静态与动态 LDS，避免重复分配。使用调用方的流，检查启动错误。

用包内 [实验代码](../assets/ck_multi_d.cpp) 对照第 2 至 6 步。`128×128×32` 块使用 `4×1×1` wave 分解，计算 tile 为 `32×64×32`。M 方向由 4 个 32 行区域覆盖，N 方向需要 2 个 64 列区域。逻辑覆盖量为 4×2×32×64=16384。中间结果的物理顺序仍要从实际 distribution 推导。

## 传统 CK Device Operator

从调用点出发，在 `include/ck/tensor_operation/` 下按接口名查找设备头文件（如 `device_gemm.hpp`），沿 device → grid → block → warp 查看实现。若库按工厂提供实例，核对 `library/src/tensor_operation_instance_hcu/`、实例声明、编译条件与链接清单。部分工程直接实例化模板。

```text
根据 dtype、layout、元素操作和架构枚举候选
对每个候选
    用真实尺寸、stride、指针及元素操作构造 Argument
    查询该类型的工作区并按其契约绑定
    不满足 IsSupportedArgument 的候选记录原因并跳过
    用 Invoker 在当前流上运行，与参考对照
    只对正确候选测量，保存实际实例名与条件
没有适用候选时，回到原实现或返回明确的不支持状态
```

上面是控制流程。不同设备类型的 `MakeArgumentPointer`、`MakeInvokerPointer`、工作区和运行签名可能不同。以当前头文件为准。正式调用通过预选表或已验证规则派发，避免在线遍历所有实例。

## 构建及发布

从目标工程的配置入口开始。示例采用空构建目录，海光 CK 开发脚本可能清理当前目录中的 CMake 文件。先确认所需编译器、架构和示例目标，再执行。不要直接在源码根目录运行清理型配置脚本。

```bash
set -euo pipefail
: "${CK_ROOT:?set an absolute CK path}"
: "${GFX:?set the measured target architecture}"
build=$(mktemp -d)
echo "$build"
cd "$build"
configure="$CK_ROOT/script/cmake-ck-dev.sh"
# 从当前 CK 脚本读取唯一的目标架构变量，避免误用默认架构。
target_var=$(awk -F= '/^CK_[A-Z0-9_]+_TARGETS=/ { key=$1; n++ } END { if (n==1) print key }' "$configure")
: "${target_var:?check the target architecture setting in cmake-ck-dev.sh}"
env "$target_var=$GFX" bash "$configure" "$CK_ROOT" 2>&1 | tee config.log
cmake --build . --target tile_example_gemm_basic -j 4 2>&1 | tee build.log
./bin/tile_example_gemm_basic -b=1 -m=128 -n=128 -k=64 -v=1 -warmup=0 -repeat=1
```

检查日志中的实际目标架构、编译器版本与生成的配置头。基础例仅证明自身 FP16、RCR 组合的情况，确认退出码、CPU 对照 `correct` 和设备状态。源码生成型算子同时检查生成清单、实际编译的翻译单元、注册表和绑定层。扩展构建每次只变化一个因素，单独保存每种架构的产物和日志。
