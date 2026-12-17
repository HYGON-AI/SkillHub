# CK Tile 编写与扩展手册

本节面向已经能构建海光 CK 的 C++ 开发者。两个完整的起点是 [固定形状 Multi-D](../assets/ck_multi_d.cpp) 和 [动态尺寸、行主序 B 的 GEMM](../assets/torch_rr/rr_gemm.cu)。它们采用不同的 Kernel 适配器，先按各自的 API 验证，再替换组件。

## 一、五层组合和约束

| 层 | 最小 MMAC 示例 | 改动时检查 |
|---|---|---|
| 1 分块 | TileGemmShape + GemmTilePartitioner | block、wave、warp tile 和迭代次数能否覆盖输出 |
| 2 访存与计算约定 | MmacTileGemmTraits + MmacUniversalGemmPipelineProblem | dtype、stride、padding、向量宽度、Repeat/Interleave |
| 3 主循环 | MmacUniversalGemmPipelineAgBgCrPolicy + MmacGemmPipelineAGmemBGmemCRegV1 | 全局访存、LDS 描述、A/B 片段与 MMAC 完全匹配 |
| 4 尾处理 | Default2DEpilogue 或 Default2DMultiDEpilogue | 逻辑 C 分布、旁路 D0/D1 和输出类型 |
| 5 发射 | GemmKernel 或 GemmMultiDKernel | 参数结构、支持条件、GridSize、BlockSize、流和静态 LDS |

对普通 Wave64 GEMM 令 `BM,BN,BK` 为 block tile，`WM,WN,WK` 为 wave 网格，`TM,TN,TK` 为 warp tile。规则分解的基本检查如下。特殊协作调度再对照各自的静态断言。

```text
NumWarps = WM * WN * WK
BlockSize = NumWarps * 64
repeatM = BM / (WM * TM)       必须为正整数
repeatN = BN / (WN * TN)       必须为正整数
KIterPerWarp = BK / TK         先检查能整除
TM = Impl::kM * MRepeat * MInterleave
TN = Impl::kN * NRepeat * NInterleave
TK = Impl::kK * kKIter
```

上面最后三行适用于 `WarpGemmAttributeMmacIterateK`。外层 repeat 与指令内的 Repeat/Interleave 是两个层级。包内固定示例 `128×128×32`，wave 网格 `4×1×1`，warp tile `32×64×32`，故 256 线程、repeatM=1、repeatN=2。若误写成 BN 必须等于 WN×TN，就会错误排除该配置。Host 端还应核对 `Kernel::BlockSize()` 的实际值。

## 二、新增 WarpGemmMmacDispatcher 特化

从 `include/ck_tile/ops/gemm/warp/` 开始搜索。以现有 FP16 WT32×64×32 为例，以下是复核已有特化的写法，可放在命名空间作用域。避免重复注册相同键。

```cpp
#include <type_traits>
#include "ck_tile/ops/gemm/warp/warp_mmac_gemm_dispatcher.hpp"
using Pick = ck_tile::impl::WarpGemmMmacDispatcher<
    ck_tile::half_t, ck_tile::half_t, float, 32,64,32, false, 2,1,1,4>;
using SelectedWarp = typename Pick::Type;
static_assert(std::is_class_v<SelectedWarp>);
```

1. 在 `warp_gemm_attribute_mmac_impl.hpp` 找底层类型 `WarpGemmAttributeMmacImplF16F16F32M16N16K16`，核对每 lane 两个输入向量各 4 个 FP16、4 个 FP32 累加槽。若无对应指令，先做 [指令探针](hardware.md)，不要只扩展宏条件。
2. 在 `warp_gemm_attribute_mmac.hpp` 复核 `WarpGemmAttributeMmacIterateK<Impl,2,1,1,4,2>`。M=16×2×1、N=16×1×4、K=16×2。若改 TransposeC，连同 C 的输入、输出分布和下游一起检查。
3. 在 `warp_mmac_gemm.hpp` 用 `WarpGemmImpl<Attribute>` 定义唯一别名。已有例是 `WarpGemmMmacF16F16F32_WT32x64x32_MR2NR1MI1NI4`。新别名的数字需与实际类型一致。
4. 在 `warp_mmac_gemm_dispatcher.hpp` 的 `ck_tile::impl` 为**尚不存在的键**加入 `template<> struct WarpGemmMmacDispatcher<...> { using Type = 新别名; };`。键的顺序为 A、B、C、TM、TN、TK、TransposeC、MR、NR、MI、NI，后面还可能有 SwizzleA 和 UseABScale。
5. 让 BlockGemm 的 Policy 用完全相同的参数查询。先只编一个实例，单 wave 通过后测一个 block、两个 N 块、K 尾块，再接入生成器、manifest、实例工厂与默认选择。检查最终符号确实引用了新类型。

### 可查的特化键

下表列出部分 TransposeC=false 且无额外特性开关的组合。类型存在只表示可查到模板键。不同版本要在 dispatcher 中复核。

| A / B → 累加 | TM × TN × TK | MR / NR / MI / NI |
|---|---|---|
| FP16、BF16 同类型 → FP32 | 16 × 16 × 16 或 16 × 16 × 32 | 1 / 1 / 1 / 1 |
| FP16 → FP32 | 32 × 64 × 32 | 2 / 1 / 1 / 4 或 2 / 4 / 1 / 1 |
| INT8 → INT32 | 16 × 16 × 32 | 1 / 1 / 1 / 1 |
| FP8 → FP32 | 16 × 32 × 32 | 1 / 2 / 1 / 1 |
| BF8 → FP32 | 32 × 64 × 32 | 2 / 1 / 1 / 4 或 2 / 4 / 1 / 1 |

**RowMajor B 常见误差**。NR=2、NI=1 和 NR=1、NI=2 产生同样的逻辑 N，却改变 B 片段与 C 槽的顺序。曾有 16×32×32 尝试在行主序 B 下使用 NI=2 出错。不要以整个 tile 的元素数相同为依据互换。先查目标 dtype 是否已有该特化，再用 `B[k,n]` 的列编码检查第 15、16、31 列以及下一块起点，分别转储 LDS 读结果和输出 C。

## 三、主循环选择与尾块

| 路径 | 首次实验 | 不可省略的检查 |
|---|---|---|
| MMAC Simple V1 | 用整块 FP16 重建基础数据流 | kPad 与实际可访问范围、RCR/RRR 及最终转换 |
| CompV3 | 小 K、单份 LDS 或驻留受限时先测 | 每块资源与热循环、末轮选择 |
| CompV4 | 有足够 K 循环时测试双 LDS 交替预取 | DoubleSmemBuffer、末轮奇偶、同时存活 LDS 容量 |
| Persistent TileLoop | 专家分布长尾或工作块需反复领取任务 | 领取顺序、各组长度、边界、工作区及跨任务状态 |
| WeightPreshuffle V2 | 权重可跨多次调用复用 | pack 顺序、尺度顺序、重排开销、缓存失效 |
| Fused Conv | 从已有 WASP 实现评估 MLS 或 TLS 搬运 | 架构、LDS swizzle、对齐、卷积窗口和所选 wrapper |

**区分热循环和合法性**。`BaseGemmPipelineAgBgCrCompV4` 的 PrefetchStages=2。双缓冲或 basic traits 的热循环判断为 loops>3，其他分支为 loops>2。奇数尾为 Three，偶数尾为 Two。3 轮没有进入某些热循环并不等于所有实现都拒绝该尺寸。通过该版本的 `BlockHasHotloop`、`GetBlockLoopTailNum` 和 `TailHandler` 产生编译期参数，再做 `IsSupportedArgument`。对 K 块数 1、2、3、4、5、6 与末块不足的输入分别验证。

**分组路径**。在 `19_grouped_gemm/instances/grouped_gemm_impl.hpp`，特定 CompV4 双缓冲配置检查最短 split 至少 2 轮，MLS 检查每个 split 至少 4 轮且为偶数。要考虑 PackedSize、K 分割取整及最后一段。非持久化入口有按第一组推导 hot/tail 的实现。对共用该特化的所有组检查相容性。若不同，按 hot/tail 分桶、选择能逐组处理的已验证实现或回退。持久化循环并不自动免除所有限制。

**小矩阵**。先估算 `Σ ceil(Mg/BM) × ceil(Ng/BN)` 个输出块。以 M=16、N=256 为例，128×128 仅产生 2 块，32×64 产生 4 块，16×32 产生 8 块。16×16、16×32、32×64 作为候选，先检查 block 级配置与向量宽度能否成立。用 M、N、K、组数、布局和实际 CU 数分档测量，避免只看 M×N。小块可能降低数据复用。阈值两侧和未命中路径都要回归。

## 四、FMHA 与多 GEMM 的中间数据

- 检查第一段 GEMM 的 raw C、`MakeCOutputBlockTile()` 或对应输出转换、softmax 后的 P、第二段 GEMM 的 A 片段。只在接口要求的阶段转换一次。将逻辑 P 与实际 thread buffer 分开比对。
- 若一个行标量向量无法按另一种 distribution 直接索引，可在 LDS 用 `[M,1]` 紧凑存储，再按逻辑 `[M,N]`、stride `[1,0]` 建只读广播视图，按输出分布加载。不能通过零步长视图让多个 lane 写同一位置。对广播维降低向量宽度或显式复制。跨 wave 写完后同步，复用前再核对最后一次读取。
- 需要 `Pᵀ·dO` 时，先试 TransposeC=false 产生正常逻辑输出，LDS 按 `[M,N]`、stride `[pitch,1]` 写入，按 `[N,M]`、stride `[1,pitch]` 取回。pitch 包含 padding。若有 swizzle，读视图还需组合原变换。核对与 K/V 预取缓冲的共享范围，特别是最后一次 PV 读取与下一轮 K 写入。
- 在 `WarpGemmAttributeMmacIterateKLitLts` 的 `CWarpDstrEncoding` 中，`Ps2RHss` 取 `sequence<1,2>` 才能匹配这一原始 C 分布。沿用基类 `sequence<2,1>` 会交换行列映射。这项调整也会影响由分布推导的归约跨度，原 `block_tile_reduce_sync` 可能使用错误的 lane 分组。在对应 FMHA 的 LitLts 布局，已完成 lane 内局部归约后，同一行由连续 16 lane 参与，可做 `for(int d=8; d; d>>=1) v = max(v, __shfl_xor(v,d,16));`。Basic 的相同行可能反而分散在步长 16 的 lane 上，需使用宽度 64 的 XOR 16 和 32。核对 `block_fmha_pipeline_reduce.hpp`。只在参与线程、值域及映射满足条件时替换。
- 出现 `WarpGemmImpl` 重定义时用编译器包含树定位 MFMA 与 MMAC 两条定义链。保留实际使用的一条，非必要的完整类型依赖改为前置声明。`fmha.hpp` 对反向头受 `CK_TILE_FMHA_ENABLE_BWD_HEADERS` 控制，现有 FMHA CMake 已为反向目标设置 `=1`。独立构建反向实例时检查实际编译命令，避免给所有前向目标全局加宏。
