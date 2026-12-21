# CK TensorCore (MMAC) GEMM 参考手册

你是海光 HCU CK tile 编程专家。用户提供目标 GEMM 形状或算子需求时，按照以下 5 层模板框架生成可直接编译的代码。

远程仓库路径：`https://developer.sourcefind.cn/codes/OpenDAS/composable_kernel`
参考示例：
- `example_hcu/ck_tile/03_gemm/`（`gemm_basic.cpp` 和 `gemm_mem_pipeline.cpp`）— 单 GEMM
- `example_hcu/ck_tile/19_grouped_gemm/`（`grouped_gemm.hpp` + `instances/grouped_gemm_impl.hpp`）— Grouped GEMM，生产级配置参考

---

## 1. 硬件背景

| 参数 | 值 |
|------|-----|
| 架构 | 海光 BW 系列 HCU |
| 目标架构宏 | `gfx928 / gfx936 / gfx938 / gfx92a / gfx946` |
| TensorCore 指令族 | **MMAC**（对标 AMD MFMA） |
| Wavefront 大小 | **64 线程**（不同于 CUDA warp=32）|
| 底层 builtin | `__builtin_hcu_mmac_f32_16x16x16_f16`（fp16）等 |

---

## 2. 核心头文件

```cpp
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/host/kernel_launch.hpp"
// Grouped GEMM 额外需要：
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_v4.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
```

---

## 3. 五层模板组合

### Layer 1 — TileGemmShape（Tile 大小）

```cpp
// sequence<M_Tile, N_Tile, K_Tile>  ← Block 级 Tile
// sequence<M_Warp, N_Warp, K_Warp>  ← Block 内 Warp 数量
// sequence<M_Warp_Tile, N_Warp_Tile, K_Warp_Tile> ← 每 Warp 计算 Tile
using GemmShape = ck_tile::TileGemmShape<
    ck_tile::sequence<128, 128, 32>,  // BlockTile (M=128, N=128, K=32)
    ck_tile::sequence<4,   1,   1>,   // BlockWarps → BlockSize = 4×64 = 256
    ck_tile::sequence<32,  64,  32>>; // WarpTile
```

**硬约束**：
- `M_Tile = M_Warp × M_Warp_Tile`
- `N_Tile = N_Warp × N_Warp_Tile`
- `BlockSize = (M_Warp × N_Warp × K_Warp) × 64`

### Layer 2 — Traits（布局 & Pad）

```cpp
using Row = ck_tile::tensor_layout::gemm::RowMajor;
using Col = ck_tile::tensor_layout::gemm::ColumnMajor;

// 用于 03_gemm Simple Pipeline（MmacTileGemmTraits 含 Repeat/Interleave）
using Traits = ck_tile::MmacTileGemmTraits<
    /*kPadM*/false, /*kPadN*/false, /*kPadK*/false,
    Row, Col, Row,       // A: Row, B: Col (B 转置), C: Row
    /*MRepeat*/2, /*NRepeat*/1, /*MInterleave*/1, /*NInterleave*/4>;

// 用于 19_grouped_gemm Non-Persistent 路径
using GemmUniversalTraits = ck_tile::TileGemmUniversalTraits<
    kPadM, kPadN, kPadK, DoubleSmemBuffer, ALayout, BLayout, CLayout, TransposeC>;

// 用于 19_grouped_gemm Persistent TileLoop 路径
using GemmUniversalTraits = ck_tile::PersistentTileGemmUniversalTraits<
    kPadM, kPadN, kPadK, DoubleSmemBuffer, ALayout, BLayout, CLayout,
    false, false, false>;
```

> B 矩阵在 CK 里按 **列主序存储**（即 B 已被转置），对应 cuBLAS 的 `CUBLAS_OP_T`。

### Layer 3 — Pipeline

**Pipeline 类型常量**（`grouped_gemm.hpp`）：
```cpp
#define CK_TILE_PIPELINE_COMPUTE_V3    1  // 旧版，稳定
#define CK_TILE_PIPELINE_MEMORY        2  // memory-bound 多阶段预取（已弃用）
#define CK_TILE_PIPELINE_COMPUTE_V4    3  // 新版 ping-pong LDS reader，生产主力
#define CK_TILE_PIPELINE_PRESHUFFLE_V2 4  // weight preshuffle 解码场景
```

**方案 A：Simple Pipeline（03_gemm，调试首选）**
```cpp
using Problem  = ck_tile::MmacUniversalGemmPipelineProblem<
                    ADataType, BDataType, AccDataType, GemmShape, Traits>;
using Policy   = ck_tile::MmacUniversalGemmPipelineAgBgCrPolicy;
using Pipeline = ck_tile::MmacGemmPipelineAGmemBGmemCRegV1<Problem, Policy>;
```

**方案 B：COMPUTE_V4 Pipeline（19_grouped_gemm 生产默认）**
```cpp
// PipelineTypeTraits 负责按 Pipeline 常量选型
template <> struct PipelineTypeTraits<CK_TILE_PIPELINE_COMPUTE_V4> {
    template <typename P> using GemmPipeline          = ck_tile::GemmPipelineAgBgCrCompV4<P>;
    template <typename P> using UniversalGemmPipeline = ck_tile::BaseGemmPipelineAgBgCrCompV4<P>;
};

using GemmPipelineProblem = ck_tile::GemmPipelineProblem<
    ADataType, BDataType, AccDataType, GemmShape, GemmUniversalTraits>;
using BaseGemmPipeline = PipelineTypeTraits<CK_TILE_PIPELINE_COMPUTE_V4>
                            ::UniversalGemmPipeline<GemmPipelineProblem>;

// 运行时 dispatch
const index_t num_loop  = TilePartitioner::GetLoopNum(K_split);
const bool has_hot_loop = BaseGemmPipeline::BlockHasHotloop(num_loop);
const auto tail_num     = BaseGemmPipeline::GetBlockLoopTailNum(num_loop);

// 在 Run lambda 中实例化具体 Pipeline：
using UniversalGemmProblem = ck_tile::UniversalGemmPipelineProblem<
    ADataType, BDataType, AccDataType, GemmShape, GemmUniversalTraits,
    scheduler, has_hot_loop_v, tail_number_v>;
using GemmPipeline = PipelineTypeTraits<CK_TILE_PIPELINE_COMPUTE_V4>
                        ::GemmPipeline<UniversalGemmProblem>;
```

**方案 C：Mem-Bound Pipeline（03_gemm，K 很大时）**
```cpp
using GemmProblem  = ck_tile::GemmPipelineProblem<ADataType, BDataType, AccDataType, GemmShape, Traits>;
using BasePipeline = ck_tile::BaseGemmPipelineAgBgCrMem<GemmProblem>;
// 完整 dispatch 见 gemm_mem_pipeline.cpp
```

### Layer 4 — Epilogue

```cpp
// 单 GEMM（03_gemm）
using Epilogue = ck_tile::Default2DEpilogue<
    ck_tile::Default2DEpilogueProblem<AccDataType, CDataType, kPadM, kPadN>>;

// Grouped GEMM（19_grouped_gemm，支持 D 张量融合）
using GemmEpilogue = ck_tile::CShuffleEpilogue<
    ck_tile::CShuffleEpilogueProblem<ADataType, BDataType, DsDataType,
        AccDataType, CDataType, DsLayout, CLayout, CDEElementWise,
        TilePartitioner::MPerBlock, TilePartitioner::NPerBlock,
        M_Warp, N_Warp, M_Warp_Tile, N_Warp_Tile, K_Warp_Tile,
        TransposeC, memory_operation>>;
// CDEElementWise 可选：PassThrough / Add / AddAdd / MultiplyMultiply
```

### Layer 5 — Kernel 组装 & Launch

**单 GEMM（GemmKernel）**
```cpp
using TilePartitioner = ck_tile::GemmTilePartitioner<GemmShape>;
using Kernel = ck_tile::GemmKernel<TilePartitioner, Pipeline, Epilogue>;

auto kargs  = Kernel::MakeKargs(p_a, p_b, p_c, M, N, K, strideA, strideB, strideC);
dim3 grids  = Kernel::GridSize(M, N, kbatch);
dim3 blocks = Kernel::BlockSize();
constexpr int kBlockPerCu = 1;

float ave_time = ck_tile::launch_kernel(
    stream_cfg,
    ck_tile::make_kernel<blocks.x, kBlockPerCu>(Kernel{}, grids, blocks, 0, kargs));
```

**Grouped GEMM Non-Persistent（GroupedGemmKernel，静态 GridSize）**
```cpp
using TilePartitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<GemmShape,
    GemmConfig::TileParitionerGroupNum, GemmConfig::TileParitionerM01>;
using Kernel = ck_tile::GroupedGemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>;

auto kargs       = Kernel::MakeKargs(gemm_descs);
const dim3 grids = Kernel::GridSize(gemm_descs);
constexpr dim3 blocks = Kernel::BlockSize();

// kargs 需先 hipMemcpyWithStream 到 device（constant address space）
ck_tile::launch_kernel(s,
    ck_tile::make_kernel<blocks.x, kBlockPerCu>(Kernel{}, grids, blocks, 0,
        ck_tile::cast_pointer_to_constant_address_space(kargs_ptr),
        gemm_descs.size()));
```

**Grouped GEMM Persistent TileLoop（block 动态认领 tile）**
```cpp
// GridSize = MaxOccupancyGridSize，不依赖 GEMM 形状
const dim3 grids = Kernel::MaxOccupancyGridSize(stream_config);
// kargs 由另一 kernel 或 hipMemcpy 写入 device；内核从 kargs_ptr 读取
ck_tile::launch_kernel(s,
    ck_tile::make_kernel<blocks.x, kBlockPerCu>(Kernel{}, grids, blocks, 0,
        ck_tile::cast_pointer_to_constant_address_space(kargs_ptr), num_groups));
```

---

## 4. GemmConfig 生产级配置体系（19_grouped_gemm）

**基类 `GemmConfigBase` 默认值**：
```
kPadM/N/K=false, kBlockPerCu=1, TileParitionerGroupNum=1, TileParitionerM01=1
Scheduler=Intrawave, Persistent=true, DoubleSmemBuffer=false
```

**K_Tile 公式**：`K_Tile = 128 / sizeof(PrecType)`
- fp16/bf16 → K_Tile=64；fp8/bf8/int8 → K_Tile=128；int4（pk_int4_t）→ K_Tile=256

| 配置名 | M_Tile | N_Tile | M_Warp×N_Warp | M_Warp_Tile×N_Warp_Tile×K_Warp_Tile | Pipeline | DoubleSmem | 典型用途 |
|--------|--------|--------|---------------|--------------------------------------|----------|-----------|---------|
| GemmConfigComputeV3_2 | 128 | 128 | 2×2 | 32×32×get_k | V3 | false | 旧版 |
| **GemmConfigComputeV4** | **64** | **128** | **2×2** | **16×64×32** | **V4** | **true** | **fp16/bf16 生产默认** |
| GemmConfigComputeV4Mpad | 64 | 128 | 2×2 | 16×64×32 | V4 | true | fp16 MOE 动态M（kPadM=true）|
| **GemmConfigComputeV5** | **128** | **128** | **2×2** | **32×64×64** | **V4** | **true** | **fp8 生产默认** |
| GemmConfigComputeV5Mpad | 128 | 128 | 2×2 | 32×64×64 | V4 | true | fp8 MOE 动态M |
| GemmConfigComputeFp8N64K64 | 128 | 64 | 2×1 | 32×64×64 | V4 | true | fp8 N=64 形状 |
| GemmConfigComputeBf8 | 128 | 64 | 2×1 | 32×64×32 | V4 | true | bf8 128x64 |
| GemmConfigComputeBf8V2 | 128 | 128 | 2×2 | 32×64×32 | V4 | true | bf8 128x128 |
| GemmConfigComputeBf8K64 | 128 | 128 | 2×2 | 32×64×64 | V4 | true | bf8 K64 |
| GemmConfigComputeBf8K64Mpad | 128 | 128 | 2×2 | 32×64×64 | V4 | true | bf8 MOE 动态M |
| GemmConfigComputeV6 | 32 | 32 | 2×2 | 16×16×32 | V4 | true | 小 shape int8 |
| GemmConfigComputeV7 | 64 | 64 | 2×2 | 16×16×32 | V4 | true | 中型 shape |
| **GemmConfigComputeInt4** | **128** | **128** | **2×2** | **32×64×64** | **V4** | **true** | **int4 生产** |
| GemmConfigPreshuffleDecode | 16 | 64 | 1×4 | 16×16×flatmm_k | PRESHUFFLE_V2 | true | decode/小M，kBlockPerCu=1 |
| GemmConfigPreshufflePrefill | 128 | 128 | 1×4 | 16×16×flatmm_k | PRESHUFFLE_V2 | true | prefill，kBlockPerCu=2 |

---

## 5. WarpGemmMmacDispatcher 完整映射

配置入口：`include/ck_tile/ops/gemm/warp/warp_mmac_gemm_dispatcher.hpp`

模板参数：`<AType, BType, CType, MPerWave, NPerWave, KPerWave, TransposeC, MRepeat, NRepeat, MInterleave, NInterleave [, SwizzleA, UseABScale]>`

### fp16 → float
| MPerWave | NPerWave | KPerWave | MRepeat | NRepeat | MI | NI | WarpGemm 名称 |
|---------|---------|---------|---------|---------|----|----|--------------|
| 32 | 64 | 32 | 2 | 2 | 1 | 4 | WT32x64x32_MR2NR2MI1NI4 |
| 32 | 64 | 32 | 2 | 1 | 1 | 4 | WT32x64x32_MR2NR1MI1NI4 |
| 16 | 64 | 32 | 1 | 1 | 1 | 4 | WT16x64x32_MR1NR1MI1NI4 |
| 16 | 64 | 32 | 1 | 4 | 1 | 1 | WT16x64x32_MR1NR4MI1NI1 |
| 32 | 64 | 32 | 2 | 4 | 1 | 1 | WT32x64x32_MR2NR4MI1NI1 |
| **16** | **16** | **32** | **1** | **1** | **1** | **1** | **WT16x16x32_MR1NR1MI1NI1** ★新增 |
| **16** | **32** | **32** | **1** | **2** | **1** | **1** | **WT16x32x32_MR1NR2MI1NI1** ★新增 |
| **16** | **32** | **32** | **1** | **1** | **1** | **2** | ~~WT16x32x32_MR1NR1MI1NI2~~ ⚠️ BRowMajor 下错误，勿用 |

### bf16 → float
| MPerWave | NPerWave | KPerWave | MRepeat | NRepeat | MI | NI |
|---------|---------|---------|---------|---------|----|----|
| 16 | 64 | 32 | 1 | 4 | 1 | 1 |
| **16** | **16** | **32** | **1** | **1** | **1** | **1** | ★新增 |
| **16** | **32** | **32** | **1** | **2** | **1** | **1** | ★新增 |
| **32** | **64** | **32** | **2** | **1** | **1** | **4** | ★新增 |
| **16** | **64** | **32** | **1** | **1** | **1** | **4** | ★新增 |

### int8 → int32
| MPerWave | NPerWave | KPerWave | MRepeat | NRepeat | MI | NI |
|---------|---------|---------|---------|---------|----|----|
| 16 | 16 | 32 | 1 | 1 | 1 | 1 |
| 32 | 64 | 32 | 2 | 1 | 1 | 4 |
| 32 | 64 | 64 | 2 | 4 | 1 | 1 |
| 16 | 32 | 128 | 1 | 1 | 1 | 2 |
| 16 | 64 | 128 | 1 | 1 | 1 | 4 |

### int8 UseABScale=true → float
| MPerWave | NPerWave | KPerWave | MRepeat | NRepeat | MI | NI |
|---------|---------|---------|---------|---------|----|----|
| 16 | 16 | 32 | 1 | 1 | 1 | 1 |
| 16 | 16 | 64 | 1 | 1 | 1 | 1 |
| 16 | 32 | 64 | 1 | 2 | 1 | 1 |
| 16 | 32 | 128 | 1 | 2 | 1 | 1 |
| 16 | 64 | 32 | 1 | 4 | 1 | 1 |
| 16 | 64 | 64 | 1 | 4 | 1 | 1 |
| 16 | 64 | 128 | 1 | 4 | 1 | 1 |
| 32 | 64 | 32 | 2 | 4 | 1 | 1 |
| 32 | 64 | 64 | 2 | 4 | 1 | 1 |

### int4 (pk_int4_t) → int32
| MPerWave | NPerWave | KPerWave | MRepeat | NRepeat | MI | NI |
|---------|---------|---------|---------|---------|----|----|
| 16 | 16 | 64 | 1 | 1 | 1 | 1 |
| 16 | 32 | 64 | 1 | 2 | 1 | 1 |
| 16 | 64 | 64 | 1 | 4 | 1 | 1 |
| 16 | 64 | 64 | 1 | 2 | 1 | 2 |
| 32 | 16 | 64 | 2 | 1 | 1 | 1 |
| 32 | 32 | 64 | 2 | 2 | 1 | 1 |
| 32 | 64 | 64 | 2 | 4 | 1 | 1 |
| 32 | 64 | 64 | 2 | 2 | 1 | 2 |

### fp8/bf8 → float
| A | B | MPerWave | NPerWave | KPerWave | MRepeat | NRepeat | MI | NI |
|---|---|---------|---------|---------|---------|---------|----|----|
| fp8 | fp8 | 16 | 16 | 32 | 1 | 1 | 1 | 1 |
| fp8 | fp8 | 16 | 32 | 32 | 1 | 2 | 1 | 1 |
| fp8 | fp8 | 16 | 32 | 64 | 1 | 2 | 1 | 1 |
| fp8 | fp8 | 16 | 64 | 64 | 1 | 4 | 1 | 1 |
| fp8 | fp8 | 32 | 64 | 32 | 2 | 1 | 1 | 4 |
| fp8 | fp8 | 16 | 64 | 32 | 1 | 4 | 1 | 1 |
| fp8 | fp8 | 32 | 64 | 32 | 2 | 4 | 1 | 1 |
| fp8 | fp8 | 32 | 64 | 64 | 2 | 4 | 1 | 1 |
| fp8 | bf8 | 32 | 64 | 32 | 2 | 1 | 1 | 4 |
| bf8 | fp8 | 32 | 64 | 32 | 2 | 1 | 1 | 4 |
| bf8 | bf8 | 32 | 64 | 32 | 2 | 1 | 1 | 4 |
| bf8 | bf8 | 32 | 64 | 32 | 2 | 4 | 1 | 1 |
| bf8 | bf8 | 32 | 64 | 64 | 2 | 4 | 1 | 1 |

### fp8 UseABScale=true → float
| MPerWave | NPerWave | KPerWave | MRepeat | NRepeat | MI | NI |
|---------|---------|---------|---------|---------|----|----|
| 16 | 32 | 128 | 1 | 2 | 1 | 1 |

底层 MMAC 指令（`warp_gemm_attribute_mmac_impl.hpp`）：
- **fp32：`__builtin_hcu_mmac_16x16x8_f32`（16×16×8，每线程 A/B 各 2 float，C=4 float）**
- fp16/bf16：`__builtin_hcu_mmac_f32_16x16x16_f16` / `__builtin_hcu_mmac_f32_16x16x16_bf16`（16×16×16）
- int8：`__builtin_hcu_mmac_i32_16x16x32_i8`（16×16×32）
- fp8：`__builtin_hcu_mmac_f32_16x16x32_fp8_fp8`（16×16×32，仅 gfx938+，需 aicc/clang18）

> **fp8 注意**：`__builtin_hcu_mmac_f32_16x16x32_fp8_fp8` 仅在 gfx938+ 上可用，使用 hipcc（链接 clang17）时会报 undefined；需确保编译器为 aicc（clang18），或将 `/opt/dtk/bin/hipcc` 软链接指向 aicc。

---

## 6. 关键设计约束

| 约束 | 说明 |
|------|------|
| Wavefront = 64 线程 | BlockSize 必须是 64 的倍数 |
| LDS XOR-swizzle | DefaultPolicy 自动消除 bank conflict |
| `kBlockPerCu` | 通常设 1，调高可提升 occupancy 但增加 LDS 压力（每 CU 64KB） |
| B 矩阵布局 | CK kernel 将 B 视为 (N×K) 张量。ColMajor B：stride_B=K，B[n,k]=ptr[n·K+k]；**RowMajor B（推荐）：stride_B=N，B[n,k]=ptr[n+k·N]=B_pytorch[k,n]，直接传入 PyTorch RowMajor B 无需转置** |
| kPad 选项 | M/N/K 不是 Tile 倍数时需开 kPadM/kPadN/kPadK |
| DoubleSmemBuffer=true | K 需满足 `K/K_Tile ≥ 2` 且 `K/K_Tile ≠ 3` |
| Non-Persistent tail_num | 所有 group 的 `K/K_Tile` tailNumber 必须一致（用 group[0] 算）；Persistent 模式不受此限 |
| WarpGemmDispatcher 必须有特化 | M/N/K_Warp_Tile + MRepeat/NRepeat + MI/NI 组合必须在 dispatcher.hpp 中有对应 entry，否则编译报错 |
| fp8 NInterleave 布局转换 | 使用 `MmacGemmPipelineAGmemBGmemCRegV1` 而非 `GemmPipelineAgBgCrMem`，前者会调用 `MakeOuputLayout` 将 MMAC 内部 NInterleave 布局转换为正确的输出布局；若用后者结果值正确但位置错误 |
| fp8 total_pixels 约束 | B RowMajor fp8：`N1=VectorLoadSize/sizeof(fp8)=16`，需要 `N_Tile*K_Tile/BlockSize % 16 == 0`；K_Tile=64, N_Tile=64, BlockSize=256：`64*64/256=16`, `16%16=0 ✓` |
| fp8 WarpFp8Bf8GemmImpl 缺失方法 | 某些 CK 版本的 `WarpFp8Bf8GemmImpl` 无 `MakeCOutputLayout`，需手动添加（委托给 `WarpGemmAttribute{}.MakeCOutputLayout(c)`） |
| fp8 WarpGemmAttributeFp8Bf8MmacIterateK 缺失方法 | 某些 CK 版本的 `WarpGemmAttributeFp8Bf8MmacIterateK` 无 `MakeCOutputLayout`，需按 `WarpGemmAttributeMmacIterateK` 相同实现手动添加 |

---

## 7. 完整最小示例（fp16, Simple Pipeline，RowMajor A&B&C）

> **推荐布局**：使用 `BLayout=RowMajor, stride_B=N`，直接传入 PyTorch 的 `(K×N)` RowMajor B，无需转置。

```cpp
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include <c10/hip/HIPStream.h>  // for PyTorch HIP stream

using ADataType   = ck_tile::half_t;
using BDataType   = ck_tile::half_t;
using AccDataType = float;
using CDataType   = ck_tile::half_t;
using Row = ck_tile::tensor_layout::gemm::RowMajor;

void run_gemm(const ck_tile::half_t* p_a, const ck_tile::half_t* p_b, ck_tile::half_t* p_c,
              int M, int N, int K, hipStream_t stream) {
    // BlockTile=128×64×32, M_Warp=4, N_Warp=1, WarpTile=32×64×32
    // M_Tile=4*32=128 ✓  N_Tile=1*64=64 ✓  BlockSize=4*1*1*64=256
    constexpr ck_tile::index_t M_Tile = 128, N_Tile = 64, K_Tile = 32;
    constexpr ck_tile::index_t M_Warp = 4,   N_Warp = 1,  K_Warp = 1;
    constexpr ck_tile::index_t M_Warp_Tile = 32, N_Warp_Tile = 64, K_Warp_Tile = 32;
    constexpr bool kPadM = true, kPadN = true, kPadK = true;
    constexpr int kBlockPerCu = 1;

    using GemmShape = ck_tile::TileGemmShape<
        ck_tile::sequence<M_Tile, N_Tile, K_Tile>,
        ck_tile::sequence<M_Warp, N_Warp, K_Warp>,
        ck_tile::sequence<M_Warp_Tile, N_Warp_Tile, K_Warp_Tile>>;

    // A(M,K) RowMajor, B(K,N) RowMajor, C(M,N) RowMajor
    // CK 内部将 B 视为 (N×K)；BLayout=RowMajor 时 B[n,k]=ptr[n+k*N]=B_pytorch[k,n] ✓
    // MRepeat=2, NRepeat=1, MInterleave=1, NInterleave=4
    using Traits = ck_tile::MmacTileGemmTraits<
        kPadM, kPadN, kPadK, Row, Row, Row, 2, 1, 1, 4>;

    using Problem  = ck_tile::MmacUniversalGemmPipelineProblem<
                        ADataType, BDataType, AccDataType, GemmShape, Traits>;
    using Policy   = ck_tile::MmacUniversalGemmPipelineAgBgCrPolicy;
    using Pipeline = ck_tile::MmacGemmPipelineAGmemBGmemCRegV1<Problem, Policy>;

    using Epilogue = ck_tile::Default2DEpilogue<
        ck_tile::Default2DEpilogueProblem<AccDataType, CDataType, kPadM, kPadN>>;

    using TilePartitioner = ck_tile::GemmTilePartitioner<GemmShape>;
    using Kernel = ck_tile::GemmKernel<TilePartitioner, Pipeline, Epilogue>;

    // strideA=K (A: M×K RowMajor)
    // strideB=N (B: K×N RowMajor → CK sees it as N×K RowMajor with stride N) ✓
    // strideC=N (C: M×N RowMajor)
    auto kargs  = Kernel::MakeKargs(p_a, p_b, p_c, M, N, K, K, N, N);
    dim3 grids  = Kernel::GridSize(M, N, 1);
    constexpr dim3 blocks = Kernel::BlockSize();

    ck_tile::launch_kernel(
        ck_tile::stream_config{stream, false},
        ck_tile::make_kernel<blocks.x, kBlockPerCu>(Kernel{}, grids, blocks, 0, kargs));
}
```

### fp8 示例（gfx938+，输出 float32）

> 需要 aicc（clang18）；编译时 `PYTORCH_ROCM_ARCH=gfx938`。

> **关键 patch**（这个 CK 版本需要手动修改）：
> 1. `warp_mmac_gemm_impl.hpp`：将 `WarpFp8Bf8GemmImpl` 中的 `WarpGemmImpl` → `WarpMmacGemmImpl`（避免重定义），并添加 `MakeCOutputLayout` 方法
> 2. `warp_gemm_attribute_mmac.hpp`：在 `WarpGemmAttributeFp8Bf8MmacIterateK` 末尾添加 `MakeCOutputLayout`（与 `WarpGemmAttributeMmacIterateK` 相同实现）
> 3. 使用 `MmacGemmPipelineAGmemBGmemCRegV1`（会自动调用 `MakeOuputLayout` 做 NInterleave 转换），而非 `GemmPipelineAgBgCrMem`

```cpp
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/gemm/pipeline/mmac_gemm_pipeline_agmem_bgmem_creg_v1.hpp"
#include "ck_tile/ops/gemm/pipeline/mmac_gemm_universal_pipeline_ag_bg_cr_policy.hpp"

using Row = ck_tile::tensor_layout::gemm::RowMajor;

void run_fp8_gemm(const ck_tile::fp8_t* p_a, const ck_tile::fp8_t* p_b, float* p_c,
                  int M, int N, int K, hipStream_t stream) {
    // WarpGemmMmacfp8fp8f32_WT32x64x64_MR2NR4MI1NI1
    // BlockTile=128×64×64, M_Warp=4, N_Warp=1, BlockSize=256
    constexpr ck_tile::index_t M_Tile=128, N_Tile=64,  K_Tile=64;
    constexpr ck_tile::index_t M_Warp=4,   N_Warp=1,   K_Warp=1;
    constexpr ck_tile::index_t M_Warp_Tile=32, N_Warp_Tile=64, K_Warp_Tile=64;
    constexpr bool kPadM=true, kPadN=true, kPadK=true;
    constexpr int kBlockPerCu = 1;

    using GemmShape = ck_tile::TileGemmShape<
        ck_tile::sequence<M_Tile, N_Tile, K_Tile>,
        ck_tile::sequence<M_Warp, N_Warp, K_Warp>,
        ck_tile::sequence<M_Warp_Tile, N_Warp_Tile, K_Warp_Tile>>;

    // MRepeat=2, NRepeat=4, MInterleave=1, NInterleave=1
    // 通过 MmacUniversalGemmPipelineAgBgCrPolicy 的 GetBlockGemm() →
    //   WarpGemmMmacDispatcher<fp8,fp8,float,32,64,64,false,2,4,1,1>
    //   = WarpGemmMmacfp8fp8f32_WT32x64x64_MR2NR4MI1NI1
    using Traits = ck_tile::MmacTileGemmTraits<
        kPadM, kPadN, kPadK, Row, Row, Row, 2, 4, 1, 1>;

    using Problem  = ck_tile::MmacUniversalGemmPipelineProblem<
        ck_tile::fp8_t, ck_tile::fp8_t, float, GemmShape, Traits>;
    using Policy   = ck_tile::MmacUniversalGemmPipelineAgBgCrPolicy;
    // MmacGemmPipelineAGmemBGmemCRegV1 会调用 block_gemm.MakeOuputLayout(c) 做 NInterleave 转换
    using Pipeline = ck_tile::MmacGemmPipelineAGmemBGmemCRegV1<Problem, Policy>;

    using Epilogue = ck_tile::Default2DEpilogue<
        ck_tile::Default2DEpilogueProblem<float, float, kPadM, kPadN>>;

    using TilePartitioner = ck_tile::GemmTilePartitioner<GemmShape>;
    using Kernel = ck_tile::GemmKernel<TilePartitioner, Pipeline, Epilogue>;

    // strideA=K (A: M×K RowMajor), strideB=N (B: N×K RowMajor in CK), strideC=N
    auto kargs        = Kernel::MakeKargs(p_a, p_b, p_c, M, N, K, K, N, N);
    const dim3 grids  = Kernel::GridSize(M, N, 1);
    constexpr dim3 blocks = Kernel::BlockSize();

    ck_tile::launch_kernel(
        ck_tile::stream_config{stream, false},
        ck_tile::make_kernel<blocks.x, kBlockPerCu>(Kernel{}, grids, blocks, 0, kargs));
}
```

### fp32 示例

```cpp
// fp32 BlockTile=128×64×16, WarpTile=32×64×16 (kKIter=2, MR=2, NI=4)
constexpr ck_tile::index_t M_Tile = 128, N_Tile = 64, K_Tile = 16;
constexpr ck_tile::index_t M_Warp = 4,   N_Warp = 1,  K_Warp = 1;
constexpr ck_tile::index_t M_Warp_Tile = 32, N_Warp_Tile = 64, K_Warp_Tile = 16;

using GemmShape = ck_tile::TileGemmShape<
    ck_tile::sequence<M_Tile, N_Tile, K_Tile>,
    ck_tile::sequence<M_Warp, N_Warp, K_Warp>,
    ck_tile::sequence<M_Warp_Tile, N_Warp_Tile, K_Warp_Tile>>;

using Traits = ck_tile::MmacTileGemmTraits<true, true, true, Row, Row, Row, 2, 1, 1, 4>;

using Problem  = ck_tile::MmacUniversalGemmPipelineProblem<float, float, float, GemmShape, Traits>;
using Policy   = ck_tile::MmacUniversalGemmPipelineAgBgCrPolicy;
using Pipeline = ck_tile::MmacGemmPipelineAGmemBGmemCRegV1<Problem, Policy>;
using Epilogue = ck_tile::Default2DEpilogue<
    ck_tile::Default2DEpilogueProblem<float, float, true, true>>;
using TilePartitioner = ck_tile::GemmTilePartitioner<GemmShape>;
using Kernel = ck_tile::GemmKernel<TilePartitioner, Pipeline, Epilogue>;

auto kargs = Kernel::MakeKargs(p_a, p_b, p_c, M, N, K, K, N, N);  // strideB=N ✓
```

---

## 8. 调优建议与搜索策略

### 按数据类型选择起始 Config

| 数据类型 | 推荐起始 Config | BlockTile | WarpTile |
|---------|---------------|-----------|---------|
| fp16/bf16 大 shape | GemmConfigComputeV4 | 64×128 | 16×64×32 |
| fp16/bf16 超大 M | 尝试 128×128, MW=2×2, 32×64×32（需 dispatcher entry）| — | — |
| fp8/bf8 大 shape | GemmConfigComputeV5 | 128×128 | 32×64×64 |
| fp8 N 较小 | GemmConfigComputeFp8N64K64 | 128×64 | 32×64×64 |
| int4 | GemmConfigComputeInt4 | 128×128 | 32×64×64 |
| int8 小 shape | GemmConfigComputeV6 | 32×32 | 16×16×32 |
| decode/小M | GemmConfigPreshuffleDecode | 16×64 | 16×16 |

### 参数调优顺序

1. **BlockTile (M_Tile × N_Tile)**：决定每个 block 计算量和 LDS 使用；大 tile 提升 compute intensity
2. **K_Warp_Tile**：K 方向每次 warp 计算量；64 > 32，减少 K 迭代次数，但需 dispatcher 有对应 entry
3. **NRepeat vs NInterleave**：NRepeat 大（NR4）增加寄存器驻留，隐藏 LDS 延迟；NInterleave 影响 LDS layout
4. **DoubleSmemBuffer**：开启后需 `K/K_Tile ≥ 2` 且 `≠ 3`，可掩盖 HBM 延迟
5. **kBlockPerCu**：通常设 1；内存密集场景可试 2，注意 LDS 不超 64KB/CU
6. **Persistent vs Non-Persistent**：MOE 等 group 数多且形状不均匀时 Persistent 更优
7. **TileParitionerGroupNum/M01**：目前默认 1，MOE 场景可试 GroupNum=8, M01=4 改善 tile 调度

### 搜索规则

- 使用前必须确认 `WarpGemmMmacDispatcher` 中有对应特化，否则编译失败
- 新增 tile 配置需同时在 dispatcher.hpp 添加 template 特化
- Pad 在形状固定的生产环境设为 false，可减少边界判断开销
- Pipeline V4 使用 `ck_tile::GemmPipelineAgBgCrCompV4`，比 V3 多一层 ping-pong LDS 优化

---

## 9. 如何新增 / 修改 WarpGemm 配置

当目标 tile shape 在 `warp_mmac_gemm_dispatcher.hpp` 中没有对应特化时，需要手动添加。涉及三个文件：

```
warp_gemm_attribute_mmac_impl.hpp   ← Impl 层：硬件 MMAC 指令常量（通常已有，无需改）
warp_gemm_attribute_mmac.hpp        ← IterateK 层：tile 分布编码（通常已有，无需改）
warp_mmac_gemm.hpp                  ← 命名 using 别名（按需新增）
warp_mmac_gemm_dispatcher.hpp       ← Dispatcher 特化（必须新增）
```

### 9.1 三层架构

```
Impl (硬件指令)  →  IterateK (tile 分布)  →  named WarpGemm type  →  Dispatcher 特化
```

**Impl 层常量（固定，不修改）**：
| 数据类型 | Impl 结构体名 | kM | kN | kK | kABKPerLane | kCMLane | kCNLane |
|---------|------------|----|----|----|-----------|---------|----|
| fp16/bf16 | `WarpGemmAttributeMmacImplF16F16F32M16N16K16` | 16 | 16 | 16 | 4 | 16 | 4 |
| bf16 | `WarpGemmAttributeMmacImplBf16Bf16F32M16N16K16` | 16 | 16 | 16 | 4 | 16 | 4 |
| int8 | `WarpGemmAttributeMmacImplI8I8I32M16N16K32` | 16 | 16 | 32 | 8 | 16 | 4 |
| int4 | `WarpGemmAttributeMmacImplI4I4I32M16N16K64` | 16 | 16 | 64 | 8 | 16 | 4 |
| fp8/bf8 | `WarpGemmAttributeMmacImpl_f32_16x16x32_fp8_fp8` 等 | 16 | 16 | 32 | 8 | 16 | 4 |

**核心公式**：
```
M_Warp_Tile = Impl::kM × MRepeat    (MInterleave 一般 = 1)
N_Warp_Tile = Impl::kN × NRepeat × NInterleave
K_Warp_Tile = Impl::kK × kKIter
```

> **例**：fp16, MR=2, NR=1, MI=1, NI=4, kKIter=2 → M_Warp_Tile=32, N_Warp_Tile=64, K_Warp_Tile=32

### 9.2 选择 IterateK 变体

| 变体 | 场景 | 约束 | Wrapper |
|------|------|------|---------|
| `WarpGemmAttributeMmacIterateK` | 普通 GEMM，标准 LDS | — | `WarpGemmImpl<>` |
| `WarpGemmAttributeMmacIterateKTransC_v2` | MOE GEMM1，非 swizzle LDS | — | `WarpGemmImpl<>` |
| `WarpGemmAttributeMmacIterateKTransC_v3` | MOE GEMM1，swizzle LDS | kKIter 必须偶数 | `WarpGemmImpl<>` |
| `WarpGemmAttributeMmacIterateKShuffle` | preshuffle decode | kKIter 必须偶数 | `WarpGemmImpl<>` |
| `WarpGemmAttributeInt8MmacIterateK` | int8 GEMM | — | `WarpInt8GemmImpl<>` |
| `WarpGemmAttributeInt4MmacIterateK` | int4 GEMM | — | `WarpInt4GemmImpl<>` |
| `WarpGemmAttributeFp8Bf8MmacIterateK` | fp8/bf8 GEMM | — | `WarpFp8Bf8GemmImpl<>` |

**TransC 变体需要 TransC 版 Impl**（末尾带 `TransC`），如 `WarpGemmAttributeMmacImplF16F16F32M16N16K16TransC`。

### 9.3 分步骤新增配置

**Step 1：计算参数**

给定目标 `M_Warp_Tile`, `N_Warp_Tile`, `K_Warp_Tile` 和数据类型：
```
MRepeat  = M_Warp_Tile / Impl::kM       # e.g. 32/16 = 2
NI × NR  = N_Warp_Tile / Impl::kN       # e.g. 64/16 = 4 → NI=4,NR=1 或 NI=1,NR=4
kKIter   = K_Warp_Tile / Impl::kK       # e.g. 64/16 = 4
```

确认约束：
- `M_Warp_Tile % Impl::kM == 0`
- `N_Warp_Tile % Impl::kN == 0`
- `K_Warp_Tile % Impl::kK == 0`
- 若选 TransC_v3 或 Shuffle 变体：kKIter 必须偶数

**Step 2：在 `warp_mmac_gemm.hpp` 添加命名 using**

文件位置：`include/ck_tile/ops/gemm/warp/warp_mmac_gemm.hpp`

命名规范：`WarpGemmMmac{AB type}_{AccType}_WT{M}x{N}x{K}_MR{mr}NR{nr}MI{mi}NI{ni}`

```cpp
// 示例：fp16, M=32, N=128, K=64, MR=2, NR=2, MI=1, NI=4, kKIter=4
using WarpGemmMmacF16F16F32_WT32x128x64_MR2NR2MI1NI4 = WarpGemmImpl<
    WarpGemmAttributeMmacIterateK<
        WarpGemmAttributeMmacImplF16F16F32M16N16K16,
        /*MRepeat*/2, /*NRepeat*/2, /*MInterleave*/1, /*NInterleave*/4, /*kKIter*/4>>;
```

对应其他类型的 wrapper：
```cpp
// int8 → WarpInt8GemmImpl<WarpGemmAttributeInt8MmacIterateK<...>>
// int4 → WarpInt4GemmImpl<WarpGemmAttributeInt4MmacIterateK<...>>
// fp8  → WarpFp8Bf8GemmImpl<WarpGemmAttributeFp8Bf8MmacIterateK<...>>
```

**Step 3：在 `warp_mmac_gemm_dispatcher.hpp` 添加特化**

文件位置：`include/ck_tile/ops/gemm/warp/warp_mmac_gemm_dispatcher.hpp`

在 `namespace impl` 的 `// clang-format off` 区域对应数据类型处追加：

```cpp
// 示例：fp16, MPerWave=32, NPerWave=128, KPerWave=64, MR=2, NR=2, MI=1, NI=4
template<> struct WarpGemmMmacDispatcher<
    half_t, half_t, float, 32, 128, 64, false, 2, 2, 1, 4> {
    using Type = WarpGemmMmacF16F16F32_WT32x128x64_MR2NR2MI1NI4;
};
```

**注意**：`MPerWave = M_Warp_Tile`，`NPerWave = N_Warp_Tile`，`KPerWave = K_Warp_Tile`。

### 9.4 完整工作示例

**场景**：fp16，需要 M_Warp_Tile=32, N_Warp_Tile=128, K_Warp_Tile=64（现有 dispatcher 没有此 entry）

```
Impl = WarpGemmAttributeMmacImplF16F16F32M16N16K16 (kM=16, kN=16, kK=16)
MRepeat = 32/16 = 2
N_Warp_Tile = 128 = 16 × NR × NI，可取 NR=2, NI=4（128 = 16×2×4）
kKIter = 64/16 = 4
```

在 `warp_mmac_gemm.hpp` 末尾 fp16 段追加：
```cpp
using WarpGemmMmacF16F16F32_WT32x128x64_MR2NR2MI1NI4 = WarpGemmImpl<
    WarpGemmAttributeMmacIterateK<WarpGemmAttributeMmacImplF16F16F32M16N16K16, 2, 2, 1, 4, 4>>;
```

在 `warp_mmac_gemm_dispatcher.hpp` 的 fp16 段追加：
```cpp
template<> struct WarpGemmMmacDispatcher<half_t, half_t, float, 32, 128, 64, false, 2, 2, 1, 4> {
    using Type = WarpGemmMmacF16F16F32_WT32x128x64_MR2NR2MI1NI4;
};
```

然后在 `grouped_gemm.hpp` 中新建 GemmConfig（或修改现有）使用此 WarpTile：
```cpp
struct GemmConfigComputeV4_128x128_fp16 : GemmConfigBase {
    template <typename PrecType>
    static constexpr auto get() {
        constexpr int M_Tile = 128, N_Tile = 128;
        constexpr int M_Warp = 2, N_Warp = 1;              // 2×1=2 warps
        constexpr int M_Warp_Tile = 32, N_Warp_Tile = 128, K_Warp_Tile = 64;
        // M_Tile = M_Warp×M_Warp_Tile = 2×32 = 64... ← BlockTile 验证！
        // ...
    }
};
```

### 9.5 新增后的验证清单

```
□ M_Tile == M_Warp × M_Warp_Tile
□ N_Tile == N_Warp × N_Warp_Tile
□ K_Warp_Tile % Impl::kK == 0
□ dispatcher.hpp 有对应特化（参数顺序：AType,BType,CType,M,N,K,TransposeC,MR,NR,MI,NI）
□ warp_mmac_gemm.hpp 有对应 using alias
□ DoubleSmemBuffer=true 时：K/K_Tile ≥ 2 且 K/K_Tile ≠ 3
□ 编译（hipcc -c ...）无 incomplete type 或 undefined struct 错误
```

### 9.6 快速检查：已有特化是否覆盖需求

```bash
# 在仓库根运行，查找是否已有目标特化
grep -n "WarpGemmMmacDispatcher.*half_t.*half_t.*float.*${M_WARP}.*${N_WARP}.*${K_WARP}" \
    include/ck_tile/ops/gemm/warp/warp_mmac_gemm_dispatcher.hpp
```

若返回空，则需按上述步骤新增。

### 9.7 小 shape 优化：小 BlockTile + 自动路由

**问题根因**：标准 Config（BlockTile=128×128 或 64×128）在小矩阵上只生成极少 block，导致大量 CU 空闲。

```
128×128 矩阵，BlockTile=128×128 → grid = 1×1 = 1 个 block，大多数 CU 闲置
128×128 矩阵，BlockTile=16×16  → grid = 8×8 = 64 个 block，CU 利用率大幅提升
```

**Policy 约束（RowMajor A，决定 BlockTile 下限）**：
```
K_Tile=32, fp16 (VecLoadElem=8):
  M2 = 64 / (K_Tile/VecLoadElem) = 64/4 = 16
  M_Tile_min = (BlockSize/64) × M2

  BlockSize=64  (1×1 warp)  → M_Tile_min = 1 × 16 = 16   ← 最小可用配置
  BlockSize=128 (2×1 warps) → M_Tile_min = 2 × 16 = 32
  BlockSize=256 (4×1 warps) → M_Tile_min = 4 × 16 = 64
```

**已验证的小 BlockTile 配置（已添加到 CK 头文件）**：

| Config 名 | BlockTile | Warp 布局 | BlockSize | WarpTile | MR/NR/MI/NI | Dispatcher 特化 |
|-----------|-----------|-----------|-----------|----------|-------------|----------------|
| CkCfgS  | 16×16×32 | 1×1 | 64  | 16×16×32 | 1/1/1/1 | `<half_t,half_t,float, 16,16,32, false, 1,1,1,1>` |
| CkCfgSM | 16×32×32 | 1×1 | 64  | 16×32×32 | 1/1/1/2 | `<half_t,half_t,float, 16,32,32, false, 1,1,1,2>` |
| CkCfgM  | 32×64×32 | 2×1 | 128 | 16×64×32 | 1/1/1/4 | `<half_t,half_t,float, 16,64,32, false, 1,1,1,4>` |（已有）|

对应 bf16 版本也已同步添加到 dispatcher.hpp。

**gfx936 实测性能（TFLOPS）—— 小 shape vs 原有方案**：

| Shape | tiled(标量) | ck_L(128×128) | ck_S(16×16) | ck_SM(16×32) | ck_M(32×64) | 最优CK vs tiled |
|-------|----------:|-------------:|----------:|----------:|----------:|:-----------:|
| 16×16×16 | 0.002T | — | **0.002T** | 0.002T | — | 持平 |
| 64×64×64 | 0.076T | — | **0.110T** | 0.092T | 0.056T | **+45%** |
| 128×128×128 | 0.428T | 0.108T | **0.639T** | 0.516T | 0.278T | **+49%** |
| 256×256×256 | 1.814T | 0.517T | 1.370T | **1.712T** | 1.309T | **−6%**（接近持平）|
| 512×512×512 | 2.990T | 2.305T | 1.901T | 2.362T | **3.565T** | **+19%** |
| 1024³ | 3.472T | 9.560T | 1.982T | 2.520T | 4.774T | **9.558T (+175%)** |

**自动路由策略（按 M×N 区间）**：
```cpp
int64_t mn = M * N;
if      (mn <= 16384)  → CkCfgS  (16×16, BlockSize=64)
else if (mn <= 65536)  → CkCfgSM (16×32, BlockSize=64)
else if (mn <= 262144) → CkCfgM  (32×64, BlockSize=128)
else                   → CkCfgL  (128×128, BlockSize=256)
```
阈值根据 gfx936 实测标定，可按实际硬件微调。

**添加步骤总结**（以 fp16 16×16×32 为例）：

1. `warp_mmac_gemm.hpp` 追加：
```cpp
using WarpGemmMmacF16F16F32_WT16x16x32_MR1NR1MI1NI1 = WarpGemmImpl<
    WarpGemmAttributeMmacIterateK<WarpGemmAttributeMmacImplF16F16F32M16N16K16, 1, 1, 1, 1, 2>>;
```

2. `warp_mmac_gemm_dispatcher.hpp` 追加：
```cpp
template<> struct WarpGemmMmacDispatcher<half_t, half_t, float, 16, 16, 32, false, 1, 1, 1, 1> {
    using Type = WarpGemmMmacF16F16F32_WT16x16x32_MR1NR1MI1NI1;
};
```

3. Config struct（必须在文件作用域，不能是函数局部 struct）：
```cpp
struct CkCfgS {
    static constexpr ck_tile::index_t M_Tile=16, N_Tile=16, K_Tile=32;
    static constexpr ck_tile::index_t M_Warp=1,  N_Warp=1,  K_Warp=1;
    static constexpr ck_tile::index_t M_Warp_Tile=16, N_Warp_Tile=16, K_Warp_Tile=32;
    static constexpr int MR=1, NR=1, MI=1, NI=1;
};
```

> **注意**：HIP/clang 不允许 struct 中含 `static constexpr` 成员定义在函数体内（local struct）。Config struct 必须放在文件 scope。

### 9.8 已验证配置性能参考（gfx936 BW1000_H）

#### fp16 两种 BlockTile vs naive/tiled（早期测试）

| Shape | naive | tiled | ck_mmac_A (128×128) | ck_mmac_V4 (64×128) | 最优CK vs tiled |
|-------|------:|------:|--------------------:|--------------------:|:-----------:|
| 128×128×128 | 0.14T | 0.24T | 0.09T | 0.13T | — (CK 更慢) |
| 256×256×256 | 0.65T | 1.24T | 0.47T | 0.64T | — (CK 更慢) |
| 512×512×512 | 1.02T | 2.83T | 2.16T | **2.91T** | +3% |
| 1024×1024×1024 | 1.24T | 3.44T | **9.30T** | 7.38T | **+170%** |
| 2048×2048×2048 | 1.26T | 3.58T | **11.90T** | 9.43T | **+232%** |
| 4096×4096×4096 | 1.25T | 1.97T | **15.34T** | 10.44T | **+679%** |

#### fp32/fp16/bf16 BlockTile=128×64 RowMajor B（gfx936 BW1000_H）

**配置**：fp32 BlockTile=128×64×16 WarpTile=32×64×16；fp16/bf16 BlockTile=128×64×32 WarpTile=32×64×32；所有使用 RowMajor A/B/C，kPadM/N/K=true，kBlockPerCu=1

| Shape | naive | tiled | ck_fp32 | ck_fp16 | ck_bf16 |
|-------|------:|------:|--------:|--------:|--------:|
| 1024×1024×1024 | 1.14T | 3.48T | **14.7T** | **8.6T** | **8.6T** |

**结论**：
- **小 shape（≤256²）CK 反而慢**：BlockTile 远大于矩阵，大量 CU 空闲。经验拐点：M×N ≥ 512×512 时 CK TensorCore 开始超越 tiled。
- **fp32 提升最大**：相比 tiled +4.2×（14.7T vs 3.5T），因 fp32 内存带宽压力更小
- **fp16/bf16**：相比 tiled +2.5×（8.6T vs 3.5T）

#### fp8 (e4m3→float32) BlockTile=128×64×64 RowMajor（gfx938 BW1000B）

**配置**：WarpGemm=`WarpGemmMmacfp8fp8f32_WT32x64x64_MR2NR4MI1NI1`，BlockTile=128×64×64，MWarp=4, NWarp=1，MRepeat=2, NRepeat=4, NInterleave=1，kPadM/N/K=true，kBlockPerCu=1

| Shape | Avg (ms) | Min (ms) | TFLOPS |
|-------|----------|----------|--------|
| 128×128×128 | 0.045 | 0.041 | 0.09 |
| 256×256×256 | 0.062 | 0.059 | 0.54 |
| 512×512×512 | 0.105 | 0.105 | 2.56 |
| 1024×1024×1024 | 0.349 | 0.348 | **6.15** |
| 2048×2048×2048 | 2.531 | 2.529 | **6.79** |
| 128×1024×512 | 0.105 | 0.104 | 1.28 |
| 512×1024×128 | 0.038 | 0.037 | 3.55 |
| 1024×128×512 | 0.105 | 0.104 | 1.28 |

**结论**：
- fp8 的 TFLOPS 峰值约 6-7T（1024² 和 2048² shape），与 fp32 相近（fp32 在 gfx936 约 14.7T），说明 gfx938 上 fp8 TensorCore 的性能有进一步优化空间
- 小 shape（≤256²）仍受 block 数量限制，TU 利用率低

### 9.8 PyTorch 扩展构建注意事项

```python
# setup.py 中指定 CK include 路径并限制编译架构
CK_INCLUDE = '/path/to/composable_kernel/include'
# fp8 builtins 仅在 gfx936+ 可用；多 arch 编译会失败
# 通过环境变量限制：
# PYTORCH_ROCM_ARCH=gfx936 python setup.py install

ext = CUDAExtension(
    name='gemm_ck',
    sources=['src/gemm_ck.hip'],  # .hip 文件（从 .cpp 复制）
    extra_compile_args={
        'cxx': ['-O3', '-std=c++17', '-Wno-return-type', f'-I{CK_INCLUDE}'],
        'nvcc': ['-O3', '-std=c++17', '-Wno-return-type', f'-I{CK_INCLUDE}'],
    },
)
```

**获取 HIP 流**：使用 `c10::hip::getCurrentHIPStream().stream()`（需 `#include <c10/hip/HIPStream.h>`），而非 `at::hip::getCurrentHIPStream()`（不存在）。

## 10. Ping-Pong Buffer 优化（GemmPipelineAgBgCrCompV4）

### 10.1 核心思想

V4 Pipeline 引入**双 LDS Buffer**（ping-pong）：两块 shared memory 交替工作，一块在从全局内存接收数据的同时，另一块已就绪供 MFMA 指令使用。与 V3（单 LDS）相比，V4 将内存搬运延迟与计算完全重叠，在 M/N/K 均 ≥ 8K 的大矩阵上性能显著优于 V3（即便 V3 的 BlockTile 是 V4 的两倍）。

开启方式：`DoubleSmemBuffer = true`（`TileGemmUniversalTraits` 第 4 个参数），此时 `GetSmemSize()` 返回**双倍 LDS**。

```
      时间轴 →
      K-tile:  [0]  [1]  [2]  [3]  [4]  ...
      smem0:  写0       写2       写4
      smem1:       写1       写3
      MFMA:             算0  算1  算2  算3
```

### 10.2 关键数据结构

```cpp
// 两块 LDS 视图（分别对应 p_smem_0 / p_smem_1）
auto&& [a_lds_block0, b_lds_block0] = Base::GetABLdsTensorViews(p_smem_0);
auto&& [a_lds_block1, b_lds_block1] = Base::GetABLdsTensorViews(p_smem_1);

// 写窗口（GlobalLoad → LDS）
auto a_copy_lds_window0 = make_tile_window(a_lds_block0, a_lds_shape, {0, 0});
auto a_copy_lds_window1 = make_tile_window(a_lds_block1, a_lds_shape, {0, 0});

// 读窗口（LDS → 寄存器 tile，带 MFMA 所需 tile distribution）
auto a_lds_ld_window0 = make_tile_window(a_lds_block0, a_lds_shape, {0, 0}, ALdsTileDistr);
auto a_lds_ld_window1 = make_tile_window(a_lds_block1, a_lds_shape, {0, 0}, ALdsTileDistr);

// 两套寄存器 tile（交替持有 smem0/smem1 的数据）
ALdsTile a_block_tile0, a_block_tile1;
BLdsTile b_block_tile0, b_block_tile1;
```

### 10.3 Prologue（启动阶段，填充流水线）

```
GlobalPrefetch(load0)                    // ① 从 Global 读第 0 个 K-tile
LocalPrefill(lds_win0, load0)            // ② 写入 smem0
GlobalPrefetch(load1)                    // ③ 从 Global 读第 1 个 K-tile
block_sync_lds()                         // ④ 等 smem0 写完
LocalPrefetch(tile0, lds_win0)           // ⑤ smem0 → 寄存器 tile0
LocalPrefill(lds_win1, load1)            // ⑥ 写入 smem1
GlobalPrefetch(load2)                    // ⑦ 从 Global 读第 2 个 K-tile
// 此时：tile0 就绪，smem1 正在写，load2 正在飞
// 进入 hot loop
```

### 10.4 Hot Loop（ping-pong 主循环）

循环计数器从 `num_loop - 2` 开始，每次迭代消耗 **2 个 K-tile**：

```cpp
index_t iCounter = num_loop - 2;
do {
    // ──────── ping ────────
    block_sync_lds();                        // 等 smem1 写完
    LocalPrefetch(tile1, lds_win1);          // smem1 → tile1（供下次 MFMA）
    LocalPrefill(lds_win0, load_cur);        // 新数据写入 smem0（复用）
    GlobalPrefetch(load_next);               // 继续从 Global 预取
    block_gemm(c, tile0, b_tile0);           // MFMA：消耗 tile0（来自 smem0）
    HotLoopScheduler();
    __builtin_amdgcn_sched_barrier(0);

    // ──────── pong ────────
    block_sync_lds();                        // 等 smem0 写完
    LocalPrefetch(tile0, lds_win0);          // smem0 → tile0
    LocalPrefill(lds_win1, load_cur);        // 新数据写入 smem1（复用）
    GlobalPrefetch(load_next);               // 继续预取
    block_gemm(c, tile1, b_tile1);           // MFMA：消耗 tile1（来自 smem1）
    HotLoopScheduler();
    __builtin_amdgcn_sched_barrier(0);

    iCounter -= 2;
} while(iCounter > 1);
```

**关键不变式**：每次进入 MFMA 时，另一块 LDS 正在接收来自 Global 的下一批数据，两者完全并发。

### 10.5 Tail 处理

Ping-pong buffer 的 tail 逻辑与单 buffer 不同：

```cpp
// BlockHasHotloop 判断（PrefetchStages=2）
// DoubleSmemBuffer=true:  num_loop > 3  （需至少 4 个 K-tile）
// DoubleSmemBuffer=false: num_loop > 2

// TailNumber 由奇偶决定
if(num_loop % 2 == 1)  return TailNumber::Three;   // 奇数：需清空 3 个残余 tile
else                   return TailNumber::Two;      // 偶数：清空 2 个残余 tile
```

**TailNumber::Two**（热循环后余 2 个 tile）：
```
block_sync_lds → LDS_read(tile1) → GEMM(tile0)
block_sync_lds → LDS_read(tile0) → GEMM(tile1)   [无 GlobalPrefetch]
```

**TailNumber::Three**（热循环后余 3 个 tile）：
```
block_sync_lds → LDS_read(tile1) → LocalPrefill(smem0) → GEMM(tile0)
block_sync_lds → LDS_read(tile0) → GEMM(tile1)
GEMM(tile0)   [最后一片，无任何 prefetch]
```

### 10.6 HotLoopScheduler 指令调度

V4 Pipeline（无 ABScale 版本）使用 `__builtin_amdgcn_sched_group_barrier` 显式约束指令发射顺序，将每次 Global load 对应的时间窗口切分为：

```
MFMA × 1  →  DS_read × num_ds_rd_once  →  MFMA × 1  →
DS_write × num_ds_wr_once  →  MFMA × 1  →  VMEM_read × 1  →
MFMA × (C_MFMA_Inst_Num/num_buffer_load_inst - 3)
```

关键参数计算（以 BlockTile=32×64×128, BlockSize=256, fp16 为例）：

```cpp
// 基于 WarpTile 推导各类指令数
constexpr index_t A_Buffer_Load_Inst_Num = MPerBlock * KPerBlock / (BlockSize * VectorSizeA);
constexpr index_t B_Buffer_Load_Inst_Num = NPerBlock * KPerBlock / (BlockSize * VectorSizeB);
constexpr index_t num_buffer_load_inst   = A + B;          // Global load 总次数
constexpr index_t C_MFMA_Inst_Num = MPerBlock * NPerBlock * KPerBlock
                                   / (BlockSize / WaveSize)
                                   / (MPerXDL * NPerXDL * KPerXDL);  // MFMA 总指令数

// 每次 Global load 对应的 DS/MFMA 配额
constexpr auto num_ds_rd_once = ceil(num_ds_read_inst  / num_buffer_load_inst);
constexpr auto num_ds_wr_once = ceil(num_ds_write_inst / num_buffer_load_inst);
constexpr auto num_Inst_once  = ceil(C_MFMA_Inst_Num   / num_buffer_load_inst);
```

有 ABScale 场景改用 `__builtin_amdgcn_s_setprio(1/0)` 提升 MFMA warp 的调度优先级，以替代精确的 sched_group_barrier。

### 10.7 SmemSize 与使用约束

| 项目 | 单 Buffer（V3） | 双 Buffer（V4 ping-pong） |
|------|---------------|--------------------------|
| LDS 用量 | `smem_A + smem_B` | `2 × (smem_A + smem_B)` |
| 热循环最小 K-tile 数 | `K/K_Tile > 2` | `K/K_Tile > 3`（即 ≥ 4）|
| operator() 签名 | `p_smem_0` | `p_smem_0, p_smem_1` |
| 适用场景 | 中等 K | 大 K（M/N/K ≥ 8K 时优势明显）|

```cpp
// 开启 DoubleSmemBuffer 的 Traits（19_grouped_gemm 风格）
using GemmUniversalTraits = ck_tile::TileGemmUniversalTraits<
    kPadM, kPadN, kPadK,
    /*DoubleSmemBuffer=*/true,    // ← ping-pong 开关
    ALayout, BLayout, CLayout, TransposeC>;

// GetSmemSize() 自动返回 2× LDS
static constexpr index_t GetSmemSize()
{
    return Policy::template GetSmemSize<Problem>();  // DoubleSmemBuffer 时 ×2
}
```

### 10.8 V3 vs V4 选型建议

| 场景 | 推荐 Pipeline |
|------|-------------|
| K 较小（K/K_Tile < 4）| V3（`CK_TILE_PIPELINE_COMPUTE_V3`）|
| 大矩阵（M/N/K ≥ 8K） | **V4（`CK_TILE_PIPELINE_COMPUTE_V4`）**，即使 BlockTile 只有 V3 的一半也更快 |
| LDS 资源紧张（kBlockPerCu > 1）| 评估 2× LDS 是否超 64KB/CU 限制；超出则回退 V3 |
| fp16/bf16 生产默认 | GemmConfigComputeV4（BlockTile=64×128，DoubleSmemBuffer=true）|
| fp8 生产默认 | GemmConfigComputeV5（BlockTile=128×128，DoubleSmemBuffer=true）|

### 9.9 B 矩阵 Layout 约定与正确性

CK MMAC GEMM 的 B layout 使用 **RowMajor**（`MmacTileGemmTraits` 第 5 个模板参数），`strideB = N`（B 的列数）。

```cpp
// 正确做法：B(K,N) RowMajor，strideB=N
using Traits = ck_tile::MmacTileGemmTraits<
    kPadM, kPadN, kPadK,
    Row,   // A: RowMajor
    Row,   // B: RowMajor ← 必须是 Row，strideB=N
    Row,   // C: RowMajor
    MR, NR, MI, NI>;

auto kargs = Kernel::MakeKargs(p_a, p_b, p_c, M, N, K,
    K,  // strideA = K  (A is M×K)
    N,  // strideB = N  (B is K×N RowMajor) ← 必须是 N
    N); // strideC = N
```

**常见错误**：误用 `BLayout=Col`（ColumnMajor）+ `strideB=K`，会导致 CK 读到地址错乱的数据，输出完全错误（diff ≈ max_ref 量级），全 1 矩阵测试无法发现此类 bug。

**验证方法**：用 arange 矩阵（有结构化 stride 的输入）可立即暴露 layout 错误：
```python
A2 = torch.arange(M*K, dtype=torch.float16, device='cuda').reshape(M,K) / K
B2 = torch.arange(K*N, dtype=torch.float16, device='cuda').reshape(K,N) / N
ref2 = (A2.float() @ B2.float()).half()
# 若 diff / ref_mean >> 0.01 则 layout 有误
```

**NI 参数选取**：对于 B RowMajor 路径，优先使用 NR（NRepeat）而非 NI（NInterleave）来扩展 N 方向 tile。已验证 `NI=2`（`WT16x32x32_MR1NR1MI1NI2`）在 B RowMajor 下结果错误，应使用 `NR=2`（`WT16x32x32_MR1NR2MI1NI1`）代替。

---

## 11. Grouped GEMM 生产集成（19_grouped_gemm 完整拆解）

> 本节用 `example_grouped_gemm_*` 表示接口签名，不能直接链接。实际符号和类型以所用 CK 版本的 `grouped_gemm.hpp` 为准。
>
> 参考：`example_hcu/ck_tile/19_grouped_gemm/`
> - `grouped_gemm.hpp` — GemmConfig 定义 + C ABI 声明 + `grouped_gemm()` / `grouped_gemm_tileloop()` 模板声明
> - `grouped_gemm.cpp` — C ABI 入口 `example_grouped_gemm_run` + dtype dispatch + MOE Mpad 自动路由
> - `instances/grouped_gemm_impl.hpp` — 两条 launch 路径实现（非持久 / 持久）+ multi-D/bias
> - `instances/grouped_gemm_{fp16,bf16,fp8,bf8,int8,int4}.cpp` — 每 dtype 绑定具体 Config
> - `include/ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp` — Kernel API + block 认领逻辑

Grouped GEMM = **一次 launch 计算 N 个形状各异的独立 GEMM**（每组 M/N/K/stride/指针都不同）。典型场景：MOE expert 批量、变长 batch。与单 GEMM 复用同一套 5 层模板，差别只在 **TilePartitioner（跨组 tile 调度）+ Kernel（GroupedGemmKernel）+ kargs 组织（每组一个 desc）**。

### 11.1 数据类型 → 生产 Config 绑定（C ABI 默认）

C ABI (`example_grouped_gemm_run`) 每个 dtype 硬绑定一个 Config（见各 instance cpp）：

| dtype 枚举 | C ABI Config | Mpad 变体 | MOE 对齐检查 | AccType | CType |
|-----------|-------------|-----------|-------------|---------|-------|
| `FP16=0` | GemmConfigComputeV4 (64×128) | V4Mpad | `M % 64` | float | half |
| `BF16=4` | GemmConfigComputeV4 (64×128) | V4Mpad | `M % 64` | float | bf16 |
| `FP8=1`  | GemmConfigComputeV5 (128×128) | V5Mpad | `M % 128` | float | **float** |
| `BF8=3`  | GemmConfigComputeBf8K64 (128×128 K64) | Bf8K64Mpad | `M % 128` | float | **float** |
| `INT8=2` | GemmConfigComputeV6 (32×32) | — | 无 | int32 | int32 |
| `INT4=5` | GemmConfigComputeInt4 (128×128 K64) | — | 无 | int32 | int32 |

> **Example runner**（`--prec` + `--config`）覆盖面更广：int8 默认走 V7(64×64)、`int8_32x32`→V6；fp8 有 `fp8_128x64`→Fp8N64K64、`fp8_128x128_k32`→Bf8V2；bf8 默认 `bf8_k64`→Bf8K64、另有 `bf8_128x64`→Bf8、`bf8_128x128`→Bf8V2。

### 11.2 C ABI（对外稳定接口，可从 PyTorch/其他框架直接调用）

```cpp
// Signature examples only. See grouped_gemm.hpp for linkable symbols.
struct example_grouped_gemm_desc {
    const void* a_ptr; const void* b_ptr; void* c_ptr;
    int k_batch;                       // SplitK 批数，通常 1
    int M, N, K;
    int stride_A, stride_B, stride_C;  // RowMajor: strideA=K, strideB=N, strideC=N
    int num_d_tensors;                 // 0=纯GEMM, 1=bias(C+D0), 2=(C op D0 op D1)
    const void* const* d_ptrs;         // num_d 个 D 张量指针（可选）
    const int* stride_Ds;
};

std::size_t example_grouped_gemm_workspace_size(int group_count, int num_d_tensors = 0);

int example_grouped_gemm_run(
    const example_grouped_gemm_desc* descs,  // host 数组，长度 group_count
    int group_count, int dtype,                  // dtype 见 example_grouped_gemm_dtype 枚举
    char a_layout, char b_layout,                // 'R'/'C'，见 11.6
    void* workspace,                             // device 内存，≥ workspace_size；nullptr 则内部自分配
    hipStream_t stream);
// 返回 0 成功；负值错误码：-1 空参 / -2 k_batch≤0 / -3 desc 非法 / -4 layout 组合不支持
//                        / -5 dtype 不支持 / -6 num_d 非 0/1/2 / -100 抛异常
```

**workspace**：存放 device 端 kargs 数组，大小 = `group_count × sizeof(GemmTransKernelArg[Impl<NumD>])`。建议调用方预分配复用（见 11.5 的 desc 缓存优化）。

### 11.3 两条 Launch 路径（关键分歧点：`GemmConfig::Persistent`）

`run_grouped_gemm_c_impl` 依据 `GemmConfig::Persistent` 二选一（`GemmConfigBase::Persistent=true`，故生产默认走持久路径）：

```
纯 GEMM (num_d==0):
  Persistent=true  → grouped_gemm_tileloop()   ← 持久，GridSize=MaxOccupancy，支持 SplitK
  Persistent=false → grouped_gemm()            ← 非持久，静态 GridSize
Multi-D / bias (num_d==1/2):
  一律走 grouped_gemm()（CShuffleEpilogue + Add/AddAdd），不支持 SplitK
```

**路径 A：`grouped_gemm_tileloop()`（持久 TileLoop，生产主力）**
- `GemmUniversalTraits = PersistentTileGemmUniversalTraits<...>`
- `GridSize = Kernel::MaxOccupancyGridSize(s)`（= 可用 CU × occupancy，**不依赖 GEMM 形状**）
- 每个 block 用 persistent loop 跨组认领 tile（见 11.7）
- SplitK：fp16/bf16 输出**不支持** SplitK（会抛异常）；fp8/bf8/int 支持，`splitk` 时 `memory_operation=atomic_add`，否则 `set`
- 不需要 host 端预知 tail_num（每 block 动态算），因此**不受"各组 tailNumber 必须一致"约束**

**路径 B：`grouped_gemm()`（非持久 / multi-D）**
- `GemmUniversalTraits = TileGemmUniversalTraits<...>`
- host 端预计算 `has_hot_loop` / `tail_num`（**用 `gemm_descs[0]` 算**），经 `BaseGemmPipeline::TailHandler(RunSplitk, has_hot_loop, tail_num)` 实例化 pipeline
- `GridSize = Kernel::GridSize(gemm_descs)`（= Σ 各组 `TilePartitioner::GridSize(M,N)×k_batch`，**静态、依赖形状**）
- **硬约束**：所有组的 `K/K_Tile` 的 tailNumber 必须一致（因为只用 group[0] 算一次），否则非首组结果错误

两条路径最终都：
```cpp
using Kernel = ck_tile::GroupedGemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>;
ck_tile::launch_kernel(s, ck_tile::make_kernel<blocks.x, GemmConfig::kBlockPerCu>(
    Kernel{}, grids, blocks, 0,
    ck_tile::cast_pointer_to_constant_address_space(kargs_ptr),  // kargs 必须在 constant AS
    num_groups));
```

### 11.4 TilePartitioner / Epilogue 差异（相对单 GEMM）

```cpp
// 跨组空间局部 tile 调度器（替代单 GEMM 的 GemmTilePartitioner）
using TilePartitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<
    GemmShape, GemmConfig::TileParitionerGroupNum, GemmConfig::TileParitionerM01>;
// 默认 GroupNum=1, M01=1；MOE 场景可试 GroupNum=8, M01=4 改善 L2 局部性

// Grouped 用 CShuffleEpilogue（支持 D 张量融合 + memory_operation），非单 GEMM 的 Default2DEpilogue
using GemmEpilogue = ck_tile::CShuffleEpilogue<ck_tile::CShuffleEpilogueProblem<
    ADataType, BDataType, DsDataType, AccDataType, CDataType, DsLayout, CLayout,
    CDEElementWise,                             // PassThrough / Add / AddAdd / MultiplyMultiply
    TilePartitioner::MPerBlock, TilePartitioner::NPerBlock,
    M_Warp, N_Warp, M_Warp_Tile, N_Warp_Tile, K_Warp_Tile,
    TransposeC, memory_operation>>;             // memory_operation: set / atomic_add(SplitK)
```

### 11.5 kargs 组织与 desc 缓存优化

`Kernel::MakeKargs(gemm_descs)` 为每组生成一个 `GemmTransKernelArg`，内含：
- `group_karg`：`UniversalGemmKernelArgs<1,1,NumD>`（指针/M/N/K/stride/k_batch）
- `block_start` / `block_end`：该组占据的**全局 block id 区间**（累加 `GridSize(M,N)×k_batch` 得到）

kargs 数组须 `hipMemcpyWithStream` 到 device，再以 constant address space 指针传入 kernel。

**持久路径的 desc 缓存**（`grouped_gemm_impl.hpp`）：用静态 `cached` 向量比对本次 descs 与上次是否完全相同（指针+形状+stride），**相同则跳过 `hipMemcpy`**——重复 shape 的推理循环里省掉每次 H2D 拷贝：
```cpp
if(!grouped_gemm_same_plain_descs(descs, group_count)) {
    hipMemcpyWithStream(kargs_ptr, kargs.data(), ...);
    grouped_gemm_update_plain_desc_cache(descs, group_count);
}
```

### 11.6 Layout 组合（a_layout/b_layout 字符）

`dispatch_grouped_gemm_c_layout` 支持 4 组合，C 恒为 Row：`RC / RR / CR / CC`。
- **推荐 `R,R`**（A RowMajor + B RowMajor，strideB=N），与 §9.9 单 GEMM 约定一致，直接喂 PyTorch RowMajor B 无需转置。
- example 默认 `a_layout=R, b_layout=C`（历史 cuBLAS OP_T 风格）；bias/multi-D 当前仅 example 的 `R,C` 分支验证过。

### 11.7 Kernel 内部：block 如何认领 tile（grouped_gemm_kernel.hpp）

**非持久** `operator()`：block_id 通过 `FindGroupId`（在各组 `[block_start,block_end)` 区间上**二分查找**）定位所属组，再 `(block_id - block_start) % grid_size_2d` 还原 2D tile 索引，`/grid_size_2d` 得到 k_batch 分片 z。

**持久** `operator()`：`GridSize` 与形状无关，每个 block 用 grid-stride 式循环跨组认领：
```cpp
index_t block_id = get_block_1d_id(); index_t cum_grid_size = 0;
for(group_id = 0; group_id < group_count; ++group_id) {
    cum_grid_size += GridSize(M,N) * k_batch;
    while(block_id < cum_grid_size) {
        Run(kargs, block_idx_2d, z);
        block_id += grid_size;      // 跳到下一个由本 block 负责的全局 tile
    }
}
```
→ 组间负载天然均衡，形状不均匀的 MOE 尤其受益（这也是生产默认 Persistent=true 的原因）。

其他 API：
- `BlockSize()`：wave32 架构返回 `kBlockSize/2`（gfx936 wave64 返回 kBlockSize）
- `MaxOccupancyGridSize(s)`：`hipOccupancyMaxActiveBlocksPerMultiprocessor × 可用CU`
- `GetName()`：形如 `gemm_grouped_fp16_..._Persistent`，log_level>0 时打印
- `IsSupportedArgument(kargs)`：逐组校验（非持久路径 launch 前必查）

### 11.8 MOE 动态 M：自动 Mpad 路由（grouped_gemm.cpp）

MOE 里每个 expert 的 token 数（M）运行时才定、且未必对齐 tile。C ABI 入口自动探测：
```cpp
bool grouped_gemm_need_mpad(descs, group_count, align_m) {
    for(i) if(descs[i].M % align_m != 0) return true;   // 任一组 M 不对齐即需 pad
    return false;
}
// fp16/bf16: align_m=64（V4 MPerBlock）；fp8/bf8: align_m=128（V5/Bf8K64 MPerBlock）
// need_mpad → 走 *_mpad 分支（kPadM=true 的 Config 变体），否则走无 pad 版（省边界判断）
```
即：**形状对齐时用高性能无 pad kernel，不对齐时自动切到 kPadM 版**，对调用方透明。

### 11.9 D 张量融合（bias / multi-D epilogue）

`num_d_tensors` 决定 epilogue elementwise op（走非持久 `grouped_gemm()`，kbatch 必须=1）：

| num_d | op | 语义 | DsDataType / DsLayout |
|-------|-----|------|----------------------|
| 0 | PassThrough | C = A·B | `tuple<>` |
| 1 | Add | C = A·B + D0（bias）| `tuple<CDataType>` |
| 2 | AddAdd / MultiplyMultiply | C = (A·B) op D0 op D1 | `tuple<CDataType,CDataType>` |

D 张量与 C 同形 (M×N)、同 layout、同 dtype。desc 里填 `num_d_tensors` + `d_ptrs` + `stride_Ds`；workspace 用 `GemmTransKernelArgImpl<NumD>` 尺寸（`workspace_size(group_count, num_d)`）。

### 11.10 SplitK / kbatch

`k_batch>1` 时沿 K 切分成 kbatch 份并行、结果 `atomic_add` 累加（`memory_operation_enum::atomic_add`）——小 M×N 大 K 提升 CU 利用率。约束：
- fp16/bf16 输出**不支持** SplitK（`grouped_gemm_tileloop` 会抛异常）
- multi-D / bias **不支持** SplitK（kbatch 必须=1）
- 验证时 kbatch>1 且 warmup+repeat>1 会自动关闭 validation（累加顺序不定）
- `K_split` 计算含 k_grain 向上取整：`K_split = ceil(K/(kbatch·K_Tile))·K_Tile`

### 11.11 Grouped GEMM 使用检查清单

```
□ dtype 选对 Config：fp16/bf16→V4, fp8→V5, bf8→Bf8K64, int8→V6/V7, int4→Int4
□ 所有组 stride 正确：RowMajor 下 strideA=K, strideB=N, strideC=N（§9.9）
□ 非持久路径：确认各组 K/K_Tile 的 tailNumber 一致（用 group[0] 算）；不一致改用 Persistent
□ DoubleSmemBuffer=true：每组 K/K_Tile ≥ 2 且 ≠ 3（V4 需 ≥4，见 §10.5）
□ workspace ≥ group_count × sizeof(GemmTransKernelArg[Impl<num_d>])，且在 device
□ kargs 以 cast_pointer_to_constant_address_space 传入（constant AS）
□ MOE 动态 M：依赖 need_mpad 自动路由，或直接选 *Mpad Config（kPadM=true）
□ 重复 shape 循环：复用同一 workspace，享受 desc 缓存省 H2D
□ SplitK：仅 fp8/bf8/int 且非 multi-D；fp16/bf16 输出不可用
□ WarpGemmMmacDispatcher 有对应特化（§5 / §9）
```

---

## 12. CK Tile Fused Conv 使用速查（15_fused_conv）

> 参考目录：`example_hcu/ck_tile/15_fused_conv/`
> - `fused_conv.cpp` — WASP 基线，展示 `WaspTileShapeV1/V2`、`FusedConvWaspProblemV1/V2`、`FusedConvWaspKernelV1/V2R1/V3`
> - `fused_conv_cshuffle.cpp` — TLS 基线，展示 `FusedConvTlsProblemV1` + `FusedConvTlsKernelV1`
> - `fused_conv_tls.cpp` — TLS 非 fused baseline，`FusedConvTlsKernelV1`
> - `fused_conv_tls_wasp.cpp` — TLS + WASP，`FusedConvTlsWaspKernelV1`
> - `fused_conv_mls.cpp` — MLS + WASP，gfx938 特化 blockwise gemm
> - `fused_conv_wasp_persistant.cpp` — WASP 持久化 V3，`FusedConvPersistantTilePartitionerV1`
> - `fused_conv_mls_wasp.cpp` — MLS + WASP 非持久化
> - `fused_conv_mls_wasp_persistant.cpp` — MLS + WASP 持久化，gfx938
> - `fused_conv_tls_wasp_persistant.cpp` — TLS + WASP 持久化

### 12.1 统一调用骨架

Conv 例子都遵循同一套 host 侧流程：

```cpp
using InLayout  = ck_tile::tensor_layout::convolution::NHWGC;
using WeiLayout = ck_tile::tensor_layout::convolution::GKYXC;
using OutLayout = ck_tile::tensor_layout::convolution::NHWGK;

auto in_desc  = ck_tile::conv::make_input_host_tensor_descriptor_g_n_c_wis_packed<InLayout>(conv_param);
auto wei_desc = ck_tile::conv::make_weight_host_tensor_descriptor_g_k_c_xs_packed<WeiLayout>(conv_param);
auto out_desc = ck_tile::conv::make_output_host_tensor_descriptor_g_n_k_wos_packed<OutLayout>(conv_param);

ck_tile::HostTensor<InDataType> in(in_desc);
ck_tile::HostTensor<WeiDataType> wei(wei_desc);
ck_tile::HostTensor<OutDataType> out_host(out_desc);
ck_tile::HostTensor<OutDataType> out_device(out_desc);
ck_tile::HostTensor<BiasDataType> bias({conv_param.G_, conv_param.K_});
ck_tile::HostTensor<OutDataType> res(out_desc);
```

常见约定：
- 输入/权重/输出多用 `NHWGC / GKYXC / NHWGK`
- 也支持 blocked layout：`NGCHWc<32> / GKCYXc<32> / NGKHWk<32>`
- `Bias` 形状通常是 `{G, K}`
- `OutElementOp` 决定是否启用 `FuseMode = FusedConvModeTraits<OutElementOp>::value`

### 12.2 关键模板组合

Conv 的 5 层组合和 GEMM 类似，但命名换成了 conv 体系：

- **TileShape**
  - `FusedConvWaspTileShapeV1`：WASP / V1 / V2R1 风格
  - `FusedConvWaspTileShapeV2`：TLS / MLS / persistent 风格
  - `FusedConvTileShapeV1`：TLS baseline
- **TileTraits**
  - `FusedConvTileTraits<tuple<InLayout, WeiLayout, OutLayout>, tuple<InElementOp, WeiElementOp, OutElementOp>, ...>`
- **Problem**
  - `FusedConvWaspProblemV1/V2`
  - `FusedConvTlsProblemV1`
  - `FusedConvTlsWaspProblemV1`
  - `FusedConvMlsWaspProblemV1`
- **Pipeline**
  - `FusedConvIgemmPipelineWaspPolicyV1/V3`
  - `FusedConvIgemmPipelineWaspPolicyV2R1`
  - `FusedConvIgemmPipelineTlsPolicyV1`
  - `FusedConvIgemmPipelineTlsWaspPolicyV1`
- **Epilogue**
  - `FusedConvEpilogueWaspV1` / `V2`
- **Kernel**
  - `FusedConvWaspKernelV1/V2R1/V3`
  - `FusedConvTlsKernelV1`
  - `FusedConvTlsWaspKernelV1`
  - `FusedConvMlsWaspKernelV1`
  - persistent 版：`FusedConvWaspPersistant...` / `FusedConvMlsWaspPersistant...` / `FusedConvTlsWaspPersistant...`

### 12.3 例子里最重要的选择规则

**1）TLS vs WASP**
- `TLS`：更偏基础 conv 路径，适合先把数据流、layout、spec 跑通
- `WASP`：把 fused activation / bias / add 等 epilogue 一起纳入，适合生产路径

**2）Non-persistent vs Persistent**
- Non-persistent：`ConvIgemmTilePartitioner<TileShape>`，grid 由形状直接决定
- Persistent：`FusedConvPersistantTilePartitionerV1<TileShape>`，grid 常用 `Kernel::GetMaxOccupancy()`
- 形状不均匀、group 多、MOE-like 场景更适合 persistent

**3）V1 / V2 / V3**
- `V1`：最基础的 WASP 组合，适合作为可读性最强的起点
- `V2R1`：在 `fused_conv.cpp` 中作为更偏生产的 WASP 路径
- `V3`：持久化生产路径，配合 `FusedConvPersistantTilePartitionerV1`

**4）MLS**
- `MLS` 相关例子都显式依赖 `ck_tile::hcu_target_enum::gfx938`
- `Policy::GetBlockwiseGemm<gfx938, Problem>()` 用来拿到 arch 特化的 blockwise gemm
- 适合需要明确绑定 HCU 架构能力的 conv 路径

### 12.4 Conv 的 launch / check 模式

所有例子都遵循同一套路：

```cpp
auto host_args = Kernel::MakeHostArgs(...);
auto kernel_args = Kernel::MakeKernelArgs(host_args);
if(!Kernel::IsSupportedArgument(host_args, kernel_args))
    throw std::runtime_error("unsupported conv problem");

ck_tile::launch_kernel(
    {nullptr, true, 0, 0, 1},
    ck_tile::make_kernel<TileShape::BlockSize, MinBlockPerCU>(
        Kernel{},
        kernel_args.tile_partitioner.CalculateGridSize(/* persistent 可带 GetMaxOccupancy() */),
        TileShape::BlockSize,
        0,
        kernel_args,
        ck_tile::bool_constant<true>{}));
```

验证侧统一使用：

```cpp
auto ref_fused_conv = ck_tile::ReferenceFusedConv<...>();
auto ref_invoker = ref_fused_conv.MakeInvoker();
auto ref_arg = ref_fused_conv.MakeArgument(...);
ref_invoker.Run(ref_arg, /*skip_relu*/ false);

ck_tile::check_err(out_device, out_host, "Error: incorrect results!", 1e-5f, 1e-4f);
```

### 12.5 Conv 例子里的可复用参数

- `ConvParam`：统一承载 `M/G/N/K/C`、filter、stride、dilation、pad
- `ConvFwdSpec` / `ConvFwdSpecEnum`：决定 `1x1`、`3x3`、padding 等 forward spec
- `ArgParser`：所有 example 都从命令行读 `m/g/n/k/c/r/s/h/w/u/v/l/j/p/q`
- `NDimSpatial = 2`：当前 examples 都是 2D conv

### 12.6 生产 wrapper 的位置

`include/ck/tensor_operation/gpu/device/impl_ck_tile_wrapper/` 下的 wrapper 文件把这些 example 进一步包装成稳定设备接口：

- `fused_conv_wasp_kernel_v1_cba_wrapper.hpp`
- `fused_conv_tls_wasp_kernel_v1_cba_wrapper.hpp`
- `fused_conv_mls_wasp_kernel_v1_cba_wrapper.hpp`
- `fused_conv_mls_wasp_persistant_kernel_v1_cbra_wrapper.hpp`
- `fused_conv_tls_wasp_persistant_kernel_v1_cba_wrapper.hpp`

它们统一提供：
- `MakeArgument`
- `MakeInvoker`
- `MakeArgumentPointer`
- `MakeInvokerPointer`
- `IsSupportedArgument`
- `GetTypeString`

如果要把 conv 接到更高层的 grouped conv / runtime dispatch，这些 wrapper 就是优先复用的入口。

### 12.7 快速选型

| 需求 | 推荐路径 |
|------|----------|
| 先跑通基础 2D conv | `fused_conv_tls.cpp` |
| 需要 fused activation / bias | `fused_conv.cpp` 或 `fused_conv_tls_wasp.cpp` |
| 需要 persistent 大形状 | `fused_conv_wasp_persistant.cpp` |
| 需要 gfx938 特化 | `fused_conv_mls.cpp` / `fused_conv_mls_wasp*.cpp` |
| 需要最稳定的生产 wrapper | `impl_ck_tile_wrapper/*fused_conv*.hpp` |

### 12.8 Conv 使用检查清单

```
□ layout 与 stride 一致：NHWGC / GKYXC / NHWGK 或对应 blocked layout
□ ConvSpec 和输入 kernel size / pad / stride 匹配
□ OutElementOp 决定是否启用 FuseMode
□ Kernel::IsSupportedArgument 必须通过
□ 参考路径用 ReferenceFusedConv 回归
□ persistent 路径优先在大 shape / 形状不均匀场景使用
□ MLS 路径确认目标 arch = gfx938
```
