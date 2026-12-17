# 海光 GPU 资源与 MMAC 布局速查

## 选硬件与工具链

以下参数用于做资源预算。先在目标机查实际设备与版本，检查编译命令的目标和实际加载的代码对象。不同 SKU 的可用 CU、带宽和可用 LDS 以设备属性及驱动为准。

| 目标 | 建模起点 | 在海光 CK 中先查什么 |
|---|---|---|
| gfx928 | Wave64，128 KiB VGPR/SIMD | FP16、BF16 的 Universal GEMM 以及传统分组卷积实例 |
| gfx92a | Wave64，满配参考 128 CU、8 SE，GDDR6，512 KiB VGPR/CU | FP8/BF8 指令封装与实际注册目标分开检查。可以评估 VGPR 分组双发射 |
| gfx936 | Wave64，192 KiB VGPR/SIMD | FP16/BF16、INT8。AITER 的 HCU W8A8 路径检查要求此架构走逐行 INT8 |
| gfx938 | Wave64，192 KiB VGPR/SIMD | FP8/BF8、Lit/LTS、MLS 搬运，检查 FP8 编码和编译器实际生成指令 |
| gfx946 | Wave64，128 KiB VGPR/SIMD | 分块量化目标、TLS 卷积路径。下代 64-bank LDS 的映射与 32-bank 实现不同，另查多 die 拓扑与实例 |

**代码守卫**。仅在设备编译分支检查 `__gfx928__`、`__gfx92a__`、`__gfx936__`、`__gfx938__`、`__gfx946__`。主机端按输入所在设备查询实际架构，去掉特性后缀后精确匹配。混合目标构建不能因其中一个设备支持某条指令就对所有设备启用。某些 CK 包装在未匹配守卫时会返回零或忽略参数，必须配合数值测试。

- FP8/BF8 的 16×16×32 MMAC 封装在所查源码有 gfx92a、gfx938、gfx946 分支。gfx938 的个别包装通过 `_lit_lts` 变体并传两个 false 选择常规布局。`38_block_scale_gemm` 只给 gfx938 或 gfx946 注册示例。MLS 需要单独审计内建函数和访问布局，不能依赖字符串大小排序或把所有架构归为同一代。
- `example_hcu/CMakeLists.txt` 的 `ck_add_arch_vgpr_compile_options()` 给 gfx936/938 传 `-mllvm -support-768-vgprs=true`，给 gfx928/92a/946 传 `-mllvm -support-512-vgprs=true`。仅在调用该函数且开关打开时生效，混合两组时跳过。它们是编译提示，不代表每个线程真能分配这么多 VGPR。
- gfx92a 专项实验可将 `-mllvm -co-issue-vgpr-size=<Size>` 作为单变量，先确认工具链支持、至少能驻留 2 waves/SIMD 且实际 VGPR 使用量低于该分组大小。比较指令组合和相同输入下的耗时。不要把此参数套到 gfx936/938 或用它解释 gfx946 的行为。
- FP8 常见版本差异涉及转换与 MMAC builtin。优先用配套 aicc，早期 hipcc 可能缺少特定签名。Clang 主版本和 `__has_builtin` 都不足以单独判定，先构造真实参数和返回值的最小探针。

## 计算驻留上限

以 gfx936、gfx938 和 gfx92a 的常用资源模型为例，每 CU 有 4 SIMD，每 SIMD 最多 10 waves，LDS 64 KiB/CU、32 banks。具体内核还受工作组、寄存器和调度限制。当每个 block 的 wave 数是 4 的整数倍，且 wave 在 SIMD 上均匀分布时，可用以下公式估算。

```text
W = ceil(threads_per_block / 64)
waves_per_SIMD_per_block = W / 4
B_wave = floor(40 / W)
B_vgpr = floor(VGPR_bytes_per_SIMD / (4 * 64 * r_alloc * (W / 4)))
B_lds  = floor(65536 / actual_LDS_bytes_per_block)
```

`r_alloc` 为按硬件分配粒度取整后的每 lane 32 位寄存器数。LDS 为零时略去该约束。以 gfx936 的 256 线程、每 lane 96 VGPR、每块 24 KiB LDS 为例，三项上界依次为 10、8、2，估计最多 2 个 block/CU。若将 LDS 增到 48 KiB，上界变为 1。多级缓冲要统计同时存活的空间及 padding。非均匀 wave 分布需逐 SIMD 核算。最终以实际资源报告和占用率计数器为准。

**LDS 冲突小实验**。32-bank、4 字节粒度、标量访问时先看 `bank=(byte_offset/4)%32` 的整数结果。FP32 的 `tile[N][32]` 按列读时跨 32 个元素会集中到同一 bank。改为 `tile[N][33]` 再测，比较 bank conflict 与驻留率。半精度打包、向量、广播、DS matrix 或 swizzle 需按真实事务重新推导。增加一列可能破坏向量对齐，不能当作固定规则。

## 16×16×16 FP16 输入、FP32 累加的三种 C 分布

表中是海光 MMAC 原始寄存器布局，使用整数除法。m、n 为 0..15，槽位 r 为 0..3。Basic、LTS 和 LitLts 只在对应指令和修饰位实际可用时适用，不能由矩阵行列主序推断。

| 形式 | lane | r | lane 17 的四个逻辑坐标 |
|---|---|---|---|
| Basic | m + 16·(n % 4) | n // 4 | (1,1)、(1,5)、(1,9)、(1,13) |
| LTS | n + 16·(m % 4) | m // 4 | (1,1)、(5,1)、(9,1)、(13,1) |
| LitLts | n + 16·(m // 4) | m % 4 | (4,1)、(5,1)、(6,1)、(7,1) |

LitLts 行对应 `lit=true, lts=true`。此映射有 gfx938 单指令探针的历史验证记录。LTS 对应 `lit=false, lts=true`。注意部分转置包装会交换传入的两个向量，先在实际调用的重载处确认 A、B 顺序与修饰位。`kCMLane/kCNLane` 在 Basic 中为 16/4，在 LTS 和 LitLts 中均为 4/16，仅凭这两个数字无法区分后两者。

按逻辑行归约时，Basic 先对每个 lane 的四槽求和，再通过跨度 16、32 合并列。LitLts 的同一 lane 四槽属于四个不同行，必须逐槽在连续 16 个 lane 内归约。见 [FMHA 归约与分布转换](tile.md)。

原始 C 还会经过 warp、block 的 distribution 嵌套以及可选的输出转换。调试时保留三个位置的转储。把原始槽顺序直接当作最终输出下标，可能让单指令测试通过而融合计算失败。

### 用单个 wave 验证

构造 A 为单位阵，B 的值为 `16*k+n`，C 初值为零。用对应指令的输入片段规则填满 64 个 lane，所有 lane 执行一次。按 `4*lane+r` 保存结果，不经过后续 shuffle。导出 CSV 表头 `lane,slot,value`，逐槽写出 256 条设备结果。再换非对称输入，单独检查 A/B 的打包。

```bash
# 从技能根目录执行
python3 scripts/mmac_layout.py --self-test
python3 scripts/mmac_layout.py litlts > expected-layout.csv
python3 scripts/mmac_layout.py litlts --dump device.csv
```

[校验脚本](../scripts/mmac_layout.py) 可选 basic、lts、litlts 三种模式。自测从 lane 和槽号独立反推行列，检查正反向映射、完整覆盖与错误识别，设备结果需由目标机提供。单个 lane 还不足以区分所有模式。

### 验证工具链确实发出了指令

以下是 FP16 Basic 编译探针，仅检查生成指令。输入由指针读入，避免被常量折叠。替换为 FP8 等指令时先对照实际声明调整位容器和参数。对每个目标在新目录单独执行。

```bash
set -euo pipefail
: "${GFX:?set target architecture}"
work=$(mktemp -d)
cd "$work"
cat > probe.hip <<'CPP'
#include <hip/hip_runtime.h>
using H4 = _Float16 __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
extern "C" __global__ void probe(const H4* a, const H4* b, F4* c) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int t = threadIdx.x;
    c[t] = __builtin_hcu_mmac_f32_16x16x16_f16(a[t], b[t], c[t]);
#endif
}
CPP
aicc -xhip -std=c++17 -O3 --offload-arch="$GFX" -c probe.hip -o probe.o
dccobjdump --inputs=probe.o --show-sass --show-instruction-encoding --separate-functions
```

若当前工具仅接收抽取后的设备 ELF，使用 [剖析手册](profiling.md) 中的保留临时汇编选项。只看到 host stub 时不能宣称核实了 MMAC。
