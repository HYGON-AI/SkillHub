# 从当前调用追到海光设备指令

先用 [计时方法](performance.md) 确认差距。以下命令供 Linux Bash 使用，每次只选所需的一组。不同 DTK 版本的选项、事件名和支持的芯片会变化。先查本机 `--help`，确认采集器支持目标架构并拥有权限。缺失的事件标为不可用，不能当作零。分配给其他任务的设备和系统级开关保持原状。

## 1. 确认进程、设备和目标

```bash
set -euo pipefail
if command -v rocm-smi >/dev/null; then
  rocm-smi --showuse --showmemuse
elif command -v hy-smi >/dev/null; then
  hy-smi
fi
env | grep -E '^(HIP_VISIBLE_DEVICES|ROCR_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES)=' || true
out=$(mktemp -d)
echo "$out"
test -x "$BUILD/bin/tile_example_gemm_basic"
bench=("$BUILD/bin/tile_example_gemm_basic" -b=1 -m=128 -n=128 -k=64 -v=1 -warmup=0 -repeat=1)
"${bench[@]}" 2>&1 | tee "$out/check.log"
```

`BUILD` 是已配置的 HCU 示例构建目录。`-b` 在此表示 kbatch。仅在无可见性限制的独占环境，才可在启动进程前按获分配的编号设置 `export HIP_VISIBLE_DEVICES="$HCU_ID"`。容器内逻辑编号可能重排。记录设备标识和运行时实际架构。

上述小例只用于验证工具。分析客户模型时，把 `bench` 数组改成能命中目标实现的最短复现命令，固定输入、流和迭代数。先从时间线标出模块、符号、grid、block、序号、执行时长和调用次数。剔除初始化及参考算子。状态更新型算子要在每次重放前复位，保留一次无采集的正确性记录。

## 2. 采集 PMC 或 xcu 报告

沿用上一步的 `bench` 和 `out`，每次采集会重新运行程序。一般先做常规 PMC，需要区分读写时再做后两次。

```bash
hipprof -o "$out/pmc"   --pmc       --pmc-type 3 "${bench[@]}"
hipprof -o "$out/read"  --pmc-read  --pmc-type 3 "${bench[@]}"
hipprof -o "$out/write" --pmc-write --pmc-type 3 "${bench[@]}"
```

使用 xcu 的环境可选择下列采集方式。若工具支持 `-K`，可在程序前加 `-K "$kernel_filter"` 只选目标符号。核对过滤后确实有被测 launch。

```bash
xcu profile -S memory_workload,speed_of_light,compute_workload \
  -D "$out/xcu" -F csv "${bench[@]}"
```

| 信号 | 先做交叉检查 | 可验证的调整 |
|---|---|---|
| `SQ_INSTS_MMOP` | 对照精度、ISA、有效 FLOP、尾块填充和总 waves。计数单位随设备变化 | 换一个匹配的 MMAC 实例，确认指令与有效吞吐同时变化 |
| `SQ_INSTS_LDS`、`SQ_LDS_BANK_CONFLICT` | 按相同工作量比较访问及冲突，读写分开。区分广播与不同地址落同 bank | 仅调整一处 pitch 或 swizzle，复算 LDS 占用 |
| `SQ_WAIT_INST_LDS` | 对照 LDS 指令数、冲突、同步点及时间线。先查指标单位 | 在不改变读写依赖的前提下试预取或缩短临界区 |
| `TD_TC-Stall` | 接近 100% 且实际带宽已接近同机可持续值时，优先考虑带宽饱和。低带宽时再查事务、命中率、并行度及依赖 | 前者减少搬运和中间写回，后者单独测试对齐、合并访问或在途请求 |
| VGPR、scratch、驻留 waves | 结合指令数量、每块资源与长尾，核对寄存器分配粒度 | 缩短临时变量生命期或降低一级流水深度，复查 spill 和性能 |

多次运行按相同符号、形状和调用顺序对齐。不同运行的事件无法逐时钟拼接。多流或混入其他进程时先隔离复测。

## 3. 代码对象与 SQTT

`elf` 指向实际加载的目标代码对象。若主程序含多个架构或运行时从扩展加载内核，先用构建记录和运行日志锁定架构、符号及对应文件。分析命令可单独使用。

```bash
test -s "$elf"
hipprof --codeobj-analyze "$elf" > "$out/codeobj.txt" 2>&1
dccobjdump --inputs="$elf" --show-sass --show-instruction-encoding \
  --separate-functions > "$out/isa.txt"
grep -Ei 'mmac|mmop|ds_read|ds_write|buffer_load|global_load|waitcnt|barrier|scratch' "$out/isa.txt" || true
```

需要跟踪等待位置时，只采集一次短运行。确保匹配工具链的 `llvm-objdump` 在 PATH 内。部分版本将 `-d` 当作路径前缀，保留末尾的 `/`。

```bash
command -v llvm-objdump
mkdir "$out/sqtt"
hipprof -d "$out/sqtt/" -o "$out/trace" --output-type 0 \
  --sqtt --sqtt-type 1 "${bench[@]}"
```

若反汇编不支持该容器格式，在独立临时目录复用真实编译命令，保留架构、宏、包含顺序、优化和链接设置。按编译器支持选用 `hipcc --resource-usage` 或 `-Rpass-analysis=kernel-resource-usage`。添加 `-save-temps=obj` 查看目标架构的 `.s` 文件。以下给出对包内示例的单独检查，`SKILL_DIR` 和 `CK_ROOT` 使用绝对路径。

```bash
(
  cd "$out"
  hipcc -x hip -std=c++17 -O3 --offload-arch="$GFX" -save-temps=obj \
    -Rpass-analysis=kernel-resource-usage -I"$CK_ROOT/include" \
    -I"$CK_ROOT/library/include" -c "$SKILL_DIR/assets/ck_multi_d.cpp" \
    -o lab.o 2>&1 | tee compile.log
  find . -name '*.s' -print
)
```

| 目标 | 代表性指令或模式 | 验收方法 |
|---|---|---|
| 矩阵运算 | `v_mmac_*`、MMOP 类 | 核对输入类型、K 粒度、累加类型与循环内位置 |
| LDS 取数 | `ds_read_m32x16_b16` 或 `_alt` | 对照 lane 分布、LDS 地址和读后消费顺序 |
| LDS 写入 | `ds_write2st64_b64` | 核对两段地址及 padding，排查不必要的拆分 |
| 直接搬入 LDS | `buffer_load_* ... lds` | 确认实际路径绕开中间寄存器，再检查同步与资源 |
| 向量读取 | `global_load_dwordx4` 或等价 buffer 指令 | 对照 16 字节地址对齐和尾部处理 |
| 等待 | `s_waitcnt vmcnt(...)`、`lgkmcnt(...)`、barrier | 从生产者追到首个消费者，检查等待前能否插入独立工作 |

指令拼写取决于架构、编译器和反汇编器。只验收设计需要的模式。编译中间汇编与最终加载产物分开标注。

## 4. 仅在定位到相应瓶颈后下沉到 HIP

```cpp
// All 64 lanes participate. Invalid lanes contribute 0. Only lane 0 owns the sum.
__device__ float wave_sum_lane0(float x) {
#pragma unroll
    for (int delta = 32; delta >= 1; delta >>= 1)
        x += __shfl_down(x, delta, 64);
    return x;
}
```

- 整个 Wave64 的树形求和有 6 步。避免部分 lane 提前返回。16-lane 子组归约见 [累加器布局](hardware.md)，按真实行所有权决定宽度。多 wave 先汇入 LDS 再同步归约。
- 仅对已证明 wave 内一致的 32 位值试 `__builtin_amdgcn_readfirstlane(v)`，核对是否生成标量路径、VGPR 是否下降。对逐 lane 偏移这样做会改变语义。
- 寄存器数组优先用模板常量下标或固定上界展开。展开会增长活跃区间，关注 scratch 和代码体积。`__restrict__` 需要无别名保证。`__launch_bounds__` 要与真实最大 block 大小和期望驻留匹配，不能为压 VGPR 破坏启动条件。
- gfx936、gfx938 上的全局 FP32 加法可先用 `atomicAdd`，再对 `__builtin_amdgcn_global_atomic_fadd_f32` 做单独编译和 ISA 对照。按目标工具链核对地址空间、返回值、签名及对齐，其他路径保留可编译的实现。原子累加改变归约顺序，需检查重复执行波动、确定性要求和热点竞争。

每次只保留一个可解释的改动，重跑独立参考、无采集计时与公开接口。记录失败候选，区分性能相关性与已确认的原因。
