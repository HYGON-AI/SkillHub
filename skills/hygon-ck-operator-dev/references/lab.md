# 融合 GEMM 实验

目标是完成一次能检测错位和漏写的真实 CK Tile 开发练习。使用 [示例程序](../assets/ck_multi_d.cpp) 与 [CPU 参考程序](../scripts/multi_d.py)。两者分开计算，示例不读取预期结果。

## 输入契约

计算 `E = half((A × B) ⊙ D0 ⊙ D1)`，其中 ⊙ 表示逐元素乘。M=128、N=256、K=32，输入和输出均为 FP16，矩阵乘累加与缩放为 FP32。用两个 N 方向的块暴露第二块起点错误。

| 输入文件中的顺序 | 逻辑坐标 | 元素地址，已含段起点 | 元素数 |
|---|---|---|---|
| A | [i,t] | i×32+t | 4096 |
| B | [t,j] | 4096+j×32+t | 8192 |
| D0 | [i,j] | 12288+i×256+j | 32768 |
| D1 | [i,j] | 45056+i×256+j | 32768 |

每个元素为小端 IEEE FP16。输入 155648 字节，输出是独立文件，按行存放 65536 字节。A、B 是 [-3,3] 区间的整数，D0 取 0.5 或 1，D1 取 ±1 或 ±2。因此每项结果均为绝对值不超过 576 的半整数，FP16 可以精确表示。这里只做数值相等检查，允许正负零等价。真实连续输入另设误差预算。

## 先在 CPU 上运行

使用 Python 3.8 或更新版本，无需第三方 Python 包。打开解压后的技能根目录，按系统选择一组命令。每段可独立执行。

### Windows PowerShell

```powershell
$caseDir = Join-Path ([IO.Path]::GetTempPath()) ("ck-lab-" + [guid]::NewGuid().ToString("N"))
py -3 .\scripts\multi_d.py --self-test
if ($LASTEXITCODE -ne 0) { throw "CPU reference test failed" }
py -3 .\scripts\compare.py --self-test
if ($LASTEXITCODE -ne 0) { throw "CSV test failed" }
py -3 .\scripts\multi_d.py --make "$caseDir" --seed 1701
if ($LASTEXITCODE -ne 0) { throw "Input generation failed" }
Get-ChildItem -LiteralPath $caseDir
```

没有 `py` 启动器时以实际 Python 3 解释器替换 `py -3`。若拿回设备输出，放到同一输入对应的目录，执行 `py -3 .\scripts\multi_d.py --check "$caseDir"`。

### Linux Bash

```bash
set -euo pipefail
export SKILL_DIR="$PWD"
python3 "$SKILL_DIR/scripts/multi_d.py" --self-test
python3 "$SKILL_DIR/scripts/compare.py" --self-test
work=$(mktemp -d)
echo "$work"
python3 "$SKILL_DIR/scripts/multi_d.py" --make "$work/case" --seed 1701
```

CPU 自测含单点矩阵乘、尾元素破坏、NaN、Inf 和截断。`--make` 拒绝覆盖已有目录。没有设备也可检查生成的数据和地址公式。禁止拿参考文件充当 HCU 产物。

## 在 Linux 海光开发环境编译

使用带有 `GemmMultiDKernel` 和 `Default2DMultiDEpilogue` 的海光 CK 源码。下例按 `composable_kernel-das` 的 HCU 示例工程组织。先确认客户版本中类型签名与包内代码匹配，并检查构建脚本。使用已安装的 DTK、CMake、Python 与目标仓库声明的构建依赖。

### 路线 A · 直接编译一个源文件

从技能根目录运行，`CK_ROOT` 指向源码根目录，`GFX` 为实际架构，`HIPCXX` 可选 aicc 或 hipcc。只在目标 CK 版本提供所需头文件和默认宏时走此路径。已有配套构建目录可将 `BUILD` 指向该目录，优先用它生成的配置头。保留目标工程的架构专用选项。

```bash
set -euo pipefail
export SKILL_DIR="$PWD"
test -d "$CK_ROOT/include/ck_tile"
test -n "$GFX"
work=$(mktemp -d)
echo "$work"
python3 "$SKILL_DIR/scripts/multi_d.py" --make "$work/case" --seed 1701
inc=(-I"$CK_ROOT/include" -I"$CK_ROOT/library/include")
if [[ -n "${BUILD:-}" && -f "$BUILD/include/ck/config.h" ]]; then
  inc=(-I"$BUILD/include" "${inc[@]}")
fi
case "${HIPCXX:-aicc}" in
  aicc)  cc=(aicc -xhip) ;;
  hipcc) cc=(hipcc -x hip) ;;
  *) echo 'select aicc or hipcc' >&2; exit 2 ;;
esac
"${cc[@]}" -std=c++17 -O3 -Wno-bit-int-extension --offload-arch="$GFX" \
  "${inc[@]}" "$SKILL_DIR/assets/ck_multi_d.cpp" \
  -o "$work/ck_multi_d_lab" 2>&1 | tee "$work/build.log"
"$work/ck_multi_d_lab" "$work/case/input.bin" "$work/case/output.bin"
python3 "$SKILL_DIR/scripts/multi_d.py" --check "$work/case"
```

若编译器报宏、类型或链接错误，先对照 `cmake --build "$BUILD" --target tile_example_gemm_multi_d --verbose` 的实际编译行或 `compile_commands.json`。缺少对应目标或需要继承项目配置时用路线 B。无计时的 `launch_kernel` 成功返回零，HIP 启动失败由内部检查报告。运行时还要检查同步及回读，不能用返回时间的正负判断成功。

### 路线 B · 继承项目构建配置

在目标机重新解压技能，进入技能根目录。这段命令会在新目录中按相同种子重新生成输入，无需沿用上一步的终端。以下命令假定 `CK_ROOT` 已指向客户的 Git 源码根目录，`GFX` 为实际设备架构（例如 gfx936）。把当前提交导出到新目录，局部注册一个独立目标，继承工程的架构、包含目录和编译设置。导出不含未提交改动和子模块内容。需要它们时，在完整的隔离源码副本中执行注册和构建部分并记录来源。

```bash
set -euo pipefail
export SKILL_DIR="$PWD"
test -f "$SKILL_DIR/assets/ck_multi_d.cpp"
: "${CK_ROOT:?set CK_ROOT to your CK checkout}"
: "${GFX:?set GFX to the actual target}"
git -C "$CK_ROOT" rev-parse HEAD
work=$(mktemp -d)
echo "$work"
python3 "$SKILL_DIR/scripts/multi_d.py" --make "$work/case" --seed 1701
mkdir "$work/src" "$work/build"
git -C "$CK_ROOT" archive HEAD | tar -x -C "$work/src"
d="$work/src/example_hcu/ck_tile/19_gemm_multi_d"
test -f "$d/CMakeLists.txt"
test -f "$work/src/include/ck_tile/ops/gemm/kernel/gemm_multi_d_kernel.hpp"
test ! -e "$d/ck_multi_d_lab.cpp"
cp "$SKILL_DIR/assets/ck_multi_d.cpp" "$d/ck_multi_d_lab.cpp"
cat >> "$d/CMakeLists.txt" <<'CMAKE'

add_executable(ck_multi_d_lab EXCLUDE_FROM_ALL ck_multi_d_lab.cpp)
target_link_libraries(ck_multi_d_lab PRIVATE utility)
CMAKE
cd "$work/build"
configure="$work/src/script/cmake-ck-dev.sh"
# 从当前 CK 脚本读取唯一的目标架构变量，避免误用默认架构。
target_var=$(awk -F= '/^CK_[A-Z0-9_]+_TARGETS=/ { key=$1; n++ } END { if (n==1) print key }' "$configure")
: "${target_var:?check the target architecture setting in cmake-ck-dev.sh}"
env "$target_var=$GFX" bash "$configure" "$work/src" 2>&1 | tee configure.log
cmake --build . --target ck_multi_d_lab -j 4 2>&1 | tee build.log
./bin/ck_multi_d_lab "$work/case/input.bin" "$work/case/output.bin"
python3 "$SKILL_DIR/scripts/multi_d.py" --check "$work/case"
```

只有程序成功退出并看到 `PASS mismatches 0 of 32768` 才算本例数值通过。重跑请新建用例目录。示例只在独立进程中使用默认流和同步回读。生产扩展接收调用方当前流，按照流的依赖管理内存，去除测试专用的同步与文件操作。

## 进阶实验 · 动态形状与行主序 B

如已有注册 Universal 示例的构建目录，先使用同一组尺寸检查其适配器。这里运行的是项目示例，和固定 Multi-D 实验的乘法旁路不同。

```bash
set -euo pipefail
cmake --build "$BUILD" --target tile_example_gemm_universal -j 4
"$BUILD/bin/tile_example_gemm_universal" -prec=fp16 -b_layout=R \
  -pipeline=compv3 -m=129 -n=264 -k=136 -split_k=1 -v=1 -warmup=0 -repeat=0
```

再按 [框架接入实验](integration.md) 编译包内的 [RR GEMM](../assets/torch_rr/rr_gemm.cu)。该模板开启 M、N、K 三个方向的 padding，按运行时 K 选择尾循环。先验证整块，再用上述尺寸检查两个 N 块、M 尾部和最后 8 个 K 元素。最后让 B 少一列，确认对齐检查会拒绝它。若改成 CompV4，须一并改 host Base、设备流水线、双缓冲和尾循环选择，按 [流水线约束](tile.md) 重新验收。

## 从这里开始修改

- 先把 D1 改为按列的单行缩放。要同时改变文件契约、CPU 参考、参数校验和 D1 访存。当前内核把 D1 当作完整二维张量，直接缩短缓冲区会越界。根据该版 view 对广播 stride 的支持决定用独立列读取还是广播视图。
- 若要改为加偏置再激活，保留 Shape、Partitioner 和主循环。新建 Epilogue，在累加结果的逻辑输出分布上取旁路输入，再做逐元素计算和最终转换。检查激活顺序及必要的中间舍入。
- 先用同一批数据做 A/B，再增加非整块和更长 K。当前例未开启 padding，不能直接接受不整除尺寸。不要将这组固定参数当作通用形状的最优配置。
