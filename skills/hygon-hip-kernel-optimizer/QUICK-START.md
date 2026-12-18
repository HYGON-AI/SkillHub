# Quick Start — 10 分钟跑通第一次优化

---

## 第一步：复制这两个文件

在任意目录新建 `my_first_case/`，把下面两个文件复制进去。

### `kernel.hip` — 一个有性能问题的归约 kernel

```cpp
#include <hip/hip_runtime.h>

// 对长度为 N 的数组做 sum，结果写到 output[0]
__global__ void reduce_sum(const float* input, float* output, int N) {
    extern __shared__ float sdata[];

    int tid  = threadIdx.x;
    int gid  = blockIdx.x * blockDim.x + tid;
    float val = (gid < N) ? input[gid] : 0.0f;

    sdata[tid] = val;
    __syncthreads();

    // ⚠️ 这里用的 warp=32 假设，在 HCU wavefront=64 上是错的
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor(val, mask, 32);   // width=32，HCU 上漏掉一半 lane
    }

    if (tid % 32 == 0) sdata[tid / 32] = val;
    __syncthreads();

    if (tid == 0) {
        float sum = 0;
        for (int i = 0; i < blockDim.x / 32; i++) sum += sdata[i];
        atomicAdd(output, sum);
    }
}

extern "C" void solve(float* input, float* output, int N) {
    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    hipMemset(output, 0, sizeof(float));
    hipLaunchKernelGGL(reduce_sum, blocks, threads,
                       threads * sizeof(float), 0, input, output, N);
}
```

### `ref.py` — 正确性验证（PyTorch 实现）

> **参数规则**：`reference()` 的参数名必须和 `solve()` 的参数名**完全一致**，框架按名字匹配传参。

```python
import torch

def reference(input, output, N):
    # input/output/N 与 solve() 签名一致
    t = torch.tensor(input[:N], dtype=torch.float32)
    return [float(t.sum())]   # 返回期望结果，与 output 形状对应
```

---

## 第二步：选择运行环境

本机直接运行可跳过这一步。使用远程容器时，将下方示例替换为自己的 SSH 目标和容器名。使用本机容器时，只设置 SKILL_DOCKER_CONTAINER。

```bash
export SKILL_SSH_HOST="user@host.example.com"
export SKILL_DOCKER_CONTAINER="your-container"
```

---

## 第三步：一键启动

```bash
SKILL="/path/to/skills/hygon-hip-kernel-optimizer"  # 改为包含 SKILL.md 的实际安装目录

cd my_first_case/

python "$SKILL/scripts/orchestrate.py" setup \
  --baseline ./kernel.hip \
  --ref      ./ref.py \
  --dims     '{"N":1048576}' \
  --iterations 3 \
  --branches   4 \
  --ptr-size   1048576
```

工具会自动：
- 编译并测量 baseline 耗时
- 用 XCU/hipprof 采集硬件指标
- 识别 `width=32` 的 wavefront 归约 bug → 触发 `latency.wavefront_shuffle_reduction` 方法

---

## 第四步：让 Claude 分析 + 生成优化方案

把 `run_*/iterv1/hcu_top.json` 和 `run_*/iterv1/roofline.json` 的内容发给 Claude，Claude 会自动：

1. 分析瓶颈
2. 在 `run_*/iterv1/branches/b1~b4/` 写 4 个优化方向的 kernel

---

## 第五步：跑优化 + 选 champion

```bash
RUN=$(ls -d run_* | tail -1)   # 自动取最新的 run 目录

python "$SKILL/scripts/orchestrate.py" close-iter --run-dir $RUN --iter 1
```

重复 Step 4-5 共 3 轮（iter 2、iter 3）。

---

## 第六步：生成报告

```bash
python "$SKILL/scripts/orchestrate.py" finalize --run-dir $RUN
```

查看结果：

```bash
cat $RUN/summary.md          # 完整优化报告
cat $RUN/final_kernel.hip    # 最终最优 kernel
```

---

## 预期结果

这个 kernel 的主要 bug 是 `__shfl_xor(..., 32)` 在 HCU wavefront=64 上只覆盖半个 wavefront（32 lane 空转）。工具会自动识别 `bound: latency`，选中 `latency.wavefront_shuffle_reduction` 方法修复，典型加速 **~1.9x**：

```
baseline:  0.1053 ms   ← __shfl_xor width=32，一半 lane 空转
iter1:     0.0553 ms   ← width 改为 64 + block size 调优  ✅ 1.90x
iter2/3:   ~0.055 ms   ← 后续方法收益在噪声范围内
speedup:   1.90x
```

setup 完成后可以直接看到 iter1 champion 结果（3 轮迭代在 setup 阶段全部自动完成）。

---

## 遇到问题？

| 报错 | 解决 |
|------|------|
| `solve() signature error` | 去掉参数里的 `const`，不用 `__half*` |
| `close-iter exit 2` | 看 `branches/b1/bench.stderr.txt`，通常是编译错误 |
| `degraded: true` | 加 `--kernel-name reduce_sum` 重跑 profile |
| ref.py 维度不对 | `reference()` 的参数名必须和 `--dims` 里的 key 一致 |

详细文档 → [README.zh.md](./README.zh.md)
