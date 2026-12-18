# Hygon HIP Kernel Optimizer — 技能介绍

> 路径：`skills/hygon-hip-kernel-optimizer/`\
> 适用场景：在 **海光 HCU** 上，对 **HIP/C++ 算子（`.hip` / `.cu` / `.cpp`）或 CK Tile kernel** 做**可复现、有证据链**的迭代性能优化。

---

## 1. 这个 Skill 解决什么问题？

在 Hygon HCU 上优化 HIP kernel，难点通常不在「改几行 C++」，而在：

- HCU wavefront 是 **64**（非 CUDA 的 32），所有 warp-size 假设都需要重新核实；
- gfx936 / gfx938 / gfx92a 在 **MMAC 指令族、FP8 builtin、buffer ops、co-issue 能力** 等行为上不同；
- `hipprof PMC / SQTT` 产物繁杂，需要与 `dccobjdump ISA` 交叉比对才能区分「算法改善」与「偶然 config 碰运气」；
- 现有框架算子（如 TransformerEngine）需要从原始文件提取 `solve()` shim，优化结束后还要写回并跑框架 UT；
- 性能结论必须以 **xcu（优先）或 hipprof PMC/SQTT → roofline → ISA 消融** 为证据才能站得住脚。

本 Skill 提供一套 **结构性预分析、Roofline 驱动、分支择优、固定 config、证据分层** 的闭环工作流：Agent 负责推理与改码，脚本负责在**运行目标 HCU**（本机/容器/远程）上产生可审计的 benchmark / profile / ISA 产物。

**与 Triton 优化 skill 的关系**：HIP skill 使用 `compute.*` / `memory.*` / `latency.*` 方法体系和 `dccobjdump ISA`，区别于 Triton skill 的 `triton.*` 方法命名与 `isa_check.py` 体系。正常迭代不做逐条 Triton 方法映射。

**若无初始 HIP kernel**：先用兄弟 skill `hygon-hip-baseline-generator` 从 `ref.py` + shape JSON 生成 `kernel.hip` / `ref.py` 基线，再进入本优化器。

---

## 2. 完整优化流程图（简明版）

建议先阅读 **阶段总览（§2.1）**，再阅读 **单轮迭代步骤（§2.2）**。图中图例：

- **蓝色**：运行目标 HCU 上由脚本自动执行（测量、验证、状态更新；本机/容器/远程均可）
- **橙色**：由 Agent 完成（知识检索、方案制定、代码修改）
- **灰色菱形**：条件分支

> 产物文件名及与 `SKILL.md` 步骤的对应关系见 **§2.5**。

### 2.1 阶段总览

```mermaid
flowchart TB
  START(["输入<br/>kernel.hip · ref.py · 维度参数"])

  START --> P0

  subgraph P0BOX["阶段 0 · 环境预检"]
    P0["check_env + preflight"] --> O0["确认 solve()/reference() 契约<br/>编译与正确性可通过"]
  end

  O0 --> P1

  subgraph P1BOX["阶段 1 · 初始化"]
    P1["orchestrate.py setup<br/>建立基线 + 第 1 轮 profile/roofline"] --> O1["记录基线耗时<br/>hcu_top.json · roofline.json"]
    O1 --> SEM["结构性预分析<br/>计算公式 + 内存访问模式<br/>历史案例 hip_optimization_memory.md"]
    SEM --> O1s["记录 iterv1/analysis.md<br/>Kernel Computation Logic<br/>Memory Access Analysis<br/>Structural Pre-Pass Result"]
    O1s --> OPT{"是否执行<br/>config tuning sweep?"}
    OPT -->|是| O1b["在候选参数空间中选取较优起点"]
    OPT -->|否| P2IN
    O1b --> P2IN
  end

  P2IN((("阶段 2 · 迭代优化<br/>共 N 轮")))

  subgraph P2BOX["单轮内容见 §2.2"]
    P2["剖析瓶颈 → 检索知识 → 生成候选实现<br/>→ 择优验证 → 更新全局最优"]
  end

  P2IN --> P2
  P2 --> MORE{"是否继续<br/>下一轮?"}
  MORE -->|是| P2IN
  MORE -->|否| P3

  subgraph P3BOX["阶段 3 · 收尾交付"]
    P3["orchestrate.py finalize"] --> O3["summary.md · final_kernel.hip<br/>Retrospective（必填）"]
    O3 --> WB{"是否优化<br/>现有框架文件?"}
    WB -->|是| P4["Champion 写回原始文件<br/>重编框架 + 跑框架 UT"]
    WB -->|否| END
    P4 --> END
  end

  END(["结束"])

  classDef script fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
  classDef agent fill:#ffedd5,stroke:#ea580c,color:#7c2d12
  class P0,P1,P3,P4 script
  class SEM agent
```

### 2.2 单轮迭代步骤（2a–2j，与 SKILL.md 一致）

每轮在 **当前全局最优实现** 基础上推进；目标为在保持正确性的前提下降低耗时。

> **读图说明**\
> - **步骤编号**（与 `SKILL.md` 一致）：看方括号里的 **`2a` … `2j`**。\
> - **`S1`、`S8` 等**：只是本图 Mermaid 的**内部节点名**（连线、上色用）；`S1` 对应内容 **2a**，以此类推见下表。

| 图节点 | 步骤 | 图节点 | 步骤 |
|--------|------|--------|------|
| S1 | 2a | S6 | 2f |
| S2 | 2b | S7 | 2g |
| S3 | 2c | S8 | 2h |
| S4 | 2d | S9 | 2i |
| S5 | 2e | S10 | 2j |

```mermaid
flowchart TB
  LOOPIN((("阶段 2 · 第 i 轮<br/>iterv{i}")))

  LOOPIN --> S1

  S1["2a profile_hcu.py（auto cascade）<br/>xcu → hipprof → timing-only"] --> O1["hcu_top.json<br/>xcu（preferred）或 hipprof（fallback）"]

  O1 --> S2["2b roofline.py<br/>三轴 gap Δ_c / Δ_m / Δ_l"]
  S2 --> O2["roofline.json · axis_budget"]

  O2 --> FAST{"near_peak<br/>三轴均 < 0.15?"}
  FAST -->|是| STOP["建议提前结束迭代<br/>进入阶段 3"]
  FAST -->|否| S3

  S3["2c Agent 检索 KB<br/>（本地 Agent/控制端执行）"] --> O3["kb_evidence.md<br/>或标注 KB 不可用"]

  O3 --> S4["2d Agent 制定优化方案<br/>methods.json · analysis.md"]
  S4 --> O4["validate_methods.py 校验"]

  O4 --> S5["2e Agent 写 K 路分支<br/>同一方法组合，不同 tile/config"]
  S5 --> O5["branches/b1 … bK/kernel.hip"]

  O5 --> S6["2f orchestrate.py close-iter<br/>branch_explore 择优 + correctness"]
  S6 --> O6["本轮 champion · bench.json"]

  O6 --> OK{"编译与<br/>正确性通过?"}
  OK -->|否| S7["2g 修正实现后<br/>重新执行 close-iter"]
  S7 --> S6
  OK -->|是| S8

  S8["2h profile_hcu.py champion<br/>dccobjdump ISA 验证"] --> O8["kernel.hipprof · isa_check.json"]

  O8 --> S9["2i ablate.py 消融归因（可选）"]
  S9 --> O9["attribution.json"]

  O9 --> S10["2j state.py update<br/>更新全局最优与方法历史"]
  S10 --> O10["state.json"]

  O10 --> MORE{"已达预定<br/>迭代次数?"}
  MORE -->|否| LOOPIN
  MORE -->|是| FIN["阶段 3 · 收尾"]
  STOP --> FIN

  classDef script fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
  classDef agent fill:#ffedd5,stroke:#ea580c,color:#7c2d12
  class S1,S2,S6,S8,S9,S10 script
  class S3,S4,S5,S7 agent
```

### 2.3 执行位置分工

```text
  运行目标 HCU                本地 Agent/控制端             运行目标 HCU
  ─────────                   ──────────                   ─────────
  2a 剖析  2b 分类    ──►   2c KB 检索
  (i=1 在 setup 已完成)             │
                               2d 方案  2e 分支实现
                                    │
                               ─────┴──────►  2f 择优  ──►  (失败 → 2g 修复重跑)
                                                    │
                                               2h  2i  2j 验证与状态更新
```

### 2.4 主要分支条件

| 分支 | 判定条件 | 建议处理 |
|------|----------|----------|
| **提前结束** | Roofline 显示三轴均接近上限（near_peak） | 进入阶段 3，撰写总结报告 |
| **本轮失败 exit 2** | 所有分支编译失败或 correctness 失败 | Agent 修正代码后重新执行 **close-iter** |
| **本轮失败 exit 3** | `analysis.md` 缺少 Kernel Computation Logic | 补写完整 `## Kernel Computation Logic` 后重跑 |
| **继续迭代** | 本轮产生有效 champion，且 `i < N` | 以更新后的全局最优为输入，开始第 `i+1` 轮 |

### 2.5 与 SKILL.md 步骤对照

| SKILL 步骤 | 流程简述 | 主要产物 / 脚本 |
|------------|----------|-----------------|
| **0** | 环境预检 | `env.json`（`check_env.py`）；`preflight.py` 通过 |
| **1** `setup` | 初始化与基线；**第 1 轮已含 2a+2b** | `run_*/`、`state.json`、`baseline/bench.json`、`iterv1/hcu_top.json`、`iterv1/roofline.json` |
| **1** pre-pass | 结构性预分析 | `iterv1/analysis.md`：`Kernel Computation Logic`、`Memory Access Analysis`、`Structural Pre-Pass Result` |
| **2a** | profile_hcu.py（xcu 优先 → hipprof 降级 → timing-only） | `iterv{i}/hcu_top.json` |
| **2b** | roofline.py 三轴 gap | `iterv{i}/roofline.json` |
| **2c** | KB 检索（本地） | `kb_evidence.md` 或 `kb_unavailable.json` |
| **2d** | 制定方案 + validate | `methods.json`、`analysis.md` |
| **2e** | 生成分支 | `iterv{i}/branches/b1..bK/kernel.hip` |
| **2f** | branch_explore 择优 | `champion kernel.hip`、`bench.json`、`branch_results.json` |
| **2g** | 修正重试 | 修码后重跑 **`close-iter`** |
| **2h** | champion profile + dccobjdump | `kernel.hipprof.csv`、`isa_check.json` |
| **2i** | 消融归因（可选） | `attribution.json` |
| **2j** | 状态更新 | `state.json` |
| **3** `finalize` | 收尾交付 | `summary.md`、`final_kernel.hip` |
| **3** retrospective | Retrospective（**必填**） | 写入 `summary.md ##  Retrospective` |
| **3** write-back | Champion 写回原始文件（现有算子优化时） | 修改原始 `.cu` / `*_hip.*`；rebuild + UT |

---

## 3. 整体架构：本地推理 + 运行目标取证

运行目标可以是 **本机 HCU、本机容器或 SSH 远程**（见 `SKILL.md` Remote Execution Support），下图不强制「必须远程」。

```mermaid
flowchart TB
  subgraph Local["本地 Agent/控制端"]
    SEM["结构性预分析<br/>计算公式 + 内存访问 + 历史案例检索"]
    KB["本地 KB 检索"]
    Agent["Agent 推理"]
    W["写 analysis.md · methods.json · branches/"]
  end

  subgraph RT["运行目标 HCU（本机 / 容器 / 远程）"]
    S["setup<br/>check_env · preflight · state init<br/>baseline · iterv1 profile+roofline"]
    O["open-iter（i≥2，若上轮未预 profile）"]
    C["close-iter<br/>validate_methods · branch_explore<br/>profile champion · ablate · isa_check · state update"]
    F["finalize<br/>final_kernel.hip · summary.md"]
    WB["champion write-back（现有算子）<br/>rebuild · UT"]
  end

  S --> SEM
  SEM --> KB
  O --> KB
  KB --> Agent --> W
  W --> C
  C -->|还有下一轮| O
  C -->|迭代结束| F
  F -->|现有框架算子| WB
```

| 角色 | 做什么 | 不做什么 |
|------|--------|----------|
| **本地 Agent/控制端** | 结构性预分析、历史 pattern 参考、KB 检索、方法选择、写 kernel / config / `analysis.md` | 不在运行目标安装 KB；不发起 profiler 或编译 |
| **运行目标 HCU** | `orchestrate` 编排下的 benchmark、`profile_hcu`、`dccobjdump`、`state` 更新 | 不做无证据的架构 / ISA 结论 |

---

## 4. 输入契约（开始前必须满足）

### 4.1 文件

| 文件 | 要求 |
|------|------|
| `kernel.hip` / `.cu` / `.cpp` | 暴露 `extern "C" void solve(...)` 入口；或 Python `setup()` / `run_kernel()` |
| `ref.py` | 暴露 `reference(**kwargs)`；**Python 可调用的正确性对照**，可为纯 Python / PyTorch / Triton / HIPC，或通过 Python 接口封装其他 backend |
| shape JSON | 如 `{"N":1048576}` 或 `{"M":4096,"N":4096,"K":4096}` |

### 4.2 `solve()` 签名约束

```cpp
// 正确示范
extern "C" void solve(float* A, float* B, float* C, int M, int N, int K);

// 常见错误
extern "C" void solve(const float* A, __half* B, int h, size_t b);
//                    ^const 不可用   ^__half* 不可用  ^与 argparse 缩写冲突
```

- 指针参数必须是裸 C 类型：`float*`、`int*`、`half*`，**不能有 `const`，不能用 `__half*`**；
- 标量参数必须是 `int` 或 `size_t`，不能是 enum 或自定义 typedef；
- 参数名不能与 `benchmark.py` argparse 缩写（`h`、`b`、`s` 等）冲突，使用完整描述名。

### 4.3 现有框架算子的提取流程

1. 判断提取源（`.cu`/`.cuh`/`.h` 存在则从这里提取，`*_hip.*` 在 build 时自动生成不要动它；若只有 `*_hip.*` 则直接提取）；
2. 将目标 device function 复制到案例目录 `kernel.cu`，去掉框架特有宏/头文件；
3. 在文件底部添加 `extern "C" void solve(...)` shim；
4. **提前查好框架 UT**（`tests/pytorch/` 中 import / call 该函数的 test），记下 `pytest` 命令，write-back 时使用。

### 4.4 远程执行环境变量

将示例中的 SSH 目标替换为自己的用户名和主机名，或使用 SSH 配置中的主机别名。容器名填写目标主机上正在运行的容器。

```bash
export SKILL_SSH_HOST="user@host.example.com"
export SKILL_DOCKER_CONTAINER="your-container"
export SKILL_REMOTE_WORKDIR=/tmp/skill_work   # 可选，默认 /tmp/skill_work
```

不设置上述变量时默认在本机 HCU 运行。设置后，编译、benchmark、profiler 全在容器内执行，产物自动 scp 拷回本地。

---

## 5. 一次完整 Run 的目录结构

运行 `orchestrate.py setup` 后，在 case 目录旁生成：

```text
run_YYYYMMDD_HHMMSS/
├── env.json                  # 环境信息（hipcc 版本、xcu/hipprof 路径、GPU arch）
├── state.json                # 全局状态机（best、方法历史、roofline 历史）
├── baseline/
│   ├── kernel.hip            # 原始 baseline 副本（永久对照）
│   └── bench.json            # baseline 计时（永不覆盖）
├── iterv1/
│   ├── analysis.md           # 结构性预分析 + 每轮诊断
│   ├── methods.json          # 本轮选定方法
│   ├── hcu_top.json          # xcu / hipprof 结构化指标
│   ├── roofline.json         # Δ_c/Δ_m/Δ_l + axis_budget + near_peak
│   ├── best_input.hipprof.csv / .log
│   ├── best_input.hipprof.codeobj_analyze.log
│   ├── kernel.hip            # 本轮 champion
│   ├── kernel.hipprof.csv / .log
│   ├── bench.json            # champion 计时 + correctness
│   ├── attribution.json      # 消融（若有 ablations/）
│   ├── isa_check.json        # dccobjdump 校验
│   └── branches/
│       ├── b1/
│       │   ├── kernel.hip
│       │   └── config.json   # 可选 launch 参数
│       └── b2/ ... bK/
├── iterv2/ ...
├── summary.md                # 总结报告（必须含 Retrospective）
└── final_kernel.hip          # 交付物（烘焙最优 config）
```

---

## 6. 迭代流程（逐步说明）

### 阶段 0：环境与预检

```bash
python <skill>/scripts/check_env.py --out ./env.json
python <skill>/scripts/preflight.py \
  --baseline ./kernel.hip --ref ./ref.py --dims '{"N":1048576}'
```

先用 `rocm-smi` / `hy-smi` 检查 HCU 使用率，固定空闲卡 `HIP_VISIBLE_DEVICES`。确认 `xcu` / `hipprof` / `dccobjdump` / `hipcc` 可用；`xcu` 缺失时 workflow 自动降级到 `hipprof`。

### 阶段 1：Setup（初始化 + 第 1 轮 open）

```bash
python <skill>/scripts/orchestrate.py setup \
  --baseline ./kernel.hip \
  --ref ./ref.py \
  --dims '{"N":1048576}' \
  --iterations 3 \
  --branches 4 \
  --ptr-size 1048576
```

内部顺序：

1. `state.py init` → 创建 `run_*`、`baseline/` 副本、`iterv1..N/`；
2. `seed-baseline` → 记录 **baseline 时间**（`baseline/bench.json`）；
3. `profile_hcu --which best_input` → xcu 优先 / hipprof 降级 / timing-only 兜底；
4. `roofline.py` → 三轴 gap 与 **axis_budget**。

#### 1.B 本地 Agent：结构性预分析（`setup` 后）

在 `setup` 完成后、写 `methods.json` 前，必须完成以下分析并写入 `iterv1/analysis.md`：

1. **`## Kernel Computation Logic`**：tensor 角色与 shape、数学公式、线程/block 映射；
2. **`## Memory Access Analysis`**：global 访问 coalescing、LDS 布局、bank conflict 风险、wavefront 对齐；
3. **`## Structural Pre-Pass Result`**：综合结论与首轮候选；
4. 用 `references/hip_optimization_memory.md` 检索历史案例，记录匹配、类比和拒绝原因。

### 阶段 2：单轮迭代

每一轮 `iterv{i}` 分为 **确定性脚本段** 与 **Agent 推理段**。

#### 2.A 确定性：测量与分类（运行目标）

| 步骤 | 脚本 | 产出 |
|------|------|------|
| **2a** | `profile_hcu.py --which best_input` | `hcu_top.json`（xcu 优先）|
| **2b** | `roofline.py` | `roofline.json`、`axis_budget` |

> **验证 profile 是否退化**：检查 `hcu_top.json → "degraded"`。若 `true` 或 `metric_count_collected == 0`，参考 §8.2 修正 xcu kernel filter 后重跑，不要直接用退化数据选方法。

#### 2.B 本地：方法选择与分支实现（**2c–2e**）

读取 `roofline.json`、`hcu_top.json`、`state.json`，然后：

1. **`methods.json`** — 每轴最多 **2** 个方法（总预算 3，按 roofline 比例分配），须通过 `validate_methods.py`；
2. **`analysis.md`** — 诊断、优先级扫描、跳过理由、分支表；
3. **`branches/b1..bK/kernel.hip`** + 各分支可选 `config.json`。

#### 2.C 确定性：关闭本轮（**2f–2j**）

```bash
python <skill>/scripts/orchestrate.py close-iter \
  --run-dir ./run_YYYYMMDD_HHMMSS \
  --iter 1
```

内部：`validate_methods.py` → `branch_explore.py` 择优 → `profile_hcu champion` → `dccobjdump ISA` → `ablate.py` → `state.py update`。

### 阶段 3：Finalize + Retrospective

```bash
python <skill>/scripts/orchestrate.py finalize \
  --run-dir ./run_YYYYMMDD_HHMMSS
```

产出 `final_kernel.hip`、`summary.md`。**Retrospective 章节为强制项**（见 §11），否则视为未完成。

---

## 7. Roofline 与「优化预算」

### 7.1 三轴 gap（Δ）

`roofline.py` 从 `hcu_top.json` 估算：

| 轴 | 含义（简化） | 典型信号 |
|----|--------------|----------|
| **compute** `delta_compute` | 离算力屋顶还有多远 | `SQ_BUSY_CYCLES`、`SQ_INSTS_MMOP` / MMAC 利用率 |
| **memory** `delta_memory` | 离带宽屋顶还有多远 | `TCC_BUSY`、HBM/L2/VL1 访问计数、coalescing 率 |
| **latency** `delta_latency` | stall / wait 压力 | SQTT `waitcnt`、barrier、高 VGPR 压力 |

`bound` 取 gap **最大** 的一轴（`compute` / `bandwidth` / `latency`），用于本轮主攻方向。

### 7.2 axis_budget（每轮最多选几个方法）

- 总方法槽位：**3**
- 单轴上限：**2**
- 按三轴 gap **比例分配** 整数槽位；gap < 0.10 的轴 budget 为 0

示例：若 `delta_memory=0.7, delta_compute=0.2, delta_latency=0.1` → 预算为 memory=2, compute=1, latency=0。

### 7.3 Near-peak 早停

当三者均 < `0.15`（`NEAR_PEAK_THRESHOLD`）：

```json
"near_peak": true,
"bound": "near_peak"
```

`setup` / `open-iter` / `close-iter` 会提示 `early_stop: true` — **建议停止迭代**。这是建议性退出，不是强制 kill；若认为 profiler 降级导致误判可继续，但须在 `analysis.md` 说明。

### 7.4 Profiler 降级时

`hcu_top.degraded=true` 时 roofline 回退为各轴 Δ≈0.5，`bound: unknown`。此时应仍以 timing 驱动改码，在报告中明确标记 **roofline 分类为 fallback**。

---

## 8. 如何优化一个 HIP Kernel？（方法论）

### 8.1 证据层级（从高到低）

1. **正确性 + 固定 config 下的 timing**
2. **xcu / XCompute 硬件指标**（memory_workload、speed_of_light、compute_workload，`hcu_top.json`）
3. **hipprof PMC / SQTT 降级证据**（`hcu_top.json`）
4. **dccobjdump** 最终 ISA / 资源（VGPR、LDS、occupancy）
5. **本地 HCU KB / 可追溯源码**（Hygon 特有行为）

**禁止**：仅凭源码推断 coalescing；无 `dccobjdump` 验证就声明 `verified=true`（对需要 ISA 的方法）。

### 8.2 Hygon HCU 关键概念（选方法前建议理解）

| 概念 | 说明 |
|------|------|
| **Wavefront = 64** | 所有 CUDA warp-32 假设必须重新核实；`blockDim.x` 应为 64 的倍数 |
| **CK Tile 优先** | GEMM/conv/norm/MoE/attention 首选 CK Tile 具名 pipeline，不要直接移植 CUTLASS 假设 |
| **MMAC 指令族** | `v_mmac_*` / MMOP；gfx938/gfx92a 额外支持 FP8 MLS |
| **gfx92a co-issue** | 同一 SIMD 上不同 wave 可同时执行 MMAC 和 VALU；需 VGPR 分组、≥2 waves/SIMD，使用 `-mllvm -co-issue-vgpr-size=<Size>` 或 `hcu_co_issue_vgpr_size(Size)` |
| **buffer ops** | `buffer_load_dwordx4` 等向量化 load；cache 行为与 global 有差异 |
| **ds_read 变体** | `ds_read_m32x16_b16` / `_alt`，由 LinearLayout 决定 |
| **FP8 builtin（gfx938/gfx92a）** | `__builtin_hcu_cvt_f32_fp8`、`__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts` 等，必须 compile-probe |

### 8.3 xcu kernel filter 异常排查

**症状**：`hcu_top.json` 中 `degraded=true` 或 `metric_count_collected=0`，`xcu_kernel_filter` 值为 `__launch_bounds__` 或以 `__` 开头。

**原因**：`profile_xcu.py` 的正则从 `__global__` 后面提取 kernel 名，若 `__launch_bounds__(...)` 紧跟 `__global__`，老版本会错误提取 `launch_bounds`。

**修复**：显式传递 `--kernel-name <actual_kernel_fn_name>` 给 `profile_hcu.py`，或使用 `--no-kernel-filter` 不过滤。

### 8.4 方法选择规则（摘要）

1. 确认结构性预分析已写入 `analysis.md`；
2. 用 roofline + hcu_top 分类瓶颈；
3. 按 **priority** 扫描 catalog，对有正 budget 的轴选方法；
4. **跳过**已试且证据未变的方法、架构/dtype 不支持的方法；
5. 方法保持 **正交**（同一 tile 改动不要记两个 method id）；
6. 在 `analysis.md` 解释每个**选中**与**高优先级未选**的理由。

---

## 9. 多轮迭代：如何进行「下一步」？

### 9.1 状态机里什么在变？

`state.json` 核心字段：

| 字段 | 含义 |
|------|------|
| `baseline_file` | 首轮 baseline 副本（只读对照） |
| `best_file` | 当前全局最优 kernel 路径 |
| `best_metric_ms` | 当前 best 耗时 |
| `selected_methods` | 所有尝试过的方法（**method id 不可复用**） |
| `effective_methods` | 验证有效且通常有提速 |
| `ineffective_methods` | 试过但无明显收益 |
| `implementation_failed_methods` | 快但 ISA/dccobjdump 证据缺失 |
| `roofline_history` | 每轮 bound 与 Δ 演变 |
| `frontier` | 非 champion 分支候选 |

### 9.2 Baseline vs Best vs 每轮 iterv 的关系

```text
baseline/bench.json     ← 永远对应「用户提交的初始 kernel」
        │
        ▼  (iter1 若改进)
best_file / best_metric_ms  ← 滚动最优，作为 iter2 的「输入画像」对象
        │
        ├── iterv1/kernel.hip   ← iter1 champion 快照
        ├── iterv2/kernel.hip   ← iter2 champion（可能替换 best）
        └── ...
final_kernel.hip         ← 来自最终 best_file 烘焙
```

### 9.3 何时不必开下一轮？

| 条件 | 建议动作 |
|------|----------|
| `near_peak: true` | finalize + 写总结 |
| 已达 `iterations_total` | finalize |
| 连续轮次无改进（< noise threshold 2%）且 roofline 变化小 | 可提前 finalize，说明「收益递减」 |
| 方法库对该瓶颈枯竭（高优先级均 skipped） | finalize，列出未探索的 frontier / 建议 |

### 9.4 close-iter 失败时的修复循环

| exit 状态 | 含义 | Agent 动作 |
|-----------|------|------------|
| `2` | 所有分支编译或 correctness 失败 | 修语法 / 接口 / 正确性后**重跑 close-iter** |
| `3` | `analysis.md` 缺少 `## Kernel Computation Logic` | 补写完整章节后**重跑 close-iter** |

**重试时只跑 close-iter**，不要重跑 setup 或 open-iter。

---

## 10. 退出条件一览

| 类型 | 条件 | 强制性 |
|------|------|--------|
| **计划内结束** | 完成 `iterations_total` 轮 | 由 setup 参数决定 |
| **Roofline 早停** | `near_peak` 且 Agent 认可 profiler 可信 | 建议性 |
| **人工停止** | 用户满意或时间预算用尽 | — |
| **无法继续** | 反复 correctness 失败且无法修复 | 应 finalize 并如实报告 |
| **工具链阻断** | 无 GPU / hipcc 不可用 | preflight/setup 失败，无法开始 |

改进判定（`state.py update`）：

```text
new_ms < best_before * (1 - noise_threshold_pct/100)   # 默认 2%
且 correctness.passed == True
```

---

## 11. 总结报告（`summary.md`）应写什么？

`summarize.py` 生成结构化骨架；**`## Retrospective` 章节为强制项**，不可留 placeholder。

### 11.1 脚本自动生成的章节

- **概要**：shape / baseline / best / speedup / final config / profiler 利用率；
- **最终 Kernel 快照与指标**：kernel、timing、launch config、GPU 环境、硬件指标；
- **迭代时间线 / Roofline 历史 / 方法汇总 / 指标来源**。

### 11.2 Agent 必须补充的 Retrospective

#### A. 结果结论

- 最终是否 **correct**、相对 baseline 的 **speedup**；
- 哪几轮带来主要收益、哪几轮无效或回退；
- benchmark 使用的卡，是否空闲/独占；若受污染需说明；
- 是否向 `references/hip_optimization_memory.md` 追加可复用 entry；若没有，说明原因。

#### B. 当前瓶颈（成功 case）

结合最后一轮 `roofline.json` + `hcu_top.json` + `isa_check.json`：

| 若 bound 为 | 应分析 | 可提的下一步 |
|-------------|--------|--------------|
| **compute** | MMAC 利用率、wavefront 占用、`v_mmac_*` 出现频次 | tile shape 调整、精度降级（FP16/FP8）、split-K |
| **bandwidth** | HBM / L2 / VL1 利用率、buffer_load vs global_load、coalescing 率 | 向量化 load（`dwordx4`）、内存融合、LDS 复用 |
| **latency** | waitcnt 频率、LDS bank conflict、VGPR 压力、barrier 数量 | pipeline staging、sync 减少、occupancy 提升 |
| **near_peak** | 三轴 Δ 均小 | 换 shape、融合算子、上层 graph 优化 |

#### C. 失败 / 未达标 case（同样必须写）

| 失败类型 | 报告要点 |
|----------|----------|
| 无提速 | 哪条轴仍是主瓶颈？已试方法为何无效（attribution + ISA）？ |
| `implementation_failed` | 预期 ISA（如 `v_mmac`）为何未出现？dccobjdump dump 完整了吗？ |
| KB-degraded | 哪些结论缺乏 KB/ISA 支撑，只能标为假设？ |
| Profiler degraded | 明确不能声称 compute/memory 谁主导，只能引用 timing |

#### D. 优化建议（可执行清单）

分**短期**（下一轮 iter 可做的 1–3 条）与**中期**（需改架构/换 op/扩参数范围）。

---

## 12. Champion 写回（现有框架算子）

优化结束后的完整写回流程：

1. **确定写回目标**：`.cu`/`.cuh`/`.h` 存在时写回它（`*_hip.*` 由 build 自动生成）；只有 `*_hip.*` 时写回它；
2. **diff 应用**：对比 champion vs baseline，只应用改动代码区域，**不要复制** `extern "C" void solve(...)` shim 和独立头文件；
3. **rebuild 框架**（如 `python setup.py build_ext --inplace`），hipify 步骤会重新生成 `*_hip.*`；
4. **运行框架 UT**（`tests/pytorch/` 中 import 该函数的测试），只有 exit 0 才算完成；
5. 若 UT 失败，诊断并修复后重新执行步骤 2–4。

---

## 13. 常用命令速查

```bash
# 1. 环境预检
python <skill>/scripts/check_env.py --out ./env.json
python <skill>/scripts/preflight.py \
  --baseline ./kernel.hip --ref ./ref.py --dims '{"N":1048576}'

# 2. 初始化 + 基线
python <skill>/scripts/orchestrate.py setup \
  --baseline ./kernel.hip --ref ./ref.py \
  --dims '{"N":1048576}' \
  --iterations 3 --branches 4 --ptr-size 1048576

# 3. Agent 结构性预分析后，验证 methods
python <skill>/scripts/validate_methods.py \
  --methods ./run_*/iterv1/methods.json \
  --state ./run_*/state.json \
  --registry <skill>/references/method_registry.json

# 4. 关闭本轮
python <skill>/scripts/orchestrate.py close-iter \
  --run-dir ./run_YYYYMMDD_HHMMSS --iter 1

# 5. 收尾
python <skill>/scripts/orchestrate.py finalize \
  --run-dir ./run_YYYYMMDD_HHMMSS
```

第 2 轮及以后若单独 open：

```bash
python <skill>/scripts/orchestrate.py open-iter \
  --run-dir ./run_YYYYMMDD_HHMMSS --iter 2
# → Agent 写 methods/branches → close-iter --iter 2
```

在远程容器中执行前，请替换示例中的 SSH 目标和容器名。

```bash
export SKILL_SSH_HOST="user@host.example.com"
export SKILL_DOCKER_CONTAINER="your-container"
python <skill>/scripts/orchestrate.py setup ...
```

---

## 14. 与团队协作时的「技术探讨」检查清单

讨论某一轮优化是否「站得住」时，可逐项核对：

1. **Config 是否固定？** `bench.json.active_config` 记录了吗？
2. **Roofline 是否可信？** `degraded` 标志？xcu / hipprof 哪个实际跑了？
3. **方法是否与证据匹配？** `isa_check.json` 中 `verified` / `implementation_failed`？
4. **提速是否来自 config alone？** `attribution.json` 支持吗？
5. **Hygon 特有假设是否有 KB 或 ISA 证据？** MMAC 指令、FP8 builtin、buffer ops？
6. **分支探索是否充分？** frontier 里有接近 champion 但未选中的点吗？
7. **Retrospective 是否覆盖失败路径？** 无效方法 + 剩余瓶颈 + 下一步？

---

## 15. 参考文件索引

| 文件 | 用途 |
|------|------|
| `SKILL.md` | Agent 操作主规范 |
| `examples/walkthrough.md` | 端到端示例 |
| `templates/iteration_report.md` | 单轮 `analysis.md` 模板 |
| `templates/methods.schema.json` | `methods.json` schema |
| `references/optimization_catalog.md` | 方法目录（按轴 + 优先级） |
| `references/method_registry.json` | 方法注册表（id / priority / ISA 签名） |
| `references/hcu_metrics_guide.md` | hipprof PMC/SQTT 指标解读 |
| `references/hcu_isa_signatures.json` | dccobjdump 模式匹配签名 |
| `references/hcu_arch_and_hip_notes.md` | 架构与 HIP 说明（wavefront、MMAC、CK Tile、LDS、waitcnt） |
| `references/hip_optimization_memory.md` | 历史可复用 HIP 优化 pattern |

---

## 16. 一句话总结

**Hygon HIP Kernel Optimizer** 把 HCU 上的 HIP/C++ 算子优化变成一条可审计流水线：**setup/profile/roofline → 结构性预分析 → KB/catalog 选方法 → 多分支实测 → xcu/hipprof 复测 → dccobjdump ISA 校验 → 消融归因 → 滚动 best → Retrospective 总结**；Agent 负责「改什么、为什么」，脚本负责「证据是什么」。
