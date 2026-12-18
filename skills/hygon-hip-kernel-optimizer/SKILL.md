---
name: hygon-hip-kernel-optimizer
description: Iteratively optimize Hygon HCU HIP/C++ and CK Tile kernels through roofline-guided branch-and-select tuning with hipprof PMC/SQTT profiling, fixed-baseline benchmarking, dccobjdump ISA verification, ablation attribution, local KB evidence, and gfx936/gfx938/gfx92a-aware optimization references. Use when the user asks to optimize a HIP kernel, speed up a Hygon HCU C++ operator, improve a CK Tile kernel, profile a .hip/.cu file, or run iterative kernel tuning with hipprof evidence.
---

# Hygon HIP Kernel Iterative Optimizer

Given `kernel.hip` (or `.cu`/`.py`) + `ref.py` + shape JSON / `--dims`, run a roofline-guided, branch-and-select optimization loop on a Hygon HCU runtime target with hipprof PMC evidence, dccobjdump ISA verification, and fixed-config benchmarking.

## User Script Auto-Detection

Before any benchmark or profiling step, the skill searches the case directory (and one level up) for user-provided scripts. When found, they take priority over the built-in scripts.

### Benchmark script (`user_benchmark`)

Searched by well-known names first:
`bench.py`, `benchmark.py`, `run_bench.py`, `perf.py`, `run_benchmark.py`, `test_perf.py`

If none match, falls back to content heuristic: files containing `average_ms`, `elapsed_time`, `benchmark`, `warmup`, `repeat`, `torch.cuda.Event`, etc.

When a user benchmark is found, it replaces the built-in `benchmark.py` for **all** compile, timing, and branch-explore calls throughout the entire run. The path is stored in `state.json → user_benchmark`.

### Compile script (`user_compile`)

Searched by well-known names first:
`compile.sh`, `build.sh`, `compile.py`, `build.py`, `compile_hip.py`, `build_hip.sh`, `make.sh`, `Makefile`

If none match, falls back to content heuristic: files containing `hipcc`, `aicc`, `offload-arch`, `hipify`, `-fPIC`, `-shared`, etc.

When a user compile script is found, it replaces the built-in compile logic for **all** HIP compilation calls. The path is stored in `state.json → user_compile`.

**Script calling convention:**
- `.py` script: invoked as `python <script> <source_file> <output_so> <arch>`
- `.sh` / other: invoked via `bash <script>` with env vars `USER_COMPILE_SRC`, `USER_COMPILE_OUT`, `USER_COMPILE_ARCH`

**Explicit override:**
```bash
python <skill>/scripts/orchestrate.py setup \
  --baseline ./kernel.hip \
  --ref ./ref.py \
  --dims '{"N":1048576}' \
  --user-compile ./compile.sh
```

### UT script (`user_ut`)

Searched by well-known names first:
`test.py`, `ut.py`, `unit_test.py`, `run_test.py`, `validate.py`, `check.py`, `test_op.py`, `test_kernel.py`

If none match, falls back to content heuristic: files containing `def test_`, `pytest.mark`, `unittest.TestCase`, etc.

When a user UT is found:
1. **Preflight** (`orchestrate.py setup`) runs it first via `pytest -v --tb=short`. If it fails, setup aborts — fix the baseline before starting the loop.
2. **Each iteration** (`close-iter`): after the champion passes `ref.py` correctness, the user UT is re-run. A failure exits with code 2 so the agent can fix and retry `close-iter`.

The path is stored in `state.json → user_ut`.

### Explicit override

To skip auto-discovery and point directly to a specific script:
```bash
python <skill>/scripts/orchestrate.py setup \
  --baseline ./kernel.hip \
  --ref ./ref.py \
  --dims '{"N":1048576}' \
  --user-benchmark ./my_bench.py \
  --user-ut ./my_test.py
```

### Fallback

If no user benchmark is found → built-in `benchmark.py` is used.
If no user UT is found → correctness is checked via `ref.py` only (existing behavior).

## Required Inputs

- `kernel.hip` (or `.cu`, `.cpp`, `.cc`, `.cxx`, `.py`) exposing:
  - For HIP/C++: `extern "C" void solve(...)` — this is the **input baseline**.
  - For Python: `setup(**kwargs)` and `run_kernel(**kwargs)` — same Python contract as the triton optimizer.
- `ref.py` exposing `reference(**kwargs)` — **Python-callable correctness oracle only**. May be pure Python/PyTorch, wrapped Triton, or another backend behind a Python interface.
- Shape selection: `--dims` JSON dict like `{"N":1048576}` or `{"M":4096,"N":4096,"K":4096}`.

If the user only has a reference implementation and shape but no compiled kernel, first use sibling `hygon-hip-baseline-generator` to generate and validate `kernel.hip` + `ref.py`.

**Optimizing an existing kernel (e.g. a TE operator)**: do NOT write a new kernel from scratch. Instead:
1. Extract the target device function(s) verbatim from the original file into a standalone `kernel.cu` in the case directory, stripping framework-specific macros/headers that prevent standalone compilation.
   - **Which file to extract from**: if the framework uses a hipify build pipeline (e.g. TransformerEngine), decide as follows:
     - If both a `.cu`/`.cuh`/`.h` source and a corresponding `*_hip.*` file exist → extract from the `.cu`/`.cuh`/`.h` file; the `*_hip.*` is auto-generated at build time and will be overwritten.
     - If only a `*_hip.*` file exists (no corresponding `.cu`) → extract from the `*_hip.*` file directly.
     - When unsure, list the directory and check for a same-named `.cu` counterpart before deciding.
   - **Discover the framework UT upfront** (before starting the optimization loop): search `tests/pytorch/` for test functions that reference the operator by name. Record the exact `pytest` command. This will be used in write-back verification and must not be looked up for the first time at that step.
2. Add a thin `extern "C" void solve(...)` shim at the bottom — this is the only new code needed.
3. Write `ref.py` with `reference(**kwargs)`. For stochastic kernels (dropout, RNG-based ops) where element-wise comparison is impossible, set module-level `atol`/`rtol` wide enough to skip value comparison; correctness is covered by the framework's own UT.
4. Run the optimization loop normally; champion diff goes back into the original file, not into `kernel.cu`.

`<skill>` in command examples resolves to the installed skill directory (absolute path to this `hygon-hip-kernel-optimizer/` directory).

## Remote Execution Support

All profiling, compilation, and GPU detection run **where the kernel runs** — not necessarily on the machine running this skill.

For a remote container, replace the examples with the SSH target and container supplied by the user. An SSH alias also works. For a local container, set only `SKILL_DOCKER_CONTAINER`.

| Variable | Example | Meaning |
|----------|---------|---------|
| `SKILL_SSH_HOST` | `user@host.example.com` | SSH target host |
| `SKILL_DOCKER_CONTAINER` | `your-container` | docker container name on that host |
| `SKILL_REMOTE_WORKDIR` | `/tmp/skill_work` | scratch dir inside container (default: `/tmp/skill_work`) |

**Local HCU** (default — no variables needed): all tools run locally.

**Remote SSH + docker**:
```bash
export SKILL_SSH_HOST="user@host.example.com"
export SKILL_DOCKER_CONTAINER="your-container"
python <skill>/scripts/orchestrate.py setup ...
```

When these variables are set:
- `check_env.py` detects xcu, hipprof, hipcc, GPU arch **inside the container**
- `benchmark.py` compiles kernel **inside the container**, pulls `.so` back for ctypes loading
- `profile_xcu.py` / `profile_hipprof.py` run profiler **inside the container**
- File sync uses `scp` + `docker cp` automatically

**xcu discovery**: the skill always searches known install paths on the execution host:
- `/opt/xcompute-4.4.4/XCompute/bin/xcu`
- `/opt/xcompute/XCompute/bin/xcu`
- PATH lookup via `which xcu`
- Override with `XCU_BIN_PATH` env var

**hipprof discovery**: searched at `/opt/dtk/bin/hipprof`, PATH, and env from `state.json`.

## Source Mutation Boundary

Treat case-root source files as read-only unless the user explicitly requests changes there.

- Do **not** edit the original `./kernel.hip`, `./ref.py`, or other hand-authored case files.
- Run `scripts/orchestrate.py setup` to create `run_YYYYMMDD_HHMMSS/`, then do all optimization work on files inside that run directory.
- Safe editable locations: `run_YYYYMMDD_HHMMSS/baseline/`, `iterv*/branches/*/`, iteration reports, config JSON, and final promoted outputs.
- Case-root delivery artifacts managed by this skill (e.g. `optimization_summary.md`, `final_kernel.hip`) may be written when required, but must not overwrite native case sources unless the user requests it.

## Runtime Boundary

The optimizer requires HCU runtime evidence but does not depend on any specific remote-execution skill. Before evidence-generating commands, identify the runtime target, working directory, GPU device policy, and copyback path when remote. Keep local KB/source inspection on the agent side; use the runtime target for HIP compilation, benchmark, profiling, and `dccobjdump`.

**Profiler cascade**: `profile_hcu.py` auto-detects and tries backends in order — do not call sub-scripts directly unless forcing a specific backend:
1. **xcu** (preferred) — richer `memory_workload`, `speed_of_light`, `compute_workload` sections. Used when `xcu` binary is found and exits 0.
2. **hipprof** (fallback) — DTK PMC/SQTT profiling. Used when xcu is absent or fails.
3. **timing-only** (last resort) — when both xcu and hipprof are unavailable/failed. Runs `benchmark.py` for wall-clock timing only, writes a degraded `hcu_top.json` so the loop can continue. Roofline falls back to equal 0.5 axis budgets (`bound: unknown`).

Force a specific backend with `--profiler xcu|hipprof|timing`. Forcing xcu or hipprof when the binary is absent exits with an error (no further fallback). Default is `--profiler auto`.

## Core Loop

0. **Native autotune fairness pre-pass**: if `kernel.py` (Python backend) contains a tunable config space, record the best config for the target shape first. Bake it as `DEFAULT_CONFIG` or pass through `--config-json`. For `.hip`/C++ files, record any pre-existing `__launch_bounds__` or hard-coded tile parameters as baseline config provenance.

1. **Setup**: run `scripts/orchestrate.py setup` once per baseline/dims to create `run_YYYYMMDD_HHMMSS/`, validate `solve()`/`reference()` contract, seed baseline benchmark, profile iter 1 (xcu preferred → hipprof fallback), and produce `roofline.json`. Do not rerun setup for the same dims; reuse existing `state.json` with `open-iter`, `close-iter`, `finalize`.

2. **Semantic / structural pre-pass**: before config tuning, analyze the kernel:
   - For HIP/C++ kernels: derive the computation formula, identify loop structure, thread/block mapping, memory access patterns, LDS usage, and wavefront occupancy.
   - For Python kernels: additionally analyze tiling and autotunable parameters.
   - Review `references/hip_optimization_memory.md` for historical case matches.
   - Record `## Kernel Computation Logic`, `## Memory Access Analysis`, `## Structural Pre-Pass Result` in `iterv1/analysis.md`.

3. **Fixed-config benchmarking**: for Python-backend kernels, scan finite config key/range when possible. For HIP/C++ kernels, tune launch parameters (block size, tile sizes, vector width) as the config space.

4. **Per iteration**: profile + roofline → query KB → select methods → write branch kernels → validate → close iteration → profile champion → ablate → ISA check → update state.

5. **Finalize**: run `scripts/orchestrate.py finalize`, verify deliverables, write `summary.md`. Then immediately fill in the `## Retrospective` section — this is **mandatory, not optional**:
   - For each effective method: explain WHY it worked, citing specific profiler metrics (e.g. `vl1_buffer_coalescing_pct`, `hbm_bandwidth_gbs`, ISA patterns found by dccobjdump).
   - For each ineffective/regressed method: explain WHY it failed (dependency chain, compiler behavior, occupancy trade-off, etc.).
   - Describe how the roofline `bound` shifted across iterations and why.
   - List concrete next steps if more iterations would be useful.
   - Read `iterv{i}/hcu_top.json → derived_metrics`, `compute`, `memory`, `latency` fields for the per-iter profiler data backing the retrospective. Do NOT leave the placeholder text.

6. **Champion write-back** (when optimizing an existing file): after finalize + retrospective, apply the champion diff to the original source file, rebuild the framework, and run the framework's **PyTorch extension** UT to confirm correctness. Do not treat `kernel.cu` in the case directory as the final deliverable.

   Exact sequence:
   1. **Determine write-back target** — apply the same decision used during extraction:
      - If a `.cu`/`.cuh`/`.h` source exists alongside the `*_hip.*` file → write back to the `.cu`/`.cuh`/`.h` file. Do **not** touch the `*_hip.*` file; it will be regenerated by the hipify build step automatically.
      - If only a `*_hip.*` exists (no `.cu` counterpart) → write back to the `*_hip.*` file directly.
   2. Apply only the changes present in the champion kernel: identify modified code regions by diffing champion vs baseline; do NOT copy the entire standalone harness (drop `extern "C" void solve()`, standalone headers, etc.).
   3. Copy the patched file back to the original path.
   4. Rebuild the framework (e.g. `python setup.py build_ext --inplace` for TE). The hipify step runs as part of the build; verify by checking that the `*_hip.*` file timestamp is newer than the patched `.cu` after the build completes.
   5. Find the relevant PyTorch test: search `tests/pytorch/` for files that import or call the optimized function by name. Ignore Jax, C++ gtest, and other framework tests unless the user asks.
   6. Run the test. Only report success after the test exits 0. If it fails, diagnose and fix before reporting done.

```text
0. check_env + preflight    -> env.json; validate solve()/reference() contract
1. orchestrate.py setup     -> run_YYYYMMDD_HHMMSS/, seed baseline, profile+roofline iter 1
   Agent structural pre-pass -> iterv1/analysis.md: computation logic + memory analysis +
                                 structural pre-pass result;
                                 references/hip_optimization_memory.md historical review
2. for i in 1..N:
     a. open-iter (or setup for i=1): profile_hcu.py auto cascade
           xcu (preferred) → hipprof (fallback) → timing-only (last resort)
           -> hcu_top.json  [degraded=true + timing_only=true if no profiler found]
     b. roofline.py: delta_c, delta_m, delta_l     -> roofline.json + axis_budget
        if near_peak (all deltas < 0.15) -> early stop
     c. Agent reads KB, picks methods (b_axis per axis, cap=2) -> methods.json + analysis.md
        validate_methods.py before branches
     d. Agent writes K branch kernels (same methods, diff tiles/configs)
     e. orchestrate.py close-iter / branch_explore -> champion kernel + bench.json
     f. if champion FAIL: fix sources/configs and retry close-iter
     g. profile_hcu.py champion (auto cascade) + dccobjdump ISA -> kernel.hipprof + isa_check.json
     h. ablate.py                                 -> attribution.json
     i. isa_check.py (dccobjdump patterns)        -> isa_check.json
     j. state.py update                           -> state.json (+ method lists)
3. orchestrate.py finalize   -> summary.md, final_kernel.hip (or .py)
4. Agent fills summary.md ## Retrospective (MANDATORY):
     - per effective method: profiler metric evidence + ISA pattern found
     - per ineffective method: root cause
     - roofline bound shift narrative across iterations
     - next steps
5. (existing-file only) champion write-back:
     - diff champion vs baseline, apply changes to original source
     - rebuild framework
     - find & run pytorch UT, verify exit 0
```

## Minimal Command Flow

```bash
python <skill>/scripts/orchestrate.py setup \
  --baseline ./kernel.hip \
  --ref ./ref.py \
  --dims '{"N":1048576}' \
  --iterations 3 \
  --branches 4 \
  --ptr-size 1048576

# Agent-side structural pre-pass:
# 1. Analyze computation logic and memory access patterns.
# 2. Review references/hip_optimization_memory.md.
# 3. Write iterv1/analysis.md minimum:
#      ## Kernel Computation Logic
#      ## Memory Access Analysis
#      ## Structural Pre-Pass Result

python <skill>/scripts/validate_methods.py \
  --methods ./run_*/iterv1/methods.json \
  --state ./run_*/state.json \
  --registry <skill>/references/method_registry.json

python <skill>/scripts/orchestrate.py close-iter \
  --run-dir ./run_YYYYMMDD_HHMMSS \
  --iter 1

python <skill>/scripts/orchestrate.py finalize \
  --run-dir ./run_YYYYMMDD_HHMMSS
```

## Loop Outputs

Per-iteration outputs under `iterv{i}/` normally include:

- `methods.json`
- `analysis.md`
- `roofline.json`
- `hcu_top.json`
- `bench.json`
- `attribution.json`
- `isa_check.json`
- `best_input.hipprof.csv`, `best_input.hipprof.log`
- `kernel.hipprof.csv`, `kernel.hipprof.log`
- `best_input.hipprof.codeobj_analyze.log`
- `branches/b{1..K}/`

## Hard Rules

- **User scripts take priority**: if `state.json` contains a `user_benchmark`, `user_ut`, or `user_compile` path, use it for every corresponding call. Never silently fall back to the built-in scripts when a user script is recorded in state.
- **No stopping to ask the user**: once a task starts, complete the full loop autonomously — setup → iterations → finalize → retrospective → write-back → UT — without pausing mid-flow to ask for input. The only exception is a genuine environment failure (container down, disk full, hardware error) that cannot be resolved by the agent alone.
- **Wavefront = 64**: every CUDA warp-32 assumption must be rechecked. `blockDim.x` divisible by 64, not 32.
- **CK Tile first**: for GEMM/conv/norm/MoE/attention, prefer CK Tile named pipelines over custom C++. Do not port CUTLASS assumptions directly.
- **hipprof discipline**: use `hipprof --pmc --pmc-type 3` for regular PMC data. Also run `--pmc-read` and `--pmc-write` when memory behavior matters. The bundled `profile_hipprof.py --pmc-mode all` merges all three CSVs into `hcu_top.json`.
- **SQTT after 3 no-improvement iterations**: if three consecutive iterations show no material gain (> noise threshold), trigger SQTT triage before selecting more methods. "Material" means > `noise_threshold_pct` (default 2%) with profiler/ISA backing.
- **Fixed-config evidence is mandatory**: for Python-backend kernels, pass `--disable-autotune`, record `bench.json.active_config`. Config-only speedups must not be attributed to algorithmic methods without ablation.
- **gfx92a co-issue**: only on gfx92a, MMAC and VALU from different waves on the same SIMD can co-issue when data is split across different VGPR groups. Require ≥2 waves/SIMD and `VGPR_used < Size`; set with `hipcc -mllvm -co-issue-vgpr-size=<Size>` or `__attribute__(((hcu_co_issue_vgpr_size(Size)))))` on the kernel. Do not apply to gfx936/gfx938.
- **dccobjdump discipline**: use `dccobjdump --inputs=<binary> --show-sass --show-instruction-encoding --separate-functions`. If `dccobjdump` fails, fall back to `hipcc -save-temps=obj` and read generated `.s` files.
- **Builtin discipline**: HCU/AMD-named builtins are candidates only when the exact call signature exists in the HCU KB or existing project source. Compile-probe before using; `__has_builtin` alone is not sufficient to accept or reject.
- **No FP4**: do not add FP4 strategies; no confirmed FP4 hardware path on current Hygon HCU targets.
- **Do not invent Hygon-specific ISA or builtin names**: start from cited KB source, compile minimal kernel, inspect emitted ISA.
- **Baseline fairness**: the baseline timing must come from a fixed-config benchmark on a representative idle device, not from an autotuned configuration unless autotune winner is explicitly recorded and baked in.
- **Evidence hierarchy**: correctness + timing > hipprof PMC > hipprof SQTT > dccobjdump ISA > source inspection. Never claim a hardware metric improvement without profiler evidence.
- **Failed evidence stays failed**: if dccobjdump cannot verify a method's expected ISA signature and the dump is complete, mark the method implementation-failed even if the kernel is faster.

## Contract

### HIP/C++ kernels (`kernel.hip`, `.cu`, `.cpp`, `.cc`, `.cxx`)

`extern "C" void solve(...)` must be the entry point. Parameter parsing follows `benchmark.py`'s `parse_solve_signature()` rules:
- Pointer parameters (`float*`, `int*`, etc.) → allocated as GPU tensors; `const` pointer → input, non-const pointer → output.
- Scalar parameters (`int`, `size_t`, etc.) → passed from `--dims` JSON by name.

`ref.py` must expose `reference(**kwargs)` callable from Python.

**`solve()` signature constraints** (enforced by `preflight.py`):
- Pointer types must be bare C types: `float*`, `int*`, `half*` — **no `const` qualifier, no `__half*`**. `const float*` and `__half*` both fail preflight. Strip `const` and replace `__half*` with `float*` (cast internally if needed).
- Scalar types must be `int` or `size_t`. No enum, no custom typedef.
- Parameter names must not collide with `benchmark.py` argparse abbreviations (`h`, `b`, `s` etc.). Use full descriptive names: `attn_heads` not `h`, `batches` not `b`.
- `--dims` JSON passed via shell must avoid single-quote splitting. Safest pattern: write dims to a file and pass `$(cat dims.json)`, or use a Python one-liner to write the file first.

### Python kernels (`kernel.py`)

`setup(**kwargs)` returns `{"inputs": dict, "outputs": list}`. Optional returned fields: `kernel_kwargs`, `active_config`, `config_source`, `config_key`, `config_hit`.

`run_kernel(**kwargs)` receives the `inputs` dict and executes the kernel.

## Method Selection

Before writing `methods.json` and branch kernels:

1. Read `iterv{i}/roofline.json` for axis budgets and `bound` classification.
2. Read `iterv{i}/hcu_top.json` for bottleneck metrics.
3. Read `state.json` for `best_file`, history, `selected_methods`, `effective_methods`, `ineffective_methods`.
4. Read current `best_file` source code.
5. Read `references/optimization_catalog.md` → priority-ordered methods.
6. Read `references/method_registry.json` → validate ids, priorities, ISA signatures.
7. Read `references/hcu_metrics_guide.md` → metric-to-cause mapping.

**Budget-aware priority scan**: for each axis with positive budget, scan from P1 downward. Skip if: already in `selected_methods`, arch incompatible, feature unavailable, skip condition applies, or no trigger evidence. Select first method passing all checks. Continue until `b_axis` methods selected.

**Hard constraints**:
1. Methods in `ineffective_methods` blocked unless bottleneck fundamentally changed.
2. Methods in `implementation_failed_methods` require explicit acknowledgment.
3. Per-axis cap = 2.
4. Mutually compatible: no two methods that are the same pipeline or tiling change.

Write `iterv{i}/methods.json` (schema: `templates/methods.schema.json`) and `iterv{i}/analysis.md` (template: `templates/iteration_report.md`). Run `validate_methods.py` before `close-iter`.

## Agent Execution Guide

Before writing branches or closing an iteration, read the [execution guide](references/agent-execution.md) for method format, evidence checks, SQTT triage and repair steps.
For CK Tile GEMM and grouped GEMM, see the [MMAC reference](references/ck-tile-gemm.md).

## Hygon-Specific Hard Rules

- Wavefront size is 64. Re-check all warp-size assumptions.
- Use CK Tile for GEMM/conv/norm/MoE template work; do not assume CUTLASS naming or layout conventions.
- `hipprof --pmc --pmc-type 3` for PMC data. Use `--pmc-read` and `--pmc-write` for memory-side analysis. `profile_hipprof.py --pmc-mode all` merges all.
- `hipprof --codeobj-analyze <elf>` after compilation to inspect VGPR/SGPR/LDS pressure.
- SQTT: `hipprof --sqtt --sqtt-type 1 --output-type 0` for full thread trace; `stat_stall` or `stat_valu` for narrower trace. SQTT export may require `llvm-objdump` in PATH.
- `dccobjdump --inputs=<binary> --show-sass --show-instruction-encoding --separate-functions` for ISA verification.
- Known useful HCU ISA families: `v_mmac_*`/`MMOP` (tensor core), `ds_read_m32x16_b16`, `ds_read_m32x16_b16_alt`, `ds_read_m32x32_b8`, `buffer_load_dwordx4`, `global_load_dwordx4`, `buffer_load_* ... lds`, `s_waitcnt vmcnt(0)/lgkmcnt(0)`.
- For gfx938/gfx92a FP8/BF8: source-backed builtins from `paged_attention_938.cu` (`__builtin_hcu_cvt_f32_fp8`, `__builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts`, etc.). Compile-probe before use.
- For gfx936: AMD-named builtins (`__builtin_amdgcn_mmac_f32_16x16x16f16`, etc.) are candidates only when source-backed and compile-probed.
- For gfx92a: topology is 128 CU / 8 SE, 512 KB VGPR per CU, 16 KB L1, 8 MB L2, 64 KB LDS, GDDR6 memory; other HCU/MMAC/FP8-BF8 rules follow gfx938 unless profiling or compile-probe shows otherwise. gfx92a-only co-issue can hide roughly 8 ordinary 4-cycle VALU ops under one 32-cycle MMAC when ≥2 waves/SIMD are resident and VGPR groups are split correctly.
- Do not add FP4 strategies.
- For unclear hardware errors or performance regressions: deep HCU KB search first, then minimal compile probe under `hygon_tmp/`, then web search for ROCm/AMD analogies (mark as analogy until `dccobjdump` confirms).

## Builtin and ASM Verification Workflow

1. Search HCU KB for exact gfx target, builtin name, call signature, source example.
2. If uncertain, create minimal probe under `hygon_tmp/<probe-name>/`.
3. Run probe with `--offload-arch gfx92a`, `--offload-arch gfx938`, or `--offload-arch gfx936` as appropriate for the runtime target.
4. Remove unsupported forms or mark unavailable for that target.
5. Verify final kernel with `dccobjdump`; compile success alone is not sufficient.

Evidence hierarchy:
1. Correctness + timing.
2. hipprof PMC/SQTT bottleneck evidence.
3. Source-backed compile probe for builtin/asm availability.
4. Final `dccobjdump` ISA and resource evidence.

## Failure Modes

- **xcu absent/failed**: `profile_hcu.py` auto-falls back to hipprof — no action needed.
- **hipprof absent/failed**: `profile_hcu.py` auto-falls back to timing-only — loop continues with `degraded=true`, roofline uses 0.5 equal budgets. Disclose in `analysis.md`; install xcu or hipprof for PMC-guided selection.
- **Both profilers unavailable** (timing-only mode): method selection is blind (`bound: unknown`). Still run the loop; champion is selected by timing only. Disclose in `analysis.md`.
- Hardware error / unexplained regression: search HCU KB deeply, create probe in `hygon_tmp/`, then revise branch.
- `dccobjdump` finds no relevant instructions: inspect compile artifacts, confirm kernel filter.
- Expected ISA pattern absent from complete dump: mark method implementation-failed.
- All branches fail correctness/compilation: repair and retry; do not attribute to a method.
- Speedup from hyperparameters only: record methods with low attribution as ineffective.
- Builtin in AMD docs but not in HCU source/probe: do not use as HCU claim.
- **`state.py update` fails with "already in selected_methods"**: this happens when `close-iter` partially completed (branch_explore wrote `bench.json` + promoted champion) but the final `state.py update` was interrupted. The run is actually complete — check `iterv{N}/bench.json` and `branch_results.json` for the champion result. Manually patch `state.json` fields `best_ms`, `best_file`, `iter`, `current_iter` from the bench data, then proceed directly to `orchestrate.py finalize`. Do NOT re-run `close-iter`.
- **`## Retrospective` left as placeholder**: not acceptable. After `orchestrate.py finalize`, always read `iterv{i}/hcu_top.json → derived_metrics / compute / memory / latency` for each iteration and write the retrospective before reporting the task as done.

### xcu kernel filter wrong due to `__launch_bounds__`

**Symptom**: xcu log shows `-K launch_bounds` (or another compiler qualifier name) instead of the real kernel function name; xcu finds no matching dispatch; `hcu_top.json` has `degraded: true` or `metric_count_collected: 0` even though xcu ran without error; all roofline iterations show `bound: unknown` with `delta_*: 0.5`.

**Root cause**: `profile_xcu.py` extracts the kernel name with a regex over `__global__`. When `__launch_bounds__(...)` appears between `__global__` and the kernel name, the old regex captured `__launch_bounds__` itself as the kernel name. The `-K launch_bounds` filter matched nothing.

**Fix applied**: `profile_xcu.py` regex now skips `__launch_bounds__(...)` correctly (patch in place). If you still see a wrong filter in the log, check the xcu log line `[xcu] kernel filter (-K): <name>` — if it starts with `__` or equals `launch_bounds`, pass `--kernel-name <actual_kernel_name>` explicitly to `profile_hcu.py` / `profile_xcu.py`, or use `--no-kernel-filter` to profile all dispatches.

**Detection**: after each `open-iter` / `close-iter`, verify `hcu_top.json` has `"degraded": false` and `"metric_count_collected" > 0`. If degraded and `"xcu_kernel_filter"` looks wrong, re-run `profile_hcu.py --state ... --iter N --which best_input --kernel-name <correct_name>` before writing methods.

## References

Load on demand:

- `references/optimization_catalog.md`: methods by axis, trigger/skip rules, combining guidance.
- `references/method_registry.json`: structured ids, priorities, ISA signatures, requirements.
- `references/hcu_metrics_guide.md`: hipprof PMC/SQTT interpretation, bottleneck signals.
- `references/hcu_isa_signatures.json`: dccobjdump pattern groups for ISA verification.
- `references/hcu_arch_and_hip_notes.md`: HCU architecture, wavefront rules, HCU/MMAC, CK Tile paths, LDS layout, waitcnt hazards.
- `references/hip_optimization_memory.md`: historical reusable HIP optimization patterns from past cases.
- `examples/walkthrough.md`: full worked example for demonstration and debugging.

## Output Contract

```text
<baseline-dir>/run_YYYYMMDD_HHMMSS/
├── env.json
├── state.json
├── baseline/
│   ├── kernel.<ext>           (copied)
│   └── bench.json
├── iterv1/
│   ├── analysis.md
│   ├── methods.json
│   ├── hcu_top.json
│   ├── roofline.json
│   ├── best_input.hipprof.csv
│   ├── best_input.hipprof.log
│   ├── best_input.hipprof.codeobj_analyze.log
│   ├── kernel.<ext>           (champion)
│   ├── kernel.hipprof.csv
│   ├── kernel.hipprof.log
│   ├── bench.json
│   ├── attribution.json
│   ├── isa_check.json
│   └── branches/
│       ├── b1/ ... bK/
├── iterv2/
├── ...
└── summary.md
```
