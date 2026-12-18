# Example Walkthrough (Hygon Triton, Single Shape, Fixed Config)

This is a Triton optimizer runbook for one concrete shape. The user-provided
baseline entrypoint is assumed to already be runnable for that shape. A
`kernel.py` in this walkthrough may be a thin benchmark adapter that imports the
project source and calls the original entrypoint; do not extract the kernel body
into a standalone file just to satisfy the benchmark contract.
The selected shape is the evidence point for timing/config decisions, not a
license to write a kernel that only works for that exact size.
The agent uses local skill instructions and KB query results to decide what to
write; the selected HCU runtime target only runs validation and evidence
collection. The target may be a remote machine/container, a local container, or
the current shell.

## Layout Before The Run

```text
<case-dir>/
|-- kernel.py   # adapter exposing setup(**kwargs) and run_kernel(...)
|-- ref.py      # exposes reference(...) as a Python-callable correctness oracle
`-- source.py   # contains xxx baseline; optimized work adds xxx_optimized
```

`orchestrate.py` defaults to `scripts/benchmark.py`: it runs `reference()` once
for correctness and times only the selected adapter/entrypoint. Pass
`--bench-reference` only when you need reference latency or
`speedup_vs_reference`.

The adapter should report the fixed config used by each benchmark:

```python
DEFAULT_CONFIG = {"BLOCK_SIZE": 1024, "num_warps": 4, "num_stages": 1}

def setup(**kwargs):
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(kwargs.get("config") or {})
    return {
        "inputs": {...},
        "outputs": ["out"],
        "kernel_kwargs": cfg,
        "active_config": cfg,
        "config_source": "fixed" if kwargs.get("config") else "baseline",
        "config_key": kwargs.get("config_key", ""),
        "config_hit": bool(kwargs.get("config")),
    }

def run_kernel(**kwargs):
    # Call the native baseline, e.g. source.xxx(...), without copying its body.
    ...
```

## Runtime Step: Setup

Run the runtime tools in the selected HCU environment:

```bash
python <runtime-tools>/scripts/orchestrate.py setup \
  --baseline ./kernel.py \
  --ref ./ref.py \
  --dims '{"N":16777216}' \
  --iterations 3 \
  --branches 2 \
  --warmup 5 \
  --repeat 10 \
  --disable-autotune
```

`setup` records environment info, validates the contracts, seeds the baseline
benchmark, profiles `iterv1/best_input`, and writes `iterv1/roofline.json`.

## Local Agent Step: Semantic Pre-Pass

After setup creates the run directory, write the analysis output requested by
`references/triton_semantic_prepass.md` in `iterv1/analysis.md`:

- `## Kernel Computation Logic`
- `## Formula-First Analysis`
- `## Loop / Candidate Inventory`
- `## Semantic Pre-Pass Result`

Use `references/triton_optimization_memory.md` for historical case review:
direct matches, analogous inspiration, negative guards, and reusable semantic
rewrites. If this produces a source-changing candidate, record it before branch
validation:

```bash
python <runtime-tools>/scripts/record_attempt.py \
  --run-dir <run-dir> \
  --iter 1 \
  --kind semantic_rewrite \
  --candidate "<rewrite name>" \
  --status pending \
  --outcome candidate_created_before_validation \
  --analysis <run-dir>/iterv1/analysis.md
```

Only map a semantic rewrite to a compute/memory/latency method when it also has
a hardware-axis effect.

## Local Agent Step: KB Evidence

Run the KB evidence helper on the local agent/control host before writing
`methods.json` and branch kernels/adapters:

```bash
python <runtime-tools>/scripts/query_kb.py \
  --out-dir <run-dir>/iterv1 \
  --iter 1 \
  --target-arch <detected-gfx-arch> \
  --op-kind memory \
  --dims '{"N":16777216}' \
  --context "memory-bound vector add, current profile and Triton lowering symptoms"
```

If the local KB is unavailable, the helper must not block the run. It writes
`kb_unavailable.json`, and the iteration is KB-degraded. Do not claim
Hygon/Triton architecture or method-selection guidance is KB-backed unless it is
separately proven by source, Triton cache IRs, or `dccobjdump`.

## Iteration Loop

For each iteration:

1. Read `state.json`, `roofline.json`, `hcu_top.json`, KB evidence, and IRs when
   present.
2. The agent writes `itervN/methods.json`, updates `itervN/analysis.md`, and
   writes branch kernels/adapters under `itervN/branches/b*/kernel.py`.
3. Branch-local `config.json` is allowed only when needed to keep that
   source-changing branch runnable; do not use branches as a broad config
   search.
4. Keep the original entrypoint, for example `xxx`, unchanged. Put successful
   source integration in `xxx_optimized`, or use branch-local adapters such as
   `xxx_optimized_b1` while exploring.
5. Preserve the baseline shape semantics. If a branch removes masks, assumes
   divisibility/alignment, or narrows stride/layout support, keep a correct
   fallback or document the explicitly requested shape-specialized contract.
6. Close the iteration:

```bash
python <runtime-tools>/scripts/orchestrate.py close-iter \
  --run-dir <run-dir> \
  --iter 1 \
  --disable-autotune
```

`close-iter` benchmarks branches, profiles the champion when possible, attempts
Triton IR/ISA checks, updates `state.json`, and opens the next iteration when
needed.

## Finalize

Do not run a final tuning iteration. Finalize the current champion directly:

```bash
python <runtime-tools>/scripts/orchestrate.py finalize --run-dir <run-dir>
python <runtime-tools>/scripts/final_validate.py --run-dir <run-dir>
```

Finalization writes:

```text
<run-dir>/
|-- final_kernel.py
|-- final_config.json
|-- final_kernel_manifest.json
|-- final_bench.json
|-- attempt_timeline.json
|-- attempt_timeline.svg
`-- summary.md
```

If the champion is integrated back into the project source, finalization and
reporting must also name the preserved baseline symbol (`xxx`) and the optimized
sibling (`xxx_optimized`) so both can be benchmarked side by side in the native
harness.

`summary.md` is Chinese by default and must include `## 概要`,
`## 最终 Kernel 快照与指标`, `## 算子计算逻辑`, `## 尝试时间线`, and
`## 知识沉淀`. Final review should replace `not_appended_by_summarize` with
`appended` or `not_appended` plus the reason, then fill `## 回顾与下一步`.

## Expected Reporting

The final answer should include:

- run path
- baseline time, best time, and speedup
- final fixed config
- correctness status
- local KB status
- profiling/ISA caveats
- optimized shape class and any guarded or narrowed assumptions
- locations of `summary.md`, `final_kernel.py`, `final_config.json`,
  `final_kernel_manifest.json`, and `attempt_timeline.svg`
- baseline and optimized symbols when the result was integrated as
  `xxx` / `xxx_optimized`
