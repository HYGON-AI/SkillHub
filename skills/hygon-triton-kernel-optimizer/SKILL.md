---
name: hygon-triton-kernel-optimizer
description: Explicit-use-only optimizer for Hygon HCU Python/Triton kernels. Use this skill only when the user's current message explicitly names `hygon-triton-kernel-optimizer` or `$hygon-triton-kernel-optimizer`. Do not infer or automatically trigger it from requests involving Triton kernels, Hygon HCU, config selection, benchmarking, profiling, autotuning, roofline analysis, performance analysis, or kernel optimization.
---

# Hygon Triton Kernel Optimizer

## Activation Gate

Proceed only when the user's current message explicitly names
`hygon-triton-kernel-optimizer` or `$hygon-triton-kernel-optimizer`.

If this skill was selected merely because the request concerns Triton, Hygon
HCU, config selection, benchmarking, profiling, or optimization, do not
execute this workflow. Handle the request normally without this skill.

Optimize a Triton kernel that must remain valid across its baseline shape class. Pick **1–2 concrete shapes as evidence targets** (bench/profile/config proof) — not as a license to specialize. Keep `xxx` callable; put work in `xxx_optimized` / run-dir copies. Do **not** run native `@triton.autotune` or broad config search.

`<skill>` = this skill directory. `README.zh.md` is human-only — do not load it for the loop.

## Progressive Disclosure (read only what the stage needs)

| Stage | Read | Do not read |
|-------|------|-------------|
| Always | this `SKILL.md` | `README.zh.md`, full catalog, full arch notes |
| After setup (iterv1) | `references/stage_cards/01_semantic.md` | later stage cards |
| After roofline, memory budget/symptoms | `references/stage_cards/02_memory_audit.md` | full `hcu_arch_and_triton_notes.md` unless AxisInfo rewrite needed (§4.6) |
| Method pick | `references/stage_cards/03_method_pick.md` + **only** matching ids in `triton_method_registry.json` / catalog | entire catalog |
| Finalize | `references/stage_cards/04_finalize.md` | Inductor card unless kernel is Inductor-generated |

Per-iter evidence (always, when present): `state.json`, `iterv{i}/roofline.json`, `hcu_top.json`, `kb_evidence.*` / `kb_unavailable.json`, `irs/`, `memory_access_audit.json`.

## Inputs And Contract

- Baseline: native `xxx` or thin adapter with `setup(**kwargs)` / `run_kernel(**kwargs)`. Do not extract the kernel body into a standalone file just for the skill.
- `ref.py`: `reference(**kwargs)` correctness oracle only (not timed by default).
- Evidence shapes (intent): pick 1–2 representative sizes for measurement. Tool contract: each `run_*` takes **one** dims object via `shape.json` / `--dims` (JSON object `name->int`, not a list of shapes). Default = one main evidence run; optional second size = a separate smoke/regression run after promote — never two shapes in one `--dims`.
- Run budget: when starting `orchestrate.py setup`, pass `--iterations 3` by default unless the user explicitly requests another limit; this initializes `state.json.iterations_total=3`.
- Benchmark metrics come from the measured entrypoint only (`scripts/benchmark.py`; optional `--bench-reference`).
- `setup()` returns `{"inputs": dict, "outputs": list}`; outputs are in-place keys in `inputs`.

## Boundaries

- Freeze `xxx`. Edit `xxx_optimized`, branch adapters, or `run_YYYYMMDD_HHMMSS/` only.
- **Shape = evidence, not specialization.** One evidence shape per `run_*` (optional second shape only for smoke/regression after promote). Do not package multi-shape dispatch as the optimization deliverable.
- Keep the same semantic shape class as baseline. Forbidden unless the user explicitly asks and you label a contract narrowing: `if N == 4096`, hard-coded loop bounds from the sample, or deleting mask/tail solely because the sample divides evenly. Divisibility/alignment/topk fast paths need a correct fallback (or documented narrowing). Sample-only kernels raise complexity and break other shapes — reject them.
- Size-aware **config** is allowed (tiles, `num_warps`, `num_stages`, constexpr blocks chosen from the evidence shape). Keep that separate from semantic specialization; preserve generic indexing, strides, masks, and boundary handling.
- No `waves_per_eu` as a knob. MMAC/`tl.dot`: `BLOCK_M,N >= 16`, power-of-two Triton blocks (or pad/mask).
- Runtime target runs bench/profile/IR/ISA; KB stays on the agent host. Do not invent hosts/GPUs.

## Core Loop

```text
0. check_env + preflight
1. orchestrate.py setup -> run_YYYYMMDD_HHMMSS/ + iterv1 roofline
   iterv1 only: stage_cards/01_semantic.md -> analysis.md
2. for i in 1..N (keep N/K small; default examples use --iterations 3 --branches 2):
   a/b. open-iter / setup: hcu_top + roofline; stop if near_peak
   c. if memory budget/symptoms: stage_cards/02_memory_audit.md
      + analyze_memory_access.py -> memory_access_audit.json
   d. query_kb.py (agent host). Set HCU_RAG_KB_QUERY and/or HCU_RAG_KB_OPTIMIZE to trusted local commands. The query command accepts --show-paths or a topic. The optimizer accepts a code type, --gpu-model and --context. Without either command, record the missing evidence and continue without KB claims.
   e. stage_cards/03_method_pick.md -> methods.json + analysis.md
      validate_methods.py
   f. write branches/b{1..K}/kernel.py (+ optional config.json)
   g. close-iter (gates analysis + memory audit; then explore/profile/ablate/isa)
3. finalize -> stage_cards/04_finalize.md
```

Memory coalescing/vectorization is the first roofline follow-up when memory matters. Do not jump to latency/split until the memory audit gate passes or records a canonical blocked id.

If `triton.vectorized_load_store` lacks final ISA width evidence (`dwordx*`, `b64`, `b128`, or an accepted target-specific equivalent), do not call it verified even when coalescing/timing improved. Record `blocked_codegen_or_resources` or retry with an explicit `retry_reason`; final reports must list any `implementation_failed_methods` separately from effective methods.

## Minimal Commands

```bash
python <skill>/scripts/orchestrate.py setup \
  --baseline ./kernel.py --ref ./ref.py \
  --dims '{"N":16777216}' --iterations 3 --branches 2 --disable-autotune

python <skill>/scripts/query_kb.py \
  --out-dir ./run_YYYYMMDD_HHMMSS/iterv1 --iter 1 \
  --target-arch <gfx> --op-kind memory --dims '{"N":16777216}' \
  --context "<bottleneck, dtype, suspected codegen issue>"

python <skill>/scripts/validate_methods.py \
  --methods ./run_YYYYMMDD_HHMMSS/iterv1/methods.json \
  --state ./run_YYYYMMDD_HHMMSS/state.json \
  --registry <skill>/references/triton_method_registry.json

python <skill>/scripts/analyze_memory_access.py \
  --state ./run_YYYYMMDD_HHMMSS/state.json --iter 1 --scan-only

python <skill>/scripts/orchestrate.py close-iter \
  --run-dir ./run_YYYYMMDD_HHMMSS --iter 1 --disable-autotune

python <skill>/scripts/orchestrate.py finalize --run-dir ./run_YYYYMMDD_HHMMSS
python <skill>/scripts/final_validate.py --run-dir ./run_YYYYMMDD_HHMMSS
```

`profile_hcu.py` runs inside setup/open/close. Default `xcu -K` filters noise; override with `--kernel-name` if `selected_kernel` is wrong. For large shapes or counter sets where full-chip xcu collection becomes excessively slow or appears stuck, restrict collection to **SE0/CU0** with the xcu version/platform's supported SE/CU selector and simultaneously apply the target kernel-name filter. Record the exact selector and kernel filter in the profiling command/log; do not retry an oversized unfiltered full-chip collection indefinitely.
If xcu is unavailable or degrades/falls back to hipprof, briefly inspect the xcu log/output first (tool path/runtime setup, metrics XML, kernel filter, SE0/CU0 selector when used, and target-command argument forwarding) and record the concrete cause when possible. If neither xcu nor hipprof can produce usable profiling evidence, **pause optimization immediately**: do not continue branch selection, method attribution, final tuning, or finalization from timing/IR/ISA alone. Preserve the failure logs and current run state, report the blocking profiler condition, and resume only after at least one profiler is usable.

Prefer `/opt/dtk/XCompute-Light-Ultra-4.7.7/bin/xcu`; retain older paths only as compatibility fallbacks. XCompute 4.7.7 can also inspect an existing full-SQTT `.perf` with `xcu status -P <perf> --sqtt-dispatches <id> --sqtt-sections ...`; available views include dispatch summary, hot instructions, bubbles, wavefronts, pipeline, and SIMD. Treat this as an optional low-level diagnostic capability, not a mandatory stage of this optimizer loop. Do not automatically expand routine PMC/config tuning into SQTT wavefront fine-tuning. When the user explicitly requests SQTT analysis, first require the exact kernel and dispatch and export CLI-readable data; when the user requests a new full `.perf`, use xprof with SQTT rather than presenting a normal xcu PMC capture as the requested file.

## Hard Rules

1. No native autotune / config search; need an explicit runnable config if autotune is required to run.
2. Record `bench.json.active_config`; separate config-only wins from algorithmic methods.
3. Evidence order: KB/source > correctness+timing > xcu > hipprof > Triton IR > ISA. Never claim coalescing from `tt.load` alone; never default `verified=True` without required ISA.
4. Idle/exclusive GPU preferred; mark contaminated timing; do not invent bandwidth/util from events.
5. One evidence shape per run (optional second for smoke only); no multi-shape dispatch packaging as the deliverable.
6. No sample-size-only semantics (`if N == sample`, drop mask/tail without fallback) unless the user asks and you document the narrowed contract — specialization that only helps the evidence case is a failed optimization.
7. Guard or document contract narrowing (divisibility/alignment/topk/…); prefer shape-class fast paths with fallback over exact-dim branches.
8. No aiter business code copied into this skill.
9. Failed/missing evidence stays recorded (`kb_unavailable.json`, unproven methods, degraded notes).
10. Hygon-specific claims need KB/source + IR/ISA when relevant.
11. At least one of xcu or hipprof must produce usable profiling evidence. If both are unavailable, fail, time out, or emit unusable/empty metrics, optimization is blocked and must pause rather than continue in degraded mode.

## Agent Writes

**analysis.md** — start from `templates/analysis_min.md`. Required before `close-iter`: non-placeholder `## Kernel Computation Logic` (tensors, formula, shape-class guard). Add `## Memory Vectorization Audit` only when the memory gate triggers (`templates/memory_audit.md`). Exit **3** if logic missing; exit **4** if memory audit incomplete.

**methods.json** — schema `templates/methods.schema.json`; ids from registry; 1–6 methods, ≤2 per axis; run `validate_methods.py`.

**branches** — `iterv{i}/branches/b*/kernel.py` (+ optional `config.json`); thin adapters OK; do not overwrite `xxx`.

**close-iter repair**: exit 2 → fix branches; 3 → fix Kernel Computation Logic; 4 → complete memory audit (`memory_access_audit.json`); retry `close-iter` only.

## On-Demand Deep References

- Memory AxisInfo / buffer-op: `references/hcu_arch_and_triton_notes.md` §4–4.6
- Method details: `references/triton_optimization_catalog.md` (by id only)
- Metrics: `references/hcu_triton_metrics_guide.md`
- ISA patterns: `references/hcu_triton_isa_signatures.json`
- Historical rewrites: `references/triton_optimization_memory.md`
- Inductor-only: `references/torch_inductor_aot_feedback.md`
