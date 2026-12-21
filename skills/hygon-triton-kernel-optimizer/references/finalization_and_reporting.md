# Finalization And Reporting

Use this file before the final response for an optimization run. Finalization is
a delivery gate, not background guidance.

This skill now assumes a single concrete target shape and a user-provided tuned
baseline entrypoint. Finalization should package the verified champion directly,
while preserving the original baseline entrypoint and, when integrating into the
project source, exposing the optimized implementation as a sibling such as
`xxx_optimized`. Do not add extra config search or multi-shape packaging.

## Finalization Writes

Finalization should write:

- `final_kernel.py`: champion kernel/adapter with the final fixed
  `DEFAULT_CONFIG` or equivalent fixed meta-parameter path.
- Optional native source integration: preserved baseline symbol (`xxx`) plus
  optimized sibling (`xxx_optimized`) with the same semantic contract.
- Shape-class/generalization note: supported dimensions, guarded fast-path
  assumptions, fallbacks, or explicitly user-approved shape specialization.
- `final_config.json` and `final_kernel_manifest.json`: exact baked config and
  provenance.
- `final_bench.json`: final correctness plus kernel timing for the selected
  shape.
- `iterv*/kb_evidence.json` plus `iterv*/kb_evidence.md`, or
  `iterv*/kb_unavailable.json`.
- `iterv*/irs/best_input/<cache-key>/`: baseline/current-best Triton cache
  directory including `.ttir`, `.ttgir`, `.amdgcn`, and `.hsaco` when generated.
- `iterv*/irs/kernel/<cache-key>/`: optimized/champion Triton cache directory
  for the fixed champion config.
- `iterv*/attempt_timeline.json`: chronological semantic rewrite and branch
  attempt events, including successes and failed or not-promoted trials.
- `attempt_timeline.svg`: final visual timeline linked or object-embedded from
  `summary.md`; each attempt point must expose hover details inside the SVG.
- Optional `references/triton_optimization_memory.md` entry when the run
  produced a reusable similar pattern or semantic rewrite with evidence.

## Finalize Gate

Do not send the final response until this checklist has passed or each missing
item has a recorded failed attempt plus degraded-evidence note:

1. Rerun the champion with the fixed final config and record correctness plus
   timing in `final_bench.json`.
2. Confirm the original baseline entrypoint is still callable and has not been
   overwritten. If the champion was integrated into project source, confirm the
   optimized symbol is named as a sibling such as `xxx_optimized` and can be
   compared against `xxx` in the same harness.
3. Confirm the fixed target shape was used as an evidence point, not as an
   unapproved one-off specialization. Exact-dimension branches, removed
   tail/mask handling, or narrowed stride/layout assumptions require either a
   correct fallback or an explicitly documented shape contract approved by the
   user.
4. Run `profile_hcu.py` for the final champion. Prefer `xcu`/XCompute when
   available and fall back to `hipprof` only when `xcu` is missing or fails. For
   Python/Triton kernels, xcu uses default `-K` filtering; override with
   `--kernel-name` if needed. If a large shape or full-chip counter collection
   is excessively slow or appears stuck, restrict xcu sampling to SE0/CU0 with
   the installed xcu version/platform's supported selector and combine it with
   the target kernel-name filter. Record both selectors in the command/log.
5. Use profiler/device-counter evidence as the primary source for
   hardware-facing metrics such as memory bandwidth, compute utilization,
   occupancy, HBM traffic, L2 cache hit rate, and TFLOPS.
6. Capture Triton cache IRs for the final champion into `irs/final_cache/` with
   a fixed `TRITON_CACHE_DIR`; include `.ttir`, `.ttgir`, `.amdgcn`, and
   `.hsaco` when Triton generated them.
7. Generate or update `attempt_timeline.json` and `attempt_timeline.svg`; link
   or object-embed the SVG from `summary.md`. Do not replace it with PNG/JPEG.
   Each point in the SVG must provide hover information for attempt number,
   iter, candidate, timing, result, outcome, and methods.
8. Write `summary.md` primarily in Chinese. The opening `## 概要` section must
   start with a compact metrics table whose columns are `shape`, `baseline`,
   `best`, `speedup`, `final config`, and `xcu 利用率`; the reader should grasp
   the outcome immediately without scrolling.
9. Review final promoted changes for reusable Triton optimization memory.
   Append only compact, equivalent, evidence-backed reusable patterns; otherwise
   state why no memory entry was added. `summarize.py` may emit
   `not_appended_by_summarize` as a provisional status; final review must
   replace it with `appended` or `not_appended` plus the reason.
10. Verify the IR tree locally and, when remote execution was used, verify remote
   and pulled-back local copies match for required deliverables.
11. If any required item is missing, first attempt the step and save command
   output or logs. Then add a `degraded_evidence` entry explaining the failed
   attempt and why the final answer is still useful.

## Metric Honesty

`triton.testing.do_bench` or CUDA/HIP event timing is acceptable for
`latency_us_event` and same-script relative comparisons. Do not present `GB/s`,
`TFLOPS`, `compute%`, or `memory%` derived only from logical bytes/FLOP counts
divided by event time as profiler truth. Label them as `logical GB/s`,
`estimated TFLOPS`, or `estimated memory%`, and state that they are not profiler
hardware counters.

If both `xcu` and `hipprof` are unavailable, fail, time out, or emit unusable or
empty metrics, pause optimization and finalization. Preserve the failure logs
and current run state, report the blocking profiler condition, and resume only
after at least one profiler produces usable evidence; timing, IR, and ISA alone
do not satisfy this gate. When `xcu` is available, collect and report L2 cache hit rate from `hcu_top.json` /
`roofline.json`. If `xcu` is unavailable and hipprof lacks stable L2 fields,
write `n/a` and add the xcu installation hint instead of guessing.

## Minimal Self-Check

```bash
test -f final_kernel.py
test -f final_config.json
test -f final_kernel_manifest.json
test -f final_bench.json
test -f summary.md
test -f attempt_timeline.json
test -f attempt_timeline.svg
find irs/final_cache -type f \( -name '*.ttir' -o -name '*.ttgir' -o -name '*.amdgcn' -o -name '*.hsaco' \) | head
grep -q "## 最终 Kernel 快照与指标" summary.md
grep -q "## 算子计算逻辑" summary.md
grep -q "## 尝试时间线" summary.md
grep -q "## 知识沉淀" summary.md
# When the champion uses TF32 tl.dot:
grep -q "TF32 精度提醒" summary.md
```

## Summary Requirements

The final `summary.md` must include:

- `## 概要` as the first section after the title: a one-row headline table with
  shape, baseline time, best time, overall speedup, final config, and xcu
  compute/memory utilization, followed by 1-2 short conclusion sentences.
- Why optimization stopped: near-peak, no-improvement branches, correctness or
  compile blocker, profiler inconclusive, user/budget stop, or sufficient win.
- `## 最终 Kernel 快照与指标` with final kernel path, source kernel path,
  shape/dims, machine/GPU/arch/CU count, toolchain/profiler environment, final
  timing, active config, rough benchmark bandwidth, hardware HBM bandwidth, L2
  cache hit rate when available, resource metrics, and links to final
  bench/profile/roofline artifacts.
- When native source integration was done, name the baseline and optimized
  symbols, for example `xxx` and `xxx_optimized`, and state that the baseline
  remains unchanged.
- State the optimized implementation's shape class: which dimensions remain
  generic, which divisibility/alignment/fixed-`topk` assumptions are guarded by
  fallbacks, and whether any narrowing is an explicitly requested
  shape-specialized contract.
- Compute or memory utilization only when `roofline.json` marks
  `utilization_reliable=true`; otherwise write `n/a` plus the degraded-evidence
  note from `roofline.json.notes`.
- `## 算子计算逻辑` immediately after the final snapshot/metrics section,
  explaining tensor roles, shape assumptions, and explicit mathematical
  formulas. Do not include `Python Reference Form` or long executable reference
  dumps in final `summary.md`.
- Promoted changes inside successful iterations and attempted branches that were
  not promoted.
- Whether a reusable optimization-memory entry was appended to
  `references/triton_optimization_memory.md`, or why no entry was added.
- `## 尝试时间线` with a linked/object-embedded `attempt_timeline.svg` plus the
  table. The SVG must keep hover details on each attempt point.
- Semantic rewrites must be recorded in `attempt_timeline.json` with
  `kind: "semantic_rewrite"` when they change source, so the timeline reflects
  more than branch exploration.
- `## 知识沉淀` stating whether `references/triton_optimization_memory.md` was
  appended. If appended, cite the entry title/number and evidence. If not
  appended, state whether the reason was lack of reusable pattern, lack of
  proof/timing, or case-specific behavior.
- `## Torch Inductor AOT Feedback` when the input kernel was generated by Torch
  Inductor, AOTInductor, or `torch.compile`/AOT.
- Degraded evidence such as missing KB, missing Triton cache IRs, missing ISA
  proof, unreliable utilization counters, or manual/ad-hoc workflow recovery.
- If the final champion uses `input_precision="tf32"` on f32 `tl.dot`, a
  prominent `## TF32 精度提醒` immediately after `## 概要`, with final
  correctness `passed`, `atol`, and `rtol`.
