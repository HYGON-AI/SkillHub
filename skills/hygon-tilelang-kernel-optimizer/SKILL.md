---
name: hygon-tilelang-kernel-optimizer
description: Optimize TileLang kernels on Hygon gfx936 and gfx938 using correctness-first baselines, profiling, roofline analysis, targeted branches, ISA verification and ablation. Covers tile-level and thread-level TileLang, async Global-to-LDS copies, gfx938 MatrixLoad, warp specialization with s_barrier, and inline HIP C.
---

# Hygon TileLang Kernel Optimizer

Optimize the native operator entrypoint for gfx936 or gfx938. Preserve its supported shapes, strides, dtypes, numerical contract and original callable. Use a sibling `xxx_optimized` or an isolated run directory so the baseline remains measurable.

## Inputs and target

- Identify the kernel, its reference and callable interface, requested platform, dtype/layout, and representative shapes. A shape used for measurement is an evidence point. Retain generic tails and masks, or prove a guarded fast path and fallback.
- Confirm the actual runtime arch, CU count, TileLang checkout/version, DTK/compiler version, GPU device and profiler availability. Use the user's runtime and project benchmark if supplied.
- Only gfx936 and gfx938 are in scope. Read [architecture and APIs](references/architecture-and-apis.md) before using target-dependent operations. Both use wave64 and 32 LDS banks. gfx936 uses the ordinary LDS copy/read path. gfx938 additionally has the B8/B16 MLS path.
- Select one shape per run, and additional shapes for regression as appropriate. Keep each trial's tile sizes, thread count, stages, layout, pass flags and launch config explicit. Use a small number of evidence-driven trials (typically 2 branches per round, 3 rounds), subject to the user's budget.

## Core loop

1. **Preflight and baseline.** Use the native tests or the bundled [benchmark adapter](references/workflow.md#benchmark-adapter). Create a timestamped run directory and save environment, shape, source provenance, correctness and fixed-config timings. Compile/initialize outside the measured interval. Establish an independent reference first if one is missing.
2. **Semantic pre-pass.** Describe the tensor roles and formula, loop invariants, masking/tail semantics, precision, and baseline shape class in `analysis.md`. Identify avoidable work, such as repeated Q loads, reductions or materialized intermediates. Test equivalent rewrites against the reference.
3. **Profile and diagnose.** Profile the current best kernel with xcu or hipprof, obtain the actual dispatch and resource metrics, and assess memory, compute and latency limits. Capture lowered TileLang IR, generated HIP and actual ISA for the relevant paths. When memory is material, complete the memory access audit in [workflow](references/workflow.md#memory-access-audit) before selecting more elaborate scheduling changes.
4. **Method selection.** Read [kernel patterns](references/kernel-patterns.md) and select applicable methods from [the registry](references/method_registry.json) for this arch and bottleneck. Use [async copy and WASP](references/async-copy-and-wasp.md) when changing Global→LDS, Shared→VGPR or wave scheduling, including staggered dual consumers. For explicit thread mapping or HIP C helpers, read [thread-level TileLang and HIP C](references/thread-level-and-hipc.md). If expected packed VALU or other native instructions are missing, follow [packed VALU and instruction probes](references/packed-valu-and-probes.md) to discover and compile-check target builtins before inline HIP C. Record the expected effect, applicability, changed source and evidence required in `methods.json`/analysis.
5. **Branch and measure.** Implement independent variants, keeping the same interface and fixed test inputs. Include one change at a time where useful. Compile, run correctness (including edge cases for the changed path) and time each branch. Reject failed/unsupported branches and preserve logs. Compare against the current best and repeat any close/noisy results.
6. **Promote and attribute.** Promote an equivalent, measurably faster candidate. Re-profile and examine generated ISA for the claimed mechanism. Ablate coupled changes where practical. Distinguish config-only gains from changed data movement or scheduling. If hardware evidence is unavailable, record an unverified hypothesis with the actual timing and limitations.
7. **Finalize.** Re-run the selected kernel and baseline on the same runtime, fixed config and inputs. Check the supported shape class and regression shapes. Save final source, config, correctness, timings, profile/ISA and all attempts, along with a concise summary. Add reusable findings to the kernel notes only when the evidence supports them.

## Correctness and target invariants

- For manually scheduled async copy, prove producer completion, all-wave rendezvous, and completion of consumer LDS reads before reusing a buffer. In this HCU backend `T.sync_warp()` emits the workgroup-wide `s_barrier`. Every wave must traverse matching dynamic barriers, including zero/one/odd-tile and final drain paths.
- Prefer ordinary TileLang layout inference and synchronization initially. When taking ownership of a pipeline, inspect inserted synchronization, layouts and allocations. Disabling compiler safety or synchronization passes requires equivalent explicit checks/synchronization on every path.
- Set the target and validate capabilities before compiling. A gfx938-only method requires a gfx936-compatible fallback when the public operator supports both targets. Confirm the selected path using the actual code object, not just DSL API availability.
- Require actual target evidence for native instructions and resource claims. Calculate logical FLOPS or GB/s separately from measured hardware counters. Use the peak for the actual SKU, datatype and clock if estimating roofline utilization.
- Treat the repository examples and local source references as candidate techniques. Measure performance and correctness for the present version, target and shape.

## Agent-written run artifacts

Use [workflow](references/workflow.md) for the run layout, adapter contract, xcu/hipprof invocation, memory audit, branch comparison, and final report. Keep the workflow useful with the available tooling and record unavailable/degraded evidence. When a benchmark is needed, `scripts/benchmark.py` provides a TileLang-specific adapter and captures fixed config, target, correctness and event samples. The project's established native benchmark can supply the same evidence.
