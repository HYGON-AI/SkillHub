# Measured optimization workflow

This follows the staged Triton optimizer flow in the same repository, adapted to TileLang TIR, generated HIP, layout inference and HCU synchronization. Use the project's existing reference and harness if they provide the same evidence.

## Preflight and run directory

Record `env.json` with actual machine, arch, device, CU count, clock/power mode if known, DTK/hipcc, TileLang source revision, PyTorch, relevant flags, profiler and cache path. Check that the runtime can import TileLang, compile, launch and synchronize a simple known-good kernel on the selected device. On separate runtime machines, use the user's SSH/container workflow.

```text
run_YYYYMMDD_HHMMSS/
  env.json
  shape.json
  baseline/
    kernel.py           # native adapter or source snapshot
    config.json
    bench.json
    source/
    profile/
  iterv1/
    analysis.md
    roofline.json
    methods.json
    branches/b1/{kernel.py,config.json,bench.json,source/,profile/}
    branches/b2/...
    ablation/
  iterv2/...
  attempt_timeline.json
  final/
    kernel.py
    config.json
    bench.json
    source/
    profile/
  summary.md
```

Keep stable adapters and immutable source snapshots/commit references for candidates. If they import native project code, record that revision and changed files. A shape.json contains one dims object such as `{"M":4096,"N":4096,"K":4096}`. Use distinct evidence directories for different devices/shapes.

## Benchmark adapter

The bundled `scripts/benchmark.py` uses fixed configs and PyTorch HIP events. It shares the original Triton workflow's `setup(**kwargs)`, `run_kernel(**kwargs)`, `ref.py: reference(**kwargs)` contract. No Triton import is needed.

- `setup(**dims, seed, config, target_arch, disable_autotune)` prepares reproducible inputs, compiles the chosen kernel, and returns `{"inputs": dict, "outputs": list, "active_config": dict}`. Keep all output tensors in inputs, including any in-place output. If native TileLang returns an output, copy it into the output buffer in the adapter or preferably compile with explicit output buffers and call directly. If the adapter adds copies/allocation, both variants must use equivalent boundaries and their overhead is included.
- `run_kernel(**inputs)` invokes the native kernel. `kernel_kwargs` may contain separately prepared objects (compiled kernels, non-reference args). `reference(**inputs)` writes the named outputs. Optionally return `reference_inputs` from setup for a different reference signature. For unusual aliasing and nontrivial layouts use independent reference input creation in setup or the native correctness harness.
- Compile, allocate inputs/outputs, create workspaces and select config in setup. The adapter must record the config actually used. When split-K/atomic accumulation or in-place state is involved, return a no-argument `reset` callable that restores the original state. It runs before every invocation outside the timed interval. Use full native end-to-end timing if reset is part of the operator.
- Optional `compiled_kernels` maps stable short names to TileLang compiled kernel objects. With `--artifacts-dir`, the harness writes their `get_kernel_source()` output. Save other real lowered artifacts/code objects as described below.
- Use `--profile-only` for filtered profiler replay (no correctness reference, no event stats). Regular trials always require a reference. Use the same seed, config policy, precision tolerances and timing method for comparison. Reference modules can define explicit `atol` and `rtol`.

For example, a thin adapter for a project function `make_gemm` that returns a PrimFunc taking explicit A/B/C buffers can have this form. The project remains responsible for the mathematical GEMM and legal tile configuration.

```python
import tilelang
import torch
from native_gemm import make_gemm

def setup(M, N, K, seed, config, target_arch, disable_autotune=True):
    active = {"BM": 128, "BN": 128, "BK": 32, "threads": 128, "num_stages": 1}
    active.update(config)
    program = make_gemm(M, N, K, **active)
    compiled = tilelang.compile(
        program, out_idx=[], target={"kind": "hcu", "mcpu": target_arch}
    )
    A = torch.randn((M, K), device="cuda", dtype=torch.float16)
    B = torch.randn((N, K), device="cuda", dtype=torch.float16)
    C = torch.empty((M, N), device="cuda", dtype=torch.float16)
    return {
        "inputs": {"A": A, "B": B, "C": C},
        "outputs": ["C"],
        "kernel_kwargs": {"compiled": compiled},
        "compiled_kernels": {"gemm": compiled},
        "active_config": active,
    }

def run_kernel(A, B, C, compiled):
    compiled(A, B, C)
```

The matching reference for this example calls `C.copy_(A @ B.T)` from `reference(A, B, C)`. The benchmark seeds PyTorch before setup, and the adapter measures the compiled launch without allocating a new output on each invocation.

Example:

```bash
python <skill>/scripts/benchmark.py kernel.py --ref ref.py \
  --arch gfx938 --dims '{"M":4096,"N":4096,"K":4096}' \
  --config-json '{"BM":128,"BN":128,"BK":32,"threads":256,"num_stages":2}' \
  --gpu 0 --json-out run/baseline/bench.json --artifacts-dir run/baseline/source
```

Use the same CLI for branches, substituting the candidate source/config and output dir. Set `--arch gfx936` on that device. The script verifies the runtime's arch and records samples in milliseconds, including actual config. For very short kernels or many small operations, use a project harness with `tilelang.profiler.do_bench(fn, backend="cudagraph")` when supported, validating both variants outside graph and ensuring repeatable state. Record the backend and report comparable statistics. Repeat if the improvement is within measurement noise.

## Profiling and roofline

Prefer xcu (including XCompute 4.7.7 if installed). Hipprof as available fallback. Confirm flags with the runtime tool's help, select the actual kernel symbol/dispatch, and save commands, stdout/stderr, raw metrics and derived metrics. Adapt the following direct profiling invocation from the reference workflow:

```bash
xcompute_lightweight=ON xcu profile -S memory_workload,speed_of_light,compute_workload \
  -D run/baseline/profile -F csv -K '<actual kernel name/filter>' \
  python <skill>/scripts/benchmark.py kernel.py --profile-only --arch gfx938 \
  --dims '{"M":4096,"N":4096,"K":4096}' --config-json '{"BM":128,"BN":128,"BK":32,"threads":256,"num_stages":2}' --gpu 0 --warmup 2 --repeat 1
```

```bash
hipprof -o run/baseline/profile/hipprof --pmc --pmc-type 3 \
  --kernel-name '<actual kernel name/filter>' \
  python <skill>/scripts/benchmark.py kernel.py --profile-only --arch gfx938 \
  --dims '{"M":4096,"N":4096,"K":4096}' --config-json '{"BM":128,"BN":128,"BK":32,"threads":256,"num_stages":2}' --gpu 0 --warmup 2 --repeat 1
```

For an excessively slow PMC collection, retain the kernel filter and use the installed tool's supported SE/CU selector to restrict collection where appropriate. Record sampling scope. Use xprof/SQTT for wavefront/instruction timeline diagnosis if available and specifically needed.

Use hardware metrics to determine if compute, memory or latency dominates. Save `roofline.json` with latency, dtype, logical FLOPs/bytes, hardware bandwidth/utilization and source counter names, actual SKU peak if known, LDS conflicts, occupancy/VGPR/SGPR, selected dispatch and reliability/degraded notes. Avoid guessing peak bandwidth from architecture name alone. For dense GEMM the logical operation count is `2*M*N*K`. Event-time throughput is logical/estimated, not a device counter. If no usable profiling evidence is available, record the failed tool attempts. Timing and correctness can still compare implementation variants without claiming a verified hardware mechanism.

For pipeline estimates, apply the [same-SIMD MMAC/VALU timing constraint](async-copy-and-wasp.md#mmac-and-valu-timing-on-gfx936gfx938) and evaluate [CU slot fill and steady-state compute/memory ratio](kernel-patterns.md#tile-size-cu-slot-utilization-and-steady-state-intensity) when selecting tile sizes or partitions.

## Memory access audit

Run when HBM/cache/DS is the bottleneck, global accesses are scalar/uncoalesced, or shared-layout conversion and bank conflicts are suspected. Record one row per material path. Gather/scatter and ragged paths require separate treatment from aligned contiguous interior.

| Source loc / path | Logical shape / strides / fastest dimension | Lane→address and alignment/tail proof | TIR / generated HIP | Actual ISA width and issue form | Problem/next action |
| --- | --- | --- | --- | --- | --- |
| Fill for each A/B/Q/K/output or scratch path | | | | | |

For the DS path, also map logical elements to LDS addresses, bank `(byte_address // 4) % 32`, phase and warp reader, and compare actual bank/conflict counters. A tile-level copy can have a different layout for MMAC, so inspect inferred layouts and any conversions. For explicit per-thread code use the concrete lane expression. When vector lowering fails, identify whether the contract is missing, mapping is non-contiguous, codegen selected a scalar fallback, or resource pressure caused spills. Try a legal layout/width or guarded interior+tail. Do not remove a true semantic mask.

For GEMM paths using async copy, include the [actual LDS strategy and wave-contiguous write check](async-copy-and-wasp.md#gemm-layout-selection-and-wave-contiguous-lds-writes) when comparing variants.

## Codegen / ISA evidence

- Capture pre/post-lowering TIR from the active compiler where available. `tilelang.lower(prim_func, target=target, enable_device_compile=False)` returns an artifact including `kernel_source` in the inspected API. Use the same target/pass flags as the measured candidate. `prim_func.script()` can capture original TIR.
- `compiled_kernel.get_kernel_source()` / `export_sources(kernel_path=...)` give generated HIP. Use a per-run `TILELANG_CACHE_DIR` and preserve the entries corresponding to the measured kernel. Keep compiler command, flags and actual code object from the active backend/cache or profiler capture. If manually recompiling, prove the same options/entrypoint and mark that artifact as a reproduction.
- Disassemble the actual HCU code object with the installed `dccobjdump` or DTK LLVM objdump (check `--help`. Normally `-d <object>`). Check actual device arch and kernel symbol. MMAC, vector loads/stores (`dwordx2/x4` or target-equivalent), direct LDS loads, MatrixLoad/DS read forms, waits and barriers are instruction-level evidence. Check allocator/resource output for VGPR, SGPR, LDS and scratch.
- The API call or generated HIP alone does not establish an ISA instruction, resource reduction or scheduling effect. Mark missing code-object evidence and keep the raw logs.

## Branch selection and ablation

Populate `methods.json` with an array of objects holding `id` from [method_registry.json](method_registry.json), `hypothesis`, applicability to current target/shape, expected evidence and result. For example, `tilelang.async_copy` addresses a measured global→LDS issue bottleneck. Compare ordinary copy vs async with otherwise matched tile/threads.

Validate selected methods for the actual target before implementation.

```bash
python <skill>/scripts/validate_methods.py --arch gfx938 --methods run/iterv1/methods.json
```

Run each candidate under an explicit fixed config and the shared correctness/measurement contract. Compare event medians or the project's selected statistic across repeated runs. Confirm meaningful improvement relative to noise. Record `attempt_timeline.json` entries with iteration, source/config, method ids, reference result, latency, evidence links and status (promoted, rejected, failed, or unverified). Candidates with different launch count must be compared at operator scope. For promoted compound changes, measure with each major technique removed when a valid ablation exists. Retain interactions and failed alternatives in the report.

For bundled-harness artifacts, compare branches with the deterministic comparator. It requires matching target/runtime, shape, input tensor signatures, reference file hash, seed, tolerances and timing backend. The timing winner is a candidate for promotion after edge-case correctness and the method evidence review.

```bash
python <skill>/scripts/compare.py --baseline run/baseline/bench.json \
  --candidate run/iterv1/branches/b1/bench.json \
  --candidate run/iterv1/branches/b2/bench.json \
  --json-out run/iterv1/comparison.json
```

Set `--min-speedup` according to measured noise when comparing close values.

## Final report

Start with a table of target/shape, baseline latency, best latency, speedup, fixed config and available profiler utilization. Include the operator formula/shape class, exact optimized entrypoint and original baseline, evidence-backed effective methods and ablations, rejected attempts, resource/sync/ISA findings, final correctness (including regression shapes), and why tuning stopped. Link raw measurements and code snapshots. Include unavailable/degraded evidence explicitly and avoid replacing missing counters with event-derived hardware utilization. If the case yields a general pattern, record the source revision, target condition, technique, proof and limitations for future optimization.
