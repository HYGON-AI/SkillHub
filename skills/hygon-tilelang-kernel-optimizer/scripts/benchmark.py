#!/usr/bin/env python3
"""Measure a fixed-config TileLang adapter on gfx936/gfx938.

The adapter owns compilation, allocation, actual launch and any state reset.
PyTorch is imported only when running, so --help also works on the agent host.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

SUPPORTED_ARCHES = ("gfx936", "gfx938")


def json_object(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return parsed


def load_module(path, name):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    sys.path.insert(0, str(path.parent))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def clone_inputs(torch, inputs):
    return {
        name: value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
        for name, value in inputs.items()
    }


def check_outputs(torch, outputs, actual, expected, atol, rtol):
    checks = {}
    for name in outputs:
        value, target = actual[name], expected[name]
        check = {"passed": True}
        try:
            if isinstance(value, torch.Tensor) and isinstance(target, torch.Tensor):
                # Preserve dtype, including integer or boolean output semantics.
                floating = value.is_floating_point() or value.is_complex()
                torch.testing.assert_close(
                    value,
                    target,
                    atol=atol if floating else 0,
                    rtol=rtol if floating else 0,
                )
            else:
                if value != target:
                    raise AssertionError(f"actual {value!r}, expected {target!r}")
        except AssertionError as exc:
            check = {"passed": False, "message": str(exc)}
        checks[name] = check
    return checks


def export_sources(prepared, directory):
    if directory is None:
        return []
    directory.mkdir(parents=True, exist_ok=True)
    exported = []
    for name, kernel in prepared.get("compiled_kernels", {}).items():
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"invalid compiled kernel name: {name!r}")
        if not callable(getattr(kernel, "get_kernel_source", None)):
            raise TypeError(f"compiled kernel {name!r} has no get_kernel_source()")
        destination = directory / f"{name}.hip"
        destination.write_text(kernel.get_kernel_source(), encoding="utf-8")
        exported.append(str(destination))
    return exported


def measure(torch, invoke, reset, warmup, repeat):
    if reset is not None:
        for _ in range(warmup):
            reset()
            torch.cuda.synchronize()
            invoke()
            torch.cuda.synchronize()
    else:
        for _ in range(warmup):
            invoke()
        torch.cuda.synchronize()

    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeat):
        if reset is not None:
            reset()
            torch.cuda.synchronize()
        start.record()
        invoke()
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)))
    return {
        "timing_backend": "hip_event",
        "samples_ms": times,
        "median_ms": statistics.median(times),
        "average_ms": statistics.mean(times),
        "min_ms": min(times),
        "max_ms": max(times),
    }


def run(args, result):
    import torch

    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        raise RuntimeError("A working PyTorch HIP runtime is required")
    torch.cuda.set_device(args.gpu)
    props = torch.cuda.get_device_properties(args.gpu)
    arch = str(getattr(props, "gcnArchName", "")).split(":", 1)[0]
    if arch not in SUPPORTED_ARCHES or arch != args.arch:
        raise RuntimeError(f"requested {args.arch}, actual GPU architecture {arch or 'unknown'}")

    import tilelang

    result["environment"] = {
        "arch": arch,
        "gpu_index": args.gpu,
        "gpu_name": props.name,
        "cu_count": props.multi_processor_count,
        "torch": str(torch.__version__),
        "hip": str(torch.version.hip),
        "tilelang": str(getattr(tilelang, "__version__", "unknown")),
        "tilelang_path": str(tilelang.__file__),
    }
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    module = load_module(args.solution_file, "_tilelang_skill_kernel")
    prepared = module.setup(
        **args.dims,
        seed=args.seed,
        config=args.config_json,
        target_arch=arch,
        disable_autotune=True,
    )
    inputs = prepared["inputs"]
    outputs = prepared["outputs"]
    active_config = prepared["active_config"]
    if not isinstance(inputs, dict) or not isinstance(outputs, (list, tuple)):
        raise TypeError("setup must return inputs (dict) and outputs (list)")
    if not outputs or any(name not in inputs for name in outputs):
        raise ValueError("setup must name existing output buffers in inputs")
    if not isinstance(active_config, dict):
        raise TypeError("setup must return active_config (dict)")
    reset = prepared.get("reset")
    if reset is not None and not callable(reset):
        raise TypeError("reset must be a no-argument callable")
    kwargs = dict(inputs)
    kwargs.update(prepared.get("kernel_kwargs", {}))
    result["active_config"] = active_config
    result["input_signature"] = {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "stride": list(value.stride()),
        }
        for name, value in inputs.items()
        if isinstance(value, torch.Tensor)
    }
    result["generated_sources"] = export_sources(prepared, args.artifacts_dir)

    def invoke():
        module.run_kernel(**kwargs)

    if args.profile_only:
        for _ in range(args.warmup + args.repeat):
            if reset is not None:
                reset()
                torch.cuda.synchronize()
            invoke()
            torch.cuda.synchronize()
        return

    if reset is not None:
        reset()
        torch.cuda.synchronize()
    # Explicit reference_inputs must already be independent, for example if
    # the adapter needs to preserve a nontrivial aliasing or stride contract.
    reference_inputs = prepared.get("reference_inputs")
    if reference_inputs is None:
        reference_inputs = clone_inputs(torch, inputs)
    ref_module = load_module(args.ref, "_tilelang_skill_reference")
    result["ref_sha256"] = hashlib.sha256(args.ref.read_bytes()).hexdigest()
    atol = float(getattr(ref_module, "atol", args.atol))
    rtol = float(getattr(ref_module, "rtol", args.rtol))
    invoke()
    torch.cuda.synchronize()
    ref_module.reference(**reference_inputs)
    torch.cuda.synchronize()

    checks = check_outputs(torch, outputs, inputs, reference_inputs, atol, rtol)
    passed = all(check["passed"] for check in checks.values())
    result["correctness"] = {
        "checked": True,
        "passed": passed,
        "atol": atol,
        "rtol": rtol,
        "outputs": checks,
    }
    if not passed:
        raise RuntimeError("correctness failed; see per-output checks")
    result["kernel"] = measure(torch, invoke, reset, args.warmup, args.repeat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solution_file", type=Path)
    parser.add_argument("--ref", type=Path)
    parser.add_argument("--arch", choices=SUPPORTED_ARCHES, required=True)
    parser.add_argument("--dims", type=json_object, required=True)
    parser.add_argument("--config-json", type=json_object, default={})
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--artifacts-dir", type=Path)
    args = parser.parse_args()
    if args.gpu < 0 or args.warmup < 0 or args.repeat <= 0:
        parser.error("gpu and warmup must be nonnegative; repeat must be positive")
    if any(type(value) is not int or value < 0 for value in args.dims.values()):
        parser.error("dims must map names to nonnegative integers")
    if not args.profile_only and (args.ref is None or args.json_out is None):
        parser.error("regular benchmarking requires --ref and --json-out")

    result = {
        "backend": "tilelang",
        "solution_file": str(args.solution_file.resolve()),
        "ref_file": str(args.ref.resolve()) if args.ref else None,
        "arch": args.arch,
        "dims": args.dims,
        "requested_config": args.config_json,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "profile_only": args.profile_only,
        "correctness": {"checked": False, "passed": None},
        "kernel": None,
        "error": None,
    }
    try:
        run(args, result)
    except Exception as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    if not args.profile_only or result["error"]:
        print(payload)
    return int(result["error"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
