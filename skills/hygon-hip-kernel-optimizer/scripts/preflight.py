#!/usr/bin/env python3
"""Preflight: validate baseline + ref files satisfy benchmark.py's contract.

Checks:
  Baseline
    .hip/.cu/.cpp/.cc/.cxx  →  contains `extern "C" void solve(...)` with parseable params
    .py  →  importable, exposes `setup(**kwargs)` AND `run_kernel(**kwargs)`
  Reference
    .py  →  importable, exposes `reference(**kwargs)` (+ optional atol/rtol)
  Dims
    Every int/long/size_t parameter in the HIP signature has a matching
    --<name>=<value> in the supplied dims dict.

Exit code: 0 iff everything checks out.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import re
import sys
from pathlib import Path


_SIG = re.compile(r'extern\s+"C"\s+void\s+solve\s*\(([\s\S]*?)\)\s*\{')

INT_TYPES = {"int", "long", "size_t", "unsigned int", "unsigned short", "unsigned char", "char", "short"}
PTR_TYPE_PREFIXES = ("float*", "double*", "int*", "long*", "short*", "char*",
                     "unsigned char*", "unsigned short*", "unsigned int*")


def _parse_solve(source_path: str) -> list[tuple[str, str, bool]]:
    src = Path(source_path).read_text(encoding="utf-8", errors="ignore")
    m = _SIG.search(src)
    if not m:
        raise ValueError(
            f'{source_path}: cannot find `extern "C" void solve(...)` — '
            f"benchmark.py will not be able to parse this file."
        )
    raw = re.sub(r"/\*.*?\*/", "", m.group(1))
    raw = re.sub(r"//[^\n]*", "", raw)
    raw = " ".join(raw.split())

    out = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        is_const = "const" in tok
        clean = re.sub(r"\s+", " ", tok.replace("const", "").strip())
        matched = False
        for prefix in sorted(
            list(PTR_TYPE_PREFIXES) + list(INT_TYPES),
            key=len, reverse=True,
        ):
            base = prefix.replace("*", r"\s*\*")
            mm = re.match(rf"({base})\s+(\w+)", clean)
            if mm:
                out.append((prefix, mm.group(2), is_const))
                matched = True
                break
        if not matched:
            raise ValueError(f"{source_path}: cannot parse parameter '{tok}' in solve signature")
    return out


def _import_module(path: str, name: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot form spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        raise ImportError(f"failed to import {path}: {e.__class__.__name__}: {e}") from e
    return mod


def _check_ref(ref_path: str) -> dict:
    mod = _import_module(ref_path, "_preflight_ref")
    if not hasattr(mod, "reference"):
        raise AttributeError(f"{ref_path}: must define `reference(**kwargs)`")
    fn = getattr(mod, "reference")
    if not callable(fn):
        raise TypeError(f"{ref_path}: `reference` must be callable")
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        params = []
    return {
        "path": ref_path,
        "params": [p.name for p in params],
        "atol": getattr(mod, "atol", None),
        "rtol": getattr(mod, "rtol", None),
    }


def _check_python_backend(py_path: str) -> dict:
    mod = _import_module(py_path, "_preflight_python")
    missing = []
    for name in ("setup", "run_kernel"):
        if not hasattr(mod, name) or not callable(getattr(mod, name)):
            missing.append(name)
    if missing:
        raise AttributeError(
            f"{py_path}: Python backend module missing required callables: {', '.join(missing)}"
        )
    try:
        setup_sig = inspect.signature(mod.setup)
        setup_params = list(setup_sig.parameters.values())
    except (TypeError, ValueError):
        setup_params = []
    return {
        "path": py_path,
        "backend": "python",
        "setup_params": [p.name for p in setup_params],
    }


def _check_dims_hip(sig: list[tuple[str, str, bool]], dims: dict) -> list[str]:
    missing = []
    for ptype, pname, _ in sig:
        if ptype in INT_TYPES and pname not in dims:
            missing.append(pname)
    return missing


def _run_user_ut(ut_path: str) -> dict:
    """Run user UT with pytest and return a result dict."""
    import subprocess as _sp
    result = {"path": ut_path, "passed": False, "returncode": None, "output": ""}
    try:
        r = _sp.run(
            [sys.executable, "-m", "pytest", ut_path, "-v", "--tb=short"],
            capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=300,
        )
        result["returncode"] = r.returncode
        result["output"] = (r.stdout or "") + (r.stderr or "")
        result["passed"] = r.returncode == 0
    except Exception as e:
        result["output"] = str(e)
    return result


def run(baseline: str, ref: str, dims: dict, strict_ref_params: bool = False,
        user_ut: str = "") -> dict:
    report = {"ok": True, "baseline": {}, "ref": {}, "warnings": [], "errors": []}

    try:
        report["ref"] = _check_ref(ref)
    except Exception as e:
        report["ok"] = False
        report["errors"].append(f"ref: {e}")
        return report

    ext = os.path.splitext(baseline)[1].lower()
    try:
        if ext in {".hip", ".cu", ".cpp", ".cc", ".cxx"}:
            sig = _parse_solve(baseline)
            report["baseline"] = {
                "path": baseline,
                "backend": "hip_or_ck_tile",
                "signature": [
                    {"type": t, "name": n, "is_const": c} for t, n, c in sig
                ],
            }
            missing = _check_dims_hip(sig, dims)
            if missing:
                report["ok"] = False
                report["errors"].append(
                    f"baseline: missing dim values for int/long params: "
                    f"{', '.join(missing)} — pass them via --dims"
                )
        elif ext == ".py":
            report["baseline"] = _check_python_backend(baseline)
            if not dims:
                report["warnings"].append(
                    "baseline: Python backend module — no dims supplied; setup() will "
                    "be called with seed only. If setup() needs shape args, "
                    "pass them via --dims."
                )
        else:
            report["ok"] = False
            report["errors"].append(
                f"baseline: unsupported extension '{ext}' (expected .hip/.cu/.cpp/.cc/.cxx or .py)"
            )
            return report
    except Exception as e:
        report["ok"] = False
        report["errors"].append(f"baseline: {e}")
        return report

    if strict_ref_params and ext in {".hip", ".cu", ".cpp", ".cc", ".cxx"}:
        ref_params = set(report["ref"].get("params", []))
        sig_names = {n for _, n, _ in sig}
        overlap = sig_names & ref_params
        if not overlap:
            report["warnings"].append(
                "ref.reference() shares no parameter names with solve() — "
                "this is usually wrong."
            )

    # Run user UT during preflight if provided
    if user_ut and os.path.isfile(user_ut):
        print(f"[preflight] Running user UT: {user_ut}")
        ut_result = _run_user_ut(user_ut)
        report["user_ut"] = ut_result
        if not ut_result["passed"]:
            report["ok"] = False
            report["errors"].append(
                f"user_ut: {user_ut} failed preflight check "
                f"(returncode={ut_result['returncode']}). "
                "Fix the baseline or UT before starting the optimization loop."
            )
        else:
            report["warnings"].append(
                f"user_ut: {user_ut} passed preflight — will also run after each iteration champion."
            )
    elif user_ut:
        report["warnings"].append(f"user_ut path not found: {user_ut}")

    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--dims", type=str, default="{}", help="JSON dict of name→int")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--out", type=str, default="")
    p.add_argument("--user-ut", type=str, default="",
                   help="Path to user-provided UT script; run during preflight")
    args = p.parse_args()

    try:
        dims = json.loads(args.dims)
    except json.JSONDecodeError as e:
        sys.exit(f"--dims must be valid JSON: {e}")

    rep = run(
        os.path.abspath(args.baseline), os.path.abspath(args.ref), dims,
        args.strict, user_ut=args.user_ut,
    )
    payload = json.dumps(rep, indent=2, ensure_ascii=False)
    print(payload)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(payload)

    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
