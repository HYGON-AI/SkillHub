#!/usr/bin/env python3
"""Scan Triton memory-access artifacts and gate the manual audit section.

This script is intentionally lightweight: it does not prove per-source-path
coalescing by itself. It catches missing TTGIR/ISA evidence, summarizes obvious
load/store forms, and enforces that analysis.md records the required
source-path audit when roofline or profiler evidence says memory work matters.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
MAX_ARTIFACT_BYTES = 20_000_000
CANONICAL_BLOCK_IDS = {
    "verified",
    "verified_impossible",
    "blocked_missing_contract",
    "blocked_axisinfo_analysis",
    "blocked_pointer_canonicalization",
    "blocked_codegen_or_resources",
    "not_applicable",
    "no_trigger",
}
LEGACY_BLOCK_IDS = {
    "missing_contract": "blocked_missing_contract",
    "axisinfo": "blocked_axisinfo_analysis",
    "axisinfo-lost": "blocked_axisinfo_analysis",
    "pointer_form": "blocked_pointer_canonicalization",
    "pointer-form/range-blocked": "blocked_pointer_canonicalization",
    "codegen": "blocked_codegen_or_resources",
    "resources": "blocked_codegen_or_resources",
    "semantic-impossible": "verified_impossible",
    "impossible": "verified_impossible",
}

VECTOR_MEM_RE = re.compile(
    r"\b(?:global|buffer|flat)_(?:load|store)_(?:dwordx[234]|b(?:64|128))\b",
    re.IGNORECASE,
)
SCALAR_MEM_RE = re.compile(
    r"\b(?:global|buffer|flat)_(?:load|store)_(?:dword(?!x[234])|b32|b16|"
    r"ushort|short|ubyte|sbyte|byte)\b",
    re.IGNORECASE,
)
SCRATCH_RE = re.compile(r"\bscratch_(?:load|store|read|write)\b", re.IGNORECASE)
TT_LOAD_RE = re.compile(r"\btt\.load\b")
TT_STORE_RE = re.compile(r"\btt\.store\b")
AMDG_BUFFER_LOAD_RE = re.compile(r"\bamdg\.buffer_load\b")
AMDG_BUFFER_STORE_RE = re.compile(r"\bamdg\.buffer_store\b")
HEADING_RE = re.compile(r"^##\s+Memory Vectorization Audit\b.*$", re.MULTILINE)
NEXT_HEADING_RE = re.compile(r"^##\s+", re.MULTILINE)


def _read_json(path: str | Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except Exception:
        return default


def _write_json(path: str | Path, payload: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _iter_dir_from_args(args: argparse.Namespace) -> Path:
    if args.iter_dir:
        return Path(args.iter_dir).resolve()
    if not args.state or args.iter is None:
        raise SystemExit("provide --iter-dir or both --state and --iter")
    state = _read_json(args.state, {})
    run_dir = state.get("run_dir")
    if not run_dir:
        raise SystemExit(f"run_dir missing from state: {args.state}")
    return (Path(run_dir) / f"iterv{args.iter}").resolve()


def _paths_from_manifest(iter_dir: Path) -> tuple[dict[str, list[str]], list[str]]:
    manifest_path = iter_dir / "artifact_manifest.json"
    manifest = _read_json(manifest_path, {}) if manifest_path.is_file() else {}
    artifacts = manifest.get("artifacts") if isinstance(manifest, dict) else None
    if not isinstance(artifacts, dict):
        artifacts = {}
    paths = {
        "ttgir": list(artifacts.get("ttgir") or []),
        "amdgcn": list(artifacts.get("amdgcn") or []),
        "hsaco": list(artifacts.get("hsaco") or []),
    }
    paths["hsaco"].extend(list(manifest.get("code_objects") or []))
    if any(paths.values()):
        return paths, []

    fallback: dict[str, list[str]] = {"ttgir": [], "amdgcn": [], "hsaco": []}
    for suffix, key in ((".ttgir", "ttgir"), (".amdgcn", "amdgcn"), (".hsaco", "hsaco")):
        fallback[key] = [str(p.resolve()) for p in iter_dir.glob(f"irs/**/*{suffix}") if p.is_file()]
    warnings = []
    if any(fallback.values()):
        warnings.append("artifact_manifest.json missing or empty; scanned iterv*/irs fallback files")
    else:
        warnings.append("no TTGIR/assembly/HSACO artifacts found")
    return fallback, warnings


def _read_artifact_text(paths: list[str]) -> tuple[str, list[str], list[str]]:
    texts: list[str] = []
    used: list[str] = []
    errors: list[str] = []
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            errors.append(f"missing artifact: {raw}")
            continue
        try:
            size = path.stat().st_size
        except OSError as exc:
            errors.append(f"{raw}: {exc}")
            continue
        if size > MAX_ARTIFACT_BYTES:
            errors.append(f"artifact too large, skipped: {raw}")
            continue
        try:
            texts.append(path.read_text(encoding="utf-8", errors="ignore"))
            used.append(str(path.resolve()))
        except OSError as exc:
            errors.append(f"{raw}: {exc}")
    return "\n".join(texts), used, errors


def _dump_hsaco_text(paths: list[str], arch: str = "") -> tuple[str, list[str], list[str]]:
    dccobjdump = shutil.which("dccobjdump")
    if not dccobjdump:
        return "", [], ["dccobjdump not found; hsaco ISA scan skipped"]
    texts: list[str] = []
    used: list[str] = []
    errors: list[str] = []
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            continue
        with tempfile.TemporaryDirectory(prefix="hygon_mem_isa_") as td:
            out_dir = Path(td) / "dump"
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                dccobjdump,
                f"--inputs={path.resolve()}",
                "--show-sass",
                "--show-instruction-encoding",
                "--separate-functions",
                f"--output={out_dir}",
            ]
            if arch:
                cmd.insert(2, f"--architecture={arch}")
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=90,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(f"{raw}: {exc}")
                continue
            if proc.returncode != 0:
                errors.append(f"{' '.join(cmd)} rc={proc.returncode}")
            texts.extend([proc.stdout or "", proc.stderr or ""])
            for dump in out_dir.rglob("*"):
                if dump.is_file() and dump.stat().st_size < MAX_ARTIFACT_BYTES:
                    try:
                        texts.append(dump.read_text(encoding="utf-8", errors="ignore"))
                    except OSError:
                        pass
            used.append(str(path.resolve()))
    return "\n".join(texts), used, errors


def _count(pattern: re.Pattern, text: str) -> int:
    return len(pattern.findall(text or ""))


def _sample_lines(text: str, pattern: re.Pattern, limit: int = 8) -> list[str]:
    out: list[str] = []
    for line in (text or "").splitlines():
        if pattern.search(line):
            stripped = line.strip()
            if stripped:
                out.append(stripped[:240])
        if len(out) >= limit:
            break
    return out


def _scan_artifacts(iter_dir: Path, arch: str = "") -> dict:
    paths, path_warnings = _paths_from_manifest(iter_dir)
    ttgir_text, ttgir_used, ttgir_errors = _read_artifact_text(paths.get("ttgir", []))
    amdgcn_text, amdgcn_used, amdgcn_errors = _read_artifact_text(paths.get("amdgcn", []))
    hsaco_text, hsaco_used, hsaco_errors = _dump_hsaco_text(paths.get("hsaco", []), arch=arch) if paths.get("hsaco") else ("", [], [])
    isa_text = "\n".join(part for part in (amdgcn_text, hsaco_text) if part.strip())

    ttgir_counts = {
        "tt_load": _count(TT_LOAD_RE, ttgir_text),
        "tt_store": _count(TT_STORE_RE, ttgir_text),
        "amdg_buffer_load": _count(AMDG_BUFFER_LOAD_RE, ttgir_text),
        "amdg_buffer_store": _count(AMDG_BUFFER_STORE_RE, ttgir_text),
        "tt_contiguity": len(re.findall(r"\btt\.contiguity\b", ttgir_text)),
        "tt_divisibility": len(re.findall(r"\btt\.divisibility\b", ttgir_text)),
        "tt_constancy": len(re.findall(r"\btt\.constancy\b", ttgir_text)),
        "tt_pointer_range": len(re.findall(r"\btt\.pointer_range\b", ttgir_text)),
        "tt_addptr": len(re.findall(r"\btt\.addptr\b", ttgir_text)),
        "tt_splat": len(re.findall(r"\btt\.splat\b", ttgir_text)),
    }
    isa_counts = {
        "vector_load_store": _count(VECTOR_MEM_RE, isa_text),
        "scalar_load_store": _count(SCALAR_MEM_RE, isa_text),
        "scratch_load_store": _count(SCRATCH_RE, isa_text),
    }
    return {
        "artifact_paths": {
            "ttgir": ttgir_used,
            "amdgcn": amdgcn_used,
            "hsaco_dumped": hsaco_used,
        },
        "ttgir_available": bool(ttgir_text.strip()),
        "isa_available": bool(isa_text.strip()),
        "ttgir_counts": ttgir_counts,
        "isa_counts": isa_counts,
        "samples": {
            "ttgir_load_store": _sample_lines(ttgir_text, re.compile(r"\b(?:tt\.(?:load|store)|amdg\.buffer_(?:load|store))\b")),
            "isa_vector_load_store": _sample_lines(isa_text, VECTOR_MEM_RE),
            "isa_scalar_load_store": _sample_lines(isa_text, SCALAR_MEM_RE),
            "isa_scratch": _sample_lines(isa_text, SCRATCH_RE),
        },
        "warnings": path_warnings + ttgir_errors + amdgcn_errors + hsaco_errors,
    }


def _float_value(data: dict, key: str) -> float | None:
    value = data.get(key)
    if value is None:
        derived = data.get("derived_metrics")
        if isinstance(derived, dict):
            value = derived.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_methods(methods_path: Path) -> list[str]:
    methods = _read_json(methods_path, {})
    if not isinstance(methods, dict):
        return []
    out: list[str] = []
    for item in methods.get("methods") or []:
        if isinstance(item, dict) and item.get("id"):
            out.append(str(item["id"]))
    return out


def _gate_required(roofline: dict, hcu_top: dict, method_ids: list[str], scan: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    axis_budget = roofline.get("axis_budget") if isinstance(roofline, dict) else {}
    if isinstance(axis_budget, dict) and int(axis_budget.get("memory") or 0) > 0:
        reasons.append("roofline.axis_budget.memory > 0")
    if _float_value(roofline, "delta_memory") and (_float_value(roofline, "delta_memory") or 0.0) > 0.10:
        reasons.append("roofline.delta_memory > 0.10")
    if roofline.get("bound") == "bandwidth":
        reasons.append("roofline.bound == bandwidth")
    for key in ("global_load_efficiency_pct", "global_store_efficiency_pct"):
        value = _float_value(roofline, key)
        if value is None:
            value = _float_value(hcu_top, key)
        if value is not None and value < 30.0:
            reasons.append(f"{key} < 30")
    coalescing = _float_value(roofline, "vl1_buffer_coalescing_pct")
    if coalescing is None:
        coalescing = _float_value(hcu_top, "vl1_buffer_coalescing_pct")
    if coalescing is not None and coalescing < 60.0:
        reasons.append("vl1_buffer_coalescing_pct < 60")
    hbm = _float_value(roofline, "hbm_bandwidth_gbs")
    peak = _float_value(roofline, "peak_bw_gbs")
    if hbm is not None and peak and peak > 0 and (hbm / peak) < 0.30:
        reasons.append("hbm_bandwidth_gbs / peak_bw_gbs < 0.30")
    isa_counts = scan.get("isa_counts") or {}
    scalar = int(isa_counts.get("scalar_load_store") or 0)
    vector = int(isa_counts.get("vector_load_store") or 0)
    if scalar >= 4 and scalar > vector:
        reasons.append("ISA scalar load/store count exceeds vector count")
    if any(mid in {"triton.coalesced_load_store", "triton.vectorized_load_store"} for mid in method_ids):
        reasons.append("selected memory coalescing/vectorization method")
    return bool(reasons), reasons


def _section(text: str) -> str:
    match = HEADING_RE.search(text or "")
    if not match:
        return ""
    rest = text[match.end():]
    next_match = NEXT_HEADING_RE.search(rest)
    return rest[: next_match.start()] if next_match else rest


def _validate_analysis(analysis_path: Path, *, required: bool) -> tuple[bool, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not required:
        return True, errors, warnings
    if not analysis_path.is_file():
        return False, [f"analysis.md missing: {analysis_path}"], warnings
    text = analysis_path.read_text(encoding="utf-8", errors="ignore")
    section = _section(text)
    if not section.strip():
        return False, ["Missing non-empty ## Memory Vectorization Audit section"], warnings

    legacy_found = []
    for legacy, canonical in LEGACY_BLOCK_IDS.items():
        if re.search(rf"(?<![A-Za-z0-9_/-]){re.escape(legacy)}(?![A-Za-z0-9_/-])", section):
            legacy_found.append(f"{legacy} -> {canonical}")
    if legacy_found:
        errors.append(
            "Memory audit uses legacy blocked ids; replace with canonical ids: "
            + ", ".join(sorted(legacy_found))
        )

    canonical_found = sorted(
        bid for bid in CANONICAL_BLOCK_IDS
        if re.search(rf"(?<![A-Za-z0-9_/-]){re.escape(bid)}(?![A-Za-z0-9_/-])", section)
    )
    if not canonical_found:
        errors.append(
            "Memory audit must include at least one canonical verdict id: "
            + ", ".join(sorted(CANONICAL_BLOCK_IDS))
        )
    if re.search(r"verified\s*/\s*(?:verified_impossible|blocked_|missing_contract|axisinfo|pointer_form|codegen|impossible)", section):
        errors.append("Memory audit still contains template verdict alternatives instead of a concrete verdict")
    if re.search(r"\|\s*(?:Q|K|V|KPE / extra-K|Indices / metadata|O / stats stores)\s*\|\s*\|\s*\|", section):
        errors.append("Memory audit table still has empty template rows")
    for token in ("TTGIR", "ISA"):
        if token not in section:
            errors.append(f"Memory audit must cite {token} evidence or explain why it is unavailable")
    if "AxisInfo / lowering diagnosis" not in section:
        errors.append("Memory audit must include 'AxisInfo / lowering diagnosis'")
    if "Source rewrite guidance" not in section:
        errors.append("Memory audit must include 'Source rewrite guidance'")
    if "Audit conclusion" not in section:
        errors.append("Memory audit must include 'Audit conclusion'")

    if "artifact unavailable" in section.lower() or "inconclusive" in section.lower():
        warnings.append("analysis marks artifact evidence degraded/inconclusive")
    return not errors, errors, warnings


def run(args: argparse.Namespace) -> dict:
    iter_dir = _iter_dir_from_args(args)
    state = _read_json(args.state, {}) if args.state else {}
    arch = (
        state.get("env", {}).get("primary_gfx_arch")
        or state.get("target_arch")
        or ""
    )
    roofline = _read_json(args.roofline or iter_dir / "roofline.json", {})
    hcu_top = _read_json(args.hcu_top or iter_dir / "hcu_top.json", {})
    methods_path = Path(args.methods or iter_dir / "methods.json")
    method_ids = _load_methods(methods_path)
    scan = _scan_artifacts(iter_dir, arch=arch)
    required, trigger_reasons = _gate_required(roofline or {}, hcu_top or {}, method_ids, scan)
    analysis_path = Path(args.analysis or iter_dir / "analysis.md")
    analysis_valid, analysis_errors, analysis_warnings = _validate_analysis(analysis_path, required=required)
    result = {
        "status": "ok" if analysis_valid else "failed",
        "mode": "scan_only" if getattr(args, "scan_only", False) else "gate",
        "required": required,
        "trigger_reasons": trigger_reasons,
        "analysis": {
            "path": str(analysis_path),
            "valid": analysis_valid,
            "errors": analysis_errors,
            "warnings": analysis_warnings,
        },
        "methods": method_ids,
        "artifact_scan": scan,
        "canonical_block_ids": sorted(CANONICAL_BLOCK_IDS),
    }
    out_path = Path(args.out or iter_dir / "memory_access_audit.json")
    result["out"] = str(out_path)
    _write_json(out_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", default="")
    parser.add_argument("--iter", type=int, default=None)
    parser.add_argument("--iter-dir", default="")
    parser.add_argument("--analysis", default="")
    parser.add_argument("--methods", default="")
    parser.add_argument("--roofline", default="")
    parser.add_argument("--hcu-top", default="")
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help=(
            "Scan TTGIR/ISA/profile artifacts and write memory_access_audit.json "
            "without failing when the manual audit section is still incomplete."
        ),
    )
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({key: value for key, value in result.items() if key != "artifact_scan"}, ensure_ascii=False))
    if result["required"] and not result["analysis"]["valid"] and not args.scan_only:
        sys.exit(1)


if __name__ == "__main__":
    main()
