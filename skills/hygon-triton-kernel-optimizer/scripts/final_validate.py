#!/usr/bin/env python3
"""Validate final Hygon Triton optimizer deliverables.

This is intentionally stricter than the runtime scripts: it checks whether the
human-facing deliverable contains the evidence and explanations that make a run
auditable, not just whether the kernel benchmarked successfully.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


REQUIRED_SECTION_ALIASES = [
    ("最终 Kernel 快照", ["## Final Kernel Snapshot", "## 最终 Kernel 快照", "## 最终 Kernel 快照与指标"]),
    ("算子计算逻辑", ["## Kernel Computation Logic", "## 算子计算逻辑"]),
    ("最终指标", ["## Final Case Metrics", "## 最终指标", "## 最终 Kernel 快照与指标"]),
    ("尝试时间线", ["## Attempt Timeline", "## 尝试时间线"]),
]

REQUIRED_EXPLANATION_MARKER_ALIASES = [
    ("指标来源", ["Metric Provenance", "指标来源"]),
    ("Config 记录", ["Config 记录", "active_config", "Active config"]),
    ("知识沉淀", ["知识沉淀", "optimization_memory", "triton_optimization_memory.md"]),
]

ARTIFACT_EXTS = {".ttir", ".ttgir", ".amdgcn", ".hsaco"}
# Fingerprints of UTF-8 Chinese mis-decoded then re-saved; not display text.
MOJIBAKE_MARKERS = ["\u9225", "\u9474", "\u7eee", "\u93bb", "\u6d93", "\u7584", "\u59e3"]
FORMULA_RE = re.compile(
    r"(\b[A-Za-z_]\w*(?:\[[^\]]+\])?\s*=)|"
    r"(\\sum|\\max|\\operatorname)|"
    r"(\b(?:max|sum|softmax|exp|exp2|dot|einsum)\s*\()|"
    r"(@)|"
    r"(\u2200)"
)
PY_REF_RE = re.compile(r"```(?:python)?[\s\S]*?(?:def\s+reference\b|torch\.|np\.|numpy\.)[\s\S]*?```")
REFERENCE_PLACEHOLDER_RE = re.compile(
    r"```(?:python)?\s*def\s+reference\(\.\.\.\):[\s\S]*?\.\.\.\s*```",
    re.IGNORECASE,
)

def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="ignore")


def _read_json(path: Path) -> dict:
    return json.loads(_read_text(path))


def _section_body(text: str, heading: str) -> str:
    start = text.find(heading)
    if start < 0:
        return ""
    rest = text[start + len(heading) :]
    match = re.search(r"\n## ", rest)
    return rest[: match.start()] if match else rest


def _section_body_any(text: str, headings: list[str]) -> str:
    for heading in headings:
        body = _section_body(text, heading)
        if body:
            return body
    return ""


def _has_chinese(text: str, min_chars: int = 80) -> bool:
    return len(re.findall(r"[\u4e00-\u9fff]", text)) >= min_chars


def _artifact_counts(root: Path) -> dict[str, int]:
    counts = {ext: 0 for ext in sorted(ARTIFACT_EXTS)}
    if not root.exists():
        return counts
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in counts:
            counts[path.suffix] += 1
    return counts


def _require_artifact_family(errors: list[str], root: Path, label: str) -> None:
    counts = _artifact_counts(root)
    missing = [ext for ext, count in counts.items() if count == 0]
    if missing:
        errors.append(f"{label} missing artifact types {missing}: {root}")


def validate(
    run_dir: Path,
    case_dir: Path | None = None,
) -> tuple[bool, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    summary = run_dir / "summary.md"
    if not summary.is_file():
        errors.append(f"summary.md missing: {summary}")
        text = ""
    else:
        text = _read_text(summary)

    for label, aliases in REQUIRED_SECTION_ALIASES:
        if not any(alias in text for alias in aliases):
            errors.append(f"required section missing from summary.md: {label} ({' / '.join(aliases)})")

    for label, aliases in REQUIRED_EXPLANATION_MARKER_ALIASES:
        if not any(alias in text for alias in aliases):
            errors.append(f"summary.md missing required explanation marker: {label} ({' / '.join(aliases)})")

    if text and not _has_chinese(text):
        errors.append("summary.md must be written in Chinese by default, preserving required English headings")

    logic = _section_body_any(text, ["## Kernel Computation Logic", "## 算子计算逻辑"])
    if logic:
        semantic_logic = REFERENCE_PLACEHOLDER_RE.sub("", logic)
        has_formula = bool(FORMULA_RE.search(semantic_logic))
        if not has_formula:
            errors.append(
                "Kernel Computation Logic must include a mathematical formula; "
                "Python Reference Form is not a substitute"
            )
        if re.search(r"###\s+Python Reference Form|\bdef\s+reference\s*\(", semantic_logic, re.IGNORECASE):
            errors.append("summary.md should not include Python Reference Form; keep the final report formula-first")
    memory = _section_body(text, "## 知识沉淀")
    if memory and re.search(r"Agent\s*必须|交付前请补充|TODO|待填写", memory, re.IGNORECASE):
        errors.append("知识沉淀 section still contains a placeholder; state whether triton_optimization_memory.md was appended or why it was not")
    if memory and "not_appended_by_summarize" in memory:
        warnings.append("知识沉淀 section still has summarize.py's provisional status; final review should replace it with appended/not_appended plus reason")
    if any(marker in text for marker in MOJIBAKE_MARKERS):
        warnings.append("summary.md appears to contain mojibake; rewrite generated template text in UTF-8 Chinese")

    for rel in [
        "final_kernel.py",
        "final_config.json",
        "final_kernel_manifest.json",
        "final_bench.json",
        "attempt_timeline.json",
        "attempt_timeline.svg",
    ]:
        if not (run_dir / rel).is_file():
            errors.append(f"required final file missing: {run_dir / rel}")

    _require_artifact_family(errors, run_dir / "irs" / "final_cache", "final_cache")
    kernel_artifact_roots = list((run_dir / "iterv1" / "irs" / "kernel").glob("*"))
    if not kernel_artifact_roots:
        errors.append("promoted iteration kernel IRs missing under iterv*/irs/kernel")
    else:
        has_full_kernel_artifacts = False
        for root in kernel_artifact_roots:
            counts = _artifact_counts(root)
            if all(counts[ext] > 0 for ext in ARTIFACT_EXTS):
                has_full_kernel_artifacts = True
                break
        if not has_full_kernel_artifacts:
            errors.append("no promoted iteration artifact directory contains ttir, ttgir, device assembly, and hsaco")

    final_bench = run_dir / "final_bench.json"
    if final_bench.is_file():
        try:
            bench = json.loads(_read_text(final_bench))
            if not bench.get("correctness", {}).get("passed"):
                errors.append("final_bench.json correctness.passed is not true")
            if not bench.get("disable_autotune", False):
                warnings.append("final_bench.json does not record disable_autotune=true")
            if not bench.get("active_config"):
                errors.append("final_bench.json missing active_config")
        except json.JSONDecodeError as exc:
            errors.append(f"final_bench.json is not valid JSON: {exc}")

    if case_dir:
        for rel in [
            "optimized_kernel.py",
            "optimized_config.json",
            "optimization_summary.md",
            "final_bench.json",
            "final_kernel_manifest.json",
            "attempt_timeline.json",
            "attempt_timeline.svg",
        ]:
            if not (case_dir / rel).is_file():
                errors.append(f"case output missing: {case_dir / rel}")
        _require_artifact_family(errors, case_dir / "irs" / "final_cache", "case final_cache")
        _require_artifact_family(errors, case_dir / "irs" / "iterv1_kernel", "case iterv1_kernel")

    state_path = run_dir / "state.json"
    if state_path.is_file():
        try:
            state = _read_json(state_path)
        except json.JSONDecodeError as exc:
            errors.append(f"state.json is not valid JSON: {exc}")
            state = {}
        impl_failed = [
            item for item in state.get("implementation_failed_methods", []) or []
            if isinstance(item, dict)
        ]
        if impl_failed:
            if "### 实现失败方法" not in text and "implementation_failed" not in text:
                errors.append("summary.md must explicitly list implementation_failed_methods")
            effective_lines = [
                line for line in text.splitlines()
                if "主要有效手段" in line or "### 有效方法" in line or "**[promoted]**" in line
            ]
            effective_text = "\n".join(effective_lines)
            for method in impl_failed:
                name = str(method.get("name") or "")
                mid = str(method.get("id") or "")
                if name and name not in text and mid and mid not in text:
                    errors.append(f"implementation_failed method missing from summary.md: {mid or name}")
                if (name and name in effective_text) or (mid and mid in effective_text):
                    errors.append(
                        "implementation_failed method is presented as effective/promoted "
                        f"in summary.md: {mid or name}"
                    )

    return (not errors, errors, warnings)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--case-dir", default="")
    args = parser.parse_args()

    ok, errors, warnings = validate(
        Path(args.run_dir).resolve(),
        Path(args.case_dir).resolve() if args.case_dir else None,
    )
    payload = {"valid": ok, "errors": errors, "warnings": warnings}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
