#!/usr/bin/env python3
"""Compile a HIP device-instruction probe and inspect its actual target ISA."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


def find_tool(override, name):
    if override:
        return override
    on_path = shutil.which(name)
    if name == "hipcc" and on_path:
        return on_path
    root = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
    for path in (root / "llvm/bin" / name, root / "bin" / name):
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    if on_path:
        return on_path
    raise FileNotFoundError(f"cannot locate {name}; provide its tool path")


def run_command(command, directory, name, report):
    step = {"command": command}
    report["steps"][name] = step
    stdout_path = directory / f"{name}.stdout"
    stderr_path = directory / f"{name}.stderr"
    step.update(stdout=str(stdout_path), stderr=str(stderr_path))
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        try:
            completed = subprocess.run(
                command, stdout=stdout, stderr=stderr,
                text=True, timeout=120, check=False,
            )
            step["returncode"] = completed.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            step["error"] = str(exc)
            raise RuntimeError(f"{name}: {exc}") from exc
    if completed.returncode:
        raise RuntimeError(f"{name} failed ({completed.returncode}); see {stderr_path}")
    return stdout_path


def matches_mnemonic(source, mnemonic):
    address_prefix = r"(?:[0-9a-fA-F]+:[ \t]+(?:[0-9a-fA-F]{2,8}[ \t]+)*)?"
    return bool(re.search(
        r"(?m)^[ \t]*" + address_prefix + re.escape(mnemonic) + r"(?=[ \t]|$)",
        source,
    ))


def probe(args, report):
    directory = args.out_dir.resolve()
    source = directory / "probe.hip"
    shutil.copyfile(args.source, source)
    compiler = find_tool(args.compiler, "hipcc")
    run_command([compiler, "--version"], directory, "compiler_version", report)

    flags = [
        f"--offload-arch={args.arch}", "-O3", "-std=c++17", "-x", "hip",
        f"-I{args.source.resolve().parent}",
    ]
    if args.bare:
        flags.append("-nogpuinc")
    flags.extend(args.flag)
    assembly = directory / "probe.s"
    report["status"] = "compiling_assembly"
    run_command(
        [compiler, *flags, "--cuda-device-only", "-S", str(source), "-o", str(assembly)],
        directory, "compile_assembly", report,
    )
    assembly_text = assembly.read_text(encoding="utf-8")
    report["assembly_matches"] = {
        mnemonic: matches_mnemonic(assembly_text, mnemonic) for mnemonic in args.expect
    }
    compiled = directory / "probe.hsaco"
    report["status"] = "compiling_device_object"
    run_command(
        [compiler, *flags, "--genco", str(source), "-o", str(compiled)],
        directory, "compile_object", report,
    )

    with compiled.open("rb") as stream:
        magic = stream.read(32)
    if magic.startswith(b"\x7fELF"):
        device_object = compiled
    elif magic.startswith(b"__CLANG_OFFLOAD_BUNDLE__"):
        report["status"] = "extracting_device_object"
        bundler = find_tool(args.bundler, "clang-offload-bundler")
        targets_path = run_command(
            [bundler, "--list", "--type=o", f"--input={compiled}"],
            directory, "list_bundle", report,
        )
        targets = [
            line.strip() for line in targets_path.read_text().splitlines()
            if line.startswith("hip")
            and line.rsplit("--", 1)[-1].split(":", 1)[0] == args.arch
        ]
        if len(targets) != 1:
            raise RuntimeError(f"expected one {args.arch} device image, found {targets}")
        device_object = directory / "probe.elf"
        run_command(
            [bundler, "--unbundle", "--type=o", f"--targets={targets[0]}",
             f"--input={compiled}", f"--output={device_object}"],
            directory, "unbundle", report,
        )
    else:
        raise RuntimeError("unrecognized device object format")
    report["device_object"] = str(device_object)

    report["status"] = "disassembling"
    objdump = find_tool(args.objdump, "llvm-objdump")
    isa_path = run_command(
        [objdump, "-d", f"--mcpu={args.arch}", str(device_object)],
        directory, "disassemble", report,
    )
    isa = directory / "probe.isa"
    shutil.copyfile(isa_path, isa)
    text = isa.read_text(encoding="utf-8")
    report["isa_matches"] = {
        mnemonic: matches_mnemonic(text, mnemonic) for mnemonic in args.expect
    }
    report["status"] = "verified_codegen" if all(report["isa_matches"].values()) else "mnemonic_missing"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("gfx936", "gfx938"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expect", action="append", required=True, help="Expected ISA mnemonic")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--compiler", help="HIP compiler path")
    parser.add_argument("--bundler", help="clang-offload-bundler path")
    parser.add_argument("--objdump", help="DTK llvm-objdump path")
    parser.add_argument("--flag", action="append", default=[], help="Additional compiler flag, e.g. --flag=-I/path")
    parser.add_argument("--bare", action="store_true", help="Compile a header-free device probe with -nogpuinc")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error("source file does not exist")
    if any(not re.fullmatch(r"[A-Za-z0-9_.]+", mnemonic) for mnemonic in args.expect):
        parser.error("--expect requires exact instruction mnemonics")
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        parser.error("use an empty output directory to avoid mixing evidence from runs")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "arch": args.arch,
        "source": str(args.source.resolve()),
        "expected": args.expect,
        "status": "setup",
        "assembly_matches": {},
        "isa_matches": {},
        "steps": {},
    }
    try:
        probe(args, report)
    except (OSError, RuntimeError) as exc:
        report["failed_stage"] = report["status"]
        report["status"] = "failed"
        report["error"] = str(exc)
    result_path = args.out_dir / "probe.json"
    result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.arch}: {report['status']}. Evidence: {result_path}")
    if "error" in report:
        print(report["error"])
    return 0 if report["status"] == "verified_codegen" else 1


if __name__ == "__main__":
    raise SystemExit(main())
