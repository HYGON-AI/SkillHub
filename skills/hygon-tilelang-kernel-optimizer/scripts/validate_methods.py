#!/usr/bin/env python3
"""Validate selected methods against the gfx936/gfx938 registry."""

import argparse
import json
from pathlib import Path


def validate(methods, registry, arch):
    if not isinstance(methods, list) or not methods:
        raise ValueError("methods.json must be a nonempty array")
    known = {method["id"]: method for method in registry["methods"]}
    for method in methods:
        if not isinstance(method, dict) or method.get("id") not in known:
            raise ValueError(f"unknown method: {method!r}")
        entry = known[method["id"]]
        if arch not in entry["arches"]:
            raise ValueError(f"{method['id']} is unsupported on {arch}")
        if not isinstance(method.get("hypothesis"), str) or not method["hypothesis"].strip():
            raise ValueError(f"{method['id']} requires a hypothesis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("gfx936", "gfx938"), required=True)
    parser.add_argument("--methods", type=Path, required=True)
    args = parser.parse_args()
    registry = Path(__file__).resolve().parents[1] / "references" / "method_registry.json"
    try:
        validate(
            json.loads(args.methods.read_text(encoding="utf-8")),
            json.loads(registry.read_text(encoding="utf-8")),
            args.arch,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Selected methods are applicable to {args.arch}")


if __name__ == "__main__":
    main()
