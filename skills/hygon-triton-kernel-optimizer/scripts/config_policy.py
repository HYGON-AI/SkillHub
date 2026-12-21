#!/usr/bin/env python3
"""Shared config policy for branch-local Triton config evidence."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


FORBIDDEN_CONFIG_KEYS = {"waves_per_eu"}
POWER_OF_TWO_TILE_KEYS = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "BLOCK_SIZE")
TENSOR_CORE_MN_KEYS = ("BLOCK_M", "BLOCK_N")


def normalize_config(value: Any) -> dict:
    if not value:
        return {}
    if isinstance(value, dict) and isinstance(value.get("config"), dict):
        value = value["config"]
    return dict(value) if isinstance(value, dict) else {}


def sanitize_config(
    value: Any,
    source: str = "config",
    warn: Callable[[str], None] | None = None,
) -> dict:
    config = normalize_config(value)
    removed = sorted(k for k in FORBIDDEN_CONFIG_KEYS if k in config)
    if not removed:
        return config
    clean = dict(config)
    for key in removed:
        clean.pop(key, None)
    if warn is not None:
        warn(f"ignoring forbidden config key(s) from {source}: {', '.join(removed)}")
    return clean


def _int_value(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return None
    return None


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def branch_config_violations(value: Any) -> list[str]:
    """Return reasons a branch-local config should be skipped before benchmark."""

    config = normalize_config(value)
    violations: list[str] = []

    for key in sorted(FORBIDDEN_CONFIG_KEYS & config.keys()):
        violations.append(f"{key} is forbidden as an optimization knob")

    for key in POWER_OF_TWO_TILE_KEYS:
        if key not in config:
            continue
        int_value = _int_value(config[key])
        if int_value is None:
            continue
        if not _is_power_of_two(int_value):
            violations.append(f"{key}={config[key]} is not a power of two")

    if all(key in config for key in TENSOR_CORE_MN_KEYS):
        for key in TENSOR_CORE_MN_KEYS:
            int_value = _int_value(config[key])
            if int_value is not None and int_value < 16:
                violations.append(f"{key}={config[key]} is below tensor-core minimum 16")

    return violations
