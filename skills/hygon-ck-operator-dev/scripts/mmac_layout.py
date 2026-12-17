#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Map raw 16x16 C registers. Check a CSV exported by a one-wave probe."""
import argparse
import csv
import io
import math
import sys

MODES = ("basic", "lts", "litlts")


def owner(mode, m, n):
    if mode == "basic":
        return m + 16*(n % 4), n // 4
    if mode == "lts":
        return n + 16*(m % 4), m // 4
    if mode == "litlts":
        return n + 16*(m // 4), m % 4
    raise ValueError(mode)


def coords(mode):
    table = {owner(mode, m, n): (m, n) for m in range(16) for n in range(16)}
    if set(table) != {(lane, slot) for lane in range(64) for slot in range(4)}:
        raise ValueError("mapping is not bijective")
    return table


def rows(mode):
    for (lane, slot), (m, n) in sorted(coords(mode).items()):
        yield lane, slot, m, n, m*16+n


def check(mode, file):
    reader = csv.reader(file, strict=True)
    if next(reader, None) != ["lane", "slot", "value"]:
        raise ValueError("expected header lane,slot,value")
    table = coords(mode)
    bad = []
    for lane, slot, value in reader:
        key = int(lane), int(slot)
        if key not in table:
            raise ValueError("unknown or duplicate lane/slot %s" % (key,))
        m, n = table.pop(key)
        x = float(value)
        if not math.isfinite(x) or x != m*16+n:
            bad.append((key, m*16+n, x))
    if table:
        raise ValueError("missing %d registers" % len(table))
    return bad


def self_test():
    for i, mode in enumerate(MODES):
        expected = [(1, 1), (1, 1), (4, 1)][i]
        if coords(mode)[17, 0] != expected or coords(mode)[17, 1] != [(1,5),(5,1),(5,1)][i]:
            raise AssertionError(mode)
        # Inverse formulas start from the lane and register index. Do not
        # generate the reference dump with the forward owner() being tested.
        samples = ["lane,slot,value\n"]
        for lane in range(64):
            group, offset = divmod(lane, 16)
            for slot in range(4):
                m, n = ((offset, 4*slot + group),
                        (4*slot + group, offset),
                        (4*group + slot, offset))[i]
                samples.append("%d,%d,%d\n" % (lane, slot, m*16+n))
        sample = "".join(samples)
        if check(mode, io.StringIO(sample)) or not check(MODES[(i+1)%3], io.StringIO(sample)):
            raise AssertionError("wrong layout not detected")
        if not check(mode, io.StringIO(sample.replace("0,0,0\n", "0,0,nan\n", 1))):
            raise AssertionError("nonfinite slot accepted")
        for invalid in (sample+"0,0,0\n", sample.rsplit("\n",2)[0],
                        sample.replace("0,0,0\n", "64,0,0\n", 1)):
            try:
                check(mode, io.StringIO(invalid))
            except ValueError:
                continue
            raise AssertionError("invalid dump accepted")
    print("PASS CPU mappings only: 3 x 256 register positions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=MODES)
    parser.add_argument("--dump", help="CSV with lane,slot,value from device")
    parser.add_argument("--self-test", action="store_true")
    a = parser.parse_args()
    if a.self_test and not a.mode and not a.dump:
        return self_test()
    if not a.mode or a.self_test:
        parser.error("provide a mode with optional --dump, or --self-test alone")
    if a.dump:
        with open(a.dump, encoding="utf-8-sig", newline="") as f:
            bad = check(a.mode, f)
        if bad:
            raise ValueError("%d mismatches; first (lane/slot, expected, actual) %r" %
                             (len(bad), bad[0]))
        print("PASS", a.mode, "dump agrees with 256 expected values")
    else:
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(["lane","slot","m","n","expected"])
        out.writerows(rows(a.mode))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, csv.Error) as e:
        sys.exit("ERROR: " + str(e))
