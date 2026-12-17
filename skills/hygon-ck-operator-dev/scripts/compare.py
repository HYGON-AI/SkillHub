#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Validate paired A/B timing rows and print CSV. All latencies are microseconds."""
import argparse
import csv
import io
import math
from pathlib import Path
import statistics
import sys

FIELDS = "environment,case,scope,round,variant,correct,us".split(",")
OUT = "environment,case,scope,pairs,base_p50_us,new_p50_us,base_p95_us,new_p95_us,p50_speedup,median_paired_speedup".split(",")


def summarize(f):
    reader = csv.DictReader(f, strict=True)
    if reader.fieldnames != FIELDS:
        raise ValueError("expected header " + ",".join(FIELDS))
    groups = {}
    for row in reader:
        line = "line %d: " % reader.line_num
        if None in row or not all(v and v.strip() for v in row.values()):
            raise ValueError(line + "empty or extra field")
        env, case, scope, rnd, variant, correct, value = [row[k].strip() for k in FIELDS]
        if variant not in ("base", "new") or correct != "1":
            raise ValueError(line + "expected base/new and correct=1")
        if not rnd.isdecimal() or int(rnd) < 1:
            raise ValueError(line + "round must be a positive integer")
        t = float(value)
        if not math.isfinite(t) or t <= 0:
            raise ValueError(line + "latency must be finite and positive")
        pairs = groups.setdefault((env, case, scope), {})
        pair = pairs.setdefault(int(rnd), {})
        if variant in pair:
            raise ValueError(line + "duplicate timing")
        pair[variant] = t
    if not groups:
        raise ValueError("no measurements")
    results = []
    for key, pairs in sorted(groups.items()):
        if any(len(p) != 2 for p in pairs.values()):
            raise ValueError("missing base or new for " + repr(key))
        a = [p["base"] for p in pairs.values()]
        b = [p["new"] for p in pairs.values()]
        ma, mb = statistics.median(a), statistics.median(b)
        ix = math.ceil(0.95 * len(pairs)) - 1
        metrics = [ma, mb, sorted(a)[ix], sorted(b)[ix], ma/mb,
                   statistics.median(x/y for x, y in zip(a, b))]
        if not all(math.isfinite(v) and v > 0 for v in metrics):
            raise ValueError("invalid derived result for " + repr(key))
        results.append([*key, len(pairs), *metrics])
    return results


def self_test():
    header = ",".join(FIELDS) + "\n"
    def parse(rows):
        return summarize(io.StringIO(header + rows))
    base = "HCU,gemm,op,1,base,1,12\n"
    new = "HCU,gemm,op,1,new,1,6\n"
    extra = "HCU,gemm,op,2,new,1,4\nHCU,gemm,op,2,base,1,16\n"
    r = parse(base + new + extra + (base + new).replace(",op,", ",model,"))
    if len(r) != 2 or r[1][3:] != [2, 14, 5, 16, 6, 2.8, 3]:
        raise AssertionError(r)
    series = "".join("e,c,s,%d,%s,1,%d\n" % (i, label, i)
                     for i in range(1, 21) for label in ("new", "base"))
    if parse(series)[0][6] != 19:
        raise AssertionError("nearest-rank P95")
    for bad in ("", base, base+new+new, base+new.replace("HCU", "HCU2"),
                base+new.replace(",op,", ",kernel,"), base+new.replace(",1,6", ",0,6"),
                *(base + new.replace(",6\n", "," + x + "\n")
                  for x in ["NaN", "inf", "0", "-2", "x", "", "1,2"])):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("PASS paired latency statistics and rejection cases")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv_file", type=Path, nargs="?")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test and args.csv_file is None:
        return self_test()
    if args.csv_file is None or args.self_test:
        p.error("provide one CSV file or --self-test")
    with args.csv_file.open(encoding="utf-8-sig", newline="") as f:
        rows = summarize(f)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(OUT)
    for r in rows:
        writer.writerow(r[:4] + [format(x, ".8g") for x in r[4:]])
        if r[3] < 20:
            print("Warning: fewer than 20 pairs, P95 equals max for", r[:3], file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        sys.exit("ERROR: " + str(exc))
