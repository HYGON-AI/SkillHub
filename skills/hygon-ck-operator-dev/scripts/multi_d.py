#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Generate little-endian FP16 inputs, or check HCU output. Python 3.8+."""
import argparse
import math
from pathlib import Path
import random
import struct
import sys
import tempfile

M, N, K = 128, 256, 32
COUNT = (M + N) * K + 2 * M * N


def pack(values):
    return struct.pack("<%de" % len(values), *values)


def unpack(raw, count):
    if len(raw) != count * 2:
        raise ValueError("expected %d bytes, found %d" % (2 * count, len(raw)))
    return struct.unpack("<%de" % count, raw)


def generate(seed):
    rng = random.Random(seed)
    a = [rng.randint(-3, 3) for _ in range(M * K)]
    # Logical B[K,N], stored column-major. Row n of bt is column n of B.
    bt = [rng.randint(-3, 3) for _ in range(N * K)]
    d0 = [rng.choice((0.5, 1.0)) for _ in range(M * N)]
    d1 = [rng.choice((-2, -1, 1, 2)) for _ in range(M * N)]
    return pack(a + bt + d0 + d1)


def reference(raw):
    values = unpack(raw, COUNT)
    start = M * K
    split = start + N * K
    a, bt = values[:start], values[start:split]
    d0, d1 = values[split:split + M * N], values[split + M * N:]
    out = []
    for i in range(M):
        row = a[i*K:(i+1)*K]
        for j in range(N):
            z = sum(x * y for x, y in zip(row, bt[j*K:(j+1)*K]))
            p = i * N + j
            out.append(z * d0[p] * d1[p])
    return pack(out)


def compare(expected, actual):
    ref, got = unpack(expected, M*N), unpack(actual, M*N)
    count, peak, first = 0, 0.0, None
    for p, (a, b) in enumerate(zip(ref, got)):
        if not math.isfinite(a) or not math.isfinite(b) or a != b:
            count += 1
            peak = max(peak, abs(a-b) if math.isfinite(a-b) else math.inf)
            if first is None:
                first = "row=%d col=%d expected=%g got=%g" % (*divmod(p, N), a, b)
    return count, peak, first


def new_file(path, data):
    with path.open("xb") as f:
        f.write(data)


def make(folder, seed):
    folder.mkdir(parents=True, exist_ok=False)
    raw = generate(seed)
    new_file(folder / "input.bin", raw)
    new_file(folder / "expected.bin", reference(raw))


def check(folder):
    expected = reference((folder / "input.bin").read_bytes())
    if (folder / "expected.bin").read_bytes() != expected:
        raise ValueError("reference differs from saved input; regenerate a fresh case")
    return compare(expected, (folder / "output.bin").read_bytes())


def self_test():
    # A single nonzero coefficient selects exactly one entry of B.
    raw = [0] * COUNT
    raw[7*K+4] = 2
    raw[M*K+191*K+4] = -3
    pos = 7*N+191
    raw[(M+N)*K+pos] = 0.5
    raw[(M+N)*K+M*N+pos] = -2
    e = unpack(reference(pack(raw)), M*N)
    if e[pos] != 6 or sum(v != 0 for v in e) != 1:
        raise AssertionError("coordinate or scale")
    with tempfile.TemporaryDirectory() as td:
        case = Path(td) / "example"
        make(case, 19)
        out = case / "output.bin"
        out.write_bytes((case / "expected.bin").read_bytes())
        if check(case)[0]:
            raise AssertionError("identity")
        for bad in (float("nan"), float("inf"), 4096):
            out.write_bytes(out.read_bytes()[:-2] + pack([bad]))
            n, _, first = check(case)
            if n != 1 or "row=127 col=255 " not in first:
                raise AssertionError("bad tail")
        out.write_bytes(b"")
        try:
            check(case)
        except ValueError:
            return
        raise AssertionError("short read")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", type=Path, metavar="NEW_CASE_DIR")
    g.add_argument("--check", type=Path, metavar="CASE_DIR")
    g.add_argument("--self-test", action="store_true")
    p.add_argument("--seed", type=int, default=1701)
    args = p.parse_args()
    if args.self_test:
        self_test()
        print("PASS CPU reference and checker only")
    elif args.make is not None:
        make(args.make, args.seed)
        print("generated", args.make, "seed", args.seed, "shape", (M, N, K))
    else:
        n, peak, first = check(args.check)
        print("FAIL" if n else "PASS", "mismatches", n, "of", M*N,
              "max_abs", peak, first or "")
        return int(n != 0)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, struct.error) as exc:
        sys.exit("ERROR: " + str(exc))
