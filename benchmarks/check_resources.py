"""Fail closed on slower calls, missing measurements or higher resource use."""
import argparse
import json
import math
from pathlib import Path


def metrics(r, binary=False):
    kernels = r["kernels"]
    result = {key: r[key] for key in ("peak", "live", "temporary")}
    result["launches"] = len(kernels) or None
    for name in ("regs", "smem", "threads", "block_regs"):
        values = []
        for k in kernels:
            threads = math.prod(k["block"]) if k["block"] else None
            v = {"regs": k["regs"], "smem": k["smem"], "threads": threads,
                 "block_regs": threads * k["regs"] if threads and k["regs"] else None}[name]
            if v is None:
                break
            values.append(v)
        result[name] = max(values) if kernels and len(values) == len(kernels) else None
    if binary:
        for name in ("binary_regs", "stack", "local", "constant0", "constant"):
            values = [k.get(name) for k in kernels]
            result[name] = max(values) if values and None not in values else None
    return result


def check(rows, binary=False):
    passed = checked = 0
    for case in rows:
        results = case["results"]
        ours = results["ours"]
        with_binary = binary or any("constant0" in k for entry in results.values()
                                    for k in entry["kernels"])
        m = metrics(ours, with_binary)
        if len(results) < 2:
            checked += 1
            print(case["case"], "missing reference")
        for name, ref in results.items():
            if name == "ours":
                continue
            checked += 1
            other = metrics(ref, with_binary)
            ratio = ref["ms"] / ours["ms"]
            failures = [] if ratio > 1 else ["time"]
            for metric, value in m.items():
                limit = other[metric]
                if value is None or limit is None:
                    failures.append(f"{metric} unknown")
                elif value > limit:
                    failures.append(f"{metric} {value}>{limit}")
            passed += not failures
            print(case["case"], name, f"{ratio:.3f}x", ", ".join(failures) or "PASS")
    print(f"{passed}/{checked} comparisons passed for the recorded metrics")
    return checked > 0 and passed == checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--binary", action="store_true",
                        help="Require cuobjdump fields even if absent from all launches")
    args = parser.parse_args()
    with args.jsonl.open() as stream:
        raise SystemExit(0 if check(map(json.loads, stream), args.binary) else 1)
