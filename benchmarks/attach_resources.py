"""Join profiler launches to SM70 cuobjdump --dump-resource-usage reports."""
import argparse
import json
from pathlib import Path
import re


def load_symbols(report, needed):
    symbols = {}
    with report.open() as lines:
        for line in lines:
            if not line.startswith(" Function "):
                continue
            name = line.strip()[len("Function "):-1]
            if name not in needed:
                continue
            attrs = {key: int(value) for key, value in
                     re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", next(lines))}
            usage = dict(binary_regs=attrs["REG"], stack=attrs["STACK"], local=attrs["LOCAL"],
                         constant0=attrs["CONSTANT[0]"],
                         constant=sum(v for k, v in attrs.items() if k.startswith("CONSTANT[")))
            if name in symbols and usage != symbols[name]:
                raise ValueError(f"Ambiguous symbol in {report} for {name}")
            symbols[name] = usage
    if missing := needed.difference(symbols):
        raise ValueError(f"Missing SM70 symbols in {report} for {sorted(missing)}")
    return symbols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    for backend in ("ours", "cutlass", "ai_bond", "xformers"):
        parser.add_argument("--" + backend.replace("_", "-"), type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    for backend in {name for row in rows for name in row["results"]}:
        report = getattr(args, backend)
        if not report:
            parser.error(f"No binary report supplied for {backend}")
        kernels = [k for row in rows if backend in row["results"]
                   for k in row["results"][backend]["kernels"]]
        symbols = load_symbols(report, {k["name"] for k in kernels})
        for k in kernels:
            record = symbols[k["name"]]
            # CUPTI reports 16 for some tiny PyTorch helpers whose binary
            # has 10 or 12 registers. Preserve both independent measurements.
            k.update(record)
        print(f"{backend} matched {len(kernels)} launches to {len(symbols)} functions")
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
