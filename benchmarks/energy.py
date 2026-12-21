"""Batch energy on an otherwise idle V100. Run via compare_resources.py --energy."""
import ctypes as ct
import json
import statistics
import sys
import time


def energy_reader():
    import torch
    lib = ct.CDLL("libnvidia-ml.so.1")
    handle = ct.c_void_p()
    uuid = "GPU-" + str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)

    def check(code):
        if code:
            raise RuntimeError(f"NVML failed on {uuid} with error {code}")

    check(lib.nvmlInit_v2())
    check(lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ct.byref(handle)))

    def read():
        value = ct.c_ulonglong()
        check(lib.nvmlDeviceGetTotalEnergyConsumption(handle, ct.byref(value)))
        return value.value
    return read, lib.nvmlShutdown


def batch(fn, count, read):
    import torch
    torch.cuda.synchronize()
    before = read()
    start = time.monotonic_ns()
    cpu = time.process_time_ns()
    for _ in range(count):
        fn()
    torch.cuda.synchronize()
    cpu = time.process_time_ns() - cpu
    elapsed = time.monotonic_ns() - start
    energy = read() - before
    return dict(count=count, mj=energy/count, wall_ms=elapsed/1e6/count, cpu_ms=cpu/1e6/count)


def measure_energy(funcs):
    read, close = energy_reader()
    try:
        samples = {k: [] for k in funcs}
        counts = {}
        for label, fn in funcs.items():
            batch(fn, 10, read)
            ms = batch(fn, 40, read)["wall_ms"]
            counts[label] = max(20, round(350/ms))
        labels = list(funcs)
        for r in range(3):
            offset = r % len(labels)
            for label in labels[offset:] + labels[:offset]:
                run = batch(funcs[label], counts[label], read)
                if run["mj"] <= 0:
                    raise RuntimeError("Energy counter did not advance")
                samples[label].append(run)
        return {label: dict(samples=runs, **{
            field: statistics.median(s[field] for s in runs)
            for field in ("mj", "wall_ms", "cpu_ms")
        }) for label, runs in samples.items()}
    finally:
        close()


if __name__ == "__main__":
    for file in sys.argv[1:]:
        with open(file) as stream:
            for row in map(json.loads, stream):
                ours = row["results"]["ours"]
                for name, other in row["results"].items():
                    if name == "ours":
                        continue
                    print(row["case"], name, *(f"{f}={ours[f]/other[f]:.3f}"
                          for f in ("mj", "wall_ms", "cpu_ms")))
