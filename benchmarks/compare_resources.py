"""Compare the same FP16 inputs on SM70. Report unknown metrics explicitly."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F
import v100_flash_attn as fa


def kernel_trace(fn):
    from torch.profiler import profile, ProfilerActivity
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "trace.json")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        prof.export_chrome_trace(path)
        kernels = []
        for event in json.loads(Path(path).read_text())["traceEvents"]:
            if event.get("cat") == "kernel":
                a = event["args"]
                kernels.append(dict(name=event["name"], us=event["dur"],
                                    regs=a.get("registers per thread"),
                                    smem=a.get("shared memory"),
                                    grid=a.get("grid"), block=a.get("block")))
    return kernels


def measure(fn, iters, profile):
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    y = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    live = torch.cuda.memory_allocated() - before
    del y
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    for e in events:
        e.record()
    torch.cuda.synchronize()
    for e in events:
        e.record()
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    ms = [a.elapsed_time(b) / iters for a, b in zip(events, events[1:])]
    return dict(ms=statistics.median(ms), samples_ms=ms, peak=peak,
                live=live, temporary=peak-live, kernels=kernel_trace(fn) if profile else [])


def compare(name, funcs, args, log, atol=0.003):
    records = {}
    reference = None
    for label, fn in funcs.items():
        y = fn()
        if reference is None:
            reference = y
        torch.testing.assert_close(y, reference, atol=atol, rtol=0)
        del y
        if not args.energy:
            records[label] = measure(fn, args.iters, not args.no_trace)
    if args.energy:
        from energy import measure_energy
        records = measure_energy(funcs)
        print(name, {k: round(v["mj"], 3) for k, v in records.items()}, "mJ", flush=True)
        log.write(json.dumps(dict(case=name, results=records)) + "\n")
        log.flush()
        return
    us = records["ours"]
    for label, data in records.items():
        if label == "ours":
            continue
        def largest(entry, key):
            values = [k[key] for k in entry["kernels"]]
            return max(values) if values and None not in values else None
        row = {}
        for key in ("regs", "smem"):
            x, y = largest(us, key), largest(data, key)
            row[key] = [x, y]
        print(name, label, "speedup", round(data["ms"]/us["ms"], 3),
              "peak", us["peak"], data["peak"], "temp", us["temporary"], data["temporary"],
              row, flush=True)
    log.write(json.dumps(dict(case=name, results=records)) + "\n")
    log.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--energy", action="store_true",
                        help="Run separate interleaved NVML and CPU process measurements")
    parser.add_argument("--ai-bond", action="store_true")
    parser.add_argument("--xformers", action="store_true",
                        help="Compare both BMHK entry points using the installed xFormers package")
    parser.add_argument("--dims", nargs="+", type=int, default=[64, 128, 256])
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length for dense cases")
    parser.add_argument("--dense-only", action="store_true")
    args = parser.parse_args()
    if args.ai_bond:
        os.environ["V100_FA_USE_CUSTOM"] = "0"
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations/flash-attention-v100"))
        import flash_attn_v100 as ab
        from flash_attn_v100 import flash_attn_interface
        assert not getattr(flash_attn_interface, "_use_v100_custom", lambda: False)()
    if args.xformers:
        import xformers
        import xformers.ops as xops
        print("xFormers", xformers.__version__, flush=True)
    torch.manual_seed(17)
    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.float16) * 0.5
    with open(args.out, "w") as log, sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for d in args.dims:
            for causal in (False, True):
                q, k, v = [sample(2, args.seq_len, 16, d) for _ in range(3)]
                inputs = (q, k, v)
                def cutlass():
                    return F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in inputs),
                                                         is_causal=causal).transpose(1, 2)
                fns = {"cutlass": cutlass, "ours": lambda: fa.flash_attn_func(*inputs, causal=causal)}
                if args.xformers:
                    bias = xops.LowerTriangularMask() if causal else None
                    fns = {
                        "xformers": lambda: xops.memory_efficient_attention(*inputs, attn_bias=bias),
                        "ours": lambda: fa.memory_efficient_attention(*inputs, attn_bias=bias),
                    }
                if args.ai_bond:
                    fns["ai_bond"] = lambda: ab.flash_attn_func(*inputs, causal=causal)
                label = f"D{d}-C{int(causal)}"
                if args.seq_len != 1024:
                    label = f"N{args.seq_len}-" + label
                compare("fwd-" + label, fns, args, log)
                for x in inputs:
                    x.requires_grad_(True)
                dy = torch.randn_like(q)
                def backward(y):
                    return lambda: torch.autograd.grad(y, inputs, dy, retain_graph=True)
                compare("bwd-" + label, {n: backward(f()) for n, f in fns.items()}, args, log, 0.008)
        if args.dense_only or args.xformers or 128 not in args.dims:
            return
        for nq, length in ((1, 2048), (1, 8192), (4, 4096), (8, 4096), (16, 4096)):
            q = sample(1, nq, 32, 128)
            k, v = [sample(1, length, 8, 128) for _ in range(2)]
            sizes = torch.tensor([length], device="cuda", dtype=torch.int32)
            fns = {"ours": lambda: fa.flash_attn_with_kvcache(q,k,v,cache_seqlens=sizes,causal=True)}
            if nq == 1:
                qg = q.view(1, 8, 4, 128)
                fns["cutlass"] = lambda: F.scaled_dot_product_attention(
                    qg, k.transpose(1, 2), v.transpose(1, 2))
                fns["ours"] = lambda: fa.flash_attn_with_kvcache(
                    q,k,v,cache_seqlens=sizes,causal=True).view_as(qg)
            if args.ai_bond:
                def ai():
                    y = ab.flash_attn_with_kvcache(q,k,v,cache_seqlens=sizes,causal=True)
                    return y.view_as(qg) if nq == 1 else y
                fns["ai_bond"] = ai
            if len(fns) > 1:
                compare(f"decode-{nq}x{length}", fns, args, log)
        for paged in (False, True):
            q = sample(4, 1, 32, 128)
            k, v = sample(4, 1, 8, 128), sample(4, 1, 8, 128)
            kc, vc = sample(4, 4096, 8, 128), sample(4, 4096, 8, 128)
            lengths = torch.full((4,), 4095, dtype=torch.int32, device="cuda")
            table = None
            if paged:
                kc, vc = kc.view(-1,256,8,128), vc.view(-1,256,8,128)
                table = torch.arange(64, device="cuda",dtype=torch.int32).view(4,16)
            def append():
                return fa.flash_attn_with_kvcache(q,kc,vc,k=k,v=v,cache_seqlens=lengths,
                                                  block_table=table,causal=True)
            y = append()
            expected = fa.flash_attn_with_kvcache(q,kc,vc,cache_seqlens=lengths+1,block_table=table,causal=True)
            torch.testing.assert_close(y, expected, atol=0.003, rtol=0)
            fns = {"ours": append}
            if args.ai_bond:
                kc_ref, vc_ref = kc.clone(), vc.clone()
                def append_other():
                    return ab.flash_attn_with_kvcache(q, kc_ref, vc_ref, k=k, v=v,
                                                      cache_seqlens=lengths, block_table=table,
                                                      causal=True)
                fns["ai_bond"] = append_other
            compare(f"append-paged{int(paged)}", fns, args, log)


if __name__ == "__main__":
    main()
