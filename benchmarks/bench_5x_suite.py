"""5x repeated V100 benchmark suite + FP32 numerical error audit.

Compares v100_flash_attn against:
  - PyTorch CUTLASS SDPA (memory-efficient attention)
  - ai-bond/flash-attention-v100 (optional, auto-detected with V100_FA_USE_CUSTOM=0)
  - 1CatAI/1CatRT v2.0.0 C ABI (optional, via --cat-so and --our-so)

Reports 5-run median and [min-max] spread for every configuration, plus
mean_err / max_err / RMSE against FP32 reference.
"""
import argparse
import ctypes
import math
import os
import statistics
import subprocess
import sys
import re

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

os.environ.setdefault("V100_FA_USE_CUSTOM", "0")
import v100_flash_attn as vfa


def try_import_aibond():
    try:
        os.environ["V100_FA_USE_CUSTOM"] = "0"
        import flash_attn
        return flash_attn
    except Exception:
        return None


def bench_ms_once(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def bench_5x(fn, repeats=5, warmup=8, iters=25):
    runs = [bench_ms_once(fn, warmup=warmup, iters=iters) for _ in range(repeats)]
    return statistics.median(runs), min(runs), max(runs)


def fp32_ref(q, k, v, causal=False):
    # q, k, v: (B, N, H, D)
    B, Nq, Hq, D = q.shape
    Hkv = k.shape[2]
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2)
    vf = v.float().transpose(1, 2)
    if Hkv != Hq:
        rep = Hq // Hkv
        kf = kf.repeat_interleave(rep, dim=1)
        vf = vf.repeat_interleave(rep, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(D)
    if causal:
        mask = torch.ones((Nq, kf.shape[2]), device=q.device, dtype=torch.bool).triu(diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vf).transpose(1, 2)
    return out


def err_stats(actual, ref):
    diff = (actual.float() - ref.float()).abs()
    return diff.mean().item(), diff.max().item(), torch.sqrt((diff * diff).mean()).item()


def run_error_audit():
    print("=" * 108)
    print("1. NUMERICAL ACCURACY AUDIT vs FP32 REFERENCE (mean_err / max_err / RMSE)")
    print("=" * 108)
    print(f"{'Case':<38} | {'Tensor':<6} | {'mean_err':>10} | {'max_err':>10} | {'RMSE':>10}")
    print("-" * 108)
    torch.manual_seed(0)
    dev, dt = "cuda", torch.float16

    fwd_bwd_cases = [
        ("D=32  N=512  non-causal", 2, 512, 8, 8, 32, False),
        ("D=32  N=512  causal", 2, 512, 8, 8, 32, True),
        ("D=64  N=512  non-causal", 2, 512, 8, 8, 64, False),
        ("D=64  N=512  causal GQA 4:1", 2, 512, 8, 2, 64, True),
        ("D=80  N=512  causal", 2, 512, 8, 8, 80, True),
        ("D=96  N=512  non-causal", 2, 512, 8, 8, 96, False),
        ("D=128 N=512  non-causal", 2, 512, 8, 8, 128, False),
        ("D=128 N=512  causal GQA 4:1", 2, 512, 8, 2, 128, True),
        ("D=256 N=512  non-causal", 2, 512, 4, 4, 256, False),
        ("D=256 N=512  causal", 2, 512, 4, 4, 256, True),
    ]
    for label, B, N, Hq, Hk, D, causal in fwd_bwd_cases:
        q = torch.randn(B, N, Hq, D, device=dev, dtype=dt)
        k = torch.randn(B, N, Hk, D, device=dev, dtype=dt)
        v = torch.randn(B, N, Hk, D, device=dev, dtype=dt)
        do = torch.randn(B, N, Hq, D, device=dev, dtype=dt)

        q_ref = q.float().detach().requires_grad_(True)
        k_ref = k.float().detach().requires_grad_(True)
        v_ref = v.float().detach().requires_grad_(True)
        o_ref = fp32_ref(q_ref, k_ref, v_ref, causal=causal)
        o_ref.backward(do.float())

        q_our = q.detach().requires_grad_(True)
        k_our = k.detach().requires_grad_(True)
        v_our = v.detach().requires_grad_(True)
        o_our = vfa.flash_attn_func(q_our, k_our, v_our, causal=causal)
        o_our.backward(do)

        for tname, act, ref in [("O", o_our, o_ref), ("dQ", q_our.grad, q_ref.grad),
                                ("dK", k_our.grad, k_ref.grad), ("dV", v_our.grad, v_ref.grad)]:
            me, mx, rm = err_stats(act, ref)
            print(f"{label if tname == 'O' else '':<38} | {tname:<6} | {me:10.6f} | {mx:10.6f} | {rm:10.6f}")

    # Decode contiguous & paged
    decode_cases = [
        ("Decode contig D=64  kv=2048 16/16", 1, 2048, 16, 16, 64, False),
        ("Decode contig D=128 kv=4096 32/8", 2, 4096, 32, 8, 128, False),
        ("Decode paged  D=128 kv=4096 32/8", 2, 4096, 32, 8, 128, True),
        ("Decode paged  D=256 kv=4096 32/8", 2, 4096, 32, 8, 256, True),
    ]
    for label, B, Nkv, Hq, Hk, D, paged in decode_cases:
        q = torch.randn(B, 1, Hq, D, device=dev, dtype=dt)
        k = torch.randn(B, Nkv, Hk, D, device=dev, dtype=dt)
        v = torch.randn(B, Nkv, Hk, D, device=dev, dtype=dt)
        o_ref = fp32_ref(q, k, v, causal=False)
        if not paged:
            o_our = vfa.flash_attn_with_kvcache(q, k, v, causal=True)
        else:
            blk = 16
            npages = Nkv // blk
            kc = k.view(B * npages, blk, Hk, D).contiguous()
            vc = v.view(B * npages, blk, Hk, D).contiguous()
            bt = torch.arange(B * npages, device=dev, dtype=torch.int32).view(B, npages)
            sl = torch.full((B,), Nkv, device=dev, dtype=torch.int32)
            o_our = vfa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=sl, block_table=bt, causal=True)
        me, mx, rm = err_stats(o_our, o_ref)
        print(f"{label:<38} | {'O':<6} | {me:10.6f} | {mx:10.6f} | {rm:10.6f}")


def run_dense_benchmarks(aibond, repeats=5):
    print("\n" + "=" * 124)
    print(f"2. DENSE FORWARD ({repeats}x REPEATS): v100_flash_attn vs PyTorch CUTLASS" +
          (" vs ai-bond" if aibond else ""))
    print("=" * 124)
    hdr = f"{'Config (B,N,Hq/Hk,D,C)':<26} | {'CUTLASS med [min-max]':>24} | {'Ours med [min-max]':>24} | {'vs CUTL':>7}"
    if aibond:
        hdr += f" | {'ai-bond med [min-max]':>24} | {'vs aiB':>7}"
    print(hdr)
    print("-" * len(hdr))

    torch.manual_seed(42)
    dev, dt = "cuda", torch.float16
    fwd_cases = [
        (4, 1024, 16, 16,  64, False),
        (4, 2048, 16, 16,  64, False),
        (4, 2048, 16, 16,  64, True),
        (4, 1024, 16, 16, 128, False),
        (4, 2048, 16, 16, 128, False),
        (4, 2048, 16, 16, 128, True),
        (2, 4096, 32,  8, 128, True),
        (2, 2048, 16, 16, 256, False),
        (2, 2048, 16, 16, 256, True),
    ]
    for B, N, Hq, Hk, D, causal in fwd_cases:
        q = torch.randn(B, N, Hq, D, device=dev, dtype=dt)
        k = torch.randn(B, N, Hk, D, device=dev, dtype=dt)
        v = torch.randn(B, N, Hk, D, device=dev, dtype=dt)
        q_bhsd = q.transpose(1, 2).contiguous()
        k_bhsd = k.transpose(1, 2).contiguous()
        v_bhsd = v.transpose(1, 2).contiguous()
        if Hq != Hk:
            k_bhsd = k_bhsd.repeat_interleave(Hq // Hk, dim=1).contiguous()
            v_bhsd = v_bhsd.repeat_interleave(Hq // Hk, dim=1).contiguous()

        def fn_cutl():
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=causal)

        def fn_ours():
            return vfa.flash_attn_func(q, k, v, causal=causal)

        cm, clo, chi = bench_5x(fn_cutl, repeats=repeats)
        om, olo, ohi = bench_5x(fn_ours, repeats=repeats)
        lbl = f"({B},{N},{Hq}/{Hk},{D},{'T' if causal else 'F'})"
        line = f"{lbl:<26} | {cm:6.3f} [{clo:5.3f}-{chi:5.3f}] ms | {om:6.3f} [{olo:5.3f}-{ohi:5.3f}] ms | {cm/om:6.2f}x"
        if aibond:
            def fn_aib():
                return aibond.flash_attn_func(q, k, v, causal=causal)
            am, alo, ahi = bench_5x(fn_aib, repeats=repeats)
            line += f" | {am:6.3f} [{alo:5.3f}-{ahi:5.3f}] ms | {am/om:6.2f}x"
        print(line, flush=True)

    print("\n" + "=" * 124)
    print(f"3. DENSE BACKWARD ({repeats}x REPEATS): v100_flash_attn vs PyTorch CUTLASS" +
          (" vs ai-bond" if aibond else ""))
    print("=" * 124)
    print(hdr)
    print("-" * len(hdr))
    bwd_cases = [
        (4, 1024, 16, 16,  64, False),
        (4, 2048, 16, 16,  64, False),
        (4, 2048, 16, 16,  64, True),
        (4, 1024, 16, 16, 128, False),
        (4, 2048, 16, 16, 128, False),
        (4, 2048, 16, 16, 128, True),
        (2, 2048, 16, 16, 256, False),
        (2, 2048, 16, 16, 256, True),
    ]
    for B, N, Hq, Hk, D, causal in bwd_cases:
        q = torch.randn(B, N, Hq, D, device=dev, dtype=dt)
        k = torch.randn(B, N, Hk, D, device=dev, dtype=dt)
        v = torch.randn(B, N, Hk, D, device=dev, dtype=dt)
        do = torch.randn(B, N, Hq, D, device=dev, dtype=dt)

        qc = q.transpose(1, 2).contiguous().requires_grad_(True)
        kc = k.transpose(1, 2).contiguous().requires_grad_(True)
        vc = v.transpose(1, 2).contiguous().requires_grad_(True)
        doc = do.transpose(1, 2).contiguous()
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            oc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=causal)

        def fn_cutl_bwd():
            qc.grad = kc.grad = vc.grad = None
            oc.backward(doc, retain_graph=True)

        qo = q.clone().requires_grad_(True)
        ko = k.clone().requires_grad_(True)
        vo = v.clone().requires_grad_(True)
        oo = vfa.flash_attn_func(qo, ko, vo, causal=causal)

        def fn_ours_bwd():
            qo.grad = ko.grad = vo.grad = None
            oo.backward(do, retain_graph=True)

        cm, clo, chi = bench_5x(fn_cutl_bwd, repeats=repeats, warmup=5, iters=15)
        om, olo, ohi = bench_5x(fn_ours_bwd, repeats=repeats, warmup=5, iters=15)
        lbl = f"({B},{N},{Hq}/{Hk},{D},{'T' if causal else 'F'})"
        line = f"{lbl:<26} | {cm:6.3f} [{clo:5.3f}-{chi:5.3f}] ms | {om:6.3f} [{olo:5.3f}-{ohi:5.3f}] ms | {cm/om:6.2f}x"
        if aibond:
            qa = q.clone().requires_grad_(True)
            ka = k.clone().requires_grad_(True)
            va = v.clone().requires_grad_(True)
            oa = aibond.flash_attn_func(qa, ka, va, causal=causal)

            def fn_aib_bwd():
                qa.grad = ka.grad = va.grad = None
                oa.backward(do, retain_graph=True)
            am, alo, ahi = bench_5x(fn_aib_bwd, repeats=repeats, warmup=5, iters=15)
            line += f" | {am:6.3f} [{alo:5.3f}-{ahi:5.3f}] ms | {am/om:6.2f}x"
        print(line, flush=True)


def run_decode_benchmarks(aibond, repeats=5):
    print("\n" + "=" * 128)
    print(f"4. FLASHDECODING N_q=1 ({repeats}x REPEATS): v100_flash_attn (2 MiB) vs PyTorch CUTLASS" +
          (" vs ai-bond" if aibond else ""))
    print("=" * 128)
    hdr = f"{'Config (B,Hq/Hk,kv,D)':<26} | {'CUTLASS med [min-max]':>24} | {'Ours med [min-max]':>24} | {'GB/s':>6} | {'vs CUTL':>7}"
    if aibond:
        hdr += f" | {'ai-bond med [min-max]':>24} | {'vs aiB':>7}"
    print(hdr)
    print("-" * len(hdr))
    torch.manual_seed(42)
    dev, dt = "cuda", torch.float16
    cases = [
        (1, 32,  8,  2048, 128),
        (1, 32,  8,  4096, 128),
        (1, 32,  8,  8192, 128),
        (1, 32,  8, 16384, 128),
        (4, 32,  8,  4096, 128),
        (1, 16, 16,  8192,  64),
        (1, 32,  8,  8192, 256),
        (4, 32,  8,  4096, 256),
    ]
    for B, Hq, Hk, kv, D in cases:
        q = torch.randn(B, 1, Hq, D, device=dev, dtype=dt)
        k = torch.randn(B, kv, Hk, D, device=dev, dtype=dt)
        v = torch.randn(B, kv, Hk, D, device=dev, dtype=dt)
        q_c = q.transpose(1, 2).contiguous()
        k_c = k.transpose(1, 2).contiguous()
        v_c = v.transpose(1, 2).contiguous()
        if Hq != Hk:
            k_c = k_c.repeat_interleave(Hq // Hk, dim=1).contiguous()
            v_c = v_c.repeat_interleave(Hq // Hk, dim=1).contiguous()

        sl = torch.full((B,), kv, device=dev, dtype=torch.int32)

        def fn_cutl():
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(q_c, k_c, v_c, is_causal=False)

        def fn_ours():
            return vfa.flash_attn_with_kvcache(q, k, v, cache_seqlens=sl, causal=True)

        cm, clo, chi = bench_5x(fn_cutl, repeats=repeats, warmup=10, iters=30)
        om, olo, ohi = bench_5x(fn_ours, repeats=repeats, warmup=10, iters=30)
        kv_bytes = B * kv * Hk * D * 2 * 2
        gbs = (kv_bytes / (om * 1e-3)) / 1e9
        lbl = f"({B},{Hq}/{Hk},{kv},{D})"
        line = f"{lbl:<26} | {cm*1e3:6.1f} [{clo*1e3:5.1f}-{chi*1e3:5.1f}] us | {om*1e3:6.1f} [{olo*1e3:5.1f}-{ohi*1e3:5.1f}] us | {gbs:6.0f} | {cm/om:6.2f}x"
        if aibond:
            def fn_aib():
                return aibond.flash_attn_with_kvcache(q, k, v, cache_seqlens=sl, causal=True)
            am, alo, ahi = bench_5x(fn_aib, repeats=repeats, warmup=10, iters=30)
            line += f" | {am*1e3:6.1f} [{alo*1e3:5.1f}-{ahi*1e3:5.1f}] us | {am/om:6.2f}x"
        print(line, flush=True)


def run_1catrt_5x(cat_so, our_so, repeats=5):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_1catrt_v2.py")
    modes = [
        ("DIRECT (C ABI)", [sys.executable, script, cat_so, our_so]),
        ("DECODE PLAN (C ABI, reused buffers)", [sys.executable, script, cat_so, our_so, "--plan"]),
        ("DECODE PLAN x32 queued", [sys.executable, script, cat_so, our_so, "--plan", "--decode-calls-per-event", "32"]),
    ]
    for title, cmd in modes:
        print("\n" + "=" * 116)
        print(f"5. 1CatRT v2.0.0 vs libv100_flash_attn.so — {title} ({repeats}x REPEATS)")
        print("=" * 116)
        prefill_data = {}
        decode_data = {}
        prefill_order, decode_order = [], []
        for r in range(repeats):
            out = subprocess.check_output(cmd, text=True)
            for line in out.splitlines():
                if line.startswith("B=") and " N=" in line:
                    parts = [p.strip() for p in line.split("|")]
                    cfg = parts[0]
                    c_ms = float(parts[1])
                    o_ms = float(parts[2])
                    md = float(parts[4])
                    if cfg not in prefill_data:
                        prefill_order.append(cfg)
                        prefill_data[cfg] = ([], [], [])
                    prefill_data[cfg][0].append(c_ms)
                    prefill_data[cfg][1].append(o_ms)
                    prefill_data[cfg][2].append(md)
                elif line.startswith("B=") and " kv=" in line:
                    parts = [p.strip() for p in line.split("|")]
                    cfg = parts[0]
                    c_us = float(parts[1].replace("us", "").strip())
                    o0_us = float(parts[2].replace("us", "").strip())
                    o2_us = float(parts[3].replace("us", "").strip())
                    md = float(parts[6])
                    if cfg not in decode_data:
                        decode_order.append(cfg)
                        decode_data[cfg] = ([], [], [], [])
                    decode_data[cfg][0].append(c_us)
                    decode_data[cfg][1].append(o0_us)
                    decode_data[cfg][2].append(o2_us)
                    decode_data[cfg][3].append(md)
        if title.startswith("DIRECT"):
            print(f"{'Prefill Config':<34} | {'1CatRT med [min-max]':>22} | {'Ours med [min-max]':>22} | {'Speedup':>7} | {'MaxDiff':>8}")
            print("-" * 116)
            for cfg in prefill_order:
                cs, os_, mds = prefill_data[cfg]
                cm, om = statistics.median(cs), statistics.median(os_)
                print(f"{cfg:<34} | {cm:6.3f} [{min(cs):5.3f}-{max(cs):5.3f}] ms | {om:6.3f} [{min(os_):5.3f}-{max(os_):5.3f}] ms | {cm/om:6.2f}x | {max(mds):8.6f}")
            print("-" * 116)
        print(f"{'Decode Config':<34} | {'1CatRT med [min-max]':>22} | {'Ours 2M med [min-max]':>22} | {'Speedup':>7} | {'MaxDiff':>8}")
        print("-" * 116)
        for cfg in decode_order:
            cs, o0s, o2s, mds = decode_data[cfg]
            cm, om = statistics.median(cs), statistics.median(o2s)
            print(f"{cfg:<34} | {cm:6.1f} [{min(cs):5.1f}-{max(cs):5.1f}] us | {om:6.1f} [{min(o2s):5.1f}-{max(o2s):5.1f}] us | {cm/om:6.2f}x | {max(mds):8.6f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cat-so", default="")
    p.add_argument("--our-so", default="")
    p.add_argument("--skip-errors", action="store_true")
    p.add_argument("--skip-dense", action="store_true")
    p.add_argument("--skip-decode", action="store_true")
    args = p.parse_args()

    aibond = try_import_aibond()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | ai-bond={'YES' if aibond else 'NO'}")
    if not args.skip_errors:
        run_error_audit()
    if not args.skip_dense:
        run_dense_benchmarks(aibond, repeats=args.repeats)
    if not args.skip_decode:
        run_decode_benchmarks(aibond, repeats=args.repeats)
    if args.cat_so and args.our_so:
        run_1catrt_5x(args.cat_so, args.our_so, repeats=args.repeats)


if __name__ == "__main__":
    main()
