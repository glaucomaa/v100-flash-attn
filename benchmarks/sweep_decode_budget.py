import os
import sys
import statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "integrations/flash-attention-v100")]

import v100_flash_attn as vfa
try:
    os.environ["V100_FA_USE_CUSTOM"] = "0"
    import flash_attn_v100 as ab
except ImportError:
    ab = None


def bench_us(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    return statistics.median(ts)


def ref_fp32_decode(q, k_cache, v_cache, block_table=None):
    # q: [B, 1, H_q, D], k_cache: [B, N_kv, H_kv, D] or [num_blocks, page, H_kv, D]
    B, _, H_q, D = q.shape
    if block_table is not None:
        nb, page, H_kv, _ = k_cache.shape
        n_pages = block_table.size(1)
        idx = block_table.long()
        k = k_cache[idx].reshape(B, n_pages * page, H_kv, D)
        v = v_cache[idx].reshape(B, n_pages * page, H_kv, D)
    else:
        k, v = k_cache, v_cache
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2)
    vf = v.float().transpose(1, 2)
    if H_q != kf.size(1):
        rep = H_q // kf.size(1)
        kf = kf.repeat_interleave(rep, dim=1)
        vf = vf.repeat_interleave(rep, dim=1)
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(qf, kf, vf, is_causal=False)
    return out.transpose(1, 2)


def main():
    torch.manual_seed(42)
    dev, dt = "cuda", torch.float16
    budgets = [
        ("0B", 0),
        ("256K", 256 * 1024),
        ("512K", 512 * 1024),
        ("1M", 1 * 1024 * 1024),
        ("2M", 2 * 1024 * 1024),
        ("4M", 4 * 1024 * 1024),
        ("16M", 16 * 1024 * 1024),
    ]

    configs = [
        # (name, B, H_q, H_kv, D, N_kv, paged)
        ("B1  32/8  D128 kv=2048",   1, 32,  8, 128,  2048, False),
        ("B1  32/8  D128 kv=4096",   1, 32,  8, 128,  4096, False),
        ("B1  32/8  D128 kv=8192",   1, 32,  8, 128,  8192, False),
        ("B1  32/8  D128 kv=16384",  1, 32,  8, 128, 16384, False),
        ("B4  32/8  D128 kv=4096",   4, 32,  8, 128,  4096, False),
        ("B4  32/8  D128 kv=8192",   4, 32,  8, 128,  8192, False),
        ("B8  32/8  D128 kv=8192",   8, 32,  8, 128,  8192, False),
        ("B16 32/8  D128 kv=4096",  16, 32,  8, 128,  4096, False),
        ("B1  32/32 D128 kv=8192",   1, 32, 32, 128,  8192, False),
        ("B1  32/8  D128 kv=8192p",  1, 32,  8, 128,  8192, True),
    ]

    print("=" * 112)
    print("DECODE SPLIT-K MEMORY BUDGET SWEEP: SPEED (us) across budgets [0B .. 16M] vs ai-bond")
    print("=" * 112)
    hdr = f"{'Config':<24} | " + " | ".join(f"{lbl:>7}" for lbl, _ in budgets) + f" | {'ai-bond':>8} | {'2M/0B':>6} | {'AB/2M':>6}"
    print(hdr)
    print("-" * len(hdr))

    quality_rows = []
    mem_rows = []

    page_size = 256
    for name, B, Hq, Hk, D, N_kv, paged in configs:
        q = torch.randn(B, 1, Hq, D, device=dev, dtype=dt)
        cs = torch.full((B,), N_kv, device=dev, dtype=torch.int32)
        if not paged:
            kc = torch.randn(B, N_kv, Hk, D, device=dev, dtype=dt)
            vc = torch.randn(B, N_kv, Hk, D, device=dev, dtype=dt)
            bt = None
        else:
            n_pages = (N_kv + page_size - 1) // page_size
            kc = torch.randn(B * n_pages, page_size, Hk, D, device=dev, dtype=dt)
            vc = torch.randn(B * n_pages, page_size, Hk, D, device=dev, dtype=dt)
            bt = torch.arange(B * n_pages, device=dev, dtype=torch.int32).view(B, n_pages)

        ref = ref_fp32_decode(q, kc, vc, bt)

        if ab is not None:
            os.environ["V100_FA_USE_CUSTOM"] = "0"
            t_ab = bench_us(lambda: ab.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=cs, block_table=bt, causal=True))
        else:
            t_ab = float("nan")

        times = {}
        temps = {}
        errs = {}
        rmses = {}

        for lbl, bval in budgets:
            os.environ["V100_FA_SPLIT_BYTES"] = str(bval)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            out = vfa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=cs, block_table=bt, causal=True)
            peak = torch.cuda.max_memory_allocated() - base - out.numel() * out.element_size()
            diff = (out.float() - ref).abs()
            errs[lbl] = diff.max().item()
            rmses[lbl] = diff.pow(2).mean().sqrt().item()
            temps[lbl] = max(0, peak)
            times[lbl] = bench_us(lambda: vfa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=cs, block_table=bt, causal=True))

        row = f"{name:<24} | " + " | ".join(f"{times[lbl]:7.1f}" for lbl, _ in budgets)
        row += f" | {t_ab:8.1f} | {times['0B']/times['2M']:5.2f}x | {t_ab/times['2M']:5.2f}x"
        print(row)

        kv_bytes = B * N_kv * Hk * D * 2 * 2
        bw_0 = kv_bytes / (times["0B"] * 1e-6) / 1e9
        bw_2m = kv_bytes / (times["2M"] * 1e-6) / 1e9
        bw_16m = kv_bytes / (times["16M"] * 1e-6) / 1e9

        quality_rows.append((name, errs["0B"], errs["2M"], errs["16M"], rmses["0B"], rmses["2M"], rmses["16M"]))
        mem_rows.append((name, temps["512K"], temps["1M"], temps["2M"], temps["4M"], temps["16M"], bw_0, bw_2m, bw_16m))

    print("\n" + "=" * 112)
    print("ALLOCATED TEMP MEMORY (KiB) & EFFECTIVE HBM BANDWIDTH (GB/s)")
    print("=" * 112)
    print(f"{'Config':<24} | {'@512K':>7} | {'@1M':>7} | {'@2M':>7} | {'@4M':>7} | {'@16M':>8} | {'BW 0B':>7} | {'BW 2M':>7} | {'BW 16M':>7}")
    print("-" * 104)
    for name, m512, m1, m2, m4, m16, bw0, bw2, bw16 in mem_rows:
        print(f"{name:<24} | {m512/1024:7.1f} | {m1/1024:7.1f} | {m2/1024:7.1f} | {m4/1024:7.1f} | {m16/1024:8.1f} | {bw0:6.0f}G | {bw2:6.0f}G | {bw16:6.0f}G")

    print("\n" + "=" * 112)
    print("NUMERICAL QUALITY vs FP32 REFERENCE (max_abs_err / RMSE)")
    print("=" * 112)
    print(f"{'Config':<24} | {'max 0B':>9} | {'max 2M':>9} | {'max 16M':>9} | {'RMSE 0B':>9} | {'RMSE 2M':>9} | {'RMSE 16M':>9}")
    print("-" * 96)
    for name, e0, e2, e16, r0, r2, r16 in quality_rows:
        print(f"{name:<24} | {e0:9.2e} | {e2:9.2e} | {e16:9.2e} | {r0:9.2e} | {r2:9.2e} | {r16:9.2e}")


if __name__ == "__main__":
    main()
