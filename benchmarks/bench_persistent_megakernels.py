"""5x A/B benchmark for both FA persistent megakernels on Tesla V100:
  1. Persistent Varlen / Mixed Chunked-Prefill+Decode Forward (V100_FA_PERSISTENT_VARLEN=0 vs 1)
  2. Persistent Single-Launch Deterministic Backward (V100_FA_PERSISTENT_BWD=0 vs 1 vs CUTLASS)
"""
import argparse
import os
import statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import v100_flash_attn as fa


def bench_5x_ms(fn, warmup=8, iters=25, repeats=5):
    runs = []
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        runs.append(statistics.median(ts))
    return statistics.median(runs), min(runs), max(runs)


def bench_persistent_varlen(repeats=5):
    print("=" * 116)
    print(f"1. PERSISTENT VARLEN & MIXED CHUNKED-PREFILL/DECODE FORWARD ({repeats}x REPEATS, causal=True)")
    print("=" * 116)
    print(f"{'Workload':<42} | {'Legacy med [min-max]':>23} | {'Persist med [min-max]':>23} | {'Speedup':>7}")
    print("-" * 116)
    torch.manual_seed(42)
    dev, dt = "cuda", torch.float16

    cases = [
        ("Unbal D=64  [64,64,128,256,4096] 32/8",
         [64, 64, 128, 256, 4096], [64, 64, 128, 256, 4096], 32, 8, 64),
        ("Unbal D=128 [64,64,128,256,4096] 32/8",
         [64, 64, 128, 256, 4096], [64, 64, 128, 256, 4096], 32, 8, 128),
        ("Unbal D=128 [32..256,8192] B=8 32/8",
         [32, 32, 64, 64, 128, 128, 256, 8192], [32, 32, 64, 64, 128, 128, 256, 8192], 32, 8, 128),
        ("Unbal D=256 [64,64,128,256,4096] 16/4",
         [64, 64, 128, 256, 4096], [64, 64, 128, 256, 4096], 16, 4, 256),
        ("Mixed D=128 1x512 prefill + 15x1 dec@4K",
         [512] + [1] * 15, [512] + [4096] * 15, 32, 8, 128),
        ("Mixed D=128 1x1024 prefill + 31x1 dec@4K",
         [1024] + [1] * 31, [1024] + [4096] * 31, 32, 8, 128),
        ("Mixed D=128 2x512 prefill + 30x1 dec@2-8K",
         [512, 512] + [1] * 30, [512, 512] + [2048, 4096, 8192] * 10, 32, 8, 128),
        ("Mixed D=64  1x1024 prefill + 31x1 dec@4K",
         [1024] + [1] * 31, [1024] + [4096] * 31, 32, 8, 64),
        ("Balanced D=128 8x1024 32/8 (sanity)",
         [1024] * 8, [1024] * 8, 32, 8, 128),
    ]
    for label, sq, sk, Hq, Hk, D in cases:
        cu_q = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        cu_k = torch.tensor([0] + list(torch.tensor(sk).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        q = torch.randn(sum(sq), Hq, D, device=dev, dtype=dt)
        k = torch.randn(sum(sk), Hk, D, device=dev, dtype=dt)
        v = torch.randn(sum(sk), Hk, D, device=dev, dtype=dt)
        mq, mk = max(sq), max(sk)

        os.environ["V100_FA_PERSISTENT_VARLEN"] = "0"
        o0 = fa.flash_attn_varlen_func(q, k, v, cu_q, cu_k, mq, mk, causal=True)
        m0, lo0, hi0 = bench_5x_ms(lambda: fa.flash_attn_varlen_func(q, k, v, cu_q, cu_k, mq, mk, causal=True), repeats=repeats)

        os.environ["V100_FA_PERSISTENT_VARLEN"] = "1"
        o1 = fa.flash_attn_varlen_func(q, k, v, cu_q, cu_k, mq, mk, causal=True)
        m1, lo1, hi1 = bench_5x_ms(lambda: fa.flash_attn_varlen_func(q, k, v, cu_q, cu_k, mq, mk, causal=True), repeats=repeats)

        assert torch.equal(o0, o1), f"Bit-exact mismatch on {label}!"
        print(f"{label:<42} | {m0:6.3f} [{lo0:5.3f}-{hi0:5.3f}] ms | {m1:6.3f} [{lo1:5.3f}-{hi1:5.3f}] ms | {m0/m1:6.2f}x", flush=True)


def bench_persistent_bwd(repeats=5):
    print("\n" + "=" * 124)
    print(f"2. PERSISTENT SINGLE-LAUNCH DETERMINISTIC BACKWARD ({repeats}x REPEATS): 2-Pass vs 1-Launch Persistent vs CUTLASS")
    print("=" * 124)
    print(f"{'Config (B,H,N,D,C)':<24} | {'CUTLASS med [min-max]':>23} | {'2-Pass med [min-max]':>23} | {'1-Launch med [min-max]':>23} | {'vs 2P':>6} | {'vs CUTL':>7}")
    print("-" * 124)
    torch.manual_seed(42)
    dev, dt = "cuda", torch.float16

    cases = [
        (2, 16,  512,  32, True),
        (4, 16, 1024,  32, True),
        (2, 16,  512,  64, True),
        (4, 16, 1024,  64, False),
        (4, 16, 1024,  64, True),
        (4, 16, 2048,  64, False),
        (4, 16, 2048,  64, True),
        (2, 16,  512, 128, True),
        (4, 16, 1024, 128, False),
        (4, 16, 1024, 128, True),
        (4, 16, 2048, 128, False),
        (4, 16, 2048, 128, True),
        (2, 16, 4096, 128, True),
    ]
    for B, H, N, D, causal in cases:
        q = torch.randn(B, N, H, D, device=dev, dtype=dt)
        k = torch.randn(B, N, H, D, device=dev, dtype=dt)
        v = torch.randn(B, N, H, D, device=dev, dtype=dt)
        do = torch.randn(B, N, H, D, device=dev, dtype=dt)

        qc = q.transpose(1, 2).contiguous().requires_grad_(True)
        kc = k.transpose(1, 2).contiguous().requires_grad_(True)
        vc = v.transpose(1, 2).contiguous().requires_grad_(True)
        doc = do.transpose(1, 2).contiguous()
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            oc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=causal)

        def fn_cutl():
            qc.grad = kc.grad = vc.grad = None
            oc.backward(doc, retain_graph=True)

        qo = q.clone().requires_grad_(True)
        ko = k.clone().requires_grad_(True)
        vo = v.clone().requires_grad_(True)
        oo = fa.flash_attn_func(qo, ko, vo, causal=causal)

        def fn_ours():
            qo.grad = ko.grad = vo.grad = None
            oo.backward(do, retain_graph=True)

        cm, clo, chi = bench_5x_ms(fn_cutl, warmup=5, iters=15, repeats=repeats)

        os.environ["V100_FA_PERSISTENT_BWD"] = "0"
        fn_ours()
        dq0, dk0, dv0 = qo.grad.clone(), ko.grad.clone(), vo.grad.clone()
        m0, lo0, hi0 = bench_5x_ms(fn_ours, warmup=5, iters=15, repeats=repeats)

        os.environ["V100_FA_PERSISTENT_BWD"] = "1"
        fn_ours()
        assert torch.equal(dq0, qo.grad) and torch.equal(dk0, ko.grad) and torch.equal(dv0, vo.grad), "Bit-exact mismatch!"
        m1, lo1, hi1 = bench_5x_ms(fn_ours, warmup=5, iters=15, repeats=repeats)

        lbl = f"({B},{H},{N},{D},{'T' if causal else 'F'})"
        print(f"{lbl:<24} | {cm:6.3f} [{clo:5.3f}-{chi:5.3f}] ms | {m0:6.3f} [{lo0:5.3f}-{hi0:5.3f}] ms | {m1:6.3f} [{lo1:5.3f}-{hi1:5.3f}] ms | {m0/m1:5.2f}x | {cm/m1:6.2f}x", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    bench_persistent_varlen(args.repeats)
    bench_persistent_bwd(args.repeats)
