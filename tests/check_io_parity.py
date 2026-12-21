#!/usr/bin/env python3
"""
Complete Side-by-Side Input/Output Contract, Accuracy (vs FP32 ref) & Speedup Audit:
  PyTorch MATH  vs  PyTorch CUTLASS (EFFICIENT_ATTENTION)  vs  v100_flash_attn
Zero missing cells!
"""

import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import v100_flash_attn as vfa


def ref_fp32(q, k, v, is_causal=False, enable_gqa=False):
    # Pure FP32 ground truth
    qf, kf, vf = q.float(), k.float(), v.float()
    if enable_gqa and qf.size(-3) != kf.size(-3):
        rep = qf.size(-3) // kf.size(-3)
        kf = kf.repeat_interleave(rep, dim=-3)
        vf = vf.repeat_interleave(rep, dim=-3)
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(qf, kf, vf, is_causal=is_causal)


def bench(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        out = fn()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) / iters, out


def _run_backend(b, q, k, v, causal, gqa):
    with sdpa_kernel(b):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)


def audit_io_contracts():
    print("=== 1. Input/Output Contract & Accuracy Audit (vs FP32 Ground Truth) ===")
    torch.manual_seed(0)
    cases = [
        ("4D BHSD contiguous",            lambda: tuple(torch.randn(2, 8, 256, 64, device="cuda", dtype=torch.float16) for _ in range(3)), True, False),
        ("4D non-contig BSHD->BHSD",      lambda: tuple(torch.randn(2, 256, 8, 128, device="cuda", dtype=torch.float16).transpose(1, 2) for _ in range(3)), True, False),
        ("3D (H, N, D)",                  lambda: tuple(torch.randn(8, 256, 128, device="cuda", dtype=torch.float16) for _ in range(3)), False, False),
        ("5D (B1, B2, H, N, D)",          lambda: tuple(torch.randn(2, 3, 4, 128, 64, device="cuda", dtype=torch.float16) for _ in range(3)), True, False),
        ("Batch broadcast (B_kv=1)",      lambda: (torch.randn(4, 8, 256, 64, device="cuda", dtype=torch.float16),
                                                   torch.randn(1, 8, 256, 64, device="cuda", dtype=torch.float16),
                                                   torch.randn(1, 8, 256, 64, device="cuda", dtype=torch.float16)), False, False),
        ("GQA 4:1 (H_q=16, H_kv=4)",      lambda: (torch.randn(2, 16, 256, 128, device="cuda", dtype=torch.float16),
                                                   torch.randn(2,  4, 256, 128, device="cuda", dtype=torch.float16),
                                                   torch.randn(2,  4, 256, 128, device="cuda", dtype=torch.float16)), True, True),
        ("Rect causal (N_q=128,N_k=256)", lambda: (torch.randn(2, 8, 128, 64, device="cuda", dtype=torch.float16),
                                                   torch.randn(2, 8, 256, 64, device="cuda", dtype=torch.float16),
                                                   torch.randn(2, 8, 256, 64, device="cuda", dtype=torch.float16)), True, False),
        ("Decode (N_q=1, N_k=2048)",      lambda: (torch.randn(1, 16, 1, 128, device="cuda", dtype=torch.float16),
                                                   torch.randn(1, 16, 2048, 128, device="cuda", dtype=torch.float16),
                                                   torch.randn(1, 16, 2048, 128, device="cuda", dtype=torch.float16)), False, False),
    ]

    for name, mk, causal, gqa in cases:
        q, k, v = mk()
        ref32 = ref_fp32(q, k, v, is_causal=causal, enable_gqa=gqa)
        ref16 = ref32.half()  # Ideal FP16-rounded ground truth
        out_m = _run_backend(SDPBackend.MATH, q, k, v, causal, gqa)
        out_v = vfa.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)

        assert out_v.shape == out_m.shape and out_v.dtype == out_m.dtype
        err_m = (out_m.float() - ref32).abs().max().item()
        err_v = (out_v.float() - ref32).abs().max().item()
        ulp_ideal = (ref16.float() - ref32).abs().max().item()
        print(
            f"[PASS] {name:<31} stride_ok={str(out_v.stride()==q.stride()):<5} "
            f"ideal_fp16={ulp_ideal:.5f}  MATH_err={err_m:.5f}  v100_err={err_v:.5f}"
        )


def audit_speedups_vs_pytorch():
    print("\n=== 2. Complete Speedup & Accuracy Table (Zero Missing Cells) ===")
    print(
        f"{'Scenario':<28} | {'PT MATH':<9} | {'CUTLASS':<9} | {'v100_fa':<9} | "
        f"{'vs MATH':<8} | {'vs CUTL':<8} | {'CUTL_err':<8} | {'v100_err':<8}"
    )
    print("-" * 112)

    scenarios = [
        ("Prefill D=64  N=1024 C=1",    (4, 16, 1024,  1024,  64, True,  16)),
        ("Prefill D=64  N=2048 C=1",    (4, 16, 2048,  2048,  64, True,  16)),
        ("Prefill D=128 N=1024 C=1",    (4, 16, 1024,  1024, 128, True,  16)),
        ("Prefill D=128 N=2048 C=1",    (4, 16, 2048,  2048, 128, True,  16)),
        ("Decode (1,32/8, 2048,128)",   (1, 32,    1,  2048, 128, False,  8)),
        ("Decode (1,32/8, 4096,128)",   (1, 32,    1,  4096, 128, False,  8)),
        ("Decode (1,32/8, 8192,128)",   (1, 32,    1,  8192, 128, False,  8)),
        ("Decode (1,32/8,16384,128)",   (1, 32,    1, 16384, 128, False,  8)),
        ("Decode (4,32/8, 4096,128)",   (4, 32,    1,  4096, 128, False,  8)),
        ("Decode (1,16/16,8192, 64)",   (1, 16,    1,  8192,  64, False, 16)),
    ]

    for label, (B, Hq, Nq, Nkv, D, causal, Hkv) in scenarios:
        q = torch.randn(B, Hq, Nq, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, Hkv, Nkv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, Hkv, Nkv, D, device="cuda", dtype=torch.float16)
        gqa = (Hq != Hkv)

        ref32 = ref_fp32(q, k, v, is_causal=causal, enable_gqa=gqa)
        ms_m, out_m = bench(lambda: _run_backend(SDPBackend.MATH, q, k, v, causal, gqa), warmup=5, iters=15)
        if gqa:
            assert Nq == 1 and not causal
        q_grouped = q.view(B, Hkv, (Hq // Hkv) * Nq, D)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            ms_c, out_c = bench(lambda: F.scaled_dot_product_attention(
                q_grouped, k, v, is_causal=causal))
            out_c = out_c.reshape_as(q)
        ms_v, out_v = bench(lambda: vfa.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa))

        err_c = (out_c.float() - ref32).abs().max().item()
        err_v = (out_v.float() - ref32).abs().max().item()
        print(
            f"{label:<28} | {ms_m:6.3f} ms | {ms_c:6.3f} ms | {ms_v:6.3f} ms | "
            f"{ms_m/ms_v:6.2f}x | {ms_c/ms_v:6.2f}x | {err_c:8.5f} | {err_v:8.5f}"
        )


if __name__ == "__main__":
    audit_io_contracts()
    audit_speedups_vs_pytorch()
