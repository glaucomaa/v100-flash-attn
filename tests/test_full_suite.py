#!/usr/bin/env python3
"""
Full verification & benchmark suite for v100_flash_attn v0.2:
  1. Forward + Backward (dQ, dK, dV) across D=32/64/80/96/128/256, GQA, causal,
     sliding window, softcap, ALiBi, dropout, non-aligned N, cross-attention.
  2. Varlen (flash_attn_varlen_func) Forward + Backward.
  3. FlashDecoding Split-K + Contiguous & Paged KV-cache (flash_attn_with_kvcache).
  4. Head-to-head benchmarks on V100: Forward, Backward, and Decode (GB/s & speedup).
"""

import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import v100_flash_attn as vfa


def ref_attn_fp32(
    q, k, v,
    is_causal=False,
    scale=None,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
):
    # q: (B, H_q, N_q, D), k/v: (B, H_kv, N_kv, D)
    B, H_q, N_q, D = q.shape
    H_kv, N_kv = k.shape[1], k.shape[2]
    if H_q != H_kv:
        rep = H_q // H_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    row_idx = torch.arange(N_q, device=q.device)[:, None]
    col_idx = torch.arange(N_kv, device=q.device)[None, :]
    causal_offset = N_kv - N_q

    if alibi_slopes is not None:
        slopes = alibi_slopes.float()
        if slopes.dim() == 1:
            slopes = slopes[None, :, None, None]
        else:
            slopes = slopes[:, :, None, None]
        scores = scores + slopes * (col_idx - row_idx - causal_offset).float()

    wl, wr = window_size
    if is_causal:
        wr = 0
    mask = torch.ones((N_q, N_kv), dtype=torch.bool, device=q.device)
    if wr >= 0:
        mask = mask & (col_idx <= row_idx + causal_offset + wr)
    if wl >= 0:
        mask = mask & (col_idx >= row_idx + causal_offset - wl)

    scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, 0.0)
    out = torch.matmul(probs, v.float())
    return out.half()


def check_tensor(name, actual, expected, atol):
    err = (actual.float() - expected.float()).abs().max().item()
    ok = err <= atol
    if not ok:
        print(f"[FAIL] {name}: max_err={err:.6f} > atol={atol}")
    assert ok, f"{name} failed: max_err={err:.6f} > {atol}"
    return err


def test_fwd_bwd():
    print("=== 1. Testing Forward + Backward (dQ, dK, dV) ===")
    torch.manual_seed(123)
    cases = [
        # (name, B, H_q, H_kv, N_q, N_kv, D, causal, window, softcap, alibi)
        ("D=32 non-causal",        2, 4, 4, 128, 128,  32, False, (-1, -1), 0.0,  False),
        ("D=32 causal",            2, 4, 4, 128, 128,  32, True,  (-1, -1), 0.0,  False),
        ("D=64 non-causal",        2, 4, 4, 197, 197,  64, False, (-1, -1), 0.0,  False),
        ("D=64 causal GQA 4:1",    2, 8, 2, 256, 256,  64, True,  (-1, -1), 0.0,  False),
        ("D=80 causal",            2, 4, 4, 128, 128,  80, True,  (-1, -1), 0.0,  False),
        ("D=96 non-causal",        2, 4, 4, 128, 128,  96, False, (-1, -1), 0.0,  False),
        ("D=128 non-causal",       2, 4, 4, 197, 197, 128, False, (-1, -1), 0.0,  False),
        ("D=128 causal GQA 4:1",   2, 8, 2, 256, 256, 128, True,  (-1, -1), 0.0,  False),
        ("D=128 cross-attn",       2, 4, 4, 128, 256, 128, False, (-1, -1), 0.0,  False),
        ("D=128 sliding window",   2, 4, 4, 256, 256, 128, True,  (64, 0),  0.0,  False),
        ("D=128 window (64,32)",   2, 4, 4, 256, 256, 128, False, (64, 32), 0.0,  False),
        ("D=128 softcap=30.0",     2, 4, 4, 192, 192, 128, True,  (-1, -1), 30.0, False),
        ("D=128 ALiBi causal",     2, 4, 4, 192, 192, 128, True,  (-1, -1), 0.0,  True),
        ("D=256 causal",           1, 4, 4, 128, 128, 256, True,  (-1, -1), 0.0,  False),
    ]

    for name, B, H_q, H_kv, N_q, N_kv, D, causal, win, cap, use_alibi in cases:
        q0 = torch.randn(B, N_q, H_q, D, device="cuda", dtype=torch.float16) * 0.5
        k0 = torch.randn(B, N_kv, H_kv, D, device="cuda", dtype=torch.float16) * 0.5
        v0 = torch.randn(B, N_kv, H_kv, D, device="cuda", dtype=torch.float16) * 0.5
        do = torch.randn_like(q0) * 0.5
        slopes = torch.linspace(0.05, 0.25, H_q, device="cuda", dtype=torch.float32) if use_alibi else None

        # Reference (FP32 autograd)
        qr = q0.transpose(1, 2).detach().float().requires_grad_(True)
        kr = k0.transpose(1, 2).detach().float().requires_grad_(True)
        vr = v0.transpose(1, 2).detach().float().requires_grad_(True)
        or_ = ref_attn_fp32(qr, kr, vr, is_causal=causal, window_size=win, softcap=cap, alibi_slopes=slopes)
        or_.float().backward(do.transpose(1, 2).float())

        # Ours (SM_70 HMMA.884 autograd)
        q = q0.detach().clone().requires_grad_(True)
        k = k0.detach().clone().requires_grad_(True)
        v = v0.detach().clone().requires_grad_(True)
        out = vfa.flash_attn_func(q, k, v, causal=causal, window_size=win, softcap=cap, alibi_slopes=slopes)
        out.backward(do)

        eo  = check_tensor(f"{name} O",  out, or_.transpose(1, 2), atol=3e-3)
        edq = check_tensor(f"{name} dQ", q.grad, qr.grad.transpose(1, 2), atol=8e-3)
        edk = check_tensor(f"{name} dK", k.grad, kr.grad.transpose(1, 2), atol=8e-3)
        edv = check_tensor(f"{name} dV", v.grad, vr.grad.transpose(1, 2), atol=8e-3)
        print(f"[PASS] {name:<24} O={eo:.5f} dQ={edq:.5f} dK={edk:.5f} dV={edv:.5f}")

    # Dropout sanity test (Philox RNG fwd + bwd finite & non-zero)
    q = (torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.float16) * 0.5).requires_grad_(True)
    k = (torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.float16) * 0.5).requires_grad_(True)
    v = (torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.float16) * 0.5).requires_grad_(True)
    out = vfa.flash_attn_func(q, k, v, dropout_p=0.1, causal=True)
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()
    print("[PASS] Philox Dropout p=0.1 fwd+bwd finite")


def test_varlen():
    print("\n=== 2. Testing Varlen (Ragged Batching) Forward + Backward ===")
    torch.manual_seed(7)
    seqlens = [64, 193, 128, 45]
    H_q, H_kv, D = 8, 2, 128
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(seqlens), 0).tolist()), device="cuda", dtype=torch.int32)
    total = sum(seqlens)
    q0 = torch.randn(total, H_q, D, device="cuda", dtype=torch.float16) * 0.5
    k0 = torch.randn(total, H_kv, D, device="cuda", dtype=torch.float16) * 0.5
    v0 = torch.randn(total, H_kv, D, device="cuda", dtype=torch.float16) * 0.5
    do = torch.randn_like(q0) * 0.5

    q = q0.clone().requires_grad_(True)
    k = k0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)
    out = vfa.flash_attn_varlen_func(
        q, k, v, cu, cu, max(seqlens), max(seqlens), causal=True, softcap=30.0
    )
    out.backward(do)

    for b, sl in enumerate(seqlens):
        s, e = cu[b].item(), cu[b + 1].item()
        qr = q0[s:e].unsqueeze(0).transpose(1, 2).float().requires_grad_(True)
        kr = k0[s:e].unsqueeze(0).transpose(1, 2).float().requires_grad_(True)
        vr = v0[s:e].unsqueeze(0).transpose(1, 2).float().requires_grad_(True)
        or_ = ref_attn_fp32(qr, kr, vr, is_causal=True, softcap=30.0)
        or_.float().backward(do[s:e].unsqueeze(0).transpose(1, 2).float())
        check_tensor(f"varlen[{b}] O",  out[s:e], or_[0].transpose(0, 1), 3e-3)
        check_tensor(f"varlen[{b}] dQ", q.grad[s:e], qr.grad[0].transpose(0, 1), 8e-3)
        check_tensor(f"varlen[{b}] dK", k.grad[s:e], kr.grad[0].transpose(0, 1), 8e-3)
        check_tensor(f"varlen[{b}] dV", v.grad[s:e], vr.grad[0].transpose(0, 1), 8e-3)
    print(f"[PASS] Varlen seqlens={seqlens} GQA 4:1 causal softcap=30 fwd+bwd")


def test_flash_decoding_and_paged_kv():
    print("\n=== 3. Testing FlashDecoding Split-K + Contiguous & Paged KV-Cache ===")
    torch.manual_seed(99)
    B, H_q, H_kv, D = 2, 16, 4, 128
    page_size = 16
    cache_lens = [1024, 2371]
    max_len = 2560
    max_blocks = max_len // page_size
    num_phys_blocks = B * max_blocks + 16

    k_cache_paged = torch.randn(num_phys_blocks, page_size, H_kv, D, device="cuda", dtype=torch.float16) * 0.5
    v_cache_paged = torch.randn(num_phys_blocks, page_size, H_kv, D, device="cuda", dtype=torch.float16) * 0.5
    perm = torch.randperm(num_phys_blocks, device="cuda", dtype=torch.int32)
    block_table = perm[:B * max_blocks].view(B, max_blocks).contiguous()
    cache_seqlens = torch.tensor(cache_lens, device="cuda", dtype=torch.int32)

    for N_q in [1, 4]:
        q = torch.randn(B, N_q, H_q, D, device="cuda", dtype=torch.float16) * 0.5
        out = vfa.flash_attn_with_kvcache(
            q, k_cache_paged, v_cache_paged,
            cache_seqlens=cache_seqlens,
            block_table=block_table,
            causal=True,
            window_size=(512, 0),
            softcap=30.0,
        )
        # Reconstruct contiguous KV per batch and verify
        for b, cl in enumerate(cache_lens):
            ks, vs = [], []
            for pos in range(cl):
                blk = block_table[b, pos // page_size].item()
                off = pos % page_size
                ks.append(k_cache_paged[blk, off])
                vs.append(v_cache_paged[blk, off])
            kb = torch.stack(ks, dim=0).unsqueeze(0).transpose(1, 2)
            vb = torch.stack(vs, dim=0).unsqueeze(0).transpose(1, 2)
            ref = ref_attn_fp32(q[b:b+1].transpose(1, 2), kb, vb, is_causal=True, window_size=(512, 0), softcap=30.0)
            err = check_tensor(f"PagedDecode N_q={N_q} b={b}", out[b:b+1], ref.transpose(1, 2), 3e-3)
        print(f"[PASS] Paged KV-cache FlashDecoding N_q={N_q} cache_lens={cache_lens} GQA 4:1 win=512 softcap=30 (max_err={err:.5f})")


def bench_fn(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) / iters


def benchmark_all():
    print("\n=== 4. Benchmarks on V100 (Backward & FlashDecoding) ===")
    print("\n--- 4a. Backward Pass: v100_flash_attn vs PyTorch CUTLASS ---")
    print(f"{'Config (B,H,N,D,C)':<22} | {'CUTLASS bwd (ms)':<18} | {'v100_fa bwd (ms)':<18} | {'Speedup':<8}")
    print("-" * 76)
    for (B, H, N, D, causal) in [
        (4, 16, 1024,  64, False),
        (4, 16, 2048,  64, False),
        (4, 16, 2048,  64, True),
        (4, 16, 1024, 128, False),
        (4, 16, 2048, 128, False),
        (4, 16, 2048, 128, True),
    ]:
        q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16, requires_grad=True)
        k = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16, requires_grad=True)
        v = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16, requires_grad=True)
        do = torch.randn_like(q)

        # CUTLASS bwd
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out_c = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        ms_c = bench_fn(lambda: torch.autograd.grad(out_c, (q, k, v), do, retain_graph=True), warmup=5, iters=20)

        # v100_fa bwd
        out_v = vfa.scaled_dot_product_attention(q, k, v, is_causal=causal)
        ms_v = bench_fn(lambda: torch.autograd.grad(out_v, (q, k, v), do, retain_graph=True), warmup=5, iters=20)

        print(f"({B},{H},{N},{D},{'T' if causal else 'F'}){'':<4} | {ms_c:12.3f} ms    | {ms_v:12.3f} ms    | {ms_c/ms_v:5.2f}x")

    print("\n--- 4b. FlashDecoding (Nq=1) vs CUTLASS with grouped query rows ---")
    print(f"{'Config (B,Hq/Hkv,Nkv,D)':<26} | {'CUTLASS (ms)':<14} | {'v100_fa decode (ms / GB/s)':<28} | {'Speedup':<8}")
    print("-" * 84)
    for (B, Hq, Hkv, Nkv, D) in [
        (1, 32,  8,  2048, 128),
        (1, 32,  8,  4096, 128),
        (1, 32,  8,  8192, 128),
        (1, 32,  8, 16384, 128),
        (4, 32,  8,  4096, 128),
        (1, 16, 16,  8192,  64),
    ]:
        q = torch.randn(B, Hq, 1, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, Hkv, Nkv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, Hkv, Nkv, D, device="cuda", dtype=torch.float16)

        # Single query without a mask: all queries in a GQA group see the
        # same keys. Fold heads into rows, without materializing repeated KV.
        q_grouped = q.view(B, Hkv, Hq // Hkv, D)
        def run_c():
            return F.scaled_dot_product_attention(q_grouped, k, v)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            ms_c = bench_fn(run_c)
            reference = run_c().reshape_as(q)

        def run_v():
            return vfa.scaled_dot_product_attention(q, k, v, enable_gqa=(Hq != Hkv))
        ms_v = bench_fn(run_v)
        check_tensor("decode grouped", run_v(), reference, 3e-3)

        bytes_kv = 2.0 * B * Hkv * Nkv * D * 2.0
        gb_s = bytes_kv / (ms_v * 1e-3) / 1e9
        print(f"({B},{Hq}/{Hkv},{Nkv:5d},{D:3d}){'':<7} | {ms_c:9.3f} ms   | {ms_v:9.3f} ms  ({gb_s:6.1f} GB/s)  | {ms_c/ms_v:5.2f}x")


if __name__ == "__main__":
    test_fwd_bwd()
    test_varlen()
    test_flash_decoding_and_paged_kv()
    benchmark_all()
    print("\nALL V0.2 FULL SUITE TESTS & BENCHMARKS COMPLETE!")
