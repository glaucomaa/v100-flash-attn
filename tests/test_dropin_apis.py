#!/usr/bin/env python3
"""
Exhaustive correctness & drop-in compatibility test suite for v100_flash_attn.
"""

import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import v100_flash_attn as vfa


def ref_sdpa_fp32(q, k, v, is_causal=False, scale=None, bottom_right=False):
    # q: (B, H_q, N_q, D), k/v: (B, H_kv, N_kv, D)
    B, H_q, N_q, D = q.shape
    H_kv = k.shape[1]
    N_kv = k.shape[2]
    if H_q != H_kv:
        rep = H_q // H_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if is_causal:
        # PyTorch SDPA = top-left (col <= row); FA2 = bottom-right (col <= row + N_kv - N_q)
        row_idx = torch.arange(N_q, device=q.device)[:, None]
        col_idx = torch.arange(N_kv, device=q.device)[None, :]
        offset = (N_kv - N_q) if bottom_right else 0
        mask = col_idx <= (row_idx + offset)
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v.float())
    return out.half()


def check_close(name, actual, expected, atol=2e-3):
    assert actual.shape == expected.shape, f"{name}: shape mismatch {actual.shape} vs {expected.shape}"
    assert actual.dtype == expected.dtype, f"{name}: dtype mismatch {actual.dtype} vs {expected.dtype}"
    max_err = (actual.float() - expected.float()).abs().max().item()
    mean_err = (actual.float() - expected.float()).abs().mean().item()
    status = "PASS" if max_err <= atol else "FAIL"
    print(f"[{status}] {name:<52} max_err={max_err:.6f} mean_err={mean_err:.6f}")
    assert max_err <= atol, f"{name} FAILED: max_err={max_err} > {atol}"


def main():
    torch.manual_seed(0)
    print("=== Testing v100_flash_attn Drop-In APIs ===")

    # 1. PyTorch SDPA interface (BHSD)
    for (B, H_q, H_kv, N_q, N_kv, D, causal, scale) in [
        (2, 8, 8, 256, 256, 64, False, None),
        (2, 8, 8, 256, 256, 64, True, None),
        (2, 8, 8, 333, 333, 64, False, 0.1),
        (2, 8, 8, 333, 333, 64, True, None),
        (2, 8, 2, 512, 512, 64, True, None),      # GQA 4:1
        (2, 8, 1, 256, 512, 64, True, None),      # MQA + cross-len KV cache
        (2, 8, 8, 256, 256, 128, False, None),
        (2, 8, 8, 256, 256, 128, True, None),
        (2, 8, 8, 333, 333, 128, False, 0.05),
        (2, 8, 8, 333, 333, 128, True, None),
        (2, 16, 4, 512, 512, 128, True, None),    # GQA 4:1
        (2, 8, 8, 192, 384, 128, False, None),    # Cross-attention N_q != N_kv
        (2, 8, 8, 192, 384, 128, True, None),     # Causal KV-cache prefill
    ]:
        q = torch.randn(B, H_q, N_q, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, H_kv, N_kv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, H_kv, N_kv, D, device="cuda", dtype=torch.float16)

        ref = ref_sdpa_fp32(q, k, v, is_causal=causal, scale=scale)
        out = vfa.scaled_dot_product_attention(
            q, k, v, is_causal=causal, scale=scale, enable_gqa=(H_q != H_kv)
        )
        check_close(f"SDPA ({B},{H_q}/{H_kv},{N_q}x{N_kv},D={D},C={int(causal)})", out, ref)

    # 2. FlashAttention-2 interface (BSHD)
    for (B, N, H_q, H_kv, D, causal) in [
        (2, 512, 8, 8, 64, False),
        (2, 512, 8, 2, 64, True),
        (2, 385, 8, 8, 128, False),
        (2, 512, 16, 4, 128, True),
    ]:
        q = torch.randn(B, N, H_q, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, N, H_kv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, N, H_kv, D, device="cuda", dtype=torch.float16)
        ref = ref_sdpa_fp32(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal).transpose(1, 2)
        out = vfa.flash_attn_func(q, k, v, causal=causal)
        check_close(f"FA2  ({B},{N},{H_q}/{H_kv},D={D},C={int(causal)})", out, ref)

    # 3. xFormers interface (BMHK)
    for (B, M, H, D, causal) in [
        (2, 512, 8, 64, False),
        (2, 512, 8, 64, True),
        (2, 512, 8, 128, False),
        (2, 512, 8, 128, True),
    ]:
        q = torch.randn(B, M, H, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, M, H, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, M, H, D, device="cuda", dtype=torch.float16)
        ref = ref_sdpa_fp32(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal).transpose(1, 2)
        bias = vfa.LowerTriangularMask() if causal else None
        out = vfa.memory_efficient_attention(q, k, v, attn_bias=bias)
        check_close(f"xF   ({B},{M},{H},D={D},C={int(causal)})", out, ref)

    # 4. Context manager drop-in hook on F.scaled_dot_product_attention
    q = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 8, 512, 128, device="cuda", dtype=torch.float16)
    ref = ref_sdpa_fp32(q, k, v, is_causal=True)
    with vfa.use_v100_flash_attention():
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    check_close("ContextManager F.sdpa (2,8,512,D=128,C=1)", out, ref)

    # 5. Seamless fallback tests (FP32, D=96, requires_grad=True)
    q32 = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    out32 = vfa.scaled_dot_product_attention(q32, q32, q32, is_causal=True)
    assert out32.dtype == torch.float32
    print("[PASS] Fallback FP32")

    q96 = torch.randn(1, 4, 64, 96, device="cuda", dtype=torch.float16)
    out96 = vfa.scaled_dot_product_attention(q96, q96, q96, is_causal=True)
    assert out96.shape == q96.shape
    print("[PASS] Fallback D=96")

    qg = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    outg = vfa.scaled_dot_product_attention(qg, qg, qg, is_causal=True)
    outg.sum().backward()
    assert qg.grad is not None
    print("[PASS] Fallback Autograd backward")

    # 6. Zero extra workspace memory verification
    q = torch.randn(4, 16, 2048, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(4, 16, 2048, 128, device="cuda", dtype=torch.float16)
    v = torch.randn(4, 16, 2048, 128, device="cuda", dtype=torch.float16)
    # Warmup
    _ = vfa.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    out = vfa.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - mem_before
    out_bytes = out.numel() * out.element_size()
    assert peak_extra == out_bytes, f"Expected 0 workspace ({out_bytes}B), got {peak_extra}B"
    print(f"[PASS] Zero extra workspace verified: peak_extra={peak_extra // (1024*1024)}MB == output_size={out_bytes // (1024*1024)}MB")

    print("\nALL TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
