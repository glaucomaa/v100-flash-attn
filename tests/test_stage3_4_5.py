"""Tests for Stage 3 (compat, transformers, diffusers), Stage 4 (vLLM V1 OOT plugin), and Stage 5 (DeepSeek MLA)."""

import math
import torch
import torch.nn as nn
import v100_flash_attn as v100
from v100_flash_attn import compat
from v100_flash_attn.integrations import v100_transformers_attention, V100FlashAttnProcessor, patch_diffusers
from v100_flash_attn.vllm_plugin import (
    V100FlashAttentionBackend,
    V100FlashAttentionMetadataBuilder,
    V100FlashAttentionImpl,
)


def ref_bshd(q, k, v, causal=False, scale=None):
    B, Nq, Hq, D = q.shape
    _, Nk, Hkv, Dv = v.shape
    sc = scale if scale is not None else (1.0 / math.sqrt(D))
    rep = Hq // Hkv
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(rep, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(rep, dim=1)
    s = torch.matmul(qf, kf.transpose(-2, -1)) * sc
    if causal:
        row = torch.arange(Nq, device=q.device).view(Nq, 1)
        col = torch.arange(Nk, device=q.device).view(1, Nk)
        s = s.masked_fill(col > (row + Nk - Nq), float("-inf"))
    p = torch.softmax(s, dim=-1)
    lse = torch.logsumexp(s, dim=-1)
    return torch.matmul(p, vf).transpose(1, 2).to(torch.float16), lse


def test_stage3_compat_transformers_diffusers():
    torch.manual_seed(1)
    device = "cuda"

    # 1. compat: qkvpacked, kvpacked, varlen_qkvpacked, varlen_kvpacked, BF16 helpful error
    B, N, H, D = 2, 128, 8, 64
    qkv = torch.randn(B, N, 3, H, D, dtype=torch.float16, device=device) * 0.5
    out_qkv = compat.flash_attn_qkvpacked_func(qkv, causal=True)
    ref_qkv, _ = ref_bshd(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], causal=True)
    assert (out_qkv - ref_qkv).abs().max().item() < 5e-3

    q = torch.randn(B, N, H, D, dtype=torch.float16, device=device) * 0.5
    kv = torch.randn(B, N, 2, H // 2, D, dtype=torch.float16, device=device) * 0.5
    out_kv = compat.flash_attn_kvpacked_func(q, kv, causal=True)
    ref_kv, _ = ref_bshd(q, kv[:, :, 0], kv[:, :, 1], causal=True)
    assert (out_kv - ref_kv).abs().max().item() < 5e-3

    # Varlen packed
    qkv_v = qkv.reshape(B * N, 3, H, D)
    cu = torch.tensor([0, N, 2 * N], dtype=torch.int32, device=device)
    out_vqkv = compat.flash_attn_varlen_qkvpacked_func(qkv_v, cu, N, causal=True)
    assert (out_vqkv.view(B, N, H, D) - ref_qkv).abs().max().item() < 5e-3

    # BF16 helpful error check
    try:
        compat.flash_attn_func(q.to(torch.bfloat16), q.to(torch.bfloat16), q.to(torch.bfloat16))
        raise AssertionError("Expected TypeError for bfloat16")
    except TypeError as e:
        assert "float16" in str(e)

    # 2. HuggingFace transformers AttentionInterface function (no mask + 2D padding mask + 4D fallback)
    dummy_mod = nn.Module()
    dummy_mod.eval()
    dummy_mod.is_causal = True
    qh = torch.randn(2, 8, 96, 128, dtype=torch.float16, device=device) * 0.5
    kh = torch.randn(2, 4, 96, 128, dtype=torch.float16, device=device) * 0.5
    vh = torch.randn(2, 4, 96, 128, dtype=torch.float16, device=device) * 0.5
    out_hf, _ = v100_transformers_attention(dummy_mod, qh, kh, vh, attention_mask=None)
    ref_hf, _ = ref_bshd(qh.transpose(1, 2), kh.transpose(1, 2), vh.transpose(1, 2), causal=True)
    assert (out_hf - ref_hf).abs().max().item() < 5e-3

    mask_2d = torch.ones((2, 96), dtype=torch.int64, device=device)
    mask_2d[0, 60:] = 0
    mask_2d[1, 80:] = 0
    out_hf_pad, _ = v100_transformers_attention(dummy_mod, qh, kh, vh, attention_mask=mask_2d)
    for b, L in enumerate((60, 80)):
        rb, _ = ref_bshd(
            qh[b : b + 1, :, :L].transpose(1, 2),
            kh[b : b + 1, :, :L].transpose(1, 2),
            vh[b : b + 1, :, :L].transpose(1, 2),
            causal=True,
        )
        assert (out_hf_pad[b, :L] - rb[0]).abs().max().item() < 5e-3
        assert (out_hf_pad[b, L:] == 0).all()

    # 3. Diffusers V100FlashAttnProcessor + patch_diffusers
    class DummyDiffusersAttn(nn.Module):
        def __init__(self, dim=256, heads=4):
            super().__init__()
            self.heads = heads
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False), nn.Identity()])
            self.processor = None

        def set_processor(self, p):
            self.processor = p

        def forward(self, x):
            return self.processor(self, x)

    mod = DummyDiffusersAttn().to(device=device, dtype=torch.float16)
    assert patch_diffusers(mod) == 1
    x = torch.randn(2, 128, 256, dtype=torch.float16, device=device) * 0.5
    y = mod(x)
    assert y.shape == x.shape and not torch.isnan(y).any()

    # patch_sdpa context manager alias
    with v100.patch_sdpa():
        sdpa_out = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh, is_causal=True, enable_gqa=True)
    assert (sdpa_out.transpose(1, 2) - ref_hf).abs().max().item() < 5e-3

    print("[PASS] Stage 3: compat API, transformers AttentionInterface, diffusers processor, patch_sdpa")


def test_stage4_vllm_oot_plugin():
    torch.manual_seed(2)
    device = "cuda"

    assert V100FlashAttentionBackend.get_name() == "V100_FLASH_ATTN"
    assert V100FlashAttentionBackend.accept_output_buffer is True
    assert V100FlashAttentionBackend.supports_dtype(torch.float16)
    assert not V100FlashAttentionBackend.supports_dtype(torch.bfloat16)
    assert V100FlashAttentionBackend.supports_kv_cache_dtype("fp8_e4m3")
    assert 192 in V100FlashAttentionBackend.get_supported_head_sizes()

    Hq, Hkv, D, bs = 8, 4, 128, 16
    scale = 1.0 / math.sqrt(D)
    builder = V100FlashAttentionMetadataBuilder(max_num_seqs=16, max_num_blocks_per_seq=32, num_layers=2, num_heads=Hq, head_dim=D)
    impl = V100FlashAttentionImpl(num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hkv, layer_idx=0)

    # 1. Encoder (non-causal embedding, zero KV-cache)
    lens = [45, 73]
    total = sum(lens)
    q = torch.randn(total, Hq, D, dtype=torch.float16, device=device) * 0.5
    k = torch.randn(total, Hkv, D, dtype=torch.float16, device=device) * 0.5
    v = torch.randn(total, Hkv, D, dtype=torch.float16, device=device) * 0.5
    cu = torch.tensor([0, lens[0], total], dtype=torch.int32, device=device)
    seq_k = torch.tensor(lens, dtype=torch.int32, device=device)
    meta_enc = builder.build(total, cu, seq_k, max(lens), max(lens), is_encoder=True, use_cuda_graph_varlen=True)
    out_enc = impl.forward(None, q, k, v, None, meta_enc)
    for b in range(2):
        s0, s1 = int(cu[b]), int(cu[b + 1])
        rb, _ = ref_bshd(q[s0:s1].unsqueeze(0), k[s0:s1].unsqueeze(0), v[s0:s1].unsqueeze(0), causal=False)
        assert (out_enc[s0:s1] - rb[0]).abs().max().item() < 5e-3

    # 2. Pure paged decode + pure paged prefill + mixed decode+prefill
    kv_cache = torch.randn(2, 32, bs, Hkv, D, dtype=torch.float16, device=device) * 0.5
    bt = torch.arange(32, dtype=torch.int32, device=device).view(4, 8)

    # Pure decode (B=2)
    q_dec = torch.randn(2, Hq, D, dtype=torch.float16, device=device) * 0.5
    csl_dec = torch.tensor([64, 96], dtype=torch.int32, device=device)
    cu_dec = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    meta_dec = builder.build(2, cu_dec, csl_dec, 1, 96, block_table=bt[:2], num_decode_tokens=2, num_decode_reqs=2)
    out_dec = impl.forward(None, q_dec, None, None, kv_cache, meta_dec)
    for b in range(2):
        L = int(csl_dec[b])
        kb = kv_cache[0, bt[b]].reshape(-1, Hkv, D)[:L].unsqueeze(0)
        vb = kv_cache[1, bt[b]].reshape(-1, Hkv, D)[:L].unsqueeze(0)
        rb, _ = ref_bshd(q_dec[b : b + 1].unsqueeze(0), kb, vb, causal=True)
        assert (out_dec[b] - rb[0, 0]).abs().max().item() < 5e-3

    # Mixed batch: 1 decode req (len 64) + 1 prefill req (q_len=32, kv_len=64)
    q_mix = torch.randn(33, Hq, D, dtype=torch.float16, device=device) * 0.5
    cu_mix = torch.tensor([0, 1, 33], dtype=torch.int32, device=device)
    csl_mix = torch.tensor([64, 64], dtype=torch.int32, device=device)
    meta_mix = builder.build(33, cu_mix, csl_mix, 32, 64, block_table=bt[:2], num_decode_tokens=1, num_decode_reqs=1)
    out_mix = impl.forward(None, q_mix, None, None, kv_cache, meta_mix)
    # Check decode req 0
    k0 = kv_cache[0, bt[0]].reshape(-1, Hkv, D)[:64].unsqueeze(0)
    v0 = kv_cache[1, bt[0]].reshape(-1, Hkv, D)[:64].unsqueeze(0)
    r0, _ = ref_bshd(q_mix[0:1].unsqueeze(0), k0, v0, causal=True)
    assert (out_mix[0] - r0[0, 0]).abs().max().item() < 5e-3
    # Check prefill req 1
    k1 = kv_cache[0, bt[1]].reshape(-1, Hkv, D)[:64].unsqueeze(0)
    v1 = kv_cache[1, bt[1]].reshape(-1, Hkv, D)[:64].unsqueeze(0)
    r1, _ = ref_bshd(q_mix[1:33].unsqueeze(0), k1, v1, causal=True)
    assert (out_mix[1:33] - r1[0]).abs().max().item() < 5e-3

    print("[PASS] Stage 4: vLLM V1 OOT plugin (backend, metadata builder, encoder, decode, prefill, mixed)")


def test_stage5_deepseek_mla():
    torch.manual_seed(3)
    device = "cuda"

    # 1. Asymmetric Prefill (D_QK=192, D_V=128): dense (causal + non-causal + GQA) & varlen
    for causal in (False, True):
        B, Nq, Nk, Hq, Hkv = 2, 137, 137, 16, 8
        q = torch.randn(B, Nq, Hq, 192, dtype=torch.float16, device=device) * 0.5
        k = torch.randn(B, Nk, Hkv, 192, dtype=torch.float16, device=device) * 0.5
        v = torch.randn(B, Nk, Hkv, 128, dtype=torch.float16, device=device) * 0.5
        out, lse = v100.flash_attn_mla_prefill(q, k, v, causal=causal, return_softmax_lse=True)
        ref, ref_lse = ref_bshd(q, k, v, causal=causal, scale=1.0 / math.sqrt(192.0))
        assert (out - ref).abs().max().item() < 5e-3, f"MLA prefill dense causal={causal}"
        assert (lse - ref_lse).abs().max().item() < 1e-2, f"MLA prefill LSE causal={causal}"

    # Varlen MLA prefill
    lens = [67, 129]
    q_v = torch.cat([q[i, : lens[i]] for i in range(2)], dim=0)
    k_v = torch.cat([k[i, : lens[i]] for i in range(2)], dim=0)
    v_v = torch.cat([v[i, : lens[i]] for i in range(2)], dim=0)
    cu = torch.tensor([0, lens[0], sum(lens)], dtype=torch.int32, device=device)
    out_v = v100.flash_attn_mla_prefill(
        q_v, k_v, v_v, causal=True, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(lens), max_seqlen_k=max(lens)
    )
    for i in range(2):
        ri, _ = ref_bshd(q[i : i + 1, : lens[i]], k[i : i + 1, : lens[i]], v[i : i + 1, : lens[i]], causal=True, scale=1.0 / math.sqrt(192.0))
        assert (out_v[cu[i] : cu[i + 1]] - ri[0]).abs().max().item() < 5e-3, f"MLA prefill varlen b={i}"

    # 2. Absorbed MLA Decode (D_QK=576=512+64, D_V=512, H_kv=1 MQA)
    for Hq in (16, 24, 128):
        B, bs = 2, 16
        kv_lens = [197, 513]
        max_blks = (max(kv_lens) + bs - 1) // bs
        total_blks = B * max_blks + 5
        kvc = torch.randn(total_blks, bs, 512, dtype=torch.float16, device=device) * 0.25
        kpe = torch.randn(total_blks, bs, 64, dtype=torch.float16, device=device) * 0.25
        perm = torch.randperm(total_blks, device=device, dtype=torch.int32)
        bt = perm[: B * max_blks].view(B, max_blks).contiguous()
        csl = torch.tensor(kv_lens, dtype=torch.int32, device=device)

        qn = torch.randn(B, Hq, 512, dtype=torch.float16, device=device) * 0.25
        qp = torch.randn(B, Hq, 64, dtype=torch.float16, device=device) * 0.25
        sc = 1.0 / math.sqrt(192.0)

        for splits in (1, 4, 0):
            out_d, lse_d = v100.flash_attn_mla_decode(
                qn, qp, kvc, kpe, bt, csl, softmax_scale=sc, return_softmax_lse=True, num_splits=splits
            )
            for b in range(B):
                L = kv_lens[b]
                kb_c = kvc[bt[b]].reshape(-1, 512)[:L].float()
                kb_p = kpe[bt[b]].reshape(-1, 64)[:L].float()
                scores = (torch.matmul(qn[b].float(), kb_c.T) + torch.matmul(qp[b].float(), kb_p.T)) * sc
                ref_o = torch.matmul(torch.softmax(scores, dim=-1), kb_c).to(torch.float16)
                ref_l = torch.logsumexp(scores, dim=-1)
                err_o = (out_d[b] - ref_o).abs().max().item()
                err_l = (lse_d[b] - ref_l).abs().max().item()
                assert err_o < 5e-3, f"MLA decode Hq={Hq} splits={splits} b={b} err={err_o}"
                assert err_l < 1e-2, f"MLA decode LSE Hq={Hq} splits={splits} b={b} err={err_l}"

        # Also test concatenated q [B, Hq, 576] + concatenated kv_cache [blocks, bs, 576]
        q_cat = torch.cat([qn, qp], dim=-1)
        kv_cat = torch.cat([kvc, kpe], dim=-1)
        out_cat = v100.flash_attn_mla_decode(q_cat, None, kv_cat, None, bt, csl, softmax_scale=sc, num_splits=4)
        assert (out_cat - out_d).abs().max().item() < 1e-3

    # 3. CUDA Graph capture/replay for MLA decode
    g = torch.cuda.CUDAGraph()
    out_eager = v100.flash_attn_mla_decode(qn, qp, kvc, kpe, bt, csl, num_splits=4)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out_graph = v100.flash_attn_mla_decode(qn, qp, kvc, kpe, bt, csl, num_splits=4)
    g.replay()
    torch.cuda.synchronize()
    assert (out_graph - out_eager).abs().max().item() == 0.0

    # 4. Empty cache_seqlens=0 safety (0 NaNs)
    csl_zero = torch.tensor([0, 33], dtype=torch.int32, device=device)
    out_z = v100.flash_attn_mla_decode(qn, qp, kvc, kpe, bt, csl_zero, num_splits=4)
    assert not torch.isnan(out_z).any() and (out_z[0] == 0).all()

    print("[PASS] Stage 5: DeepSeek MLA asymmetric prefill (192/128) + absorbed decode (576/512, MQA, Split-K, CUDA Graph)")


if __name__ == "__main__":
    test_stage3_compat_transformers_diffusers()
    test_stage4_vllm_oot_plugin()
    test_stage5_deepseek_mla()
    print("ALL STAGE 3-5 TESTS PASSED")
