"""Numerical stability, zero-copy D=160/192, s_aux, prefix_lens, and FP8 E4M3 KV-cache tests."""

import math
import torch
import v100_flash_attn as v100


def ref_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    window_size=(-1, -1),
    softcap: float = 0.0,
    s_aux: torch.Tensor = None,
    prefix_lens: torch.Tensor = None,
    softmax_scale: float = None,
):
    """Exact FP32 reference for BSHD attention with GQA, s_aux, prefix_lens, window, softcap."""
    B, Nq, Hq, D = q.shape
    _, Nk, Hkv, _ = k.shape
    scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(D))
    rep = Hq // Hkv
    qf = q.float().transpose(1, 2)  # [B, Hq, Nq, D]
    kf = k.float().transpose(1, 2).repeat_interleave(rep, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(rep, dim=1)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, Hq, Nq, Nk]
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    row = torch.arange(Nq, device=q.device).view(1, 1, Nq, 1)
    col = torch.arange(Nk, device=q.device).view(1, 1, 1, Nk)
    causal_off = Nk - Nq

    mask = torch.zeros((B, 1, Nq, Nk), dtype=torch.bool, device=q.device)
    if causal:
        right = row + causal_off
        if prefix_lens is not None:
            pref = prefix_lens.to(q.device).view(B, 1, 1, 1) - 1
            right = torch.maximum(right, pref)
        mask |= col > right
    if window_size[0] >= 0:
        mask |= col < (row + causal_off - window_size[0])
    if window_size[1] >= 0:
        mask |= col > (row + causal_off + window_size[1])

    scores = scores.masked_fill(mask, float("-inf"))

    if s_aux is not None:
        sink = s_aux.float().view(1, Hq, 1, 1).expand(B, Hq, Nq, 1)
        scores_aug = torch.cat([scores, sink], dim=-1)
        m = scores_aug.max(dim=-1, keepdim=True).values
        all_neg_inf = torch.isneginf(m)
        m_safe = torch.where(all_neg_inf, torch.zeros_like(m), m)
        p_aug = torch.exp(scores_aug - m_safe)
        denom = p_aug.sum(dim=-1, keepdim=True)
        p = torch.where(all_neg_inf, torch.zeros_like(scores), p_aug[..., :-1] / denom)
        lse = torch.where(all_neg_inf, torch.full_like(m, float("-inf")), m_safe + torch.log(denom)).squeeze(-1)
    else:
        m = scores.max(dim=-1, keepdim=True).values
        all_neg_inf = torch.isneginf(m)
        m_safe = torch.where(all_neg_inf, torch.zeros_like(m), m)
        p = torch.exp(scores - m_safe)
        denom = p.sum(dim=-1, keepdim=True)
        p = torch.where(all_neg_inf | (denom == 0), torch.zeros_like(p), p / torch.where(denom == 0, torch.ones_like(denom), denom))
        lse = torch.where(all_neg_inf, torch.full_like(m, float("-inf")), m_safe + torch.log(denom)).squeeze(-1)

    out = torch.matmul(p, vf).transpose(1, 2).to(torch.float16)
    return out, lse


def make_paged_kv(k_list, v_list, block_size=16):
    """Pack per-batch [Nk, Hkv, D] tensors into a shuffled paged KV-cache."""
    B = len(k_list)
    Hkv, D = k_list[0].shape[1], k_list[0].shape[2]
    max_blocks = max((k.shape[0] + block_size - 1) // block_size for k in k_list)
    total_blocks = B * max_blocks + 3
    k_cache = torch.zeros((total_blocks, block_size, Hkv, D), dtype=k_list[0].dtype, device=k_list[0].device)
    v_cache = torch.zeros_like(k_cache)
    perm = torch.randperm(total_blocks, device=k_list[0].device, dtype=torch.int32)
    block_table = torch.zeros((B, max_blocks), dtype=torch.int32, device=k_list[0].device)
    ptr = 0
    for b in range(B):
        nb = (k_list[b].shape[0] + block_size - 1) // block_size
        for blk in range(nb):
            pid = int(perm[ptr].item())
            ptr += 1
            block_table[b, blk] = pid
            s0 = blk * block_size
            s1 = min(s0 + block_size, k_list[b].shape[0])
            k_cache[pid, : s1 - s0] = k_list[b][s0:s1]
            v_cache[pid, : s1 - s0] = v_list[b][s0:s1]
    return k_cache, v_cache, block_table


def fp8_e4m3_reference_table(device):
    """Exact FP32 values for all 256 FP8 E4M3FN byte codes (0x7f/0xff -> NaN)."""
    vals = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0xF and mant == 0x7:
            vals.append(float("nan"))
        elif exp == 0:
            vals.append(sign * (mant / 8.0) * (2.0 ** -6))
        else:
            vals.append(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return torch.tensor(vals, dtype=torch.float32, device=device)


def test_extreme_magnitudes_and_empty_masks():
    torch.manual_seed(42)
    device = "cuda"

    # 1. Extreme magnitudes and outliers
    for mag in (1e-4, 1.0, 50.0):
        q = torch.randn(2, 128, 8, 128, dtype=torch.float16, device=device) * mag
        k = torch.randn(2, 128, 8, 128, dtype=torch.float16, device=device) * mag
        v = torch.randn(2, 128, 8, 128, dtype=torch.float16, device=device) * 0.5
        if mag == 50.0:
            q[:, 0, :, :] = 200.0
            k[:, 0, :, :] = 200.0
        out = v100.flash_attn_func(q, k, v, causal=True)
        ref, _ = ref_attention(q, k, v, causal=True)
        assert not torch.isnan(out).any() and not torch.isinf(out).any(), f"NaN/Inf at mag={mag}"
        err = (out - ref).abs().max().item()
        assert err < 2e-2, f"mag={mag} max_err={err}"

    # 2. All -inf masked rows (e.g. causal with empty cache_seqlens=0, or impossible window)
    q = torch.randn(2, 1, 8, 128, dtype=torch.float16, device=device)
    kc = torch.randn(2, 64, 4, 128, dtype=torch.float16, device=device)
    vc = torch.randn(2, 64, 4, 128, dtype=torch.float16, device=device)
    csl = torch.tensor([0, 32], dtype=torch.int32, device=device)
    for num_splits in (1, 4):
        out, lse = v100.flash_attn_with_kvcache(
            q, kc, vc, cache_seqlens=csl, causal=True, num_splits=num_splits, return_softmax_lse=True
        )
        assert not torch.isnan(out).any() and not torch.isinf(out).any()
        assert (out[0] == 0).all(), f"Expected exact zero for cache_seqlens=0 (splits={num_splits})"
        assert not torch.isnan(lse).any()

    # 3. seqlen_k = 1 edge case
    for D in (64, 128, 192, 256):
        q = torch.randn(2, 16, 4, D, dtype=torch.float16, device=device)
        k = torch.randn(2, 1, 2, D, dtype=torch.float16, device=device)
        v = torch.randn(2, 1, 2, D, dtype=torch.float16, device=device)
        out = v100.flash_attn_func(q, k, v, causal=False)
        ref, _ = ref_attention(q, k, v, causal=False)
        assert not torch.isnan(out).any()
        assert (out - ref).abs().max().item() < 5e-3, f"seqlen_k=1 D={D}"

    print("[PASS] extreme magnitudes, empty masks, seqlen_k=1")


def test_zero_copy_head_dims():
    torch.manual_seed(123)
    device = "cuda"
    for D in (32, 64, 80, 96, 128, 160, 192, 256):
        # Dense prefill (causal + GQA)
        q = torch.randn(2, 137, 8, D, dtype=torch.float16, device=device) * 0.5
        k = torch.randn(2, 137, 4, D, dtype=torch.float16, device=device) * 0.5
        v = torch.randn(2, 137, 4, D, dtype=torch.float16, device=device) * 0.5
        out, lse = v100.flash_attn_func(q, k, v, causal=True, return_softmax_lse=True)
        ref, ref_lse = ref_attention(q, k, v, causal=True)
        err = (out - ref).abs().max().item()
        lse_err = (lse - ref_lse).abs().max().item()
        assert err < 5e-3, f"dense D={D} err={err}"
        assert lse_err < 1e-2, f"dense D={D} lse_err={lse_err}"

        # Varlen prefill
        lens = [73, 129]
        q_cat = torch.cat([q[i, : lens[i]] for i in range(2)], dim=0)
        k_cat = torch.cat([k[i, : lens[i]] for i in range(2)], dim=0)
        v_cat = torch.cat([v[i, : lens[i]] for i in range(2)], dim=0)
        cu = torch.tensor([0, lens[0], lens[0] + lens[1]], dtype=torch.int32, device=device)
        out_v = v100.flash_attn_varlen_func(q_cat, k_cat, v_cat, cu, cu, max(lens), max(lens), causal=True)
        for i in range(2):
            r_i, _ = ref_attention(q[i : i + 1, : lens[i]], k[i : i + 1, : lens[i]], v[i : i + 1, : lens[i]], causal=True)
            s0, s1 = int(cu[i]), int(cu[i + 1])
            assert (out_v[s0:s1] - r_i[0]).abs().max().item() < 5e-3, f"varlen D={D} b={i}"

        # Decode (single-split & Split-K)
        qd = torch.randn(2, 1, 8, D, dtype=torch.float16, device=device) * 0.5
        kd = torch.randn(2, 256, 4, D, dtype=torch.float16, device=device) * 0.5
        vd = torch.randn(2, 256, 4, D, dtype=torch.float16, device=device) * 0.5
        csl = torch.tensor([197, 256], dtype=torch.int32, device=device)
        for splits in (1, 4):
            od = v100.flash_attn_with_kvcache(qd, kd, vd, cache_seqlens=csl, causal=True, num_splits=splits)
            for i in range(2):
                L = int(csl[i])
                rd, _ = ref_attention(qd[i : i + 1], kd[i : i + 1, :L], vd[i : i + 1, :L], causal=True)
                assert (od[i : i + 1] - rd).abs().max().item() < 5e-3, f"decode D={D} splits={splits} b={i}"

    print("[PASS] zero-copy head dims D in {32,64,80,96,128,160,192,256}")


def test_attention_sinks():
    torch.manual_seed(7)
    device = "cuda"
    for D in (64, 128, 192, 256):
        B, N, Hq, Hkv = 2, 140, 8, 4
        q = torch.randn(B, N, Hq, D, dtype=torch.float16, device=device) * 0.5
        k = torch.randn(B, N, Hkv, D, dtype=torch.float16, device=device) * 0.5
        v = torch.randn(B, N, Hkv, D, dtype=torch.float16, device=device) * 0.5
        s_aux = torch.tensor([-2.0, 0.0, 1.5, 4.0, -5.0, 2.5, 0.5, 6.0], dtype=torch.float32, device=device)

        # Dense fwd + LSE
        out, lse = v100.flash_attn_func(q, k, v, causal=True, s_aux=s_aux, return_softmax_lse=True)
        ref, ref_lse = ref_attention(q, k, v, causal=True, s_aux=s_aux)
        assert (out - ref).abs().max().item() < 5e-3, f"s_aux dense D={D}"
        assert (lse - ref_lse).abs().max().item() < 1e-2, f"s_aux dense LSE D={D}"

        # Varlen fwd
        lens = [65, 111]
        q_cat = torch.cat([q[i, : lens[i]] for i in range(B)], dim=0)
        k_cat = torch.cat([k[i, : lens[i]] for i in range(B)], dim=0)
        v_cat = torch.cat([v[i, : lens[i]] for i in range(B)], dim=0)
        cu = torch.tensor([0, lens[0], lens[0] + lens[1]], dtype=torch.int32, device=device)
        out_v = v100.flash_attn_varlen_func(
            q_cat, k_cat, v_cat, cu, cu, max(lens), max(lens), causal=True, s_aux=s_aux
        )
        for i in range(B):
            r_i, _ = ref_attention(
                q[i : i + 1, : lens[i]], k[i : i + 1, : lens[i]], v[i : i + 1, : lens[i]], causal=True, s_aux=s_aux
            )
            assert (out_v[cu[i] : cu[i + 1]] - r_i[0]).abs().max().item() < 5e-3, f"s_aux varlen D={D}"

        # Decode single-split & Split-K
        qd = torch.randn(B, 1, Hq, D, dtype=torch.float16, device=device) * 0.5
        kd = torch.randn(B, 256, Hkv, D, dtype=torch.float16, device=device) * 0.5
        vd = torch.randn(B, 256, Hkv, D, dtype=torch.float16, device=device) * 0.5
        csl = torch.tensor([173, 256], dtype=torch.int32, device=device)
        for splits in (1, 4):
            od, ld = v100.flash_attn_with_kvcache(
                qd, kd, vd, cache_seqlens=csl, causal=True, num_splits=splits, s_aux=s_aux, return_softmax_lse=True
            )
            for i in range(B):
                L = int(csl[i])
                rd, rld = ref_attention(qd[i : i + 1], kd[i : i + 1, :L], vd[i : i + 1, :L], causal=True, s_aux=s_aux)
                assert (od[i : i + 1] - rd).abs().max().item() < 5e-3, f"s_aux decode D={D} splits={splits}"
                assert (ld[i : i + 1] - rld).abs().max().item() < 1e-2, f"s_aux decode LSE D={D} splits={splits}"

    print("[PASS] attention sinks (s_aux) across dense, varlen, decode single-split & Split-K")


def test_prefix_lm_mask():
    torch.manual_seed(19)
    device = "cuda"
    for D in (64, 128, 256):
        B, N, Hq, Hkv = 4, 160, 8, 4
        q = torch.randn(B, N, Hq, D, dtype=torch.float16, device=device) * 0.5
        k = torch.randn(B, N, Hkv, D, dtype=torch.float16, device=device) * 0.5
        v = torch.randn(B, N, Hkv, D, dtype=torch.float16, device=device) * 0.5
        prefix_lens = torch.tensor([0, 32, 96, 160], dtype=torch.int32, device=device)

        # Dense causal + prefix_lens
        out = v100.flash_attn_func(q, k, v, causal=True, prefix_lens=prefix_lens)
        ref, _ = ref_attention(q, k, v, causal=True, prefix_lens=prefix_lens)
        assert (out - ref).abs().max().item() < 5e-3, f"prefix_lens dense D={D}"

        # Varlen causal + prefix_lens
        lens = [80, 120, 150, 160]
        q_cat = torch.cat([q[i, : lens[i]] for i in range(B)], dim=0)
        k_cat = torch.cat([k[i, : lens[i]] for i in range(B)], dim=0)
        v_cat = torch.cat([v[i, : lens[i]] for i in range(B)], dim=0)
        cu = torch.tensor([0, 80, 200, 350, 510], dtype=torch.int32, device=device)
        out_v = v100.flash_attn_varlen_func(
            q_cat, k_cat, v_cat, cu, cu, max(lens), max(lens), causal=True, prefix_lens=prefix_lens
        )
        for i in range(B):
            r_i, _ = ref_attention(
                q[i : i + 1, : lens[i]],
                k[i : i + 1, : lens[i]],
                v[i : i + 1, : lens[i]],
                causal=True,
                prefix_lens=prefix_lens[i : i + 1],
            )
            assert (out_v[cu[i] : cu[i + 1]] - r_i[0]).abs().max().item() < 5e-3, f"prefix_lens varlen D={D} b={i}"

    print("[PASS] prefix_lens (Prefix-LM / VLM bidirectional prefix + causal suffix)")


def test_fp8_e4m3_kv_cache():
    torch.manual_seed(99)
    device = "cuda"

    # 1. Bit-exact verification of all 254 non-NaN FP8 E4M3FN byte values through the kernel.
    # Use a 1-token KV cache (block_size=16, seqlen=1) with D=64, 4 batches x 64 dims = 256 byte slots!
    ref_tbl = fp8_e4m3_reference_table(device)
    codes = torch.arange(256, dtype=torch.uint8, device=device)
    # Replace NaN codes (0x7f, 0xff) with 0x00 so output stays finite
    codes_clean = torch.where((codes == 0x7F) | (codes == 0xFF), torch.zeros_like(codes), codes)
    expected = torch.where((codes == 0x7F) | (codes == 0xFF), torch.zeros_like(ref_tbl), ref_tbl)

    q1 = torch.zeros((4, 1, 1, 64), dtype=torch.float16, device=device)
    kc1 = torch.zeros((4, 16, 1, 64), dtype=torch.uint8, device=device)
    vc1 = torch.zeros((4, 16, 1, 64), dtype=torch.uint8, device=device)
    for b in range(4):
        vc1[b, 0, 0, :] = codes_clean[b * 64 : (b + 1) * 64]
    bt1 = torch.arange(4, dtype=torch.int32, device=device).view(4, 1)
    csl1 = torch.ones(4, dtype=torch.int32, device=device)
    scale1 = torch.ones(1, dtype=torch.float32, device=device)
    out1 = v100.flash_attn_with_kvcache(
        q1, kc1, vc1, cache_seqlens=csl1, block_table=bt1, causal=False,
        num_splits=1, k_scale=scale1, v_scale=scale1,
    )
    out1_flat = out1.reshape(-1)
    expected_fp16 = expected.to(torch.float16)
    diff = (out1_flat - expected_fp16).abs().max().item()
    assert diff == 0.0, f"FP8 E4M3FN bit-exact mismatch: max_diff={diff}"

    # 2. End-to-end FP8 E4M3FN paged decode (single-split, Split-K, per-tensor & per-head) + paged varlen
    has_fp8 = hasattr(torch, "float8_e4m3fn")
    dtypes_to_test = [torch.float8_e4m3fn, torch.uint8] if has_fp8 else [torch.uint8]

    for D in (64, 128, 256):
        B, Hq, Hkv = 2, 8, 4
        kv_lens = [193, 256]
        k_fp32_list = [torch.randn(L, Hkv, D, device=device) * 0.5 for L in kv_lens]
        v_fp32_list = [torch.randn(L, Hkv, D, device=device) * 0.5 for L in kv_lens]

        for scale_mode in ("per_tensor", "per_head"):
            if scale_mode == "per_tensor":
                k_scale = torch.tensor([0.125], dtype=torch.float32, device=device)
                v_scale = torch.tensor([0.25], dtype=torch.float32, device=device)
            else:
                k_scale = torch.linspace(0.05, 0.25, Hkv, dtype=torch.float32, device=device)
                v_scale = torch.linspace(0.10, 0.30, Hkv, dtype=torch.float32, device=device)

            # Quantize to float8_e4m3fn then dequantize for exact reference
            k_q_list, v_q_list = [], []
            k_dq_list, v_dq_list = [], []
            for b in range(B):
                ks = k_scale.view(1, -1, 1) if scale_mode == "per_head" else k_scale
                vs = v_scale.view(1, -1, 1) if scale_mode == "per_head" else v_scale
                kq = (k_fp32_list[b] / ks).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                vq = (v_fp32_list[b] / vs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                k_q_list.append(kq)
                v_q_list.append(vq)
                k_dq_list.append((kq.float() * ks).to(torch.float16))
                v_dq_list.append((vq.float() * vs).to(torch.float16))

            kc_fp8, vc_fp8, bt = make_paged_kv(k_q_list, v_q_list, block_size=16)
            csl = torch.tensor(kv_lens, dtype=torch.int32, device=device)

            for dt in dtypes_to_test:
                kc_in = kc_fp8.view(torch.uint8) if dt == torch.uint8 else kc_fp8
                vc_in = vc_fp8.view(torch.uint8) if dt == torch.uint8 else vc_fp8

                # Decode single-split & Split-K
                qd = torch.randn(B, 1, Hq, D, dtype=torch.float16, device=device) * 0.5
                for splits in (1, 4):
                    od = v100.flash_attn_with_kvcache(
                        qd, kc_in, vc_in, cache_seqlens=csl, block_table=bt,
                        causal=True, num_splits=splits, k_scale=k_scale, v_scale=v_scale,
                    )
                    for b in range(B):
                        rd, _ = ref_attention(qd[b : b + 1], k_dq_list[b].unsqueeze(0), v_dq_list[b].unsqueeze(0), causal=True)
                        err = (od[b : b + 1] - rd).abs().max().item()
                        assert err < 5e-3, f"fp8 decode D={D} {scale_mode} {dt} splits={splits} err={err}"

                # Paged varlen prefill
                q_lens = [33, 65]
                q_var = torch.randn(sum(q_lens), Hq, D, dtype=torch.float16, device=device) * 0.5
                cu_q = torch.tensor([0, q_lens[0], sum(q_lens)], dtype=torch.int32, device=device)
                ov = v100.flash_attn_varlen_func(
                    q_var, kc_in, vc_in, cu_q, None, max(q_lens), max(kv_lens),
                    causal=True, block_table=bt, seqused_k=csl, k_scale=k_scale, v_scale=v_scale,
                )
                for b in range(B):
                    qb = q_var[cu_q[b] : cu_q[b + 1]].unsqueeze(0)
                    rv, _ = ref_attention(qb, k_dq_list[b].unsqueeze(0), v_dq_list[b].unsqueeze(0), causal=True)
                    err = (ov[cu_q[b] : cu_q[b + 1]] - rv[0]).abs().max().item()
                    assert err < 5e-3, f"fp8 varlen D={D} {scale_mode} {dt} err={err}"

    # 3. CUDA Graph capture/replay with FP8 E4M3FN paged decode
    D = 128
    B, Hq, Hkv = 2, 8, 4
    kc_g = torch.zeros((32, 16, Hkv, D), dtype=torch.float8_e4m3fn, device=device)
    vc_g = torch.zeros_like(kc_g)
    qd_g = torch.randn(B, 1, Hq, D, dtype=torch.float16, device=device) * 0.5
    bt_g = torch.arange(32, dtype=torch.int32, device=device).view(B, 16)
    csl_g = torch.tensor([128, 192], dtype=torch.int32, device=device)
    ks_g = torch.ones(Hkv, dtype=torch.float32, device=device) * 0.1
    vs_g = torch.ones(Hkv, dtype=torch.float32, device=device) * 0.1

    # Warmup
    out_eager = v100.flash_attn_with_kvcache(
        qd_g, kc_g, vc_g, cache_seqlens=csl_g, block_table=bt_g, causal=True, num_splits=1, k_scale=ks_g, v_scale=vs_g
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = v100.flash_attn_with_kvcache(
            qd_g, kc_g, vc_g, cache_seqlens=csl_g, block_table=bt_g, causal=True, num_splits=1, k_scale=ks_g, v_scale=vs_g
        )
    g.replay()
    torch.cuda.synchronize()
    assert (out_graph - out_eager).abs().max().item() == 0.0, "FP8 CUDA Graph mismatch"

    print("[PASS] software FP8 E4M3FN KV-cache (all 256 bytes bit-exact, decode, varlen, CUDA Graph)")


if __name__ == "__main__":
    test_extreme_magnitudes_and_empty_masks()
    test_zero_copy_head_dims()
    test_attention_sinks()
    test_prefix_lm_mask()
    test_fp8_e4m3_kv_cache()
    print("ALL NUMERICAL STABILITY & CORE FEATURE TESTS PASSED")
