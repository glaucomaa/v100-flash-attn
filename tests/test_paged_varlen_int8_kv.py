"""Tests for Phase 1 (paged varlen KV), Phase 2A (INT8 KV decode), and Phase 2B (INT8 paged varlen)."""
import math
import os
import torch
import v100_flash_attn as fa


def make_paged_kv(k_list, v_list, page_size, unified_kv=False, quant_int8=False, scale_mult=1.0):
    """Pack per-sequence [L, H_kv, D] tensors into randomly permuted paged KV-cache with OOB sentinels."""
    B = len(k_list)
    H_kv, D = k_list[0].shape[1], k_list[0].shape[2]
    dev = k_list[0].device
    max_pages_per_seq = max((t.size(0) + page_size - 1) // page_size for t in k_list)
    total_pages = sum((t.size(0) + page_size - 1) // page_size for t in k_list) + 4
    perm = torch.randperm(total_pages, device=dev)

    # Fill unused block_table slots with an illegal sentinel to catch any OOB lookup.
    block_table = torch.full((B, max_pages_per_seq + 2), -999999, device=dev, dtype=torch.int32)

    dtype = torch.int8 if quant_int8 else torch.float16
    if unified_kv:
        # vLLM unified [2, num_blocks, page_size, H_kv, D] non-contiguous slice layout
        kv_buf = torch.zeros((2, total_pages, page_size, H_kv, D), device=dev, dtype=dtype)
        k_cache, v_cache = kv_buf[0], kv_buf[1]
    else:
        k_cache = torch.zeros((total_pages, page_size, H_kv, D), device=dev, dtype=dtype)
        v_cache = torch.zeros((total_pages, page_size, H_kv, D), device=dev, dtype=dtype)

    k_scale = torch.zeros((total_pages, page_size, H_kv), device=dev, dtype=torch.float32) if quant_int8 else None
    v_scale = torch.zeros((total_pages, page_size, H_kv), device=dev, dtype=torch.float32) if quant_int8 else None

    k_ref_list, v_ref_list = [], []
    cursor = 0
    for b in range(B):
        kb = k_list[b].float() * scale_mult
        vb = v_list[b].float() * scale_mult
        L = kb.size(0)
        n_pages = (L + page_size - 1) // page_size
        if quant_int8:
            ks = (kb.abs().amax(dim=-1).clamp(min=1e-7) / 127.0)
            vs = (vb.abs().amax(dim=-1).clamp(min=1e-7) / 127.0)
            ki = torch.round(kb / ks.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            vi = torch.round(vb / vs.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            k_ref_list.append((ki.float() * ks.unsqueeze(-1)).half())
            v_ref_list.append((vi.float() * vs.unsqueeze(-1)).half())
        else:
            k_ref_list.append(kb.half())
            v_ref_list.append(vb.half())

        for p_idx in range(n_pages):
            phys = int(perm[cursor].item())
            cursor += 1
            block_table[b, p_idx] = phys
            s = p_idx * page_size
            e = min(L, s + page_size)
            n = e - s
            if quant_int8:
                k_cache[phys, :n] = ki[s:e]
                v_cache[phys, :n] = vi[s:e]
                k_scale[phys, :n] = ks[s:e]
                v_scale[phys, :n] = vs[s:e]
            else:
                k_cache[phys, :n] = kb[s:e].half()
                v_cache[phys, :n] = vb[s:e].half()

    return k_cache, v_cache, block_table, k_scale, v_scale, k_ref_list, v_ref_list


def ref_varlen_attn(q_list, k_list, v_list, causal=False, softcap=0.0, window_size=(-1, -1)):
    outs = []
    for q, k, v in zip(q_list, k_list, v_list):
        Nq, Hq, D = q.shape
        Nk, Hk, _ = k.shape
        G = Hq // Hk
        qf = q.float().transpose(0, 1)  # [Hq, Nq, D]
        kf = k.float().transpose(0, 1).repeat_interleave(G, dim=0)
        vf = v.float().transpose(0, 1).repeat_interleave(G, dim=0)
        s = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(D)
        if softcap > 0.0:
            s = softcap * torch.tanh(s / softcap)
        q_idx = torch.arange(Nq, device=q.device)[:, None]
        k_idx = torch.arange(Nk, device=q.device)[None, :]
        off = Nk - Nq
        mask = torch.zeros((Nq, Nk), device=q.device, dtype=torch.bool)
        if causal:
            mask |= (k_idx > q_idx + off)
        wl, wr = window_size
        if wl >= 0:
            mask |= (k_idx < q_idx + off - wl)
        if not causal and wr >= 0:
            mask |= (k_idx > q_idx + off + wr)
        s = s.masked_fill(mask.unsqueeze(0), float("-inf"))
        p = torch.softmax(s, dim=-1)
        p = torch.nan_to_num(p, 0.0)
        o = torch.matmul(p, vf).transpose(0, 1).half()
        outs.append(o)
    return torch.cat(outs, dim=0)


def test_phase1_paged_varlen():
    torch.manual_seed(101)
    dev = "cuda"
    configs = [
        # (sq, sk, Hq, Hk, D, page_size, causal, unified, use_seqused, softcap)
        ([64, 128, 33, 17], [64, 128, 33, 17], 16, 4, 64, 16, True, False, True, 0.0),
        ([64, 128, 33, 17], [64, 128, 33, 17], 16, 8, 128, 16, False, True, True, 0.0),
        # Chunked prefill / prefix caching: seqlen_q < seqlen_k with odd lengths
        ([1, 15, 17, 65, 256], [513, 15, 33, 512, 1024], 16, 4, 128, 16, True, True, True, 0.0),
        ([1, 16, 31, 129], [1, 31, 65, 513], 20, 20, 64, 16, True, False, True, 0.0),
        # cu_seqlens_k fallback (seqused_k=None) + page_size=32 and 64
        ([32, 64, 128], [128, 256, 513], 16, 4, 64, 32, True, False, False, 0.0),
        ([17, 64, 128], [65, 256, 513], 16, 8, 128, 64, True, True, False, 0.0),
        # Extra dims (32, 256) and features (softcap)
        ([33, 97], [129, 257], 16, 4, 32, 16, True, False, True, 0.0),
        ([33, 97], [129, 257], 16, 4, 256, 16, True, False, True, 0.0),
        ([17, 65], [129, 257], 16, 4, 128, 16, True, False, True, 30.0),
    ]
    for sq, sk, Hq, Hk, D, ps, causal, unified, use_seqused, softcap in configs:
        q_list = [torch.randn(l, Hq, D, device=dev, dtype=torch.float16) for l in sq]
        k_list = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in sk]
        v_list = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in sk]
        kc, vc, bt, _, _, k_ref, v_ref = make_paged_kv(k_list, v_list, ps, unified_kv=unified)
        # Pad block_table with extra dummy rows to test size(0) > B
        bt_pad = torch.cat([bt, torch.full((2, bt.size(1)), -999999, device=dev, dtype=torch.int32)], dim=0)
        q = torch.cat(q_list, dim=0)
        cu_q = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        cu_k = torch.tensor([0] + list(torch.tensor(sk).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        seqused_k = torch.tensor(sk, device=dev, dtype=torch.int32)

        out = fa.flash_attn_varlen_func(
            q, kc, vc, cu_q,
            None if use_seqused else cu_k,
            max(sq), max(sk),
            causal=causal, softcap=softcap,
            block_table=bt_pad,
            seqused_k=seqused_k if use_seqused else None,
        )
        ref = ref_varlen_attn(q_list, k_ref, v_ref, causal=causal, softcap=softcap)
        err = (out.float() - ref.float()).abs().max().item()
        assert err < 2.5e-3, f"Phase 1 mismatch D={D} ps={ps} causal={causal}: max_err={err}"
    print("[PASS] Phase 1: paged varlen KV-cache (all dims, page sizes, chunked prefill, strided, OOB sentinels)")


def test_phase2a_int8_decode():
    torch.manual_seed(202)
    dev = "cuda"
    configs = [
        # (B, Hq, Hk, D, kv_lens, page_size, scale_mult, unified, split_bytes)
        (1, 20, 20, 64, [1500], 16, 1.0, False, "0"),
        (16, 20, 20, 64, [1, 15, 16, 17, 31, 33, 127, 256, 513, 1024, 1500, 1500, 64, 128, 777, 1499], 16, 1.0, True, "0"),
        (32, 20, 20, 64, [1500] * 32, 16, 1e-4, False, "0"),     # tiny scale: no underflow!
        (8, 20, 20, 64, [513] * 8, 16, 10.0, False, "0"),        # large scale: no overflow!
        (4, 32, 8, 128, [17, 129, 513, 1025], 16, 1.0, True, "0"),
        (2, 32, 8, 128, [513, 1025], 32, 1e-4, False, "2097152"),  # Split-K INT8 GQA
        (4, 20, 20, 64, [513, 1000, 1500, 1500], 16, 1.0, False, "2097152"),  # Split-K INT8 MHA
    ]
    for B, Hq, Hk, D, kv_lens, ps, smult, unified, split_bytes in configs:
        os.environ["V100_FA_SPLIT_BYTES"] = split_bytes
        q = torch.randn(B, 1, Hq, D, device=dev, dtype=torch.float16)
        k_list = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in kv_lens]
        v_list = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in kv_lens]
        kc, vc, bt, ks, vs, k_ref, v_ref = make_paged_kv(
            k_list, v_list, ps, unified_kv=unified, quant_int8=True, scale_mult=smult
        )
        seqlens = torch.tensor(kv_lens, device=dev, dtype=torch.int32)
        out = fa.flash_attn_with_kvcache(
            q, kc, vc, cache_seqlens=seqlens, block_table=bt, causal=False, k_scale=ks, v_scale=vs
        )
        # Reference via exact FP32 math from int8 * scale
        outs_ref = []
        G = Hq // Hk
        for b in range(B):
            L = kv_lens[b]
            pages = bt[b, :(L + ps - 1) // ps]
            kf = (kc[pages].float() * ks[pages].unsqueeze(-1)).reshape(-1, Hk, D)[:L].repeat_interleave(G, dim=1)
            vf = (vc[pages].float() * vs[pages].unsqueeze(-1)).reshape(-1, Hk, D)[:L].repeat_interleave(G, dim=1)
            qf = q[b, 0].float()
            s = torch.einsum("hd,nhd->hn", qf, kf) / math.sqrt(D)
            p = torch.softmax(s, dim=-1)
            outs_ref.append(torch.einsum("hn,nhd->hd", p, vf).half())
        ref = torch.stack(outs_ref, dim=0).unsqueeze(1)
        err = (out.float() - ref.float()).abs().max().item()
        tol = 2e-3 * max(1.0, smult)
        assert err < tol, f"Phase 2A mismatch B={B} H={Hq}/{Hk} D={D} smult={smult} split={split_bytes}: err={err}"
    os.environ.pop("V100_FA_SPLIT_BYTES", None)
    print("[PASS] Phase 2A: native INT8 per-token-head KV flash_decoding (MHA/GQA, D=64/128, single & Split-K, extreme scales)")


def test_phase2b_int8_paged_varlen():
    torch.manual_seed(303)
    dev = "cuda"
    configs = [
        ([1, 15, 33, 129], [513, 15, 65, 1024], 20, 20, 64, 16, True, 1.0, 0.0),
        ([17, 64, 129], [129, 256, 513], 16, 4, 128, 16, True, 1e-4, 0.0),
        ([17, 64, 129], [129, 256, 513], 16, 4, 128, 32, False, 5.0, 30.0),
        ([32, 64], [1500, 1500], 20, 20, 64, 16, False, 1.0, 0.0),
    ]
    for sq, sk, Hq, Hk, D, ps, causal, smult, softcap in configs:
        q_list = [torch.randn(l, Hq, D, device=dev, dtype=torch.float16) for l in sq]
        k_list = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in sk]
        v_list = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in sk]
        kc, vc, bt, ks, vs, k_ref, v_ref = make_paged_kv(
            k_list, v_list, ps, unified_kv=True, quant_int8=True, scale_mult=smult
        )
        q = torch.cat(q_list, dim=0)
        cu_q = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        seqused_k = torch.tensor(sk, device=dev, dtype=torch.int32)

        out = fa.flash_attn_varlen_func(
            q, kc, vc, cu_q, None, max(sq), max(sk),
            causal=causal, softcap=softcap,
            block_table=bt, seqused_k=seqused_k, k_scale=ks, v_scale=vs,
        )
        ref = ref_varlen_attn(q_list, k_ref, v_ref, causal=causal, softcap=softcap)
        err = (out.float() - ref.float()).abs().max().item()
        tol = 3e-3 * max(1.0, smult)
        assert err < tol, f"Phase 2B mismatch D={D} ps={ps} causal={causal} smult={smult}: err={err}"
    print("[PASS] Phase 2B: native INT8 per-token-head KV paged varlen (D=64/128, causal/non-causal, extreme scales, softcap)")


def test_cuda_graph_and_compile():
    torch.manual_seed(404)
    dev = "cuda"
    # 1. CUDA Graph capture & replay for Phase 1 (paged varlen) and Phase 2A (INT8 decode PackedFwdArgsInt8)
    B, Hq, Hk, D, ps = 8, 20, 20, 64, 16
    kv_lens = [1500] * B
    q = torch.randn(B, 1, Hq, D, device=dev, dtype=torch.float16)
    k_list = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in kv_lens]
    v_list = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in kv_lens]
    kc, vc, bt, ks, vs, _, _ = make_paged_kv(k_list, v_list, ps, quant_int8=True)
    seqlens = torch.tensor(kv_lens, device=dev, dtype=torch.int32)

    eager_dec = fa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=seqlens, block_table=bt, k_scale=ks, v_scale=vs)
    g = torch.cuda.CUDAGraph()
    # Warmup on side stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = fa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=seqlens, block_table=bt, k_scale=ks, v_scale=vs)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        graph_dec = fa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=seqlens, block_table=bt, k_scale=ks, v_scale=vs)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager_dec, graph_dec), "CUDA Graph INT8 decode mismatch!"

    # Paged varlen CUDA Graph
    sq = [32] * B
    qv = torch.randn(sum(sq), Hq, D, device=dev, dtype=torch.float16)
    cu_q = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
    eager_var = fa.flash_attn_varlen_func(qv, kc, vc, cu_q, None, 32, 1500, causal=True, block_table=bt, seqused_k=seqlens, k_scale=ks, v_scale=vs)
    gv = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        _ = fa.flash_attn_varlen_func(qv, kc, vc, cu_q, None, 32, 1500, causal=True, block_table=bt, seqused_k=seqlens, k_scale=ks, v_scale=vs)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(gv):
        graph_var = fa.flash_attn_varlen_func(qv, kc, vc, cu_q, None, 32, 1500, causal=True, block_table=bt, seqused_k=seqlens, k_scale=ks, v_scale=vs)
    gv.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager_var, graph_var), "CUDA Graph INT8 paged varlen mismatch!"

    # 2. torch.compile(fullgraph=True) check
    def fn_dec(q_in):
        return fa.flash_attn_with_kvcache(q_in, kc, vc, cache_seqlens=seqlens, block_table=bt, k_scale=ks, v_scale=vs)

    def fn_var(q_in):
        return fa.flash_attn_varlen_func(q_in, kc, vc, cu_q, None, 32, 1500, causal=True, block_table=bt, seqused_k=seqlens, k_scale=ks, v_scale=vs)

    c_dec = torch.compile(fn_dec, fullgraph=True)
    c_var = torch.compile(fn_var, fullgraph=True)
    assert torch.equal(eager_dec, c_dec(q)), "torch.compile INT8 decode mismatch!"
    assert torch.equal(eager_var, c_var(qv)), "torch.compile INT8 paged varlen mismatch!"
    print("[PASS] CUDA Graph capture/replay & torch.compile(fullgraph=True) for INT8 decode & paged varlen")


if __name__ == "__main__":
    test_phase1_paged_varlen()
    test_phase2a_int8_decode()
    test_phase2b_int8_paged_varlen()
    test_cuda_graph_and_compile()
    print("ALL PAGED VARLEN & INT8 KV TESTS PASSED!")
