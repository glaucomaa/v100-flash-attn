"""Comprehensive tests for Wave 2:
  1. FULL CUDA Graph persistent varlen (single captured graph replayed across changing shapes, multi-layer).
  2. Wave-aware Split-K decode + CUDA Graph replay across shrinking kv_len (early-return empty splits).
  3. Head dim 256 paged FP16/INT8 + unified sliding_window (incl. q_abs < window_left) & softcap (k_scale -> softcap).
  4. torch.compile(fullgraph=True) for varlen_graph_prep + graph-safe varlen_fwd.
"""
import math
import os
import torch
import v100_flash_attn as fa
from tests.test_paged_varlen_int8_kv import make_paged_kv, ref_varlen_attn


def test_full_cuda_graph_varlen_multilayer():
    torch.manual_seed(501)
    dev = "cuda"
    max_tokens = 8192
    max_B = 64
    num_layers = 4  # tests shared cu_m_blocks + per-layer tile_counters[num_layers]

    for D, Hq, Hk, causal in [(64, 16, 16, False), (128, 16, 8, True), (256, 16, 4, True)]:
        block_m = fa.varlen_block_m(D)
        q_buf = torch.zeros((max_tokens, Hq, D), device=dev, dtype=torch.float16)
        k_buf = torch.zeros((max_tokens, Hk, D), device=dev, dtype=torch.float16)
        v_buf = torch.zeros((max_tokens, Hk, D), device=dev, dtype=torch.float16)
        cu_q_buf = torch.zeros((max_B + 1,), device=dev, dtype=torch.int32)
        cu_k_buf = torch.zeros((max_B + 1,), device=dev, dtype=torch.int32)
        num_seqs_buf = torch.tensor([1], device=dev, dtype=torch.int32)
        cu_m_blocks = torch.zeros((max_B + 1,), device=dev, dtype=torch.int32)
        total_tiles = torch.zeros((1,), device=dev, dtype=torch.int32)
        tile_counters = torch.zeros((num_layers,), device=dev, dtype=torch.int32)

        def run_layers():
            fa.flash_attn_varlen_graph_prep(
                cu_q_buf, num_seqs_buf, cu_m_blocks, total_tiles, tile_counters, Hq, block_m
            )
            x = q_buf
            for layer in range(num_layers):
                x = fa.flash_attn_varlen_func(
                    x, k_buf, v_buf, cu_q_buf, cu_k_buf, max_tokens, max_tokens,
                    causal=causal,
                    graph_metadata=(cu_m_blocks, total_tiles, tile_counters[layer:layer + 1], num_seqs_buf),
                )
            return x

        # Warmup & capture ONE FULL CUDA Graph on dummy shape
        cu_q_buf[1] = 64
        cu_k_buf[1] = 64
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = run_layers()
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf = run_layers()

        # Replay the EXACT SAME captured graph on wildly varying batch shapes!
        replay_shapes = [
            [512],               # 1 x 512
            [512] * 16,          # 16 x 512 = 8192
            [128] * 64,          # 64 x 128 = 8192
            [2048] * 4,          # 4 x 2048 = 8192
            [32] * 32,           # 32 x 32 = 1024
            [17, 65, 129, 513],  # ragged odd lengths
        ]
        for sq in replay_shapes:
            B = len(sq)
            tot = sum(sq)
            q_in = torch.randn(tot, Hq, D, device=dev, dtype=torch.float16)
            k_in = torch.randn(tot, Hk, D, device=dev, dtype=torch.float16)
            v_in = torch.randn(tot, Hk, D, device=dev, dtype=torch.float16)
            cu = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)

            q_buf[:tot].copy_(q_in)
            k_buf[:tot].copy_(k_in)
            v_buf[:tot].copy_(v_in)
            cu_q_buf.fill_(tot)
            cu_k_buf.fill_(tot)
            cu_q_buf[:B + 1].copy_(cu)
            cu_k_buf[:B + 1].copy_(cu)
            num_seqs_buf[0] = B

            g.replay()
            torch.cuda.synchronize()

            # Eager reference (multi-layer)
            ref = q_in
            for _ in range(num_layers):
                ref = fa.flash_attn_varlen_func(ref, k_in, v_in, cu, cu, max(sq), max(sq), causal=causal)
            err = (out_buf[:tot].float() - ref.float()).abs().max().item()
            assert err < 1e-3, f"FULL Graph varlen mismatch D={D} sq={sq[:4]}: err={err}"

    print("[PASS] FULL CUDA Graph persistent varlen (1 graph replayed across 1x512..64x128..4x2048..ragged, D=64/128/256)")


def test_full_cuda_graph_paged_int8_varlen():
    torch.manual_seed(502)
    dev = "cuda"
    ps = 16
    max_B = 16
    max_tokens = 2048
    Hq, Hk, D = 16, 4, 128
    block_m = fa.varlen_block_m(D)
    max_pages = 32
    total_pages = max_B * max_pages + 4

    q_buf = torch.zeros((max_tokens, Hq, D), device=dev, dtype=torch.float16)
    kc_buf = torch.zeros((total_pages, ps, Hk, D), device=dev, dtype=torch.int8)
    vc_buf = torch.zeros((total_pages, ps, Hk, D), device=dev, dtype=torch.int8)
    ks_buf = torch.ones((total_pages, ps, Hk), device=dev, dtype=torch.float32) * 0.02
    vs_buf = torch.ones((total_pages, ps, Hk), device=dev, dtype=torch.float32) * 0.02
    bt_buf = torch.zeros((max_B, max_pages), device=dev, dtype=torch.int32)
    cu_q_buf = torch.zeros((max_B + 1,), device=dev, dtype=torch.int32)
    seqused_buf = torch.zeros((max_B,), device=dev, dtype=torch.int32)
    num_seqs_buf = torch.tensor([1], device=dev, dtype=torch.int32)
    cu_m_blocks = torch.zeros((max_B + 1,), device=dev, dtype=torch.int32)
    total_tiles = torch.zeros((1,), device=dev, dtype=torch.int32)
    tile_counters = torch.zeros((1,), device=dev, dtype=torch.int32)

    def run_graph():
        fa.flash_attn_varlen_graph_prep(cu_q_buf, num_seqs_buf, cu_m_blocks, total_tiles, tile_counters, Hq, block_m)
        return fa.flash_attn_varlen_func(
            q_buf, kc_buf, vc_buf, cu_q_buf, None, max_tokens, max_pages * ps,
            causal=True, block_table=bt_buf, seqused_k=seqused_buf, k_scale=ks_buf, v_scale=vs_buf,
            graph_metadata=(cu_m_blocks, total_tiles, tile_counters, num_seqs_buf),
        )

    cu_q_buf[1] = 16
    seqused_buf[0] = 32
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = run_graph()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf = run_graph()

    for sq, sk in [([17, 65], [65, 257]), ([1, 15, 33, 128], [128, 128, 256, 400])]:
        B = len(sq)
        tot = sum(sq)
        ql = [torch.randn(l, Hq, D, device=dev, dtype=torch.float16) for l in sq]
        kl = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in sk]
        vl = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in sk]
        kc, vc, bt, ks, vs, k_ref, v_ref = make_paged_kv(kl, vl, ps, quant_int8=True)
        q_buf[:tot].copy_(torch.cat(ql, 0))
        kc_buf[:kc.size(0)].copy_(kc)
        vc_buf[:vc.size(0)].copy_(vc)
        ks_buf[:ks.size(0)].copy_(ks)
        vs_buf[:vs.size(0)].copy_(vs)
        bt_buf.fill_(-999999)
        bt_buf[:B, :bt.size(1)].copy_(bt)
        cu = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        cu_q_buf[:B + 1].copy_(cu)
        seqused_buf[:B].copy_(torch.tensor(sk, device=dev, dtype=torch.int32))
        num_seqs_buf[0] = B
        g.replay()
        torch.cuda.synchronize()
        ref = ref_varlen_attn(ql, k_ref, v_ref, causal=True)
        err = (out_buf[:tot].float() - ref.float()).abs().max().item()
        assert err < 3e-3, f"FULL Graph paged INT8 varlen mismatch: err={err}"

    # torch.compile(fullgraph=True) check for prep + graph-safe varlen
    def fn_compile(q_in):
        fa.flash_attn_varlen_graph_prep(cu_q_buf, num_seqs_buf, cu_m_blocks, total_tiles, tile_counters, Hq, block_m)
        return fa.flash_attn_varlen_func(
            q_in, kc_buf, vc_buf, cu_q_buf, None, max_tokens, max_pages * ps,
            causal=True, block_table=bt_buf, seqused_k=seqused_buf, k_scale=ks_buf, v_scale=vs_buf,
            graph_metadata=(cu_m_blocks, total_tiles, tile_counters, num_seqs_buf),
        )
    c_fn = torch.compile(fn_compile, fullgraph=True)
    out_c = c_fn(q_buf)
    assert torch.equal(out_buf[:tot], out_c[:tot]), "torch.compile graph varlen mismatch!"
    print("[PASS] FULL CUDA Graph + torch.compile(fullgraph=True) for Paged INT8 varlen")


def test_d256_int8_window_softcap():
    torch.manual_seed(503)
    dev = "cuda"
    ps = 16
    # Test D=256 (plus D=64/128) with INT8 KV, sliding_window (including q_abs < window_left!), and softcap (k_scale -> softcap!)
    for D, Hq, Hk in [(64, 16, 4), (128, 16, 4), (256, 16, 4)]:
        for wl, sc in [(64, 30.0), (512, 50.0)]:
            # Varlen paged INT8 with q_abs < window_left (sq=[17, 65], sk=[33, 513] -> when wl=512, q_abs < wl!)
            sq, sk = [17, 65], [33, 513]
            ql = [torch.randn(l, Hq, D, device=dev, dtype=torch.float16) for l in sq]
            kl = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in sk]
            vl = [torch.randn(l, Hk, D, device=dev, dtype=torch.float16) for l in sk]
            kc, vc, bt, ks, vs, k_ref, v_ref = make_paged_kv(kl, vl, ps, quant_int8=True, scale_mult=2.5)
            cu_q = torch.tensor([0, 17, 82], device=dev, dtype=torch.int32)
            sl = torch.tensor(sk, device=dev, dtype=torch.int32)
            out = fa.flash_attn_varlen_func(
                torch.cat(ql, 0), kc, vc, cu_q, None, max(sq), max(sk),
                causal=True, window_size=(wl, 0), softcap=sc,
                block_table=bt, seqused_k=sl, k_scale=ks, v_scale=vs,
            )
            ref = ref_varlen_attn(ql, k_ref, v_ref, causal=True, softcap=sc, window_size=(wl, 0))
            err = (out.float() - ref.float()).abs().max().item()
            assert err < 8e-3, f"Varlen D={D} wl={wl} sc={sc} INT8 mismatch: err={err}"

            # Decode INT8 with sliding_window + softcap (both single-split and Split-K!)
            for split_bytes in ("0", "2097152"):
                os.environ["V100_FA_SPLIT_BYTES"] = split_bytes
                qd = torch.randn(2, 1, Hq, D, device=dev, dtype=torch.float16)
                out_d = fa.flash_attn_with_kvcache(
                    qd, kc, vc, cache_seqlens=sl, block_table=bt,
                    causal=True, window_size=(wl, 0), softcap=sc, k_scale=ks, v_scale=vs,
                )
                outs_ref = []
                G = Hq // Hk
                for b in range(2):
                    L = sk[b]
                    pages = bt[b, :(L + ps - 1) // ps]
                    kf = (kc[pages].float() * ks[pages].unsqueeze(-1)).reshape(-1, Hk, D)[:L].repeat_interleave(G, dim=1)
                    vf = (vc[pages].float() * vs[pages].unsqueeze(-1)).reshape(-1, Hk, D)[:L].repeat_interleave(G, dim=1)
                    qf = qd[b, 0].float()
                    s = torch.einsum("hd,nhd->hn", qf, kf) / math.sqrt(D)
                    s = sc * torch.tanh(s / sc)
                    k_idx = torch.arange(L, device=dev)
                    q_abs = L - 1
                    s = s.masked_fill((k_idx < q_abs - wl).unsqueeze(0), float("-inf"))
                    p = torch.softmax(s, dim=-1)
                    outs_ref.append(torch.einsum("hn,nhd->hd", p, vf).half())
                ref_d = torch.stack(outs_ref, 0).unsqueeze(1)
                err_d = (out_d.float() - ref_d.float()).abs().max().item()
                assert err_d < 8e-3, f"Decode D={D} wl={wl} sc={sc} split={split_bytes} INT8 mismatch: err={err_d}"
    os.environ.pop("V100_FA_SPLIT_BYTES", None)
    print("[PASS] D=64/128/256 INT8 KV + sliding_window (incl. q_abs < window_left) + softcap (k_scale -> softcap)")


def test_wave_aware_splits_graph_replay_shrinking_kv():
    torch.manual_seed(504)
    dev = "cuda"
    os.environ["V100_FA_SPLIT_BYTES"] = "2097152"
    B, Hq, Hk, D, ps = 1, 20, 20, 64, 16
    max_kv = 1500
    n_p = (max_kv + ps - 1) // ps
    q = torch.randn(B, 1, Hq, D, device=dev, dtype=torch.float16)
    kl = [torch.randn(max_kv, Hk, D, device=dev, dtype=torch.float16)]
    vl = [torch.randn(max_kv, Hk, D, device=dev, dtype=torch.float16)]
    kc, vc, bt, ks, vs, _, _ = make_paged_kv(kl, vl, ps, quant_int8=True)
    sl_buf = torch.tensor([max_kv], device=dev, dtype=torch.int32)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = fa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=sl_buf, block_table=bt, k_scale=ks, v_scale=vs)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf = fa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=sl_buf, block_table=bt, k_scale=ks, v_scale=vs)

    # Replay graph captured with wave-aware S=8 on tiny kv_len=5, 17, 64, 512, 1500 (empty splits must early-return!)
    for kv_len in (5, 17, 64, 512, 1500):
        sl_buf[0] = kv_len
        g.replay()
        torch.cuda.synchronize()
        pages = bt[0, :(kv_len + ps - 1) // ps]
        kf = (kc[pages].float() * ks[pages].unsqueeze(-1)).reshape(-1, Hk, D)[:kv_len]
        vf = (vc[pages].float() * vs[pages].unsqueeze(-1)).reshape(-1, Hk, D)[:kv_len]
        s_ref = torch.einsum("hd,nhd->hn", q[0, 0].float(), kf) / math.sqrt(D)
        ref = torch.einsum("hn,nhd->hd", torch.softmax(s_ref, dim=-1), vf).half()
        err = (out_buf[0, 0].float() - ref.float()).abs().max().item()
        assert err < 2e-3, f"Wave-aware Split-K graph replay mismatch kv_len={kv_len}: err={err}"
    os.environ.pop("V100_FA_SPLIT_BYTES", None)
    print("[PASS] Wave-aware Split-K CUDA Graph replay across shrinking kv_len (5..1500, empty splits early-return)")


if __name__ == "__main__":
    test_full_cuda_graph_varlen_multilayer()
    test_full_cuda_graph_paged_int8_varlen()
    test_d256_int8_window_softcap()
    test_wave_aware_splits_graph_replay_shrinking_kv()
    print("ALL WAVE 2 TESTS PASSED!")
