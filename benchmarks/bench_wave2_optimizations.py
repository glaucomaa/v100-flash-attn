"""5x comparative benchmarks for Wave 2 optimizations on Tesla V100:
  1. FULL CUDA Graph persistent varlen (24 layers, 1 cudaGraphLaunch) vs 24 eager varlen launches
  2. Tuned flash_decoding (CHUNK=4 <=128 regs + wave-aware num_splits under 80 SMs)
  3. D=256 paged FP16 & native INT8 KV (varlen & flash_decoding)
"""
import argparse
import os
import statistics
import torch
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


def bench_full_graph_varlen(repeats=5):
    print("=" * 116)
    print(f"1. FULL CUDA GRAPH VARLEN (24 LAYERS, 1 GRAPH LAUNCH) vs 24 EAGER LAUNCHES ({repeats}x REPEATS)")
    print("=" * 116)
    print(f"{'Workload (24 layers)':<40} | {'Eager 24x (ms)':>16} | {'FULL Graph (ms)':>16} | {'Speedup':>8}")
    print("-" * 116)
    torch.manual_seed(42)
    dev = "cuda"
    num_layers = 24
    cases = [
        ("BGE-M3    1x512  H=16/16 D=64  C=0", [512],      16, 16, 64,  False),
        ("BGE-M3   64x32   H=16/16 D=64  C=0", [32]*64,    16, 16, 64,  False),
        ("BGE-M3   16x512  H=16/16 D=64  C=0", [512]*16,   16, 16, 64,  False),
        ("Qwen3-E   1x512  H=16/8  D=128 C=1", [512],      16, 8,  128, True),
        ("Qwen3-E  16x512  H=16/8  D=128 C=1", [512]*16,   16, 8,  128, True),
    ]
    for lbl, sq, Hq, Hk, D, causal in cases:
        B = len(sq)
        tot = sum(sq)
        mq = max(sq)
        block_m = fa.varlen_block_m(D)
        q = torch.randn(tot, Hq, D, device=dev, dtype=torch.float16)
        k = torch.randn(tot, Hk, D, device=dev, dtype=torch.float16)
        v = torch.randn(tot, Hk, D, device=dev, dtype=torch.float16)
        cu = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        ns = torch.tensor([B], device=dev, dtype=torch.int32)
        cu_m = torch.zeros(B + 1, device=dev, dtype=torch.int32)
        tot_t = torch.zeros(1, device=dev, dtype=torch.int32)
        cnts = torch.zeros(num_layers, device=dev, dtype=torch.int32)

        def fn_eager():
            x = q
            for _ in range(num_layers):
                x = fa.flash_attn_varlen_func(x, k, v, cu, cu, mq, mq, causal=causal)
            return x

        def fn_graph_body():
            fa.flash_attn_varlen_graph_prep(cu, ns, cu_m, tot_t, cnts, Hq, block_m)
            x = q
            for l in range(num_layers):
                x = fa.flash_attn_varlen_func(
                    x, k, v, cu, cu, mq, mq, causal=causal,
                    graph_metadata=(cu_m, tot_t, cnts[l:l + 1], ns),
                )
            return x

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = fn_graph_body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _ = fn_graph_body()

        me, _, _ = bench_5x_ms(fn_eager, repeats=repeats)
        mg, _, _ = bench_5x_ms(lambda: g.replay(), repeats=repeats)
        print(f"{lbl:<40} | {me:13.3f} ms | {mg:13.3f} ms | {me/mg:7.2f}x", flush=True)


def bench_wave_aware_decode(repeats=5):
    print("\n" + "=" * 116)
    print(f"2. TUNED FLASH_DECODING (<=128 REGS + WAVE-AWARE 80-SM SPLITS, {repeats}x REPEATS, page_size=16)")
    print("=" * 116)
    print(f"{'Workload (Whisper/LLM)':<38} | {'FP16 S=1':>12} | {'FP16 Wave':>12} | {'INT8 S=1':>12} | {'INT8 Wave':>12} | {'Best vs FP16 S=1':>16}")
    print("-" * 116)
    torch.manual_seed(42)
    dev = "cuda"
    ps = 16
    cases = [
        ("Whisper B=1  H=20/20 D=64  kv=1500",  1,  20, 20, 64,  1500),
        ("Whisper B=1  H=20/20 D=64  kv=512",   1,  20, 20, 64,  512),
        ("Whisper B=5  H=20/20 D=64  kv=1500",  5,  20, 20, 64,  1500),  # 100 blocks -> S=4 = 400 (5 waves!)
        ("Whisper B=10 H=20/20 D=64  kv=1500",  10, 20, 20, 64,  1500),  # 200 blocks -> S=2 = 400 (5 waves!)
        ("Whisper B=32 H=20/20 D=64  kv=1500",  32, 20, 20, 64,  1500),
        ("Gemma   B=4  H=16/4  D=256 kv=2048",  4,  16, 4,  256, 2048),
    ]
    for lbl, B, Hq, Hk, D, kv_len in cases:
        n_p = (kv_len + ps - 1) // ps
        tot_p = B * n_p
        q = torch.randn(B, 1, Hq, D, device=dev, dtype=torch.float16)
        kc_i8 = torch.randint(-127, 127, (tot_p, ps, Hk, D), device=dev, dtype=torch.int8)
        vc_i8 = torch.randint(-127, 127, (tot_p, ps, Hk, D), device=dev, dtype=torch.int8)
        ks = torch.rand(tot_p, ps, Hk, device=dev, dtype=torch.float32) * 0.05 + 1e-3
        vs = torch.rand(tot_p, ps, Hk, device=dev, dtype=torch.float32) * 0.05 + 1e-3
        kc_f16 = (kc_i8.float() * ks.unsqueeze(-1)).half()
        vc_f16 = (vc_i8.float() * vs.unsqueeze(-1)).half()
        bt = torch.arange(tot_p, device=dev, dtype=torch.int32).view(B, n_p)
        seqlens = torch.full((B,), kv_len, device=dev, dtype=torch.int32)

        os.environ["V100_FA_SPLIT_BYTES"] = "0"
        f1, _, _ = bench_5x_ms(lambda: fa.flash_attn_with_kvcache(q, kc_f16, vc_f16, cache_seqlens=seqlens, block_table=bt), repeats=repeats)
        i1, _, _ = bench_5x_ms(lambda: fa.flash_attn_with_kvcache(q, kc_i8, vc_i8, cache_seqlens=seqlens, block_table=bt, k_scale=ks, v_scale=vs), repeats=repeats)

        os.environ["V100_FA_SPLIT_BYTES"] = "4194304"
        fw, _, _ = bench_5x_ms(lambda: fa.flash_attn_with_kvcache(q, kc_f16, vc_f16, cache_seqlens=seqlens, block_table=bt), repeats=repeats)
        iw, _, _ = bench_5x_ms(lambda: fa.flash_attn_with_kvcache(q, kc_i8, vc_i8, cache_seqlens=seqlens, block_table=bt, k_scale=ks, v_scale=vs), repeats=repeats)
        best = min(f1, fw, i1, iw)
        print(f"{lbl:<38} | {f1:9.3f} ms | {fw:9.3f} ms | {i1:9.3f} ms | {iw:9.3f} ms | {f1/best:15.2f}x", flush=True)
    os.environ.pop("V100_FA_SPLIT_BYTES", None)


def bench_d256_paged_int8(repeats=5):
    print("\n" + "=" * 116)
    print(f"3. HEAD_DIM=256 PAGED FP16 & NATIVE INT8 VARLEN ({repeats}x REPEATS, smem=25.3 KB < 48 KB)")
    print("=" * 116)
    print(f"{'Workload (D=256)':<38} | {'Contig FP16':>13} | {'Paged FP16':>13} | {'Dequant+FP16':>13} | {'Native INT8':>13} | {'vs Dequant':>10}")
    print("-" * 116)
    torch.manual_seed(42)
    dev = "cuda"
    ps = 16
    B, Hq, Hk, D = 8, 16, 4, 256
    for lbl, sq, sk, causal in [
        ("Prefill B=8 N=1024 16/4 D=256 C=1", [1024]*B, [1024]*B, True),
        ("Chunk   B=8 q=128 kv=2048 D=256 C=1", [128]*B, [2048]*B, True),
    ]:
        n_p = max((l + ps - 1) // ps for l in sk)
        tot_p = B * n_p
        q = torch.randn(sum(sq), Hq, D, device=dev, dtype=torch.float16)
        k_c = torch.randn(sum(sk), Hk, D, device=dev, dtype=torch.float16)
        v_c = torch.randn(sum(sk), Hk, D, device=dev, dtype=torch.float16)
        cu_q = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        cu_k = torch.tensor([0] + list(torch.tensor(sk).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        sl = torch.tensor(sk, device=dev, dtype=torch.int32)
        kc_i8 = torch.randint(-127, 127, (tot_p, ps, Hk, D), device=dev, dtype=torch.int8)
        vc_i8 = torch.randint(-127, 127, (tot_p, ps, Hk, D), device=dev, dtype=torch.int8)
        ks = torch.rand(tot_p, ps, Hk, device=dev, dtype=torch.float32) * 0.05 + 1e-3
        vs = torch.rand(tot_p, ps, Hk, device=dev, dtype=torch.float32) * 0.05 + 1e-3
        kc_f16 = (kc_i8.float() * ks.unsqueeze(-1)).half()
        vc_f16 = (vc_i8.float() * vs.unsqueeze(-1)).half()
        bt = torch.arange(tot_p, device=dev, dtype=torch.int32).view(B, n_p)

        mc, _, _ = bench_5x_ms(lambda: fa.flash_attn_varlen_func(q, k_c, v_c, cu_q, cu_k, max(sq), max(sk), causal=causal), repeats=repeats)
        mp, _, _ = bench_5x_ms(lambda: fa.flash_attn_varlen_func(q, kc_f16, vc_f16, cu_q, None, max(sq), max(sk), causal=causal, block_table=bt, seqused_k=sl), repeats=repeats)
        md, _, _ = bench_5x_ms(lambda: fa.flash_attn_varlen_func(q, (kc_i8.float()*ks.unsqueeze(-1)).half(), (vc_i8.float()*vs.unsqueeze(-1)).half(), cu_q, None, max(sq), max(sk), causal=causal, block_table=bt, seqused_k=sl), repeats=repeats)
        mi, _, _ = bench_5x_ms(lambda: fa.flash_attn_varlen_func(q, kc_i8, vc_i8, cu_q, None, max(sq), max(sk), causal=causal, block_table=bt, seqused_k=sl, k_scale=ks, v_scale=vs), repeats=repeats)
        print(f"{lbl:<38} | {mc:10.3f} ms | {mp:10.3f} ms | {md:10.3f} ms | {mi:10.3f} ms | {md/mi:9.2f}x", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    bench_full_graph_varlen(args.repeats)
    bench_wave_aware_decode(args.repeats)
    bench_d256_paged_int8(args.repeats)
