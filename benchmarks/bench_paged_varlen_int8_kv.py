"""5x microbenchmarks for Paged Varlen KV and Native INT8 per-token-head KV on Tesla V100."""
import argparse
import os
import statistics
import torch
import v100_flash_attn as fa


def bench_5x_ms(fn, warmup=8, iters=30, repeats=5):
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


def bench_paged_varlen(repeats=5):
    print("=" * 116)
    print(f"1. PAGED VARLEN vs CONTIGUOUS VARLEN vs MANUAL GATHER+CONTIG ({repeats}x REPEATS, page_size=16)")
    print("=" * 116)
    print(f"{'Workload':<38} | {'Contig (ms)':>14} | {'Gather+Contig':>14} | {'Paged (ms)':>14} | {'vs Contig':>9} | {'vs Gather':>9}")
    print("-" * 116)
    torch.manual_seed(42)
    dev = "cuda"
    ps = 16
    cases = [
        ("Emb B=32 N=512  H=16/8  D=128 C=0", [512]*32, [512]*32, 16, 8, 128, False),
        ("Pref B=8 N=1024 H=32/8  D=128 C=1", [1024]*8, [1024]*8, 32, 8, 128, True),
        ("Pref B=8 N=1024 H=20/20 D=64  C=1", [1024]*8, [1024]*8, 20, 20, 64, True),
        ("Chunk B=16 q=128 kv=2048 D=128 C=1", [128]*16, [2048]*16, 32, 8, 128, True),
        ("Chunk B=16 q=128 kv=1500 D=64  C=0", [128]*16, [1500]*16, 20, 20, 64, False),
    ]
    for lbl, sq, sk, Hq, Hk, D, causal in cases:
        B = len(sq)
        q = torch.randn(sum(sq), Hq, D, device=dev, dtype=torch.float16)
        k_c = torch.randn(sum(sk), Hk, D, device=dev, dtype=torch.float16)
        v_c = torch.randn(sum(sk), Hk, D, device=dev, dtype=torch.float16)
        cu_q = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        cu_k = torch.tensor([0] + list(torch.tensor(sk).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        seqused_k = torch.tensor(sk, device=dev, dtype=torch.int32)

        max_p = max((l + ps - 1) // ps for l in sk)
        n_pages = B * max_p
        kc = torch.randn(n_pages, ps, Hk, D, device=dev, dtype=torch.float16)
        vc = torch.randn(n_pages, ps, Hk, D, device=dev, dtype=torch.float16)
        bt = torch.randperm(n_pages, device=dev, dtype=torch.int32).view(B, max_p)
        flat_idx = bt.reshape(-1)

        def fn_contig():
            return fa.flash_attn_varlen_func(q, k_c, v_c, cu_q, cu_k, max(sq), max(sk), causal=causal)

        def fn_gather():
            kg = kc.index_select(0, flat_idx).reshape(-1, Hk, D)[:sum(sk)]
            vg = vc.index_select(0, flat_idx).reshape(-1, Hk, D)[:sum(sk)]
            return fa.flash_attn_varlen_func(q, kg, vg, cu_q, cu_k, max(sq), max(sk), causal=causal)

        def fn_paged():
            return fa.flash_attn_varlen_func(q, kc, vc, cu_q, None, max(sq), max(sk), causal=causal, block_table=bt, seqused_k=seqused_k)

        mc, _, _ = bench_5x_ms(fn_contig, repeats=repeats)
        mg, _, _ = bench_5x_ms(fn_gather, repeats=repeats)
        mp, _, _ = bench_5x_ms(fn_paged, repeats=repeats)
        print(f"{lbl:<38} | {mc:11.3f} ms | {mg:11.3f} ms | {mp:11.3f} ms | {mc/mp:8.2f}x | {mg/mp:8.2f}x", flush=True)


def bench_int8_decode(repeats=5):
    print("\n" + "=" * 116)
    print(f"2. NATIVE INT8 PER-TOKEN-HEAD KV DECODE vs FP16 DECODE vs DEQUANT+FP16 ({repeats}x REPEATS, page_size=16)")
    print("=" * 116)
    print(f"{'Workload':<38} | {'Dequant+FP16':>14} | {'FP16 KV (ms)':>14} | {'INT8 KV (ms)':>14} | {'vs FP16':>8} | {'vs Bridge':>9}")
    print("-" * 116)
    torch.manual_seed(42)
    dev = "cuda"
    ps = 16
    cases = [
        ("Whisper B=32 H=20/20 D=64  kv=1500", 32, 20, 20, 64, 1500, "0"),
        ("Whisper B=16 H=20/20 D=64  kv=1500", 16, 20, 20, 64, 1500, "0"),
        ("Whisper B=32 H=20/20 D=64  kv=512",  32, 20, 20, 64, 512,  "0"),
        ("LLM     B=16 H=32/8  D=128 kv=2048", 16, 32, 8,  128, 2048, "0"),
        ("LLM     B=4  H=32/8  D=128 kv=4096", 4,  32, 8,  128, 4096, "2097152"),
        ("LLM     B=1  H=32/8  D=128 kv=8192", 1,  32, 8,  128, 8192, "2097152"),
    ]
    for lbl, B, Hq, Hk, D, kv_len, split_bytes in cases:
        os.environ["V100_FA_SPLIT_BYTES"] = split_bytes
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

        def fn_bridge():
            kf = (kc_i8.float() * ks.unsqueeze(-1)).half()
            vf = (vc_i8.float() * vs.unsqueeze(-1)).half()
            return fa.flash_attn_with_kvcache(q, kf, vf, cache_seqlens=seqlens, block_table=bt)

        def fn_fp16():
            return fa.flash_attn_with_kvcache(q, kc_f16, vc_f16, cache_seqlens=seqlens, block_table=bt)

        def fn_int8():
            return fa.flash_attn_with_kvcache(q, kc_i8, vc_i8, cache_seqlens=seqlens, block_table=bt, k_scale=ks, v_scale=vs)

        mb, _, _ = bench_5x_ms(fn_bridge, repeats=repeats)
        mf, _, _ = bench_5x_ms(fn_fp16, repeats=repeats)
        mi, _, _ = bench_5x_ms(fn_int8, repeats=repeats)
        print(f"{lbl:<38} | {mb:11.3f} ms | {mf:11.3f} ms | {mi:11.3f} ms | {mf/mi:7.2f}x | {mb/mi:8.2f}x", flush=True)
    os.environ.pop("V100_FA_SPLIT_BYTES", None)


def bench_int8_varlen(repeats=5):
    print("\n" + "=" * 116)
    print(f"3. NATIVE INT8 PAGED VARLEN vs FP16 PAGED VARLEN vs DEQUANT+FP16 ({repeats}x REPEATS, page_size=16)")
    print("=" * 116)
    print(f"{'Workload':<38} | {'Dequant+FP16':>14} | {'FP16 KV (ms)':>14} | {'INT8 KV (ms)':>14} | {'vs FP16':>8} | {'vs Bridge':>9}")
    print("-" * 116)
    torch.manual_seed(42)
    dev = "cuda"
    ps = 16
    cases = [
        ("Whisper B=16 q=128 kv=1500 D=64  C=0", [128]*16, [1500]*16, 20, 20, 64, False),
        ("Chunk   B=16 q=128 kv=2048 D=128 C=1", [128]*16, [2048]*16, 32, 8,  128, True),
    ]
    for lbl, sq, sk, Hq, Hk, D, causal in cases:
        B = len(sq)
        n_p = max((l + ps - 1) // ps for l in sk)
        tot_p = B * n_p
        q = torch.randn(sum(sq), Hq, D, device=dev, dtype=torch.float16)
        cu_q = torch.tensor([0] + list(torch.tensor(sq).cumsum(0).tolist()), device=dev, dtype=torch.int32)
        seqlens = torch.tensor(sk, device=dev, dtype=torch.int32)
        kc_i8 = torch.randint(-127, 127, (tot_p, ps, Hk, D), device=dev, dtype=torch.int8)
        vc_i8 = torch.randint(-127, 127, (tot_p, ps, Hk, D), device=dev, dtype=torch.int8)
        ks = torch.rand(tot_p, ps, Hk, device=dev, dtype=torch.float32) * 0.05 + 1e-3
        vs = torch.rand(tot_p, ps, Hk, device=dev, dtype=torch.float32) * 0.05 + 1e-3
        kc_f16 = (kc_i8.float() * ks.unsqueeze(-1)).half()
        vc_f16 = (vc_i8.float() * vs.unsqueeze(-1)).half()
        bt = torch.arange(tot_p, device=dev, dtype=torch.int32).view(B, n_p)

        def fn_bridge():
            kf = (kc_i8.float() * ks.unsqueeze(-1)).half()
            vf = (vc_i8.float() * vs.unsqueeze(-1)).half()
            return fa.flash_attn_varlen_func(q, kf, vf, cu_q, None, max(sq), max(sk), causal=causal, block_table=bt, seqused_k=seqlens)

        def fn_fp16():
            return fa.flash_attn_varlen_func(q, kc_f16, vc_f16, cu_q, None, max(sq), max(sk), causal=causal, block_table=bt, seqused_k=seqlens)

        def fn_int8():
            return fa.flash_attn_varlen_func(q, kc_i8, vc_i8, cu_q, None, max(sq), max(sk), causal=causal, block_table=bt, seqused_k=seqlens, k_scale=ks, v_scale=vs)

        mb, _, _ = bench_5x_ms(fn_bridge, repeats=repeats)
        mf, _, _ = bench_5x_ms(fn_fp16, repeats=repeats)
        mi, _, _ = bench_5x_ms(fn_int8, repeats=repeats)
        print(f"{lbl:<38} | {mb:11.3f} ms | {mf:11.3f} ms | {mi:11.3f} ms | {mf/mi:7.2f}x | {mb/mi:8.2f}x", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    bench_paged_varlen(args.repeats)
    bench_int8_decode(args.repeats)
    bench_int8_varlen(args.repeats)
