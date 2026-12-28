"""Built-in benchmark CLI: python -m v100_flash_attn.bench"""

import argparse
import math
import torch
import torch.nn.functional as F

import v100_flash_attn as v100


def _bench_cuda(fn, warmup: int, iters: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        out = fn()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return ms, peak_mib, out


def _attn_flops(B: int, Hq: int, Nq: int, Nk: int, D: int, causal: bool) -> float:
    ops = 4.0 * B * Hq * Nq * Nk * D
    if causal and Nq > 1:
        ops *= 0.5
    return ops


def _decode_bytes(B: int, Hq: int, Hkv: int, Nk: int, D: int, kv_elem_bytes: int) -> float:
    return float(B * (2 * Hkv * Nk * D * kv_elem_bytes + 2 * Hq * D * 2))


def _print_row(name, v_ms, ref_ms, tflops, gbps, vram_mib, err):
    speedup = f"{ref_ms / v_ms:5.2f}x" if ref_ms > 0 else "   n/a"
    ref_s = f"{ref_ms:7.3f}" if ref_ms > 0 else "    n/a"
    tf_s = f"{tflops:6.2f}" if tflops > 0 else "   n/a"
    bw_s = f"{gbps:6.1f}" if gbps > 0 else "   n/a"
    print(f"{name:<32} | {v_ms:7.3f} | {ref_s} | {speedup} | {tf_s} | {bw_s} | {vram_mib:7.1f} | {err:.2e}")


def run_prefill(warmup: int, iters: int):
    device = "cuda"
    configs = [
        ("prefill D=64  B4 H32 N2048", 4, 32, 32, 2048, 64),
        ("prefill D=128 B4 H32/8 N2048", 4, 32, 8, 2048, 128),
        ("prefill D=192 B2 H16/8 N1024", 2, 16, 8, 1024, 192),
        ("prefill D=256 B2 H16/8 N2048", 2, 16, 8, 2048, 256),
    ]
    for name, B, Hq, Hkv, N, D in configs:
        q = torch.randn(B, N, Hq, D, dtype=torch.float16, device=device) * 0.5
        k = torch.randn(B, N, Hkv, D, dtype=torch.float16, device=device) * 0.5
        v = torch.randn(B, N, Hkv, D, dtype=torch.float16, device=device) * 0.5
        qt, kt, vt = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()

        v_ms, vram, out = _bench_cuda(lambda: v100.flash_attn_func(q, k, v, causal=True), warmup, iters)
        r_ms, _, ref_t = _bench_cuda(
            lambda: F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, enable_gqa=(Hq != Hkv)),
            warmup,
            iters,
        )
        err = (out - ref_t.transpose(1, 2)).abs().max().item()
        tflops = _attn_flops(B, Hq, N, N, D, True) / (v_ms * 1e9)
        _print_row(name, v_ms, r_ms, tflops, 0.0, vram, err)


def run_varlen_and_paged(warmup: int, iters: int):
    device = "cuda"
    B, Hq, Hkv, D, block_size = 4, 32, 8, 128, 16
    lens = [512, 768, 1024, 1536]
    cu = torch.tensor([0, 512, 1280, 2304, 3840], dtype=torch.int32, device=device)
    total = int(cu[-1].item())
    q = torch.randn(total, Hq, D, dtype=torch.float16, device=device) * 0.5
    k = torch.randn(total, Hkv, D, dtype=torch.float16, device=device) * 0.5
    v = torch.randn(total, Hkv, D, dtype=torch.float16, device=device) * 0.5

    v_ms, vram, out = _bench_cuda(
        lambda: v100.flash_attn_varlen_func(q, k, v, cu, cu, max(lens), max(lens), causal=True),
        warmup,
        iters,
    )
    flops = sum(_attn_flops(1, Hq, L, L, D, True) for L in lens)
    _print_row("varlen  D=128 B4 H32/8 ragged", v_ms, 0.0, flops / (v_ms * 1e9), 0.0, vram, 0.0)

    # Paged varlen
    max_blk = max((L + block_size - 1) // block_size for L in lens)
    kc = torch.randn(B * max_blk, block_size, Hkv, D, dtype=torch.float16, device=device) * 0.5
    vc = torch.randn_like(kc)
    bt = torch.arange(B * max_blk, dtype=torch.int32, device=device).view(B, max_blk)
    seq_k = torch.tensor(lens, dtype=torch.int32, device=device)
    p_ms, pvram, _ = _bench_cuda(
        lambda: v100.flash_attn_varlen_func(
            q, kc, vc, cu, None, max(lens), max(lens), causal=True, block_table=bt, seqused_k=seq_k
        ),
        warmup,
        iters,
    )
    _print_row("paged   D=128 B4 H32/8 ragged", p_ms, 0.0, flops / (p_ms * 1e9), 0.0, pvram, 0.0)


def run_decode_and_quant(warmup: int, iters: int):
    device = "cuda"
    B, Hq, Hkv, Nk, D, block_size = 4, 32, 8, 4096, 128, 16
    num_blocks = B * (Nk // block_size)
    q = torch.randn(B, 1, Hq, D, dtype=torch.float16, device=device) * 0.5
    kc = torch.randn(num_blocks, block_size, Hkv, D, dtype=torch.float16, device=device) * 0.5
    vc = torch.randn_like(kc)
    bt = torch.arange(num_blocks, dtype=torch.int32, device=device).view(B, Nk // block_size)
    csl = torch.full((B,), Nk, dtype=torch.int32, device=device)

    # Dense SDPA baseline for decode
    kd = kc.view(B, Nk, Hkv, D).transpose(1, 2).contiguous()
    vd = vc.view(B, Nk, Hkv, D).transpose(1, 2).contiguous()
    qt = q.transpose(1, 2).contiguous()
    r_ms, _, ref_t = _bench_cuda(
        lambda: F.scaled_dot_product_attention(qt, kd, vd, is_causal=False, enable_gqa=(Hq != Hkv)),
        warmup,
        iters,
    )
    ref = ref_t.transpose(1, 2)

    # FP16 paged decode
    v_ms, vram, out = _bench_cuda(
        lambda: v100.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=csl, block_table=bt, causal=True, num_splits=4),
        warmup,
        iters,
    )
    err = (out - ref).abs().max().item()
    gbps = _decode_bytes(B, Hq, Hkv, Nk, D, 2) / (v_ms * 1e6)
    _print_row("decode FP16  B4 H32/8 N4096", v_ms, r_ms, 0.0, gbps, vram, err)

    # INT8 per-token-head paged decode
    k_abs = kc.float().abs().amax(dim=-1).clamp_min(1e-6)
    v_abs = vc.float().abs().amax(dim=-1).clamp_min(1e-6)
    ks_i8 = (k_abs / 127.0).contiguous()
    vs_i8 = (v_abs / 127.0).contiguous()
    kc_i8 = (kc.float() / ks_i8.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    vc_i8 = (vc.float() / vs_i8.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    i8_ms, i8_vram, out_i8 = _bench_cuda(
        lambda: v100.flash_attn_with_kvcache(
            q, kc_i8, vc_i8, cache_seqlens=csl, block_table=bt, causal=True, num_splits=4, k_scale=ks_i8, v_scale=vs_i8
        ),
        warmup,
        iters,
    )
    err_i8 = (out_i8 - ref).abs().max().item()
    gbps_i8 = _decode_bytes(B, Hq, Hkv, Nk, D, 1) / (i8_ms * 1e6)
    _print_row("decode INT8  B4 H32/8 N4096", i8_ms, r_ms, 0.0, gbps_i8, i8_vram, err_i8)

    # Software FP8 E4M3FN paged decode
    if hasattr(torch, "float8_e4m3fn"):
        ks_f8 = (kc.float().abs().amax(dim=(0, 1, 3)).clamp_min(1e-6) / 448.0).contiguous()
        vs_f8 = (vc.float().abs().amax(dim=(0, 1, 3)).clamp_min(1e-6) / 448.0).contiguous()
        kc_f8 = (kc.float() / ks_f8.view(1, 1, Hkv, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        vc_f8 = (vc.float() / vs_f8.view(1, 1, Hkv, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        f8_ms, f8_vram, out_f8 = _bench_cuda(
            lambda: v100.flash_attn_with_kvcache(
                q, kc_f8, vc_f8, cache_seqlens=csl, block_table=bt, causal=True, num_splits=4, k_scale=ks_f8, v_scale=vs_f8
            ),
            warmup,
            iters,
        )
        err_f8 = (out_f8 - ref).abs().max().item()
        gbps_f8 = _decode_bytes(B, Hq, Hkv, Nk, D, 1) / (f8_ms * 1e6)
        _print_row("decode FP8   B4 H32/8 N4096", f8_ms, r_ms, 0.0, gbps_f8, f8_vram, err_f8)


def run_mla(warmup: int, iters: int):
    device = "cuda"
    # 1. MLA Asymmetric Prefill (192/128, DeepSeek-V2/V3)
    B, N, Hq, Hkv = 2, 1024, 16, 16
    q = torch.randn(B, N, Hq, 192, dtype=torch.float16, device=device) * 0.5
    k = torch.randn(B, N, Hkv, 192, dtype=torch.float16, device=device) * 0.5
    v = torch.randn(B, N, Hkv, 128, dtype=torch.float16, device=device) * 0.5
    v_ms, vram, out = _bench_cuda(lambda: v100.flash_attn_mla_prefill(q, k, v, causal=True), warmup, iters)

    def ref_mla_pref():
        qf = q.float().transpose(1, 2)
        kf = k.float().transpose(1, 2)
        vf = v.float().transpose(1, 2)
        s = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(192.0)
        m = torch.triu(torch.ones((N, N), dtype=torch.bool, device=device), diagonal=1)
        s = s.masked_fill(m, float("-inf"))
        return torch.matmul(torch.softmax(s, dim=-1), vf).transpose(1, 2).to(torch.float16)

    r_ms, _, ref = _bench_cuda(ref_mla_pref, warmup, max(5, iters // 5))
    err = (out - ref).abs().max().item()
    flops = 0.5 * 2.0 * B * Hq * N * N * (192 + 128)
    _print_row("MLA prefill 192/128 B2 H16 N1K", v_ms, r_ms, flops / (v_ms * 1e9), 0.0, vram, err)

    # 2. Absorbed MLA Decode (576/512, H_kv=1 MQA, DeepSeek-V3 H_q=128)
    B, Hq, Nk, bs = 1, 128, 4096, 16
    nb = B * (Nk // bs)
    qn = torch.randn(B, Hq, 512, dtype=torch.float16, device=device) * 0.2
    qp = torch.randn(B, Hq, 64, dtype=torch.float16, device=device) * 0.2
    kvc = torch.randn(nb, bs, 512, dtype=torch.float16, device=device) * 0.2
    kpe = torch.randn(nb, bs, 64, dtype=torch.float16, device=device) * 0.2
    bt = torch.arange(nb, dtype=torch.int32, device=device).view(B, Nk // bs)
    csl = torch.full((B,), Nk, dtype=torch.int32, device=device)
    d_ms, dvram, out_d = _bench_cuda(
        lambda: v100.flash_attn_mla_decode(qn, qp, kvc, kpe, bt, csl), warmup, iters
    )

    kvc_flat = kvc.view(B, Nk, 512)
    kpe_flat = kpe.view(B, Nk, 64)

    def ref_mla_dec():
        s = (torch.matmul(qn.float(), kvc_flat.float().transpose(-2, -1)) +
             torch.matmul(qp.float(), kpe_flat.float().transpose(-2, -1))) / math.sqrt(192.0)
        return torch.matmul(torch.softmax(s, dim=-1), kvc_flat.float()).to(torch.float16)

    rd_ms, _, ref_d = _bench_cuda(ref_mla_dec, warmup, max(5, iters // 5))
    err_d = (out_d - ref_d).abs().max().item()
    bytes_d = float(B * (Nk * (512 + 64) * 2 + Hq * (576 + 512) * 2))
    _print_row("MLA decode  576/512 B1 H128 4K", d_ms, rd_ms, 0.0, bytes_d / (d_ms * 1e6), dvram, err_d)


def main():
    parser = argparse.ArgumentParser(description="v100_flash_attn built-in benchmark CLI")
    parser.add_argument("--suite", choices=["all", "prefill", "varlen", "decode", "mla"], default="all")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    dev = torch.cuda.get_device_name(0)
    print(f"Device: {dev} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    print(f"{'Benchmark':<32} | {'v100 ms':>7} | {'SDPA ms':>7} | {'Speed':>6} | {'TFLOP/s':>6} | {'GB/s':>6} | {'MiB':>7} | {'MaxErr':>8}")
    print("-" * 102)
    with torch.inference_mode():
        if args.suite in ("all", "prefill"):
            run_prefill(args.warmup, args.iters)
        if args.suite in ("all", "varlen"):
            run_varlen_and_paged(args.warmup, args.iters)
        if args.suite in ("all", "decode"):
            run_decode_and_quant(args.warmup, args.iters)
        if args.suite in ("all", "mla"):
            run_mla(args.warmup, args.iters)


if __name__ == "__main__":
    main()
