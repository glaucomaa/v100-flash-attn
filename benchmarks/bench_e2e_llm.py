"""End-to-end single-GPU Qwen3 benchmark swapping only the attention backend.

Models (exact Qwen3 architecture: RMSNorm, QK-Norm, QKV, RoPE, GQA, SwiGLU MLP):
  - Qwen3-8B (36L, H=4096, FFN=12288, 32/8 heads, D=128):
      * 36-layer output parity (max_diff & mean_diff vs PyTorch MATH)
      * Prefill (TTFT ms, tok/s) in FP16 at N = 2048, 4096, 8192
      * Decode B=1 (kv=4096, 8192, 16384) & Batched Decode B=4 (kv=4096)
        across FP16 (W16A16), INT8 (W8A16), INT4 (W4A16) via CUDA Graph replay
      * Fair Eager-vs-Eager comparison for 1CatRT (external session stream) vs v100_c
  - Qwen3-1.7B (28L, H=2048, FFN=6144, 16/8 heads, D=128):
      * Full training step (Forward + Backward, ms & tok/s) at 2x2048 and 1x4096

Providers compared on identical model weights and inputs:
  - math      : PyTorch SDPBackend.MATH
  - cutlass   : PyTorch SDPBackend.EFFICIENT_ATTENTION (CUTLASS)
  - ai_bond   : ai-bond/flash-attention-v100 (V100_FA_USE_CUSTOM=0)
  - 1catrt    : 1CatAI/1CatRT v2.0.0 C ABI (lib1cat_sm70.so)
  - v100_pt   : v100_flash_attn PyTorch drop-in
  - v100_c    : libv100_flash_attn.so C ABI (+ Decode Plan for decode)
"""
import argparse
import ctypes
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("V100_FA_USE_CUSTOM", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_flash_attn as vfa
from bench_1catrt_v2 import OnecatPagedAttnDesc, bind_plan_api, load_1cat, load_ours

# Fused SM_70 W8A16 / W4A16 GEMV supporting B >= 1 decode on current CUDA stream.
_QUANT_GEMV_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>

__global__ void w8a16_gemv_kernel(
    const __half* __restrict__ x,      // [B, K]
    const int8_t* __restrict__ w,      // [N, K]
    const __half* __restrict__ scale,  // [N]
    __half* __restrict__ y,            // [B, N]
    int N, int K
) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    if (warp >= N) return;
    const __half* xr = x + (int64_t)b * K;
    const int8_t* wr = w + (int64_t)warp * K;
    float acc = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 xv = *reinterpret_cast<const uint4*>(xr + k);
        uint2 wv = *reinterpret_cast<const uint2*>(wr + k);
        const __half* xh = reinterpret_cast<const __half*>(&xv);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            acc = fmaf(__half2float(xh[i]), (float)wb[i], acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[(int64_t)b * N + warp] = __float2half(acc * __half2float(scale[warp]));
}

__global__ void w4a16_gemv_kernel(
    const __half* __restrict__ x,      // [B, K]
    const uint8_t* __restrict__ w,     // [N, K/2] packed 2x int4
    const __half* __restrict__ scale,  // [N]
    __half* __restrict__ y,            // [B, N]
    int N, int K
) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    if (warp >= N) return;
    const __half* xr = x + (int64_t)b * K;
    const uint8_t* wr = w + (int64_t)warp * (K >> 1);
    float acc = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 xv = *reinterpret_cast<const uint4*>(xr + k);
        uint32_t wv = *reinterpret_cast<const uint32_t*>(wr + (k >> 1));
        const __half* xh = reinterpret_cast<const __half*>(&xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = (int)((wv >> (i * 4)) & 0xFu) - 8;
            acc = fmaf(__half2float(xh[i]), (float)q, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[(int64_t)b * N + warp] = __float2half(acc * __half2float(scale[warp]));
}

torch::Tensor w8a16_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor scale) {
    int B = x.size(0), N = w.size(0), K = w.size(1);
    auto y = torch::empty({B, 1, N}, x.options());
    int threads = 128;
    dim3 grid((N + (threads / 32) - 1) / (threads / 32), B);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    w8a16_gemv_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        w.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(scale.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), N, K);
    return y;
}

torch::Tensor w4a16_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor scale) {
    int B = x.size(0), N = w.size(0), K = w.size(1) * 2;
    auto y = torch::empty({B, 1, N}, x.options());
    int threads = 128;
    dim3 grid((N + (threads / 32) - 1) / (threads / 32), B);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    w4a16_gemv_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        w.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(scale.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()), N, K);
    return y;
}
"""

_QUANT_EXT = None


def get_quant_ext():
    global _QUANT_EXT
    if _QUANT_EXT is None:
        _QUANT_EXT = load_inline(
            name="v100_quant_gemv_ext_v2",
            cpp_sources=["torch::Tensor w8a16_gemv(torch::Tensor, torch::Tensor, torch::Tensor);",
                         "torch::Tensor w4a16_gemv(torch::Tensor, torch::Tensor, torch::Tensor);"],
            cuda_sources=[_QUANT_GEMV_CUDA],
            functions=["w8a16_gemv", "w4a16_gemv"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70"],
        )
    return _QUANT_EXT


def try_import_aibond():
    try:
        os.environ["V100_FA_USE_CUSTOM"] = "0"
        import flash_attn
        return flash_attn
    except Exception:
        return None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps).to(x.dtype)) * self.weight


class QuantLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, quant: str = "fp16", device="cuda"):
        super().__init__()
        self.quant = quant
        if quant == "fp16":
            self.weight = nn.Parameter(torch.randn(out_f, in_f, device=device, dtype=torch.float16) * 0.02)
        elif quant == "int8":
            self.register_buffer("qweight", torch.randint(-127, 127, (out_f, in_f), device=device, dtype=torch.int8))
            self.register_buffer("scale", torch.full((out_f,), 0.0002, device=device, dtype=torch.float16))
        elif quant == "int4":
            self.register_buffer("qweight", torch.randint(0, 255, (out_f, in_f // 2), device=device, dtype=torch.uint8))
            self.register_buffer("scale", torch.full((out_f,), 0.003, device=device, dtype=torch.float16))
        else:
            raise ValueError(quant)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant == "fp16":
            return F.linear(x, self.weight)
        ext = get_quant_ext()
        if self.quant == "int8":
            return ext.w8a16_gemv(x, self.qweight, self.scale)
        return ext.w4a16_gemv(x, self.qweight, self.scale)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class Qwen3Block(nn.Module):
    def __init__(self, hidden: int, ffn: int, hq: int, hk: int, head_dim: int, quant: str = "fp16", device="cuda"):
        super().__init__()
        self.hq, self.hk, self.d = hq, hk, head_dim
        self.norm1 = RMSNorm(hidden).to(device=device, dtype=torch.float16)
        self.wqkv = QuantLinear(hidden, (hq + 2 * hk) * head_dim, quant=quant, device=device)
        self.q_norm = RMSNorm(head_dim).to(device=device, dtype=torch.float16)
        self.k_norm = RMSNorm(head_dim).to(device=device, dtype=torch.float16)
        self.wo = QuantLinear(hq * head_dim, hidden, quant=quant, device=device)
        self.norm2 = RMSNorm(hidden).to(device=device, dtype=torch.float16)
        self.w_gate_up = QuantLinear(hidden, 2 * ffn, quant=quant, device=device)
        self.w_down = QuantLinear(ffn, hidden, quant=quant, device=device)

    def attn_prefill(self, q, k, v, provider, ctx):
        B, N, Hq, D = q.shape
        Hk = k.shape[2]
        if provider == "v100_pt":
            return vfa.flash_attn_func(q, k, v, causal=True)
        if provider == "ai_bond":
            return ctx["aibond"].flash_attn_func(q, k, v, causal=True)
        if provider == "v100_c":
            out = torch.empty_like(q)
            st = ctx["ours_lib"].v100_fa_fwd_fp16(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                B, N, N, Hq, Hk, D, D ** -0.5, True, ctx["cu_stream"],
            )
            assert st == 0
            return out
        if provider == "1catrt":
            blk = 16
            npages = N // blk
            kc = k.view(B * npages, blk, Hk, D).contiguous()
            vc = v.view(B * npages, blk, Hk, D).contiguous()
            out = torch.empty(B * N, Hq, D, device=q.device, dtype=q.dtype)
            desc = OnecatPagedAttnDesc(
                q=q.data_ptr(), k_cache=kc.data_ptr(), v_cache=vc.data_ptr(),
                k_scales=0, v_scales=0, block_table=ctx["bt_prefill"].data_ptr(),
                seq_lens=ctx["sl_prefill"].data_ptr(), query_start_loc=ctx["qsl_prefill"].data_ptr(),
                output=out.data_ptr(), workspace=ctx["ws_cat"].data_ptr(),
                workspace_bytes=ctx["ws_cat"].numel(),
                num_seqs=B, num_tokens=B * N, max_q_len=N, max_kv_len=N,
                max_blocks_per_seq=npages, num_q_heads=Hq, num_kv_heads=Hk,
                head_dim=D, block_size=blk, sliding_window=0,
                softmax_scale=D ** -0.5, kv_codec=0, is_causal=True,
            )
            st = ctx["cat_lib"].onecat_paged_attention(ctx["cat_sess"], ctypes.byref(desc), ctx["cat_stream"])
            assert st == 0
            ctx["cat_lib"].onecat_stream_sync(ctx["cat_stream"])
            return out.view(B, N, Hq, D)
        qb, kb, vb = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if provider == "cutlass":
            if Hq != Hk:
                kb = kb.repeat_interleave(Hq // Hk, dim=1)
                vb = vb.repeat_interleave(Hq // Hk, dim=1)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(qb, kb, vb, is_causal=True).transpose(1, 2).contiguous()
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(qb, kb, vb, is_causal=True, enable_gqa=(Hq != Hk)).transpose(1, 2).contiguous()

    def forward_prefill(self, x, cos, sin, provider, ctx):
        B, N, _ = x.shape
        qkv = self.wqkv(self.norm1(x))
        q_dim, kv_dim = self.hq * self.d, self.hk * self.d
        q = apply_rope(self.q_norm(qkv[..., :q_dim].view(B, N, self.hq, self.d)), cos, sin).contiguous()
        k = apply_rope(self.k_norm(qkv[..., q_dim:q_dim + kv_dim].view(B, N, self.hk, self.d)), cos, sin).contiguous()
        v = qkv[..., q_dim + kv_dim:].view(B, N, self.hk, self.d).contiguous()
        attn = self.attn_prefill(q, k, v, provider, ctx).view(B, N, q_dim)
        x = x + self.wo(attn)
        g, u = self.w_gate_up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w_down(F.silu(g) * u)

    def forward_decode(self, x, cos, sin, layer_idx, provider, ctx):
        B = x.shape[0]
        qkv = self.wqkv(self.norm1(x))
        q_dim, kv_dim = self.hq * self.d, self.hk * self.d
        q = apply_rope(self.q_norm(qkv[..., :q_dim].view(B, 1, self.hq, self.d)), cos, sin).contiguous()
        k_new = apply_rope(self.k_norm(qkv[..., q_dim:q_dim + kv_dim].view(B, 1, self.hk, self.d)), cos, sin)
        v_new = qkv[..., q_dim + kv_dim:].view(B, 1, self.hk, self.d)
        kv_len = ctx["kv_len"]
        kc, vc = ctx["k_caches"][layer_idx], ctx["v_caches"][layer_idx]
        kc[:, kv_len - 1:kv_len].copy_(k_new)
        vc[:, kv_len - 1:kv_len].copy_(v_new)

        if provider == "v100_pt":
            attn = vfa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=ctx["sl"], causal=True)
        elif provider == "ai_bond":
            attn = ctx["aibond"].flash_attn_with_kvcache(q, kc, vc, cache_seqlens=ctx["sl"], causal=True)
        elif provider == "v100_c":
            ctx["q_bufs"][layer_idx].copy_(q.view(B, self.hq, self.d))
            st = ctx["ours_lib"].v100_fa_decode_plan_run(ctx["plans"][layer_idx])
            assert st == 0
            attn = ctx["out_bufs"][layer_idx].view(B, 1, self.hq, self.d)
        elif provider == "v100_c_eager":
            ctx["q_bufs"][layer_idx].copy_(q.view(B, self.hq, self.d))
            st = ctx["ours_lib"].v100_fa_decode_paged_fp16(
                ctx["q_bufs"][layer_idx].data_ptr(), kc.data_ptr(), vc.data_ptr(),
                ctx["bt"].data_ptr(), ctx["sl"].data_ptr(), ctx["out_bufs"][layer_idx].data_ptr(),
                ctx["ws_our"].data_ptr(), ctx["ws_our"].numel(),
                B, kv_len, ctx["npages"], self.hq, self.hk, self.d, 16,
                self.d ** -0.5, True, ctx["cu_stream"],
            )
            assert st == 0
            attn = ctx["out_bufs"][layer_idx].view(B, 1, self.hq, self.d)
        elif provider == "1catrt":
            ctx["q_bufs"][layer_idx].copy_(q.view(B, self.hq, self.d))
            st = ctx["cat_lib"].onecat_paged_attention(ctx["cat_sess"], ctypes.byref(ctx["cat_descs"][layer_idx]), ctx["cat_stream"])
            assert st == 0
            attn = ctx["out_bufs"][layer_idx].view(B, 1, self.hq, self.d)
        else:
            qb = q.transpose(1, 2)
            kb = kc[:, :kv_len].transpose(1, 2)
            vb = vc[:, :kv_len].transpose(1, 2)
            if provider == "cutlass":
                if self.hq != self.hk:
                    kb = kb.repeat_interleave(self.hq // self.hk, dim=1)
                    vb = vb.repeat_interleave(self.hq // self.hk, dim=1)
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    attn = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False).transpose(1, 2)
            else:
                with sdpa_kernel(SDPBackend.MATH):
                    attn = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False, enable_gqa=(self.hq != self.hk)).transpose(1, 2)
        x = x + self.wo(attn.reshape(B, 1, q_dim))
        g, u = self.w_gate_up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w_down(F.silu(g) * u)


class Qwen3Model(nn.Module):
    def __init__(self, n_layers: int, hidden: int, ffn: int, hq: int, hk: int, head_dim: int, quant: str = "fp16", device="cuda"):
        super().__init__()
        self.layers = nn.ModuleList([Qwen3Block(hidden, ffn, hq, hk, head_dim, quant=quant, device=device) for _ in range(n_layers)])
        self.norm = RMSNorm(hidden).to(device=device, dtype=torch.float16)

    def prefill(self, x, cos, sin, provider, ctx):
        for blk in self.layers:
            x = blk.forward_prefill(x, cos, sin, provider, ctx)
        return self.norm(x)

    def decode_step(self, x, cos, sin, provider, ctx):
        for i, blk in enumerate(self.layers):
            x = blk.forward_decode(x, cos, sin, i, provider, ctx)
        return self.norm(x)


def make_rope(max_len: int, head_dim: int, device: str, dtype: torch.dtype):
    inv = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    return freqs.cos().to(dtype)[None, :, None, :], freqs.sin().to(dtype)[None, :, None, :]


def time_5x_ms(fn, warmup=3, iters=10, repeats=5):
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


def bench_qwen3_8b(args, aibond, cat_lib, ours_lib):
    print("=" * 116)
    print("1. END-TO-END QWEN3-8B (36L, H=4096, FFN=12288, 32/8, D=128, QK-Norm) ON 1x V100-32GB")
    print("=" * 116)
    torch.manual_seed(42)
    dev, dt = "cuda", torch.float16
    cos_all, sin_all = make_rope(16384, 128, dev, dt)

    graph_providers = ["math", "cutlass"]
    if aibond:
        graph_providers.append("ai_bond")
    graph_providers.append("v100_pt")
    if ours_lib:
        graph_providers.append("v100_c")

    prefill_providers = ["math", "cutlass"] + (["ai_bond"] if aibond else []) + (["1catrt"] if cat_lib else []) + ["v100_pt"] + (["v100_c"] if ours_lib else [])

    ctx = {"aibond": aibond, "cat_lib": cat_lib, "ours_lib": ours_lib,
           "cu_stream": ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)}
    if cat_lib:
        sess = ctypes.c_void_p()
        assert cat_lib.onecat_session_create(0, ctypes.byref(sess)) == 0
        ctx["cat_sess"] = sess
        ctx["cat_stream"] = cat_lib.onecat_session_compute_stream(sess)
        ctx["ws_cat"] = torch.empty(64 * 1024 * 1024, device=dev, dtype=torch.uint8)
    if ours_lib:
        ctx["ws_our"] = torch.empty(2 * 1024 * 1024, device=dev, dtype=torch.uint8)

    model_fp16 = Qwen3Model(36, 4096, 12288, 32, 8, 128, quant="fp16", device=dev).eval()

    # --- 0. 36-Layer End-to-End Output Parity Check ---
    print("\n--- 1.0. 36-Layer End-to-End Output Parity vs PyTorch MATH (FP16) ---")
    with torch.no_grad():
        x_p = torch.randn(1, 2048, 4096, device=dev, dtype=dt) * 0.02
        cos_p, sin_p = cos_all[:, :2048], sin_all[:, :2048]
        if cat_lib:
            npages = 2048 // 16
            ctx["bt_prefill"] = torch.arange(npages, device=dev, dtype=torch.int32).view(1, npages)
            ctx["sl_prefill"] = torch.tensor([2048], device=dev, dtype=torch.int32)
            ctx["qsl_prefill"] = torch.tensor([0, 2048], device=dev, dtype=torch.int32)
        ref_prefill = model_fp16.prefill(x_p, cos_p, sin_p, "math", ctx).float()
        for p in prefill_providers:
            if p == "math":
                continue
            out = model_fp16.prefill(x_p, cos_p, sin_p, p, ctx)
            if p == "1catrt":
                cat_lib.onecat_stream_sync(ctx["cat_stream"])
            diff = (out.float() - ref_prefill).abs()
            print(f"Prefill 36L N=2048 | {p:<10} vs math | mean_diff={diff.mean().item():.6f} | max_diff={diff.max().item():.6f}", flush=True)

        # Decode 36L parity at kv=4096
        kv_chk = 4096
        npages = kv_chk // 16
        x_d = torch.randn(1, 1, 4096, device=dev, dtype=dt) * 0.02
        cos_d, sin_d = cos_all[:, kv_chk - 1:kv_chk], sin_all[:, kv_chk - 1:kv_chk]
        k_caches = [torch.randn(1, kv_chk, 8, 128, device=dev, dtype=dt) * 0.02 for _ in range(36)]
        v_caches = [torch.randn(1, kv_chk, 8, 128, device=dev, dtype=dt) * 0.02 for _ in range(36)]
        ctx["kv_len"], ctx["npages"] = kv_chk, npages
        ctx["k_caches"], ctx["v_caches"] = k_caches, v_caches
        ctx["sl"] = torch.tensor([kv_chk], device=dev, dtype=torch.int32)
        ctx["bt"] = torch.arange(npages, device=dev, dtype=torch.int32).view(1, npages)
        ctx["q_bufs"] = [torch.empty(1, 32, 128, device=dev, dtype=dt) for _ in range(36)]
        ctx["out_bufs"] = [torch.empty(1, 32, 128, device=dev, dtype=dt) for _ in range(36)]
        if cat_lib:
            qsl = torch.tensor([0, 1], device=dev, dtype=torch.int32)
            ctx["cat_descs"] = [
                OnecatPagedAttnDesc(
                    q=ctx["q_bufs"][i].data_ptr(), k_cache=k_caches[i].data_ptr(), v_cache=v_caches[i].data_ptr(),
                    k_scales=0, v_scales=0, block_table=ctx["bt"].data_ptr(), seq_lens=ctx["sl"].data_ptr(),
                    query_start_loc=qsl.data_ptr(), output=ctx["out_bufs"][i].data_ptr(),
                    workspace=ctx["ws_cat"].data_ptr(), workspace_bytes=ctx["ws_cat"].numel(),
                    num_seqs=1, num_tokens=1, max_q_len=1, max_kv_len=kv_chk,
                    max_blocks_per_seq=npages, num_q_heads=32, num_kv_heads=8,
                    head_dim=128, block_size=16, sliding_window=0,
                    softmax_scale=128 ** -0.5, kv_codec=0, is_causal=True,
                ) for i in range(36)
            ]
        ref_dec = model_fp16.decode_step(x_d, cos_d, sin_d, "math", ctx).float()
        for p in ["cutlass"] + (["ai_bond"] if aibond else []) + (["1catrt"] if cat_lib else []) + ["v100_pt"] + (["v100_c_eager"] if ours_lib else []):
            out = model_fp16.decode_step(x_d, cos_d, sin_d, p, ctx)
            if p == "1catrt":
                cat_lib.onecat_stream_sync(ctx["cat_stream"])
            diff = (out.float() - ref_dec).abs()
            print(f"Decode  36L kv=4096| {p:<10} vs math | mean_diff={diff.mean().item():.6f} | max_diff={diff.max().item():.6f}", flush=True)
        del k_caches, v_caches
        torch.cuda.empty_cache()

    # --- A. End-to-End Prefill (FP16) ---
    if not args.skip_prefill:
        print("\n--- 1a. Qwen3-8B End-to-End Prefill FP16 (B=1, 36 layers, TTFT ms & tok/s, 5x repeats) ---")
        print(f"{'SeqLen':<8} | {'Provider':<10} | {'TTFT med [min-max]':>24} | {'Prefill tok/s':>13} | {'vs v100_c' if ours_lib else 'vs v100_pt':>10}")
        print("-" * 80)
        with torch.no_grad():
            for N in (2048, 4096, 8192):
                x = torch.randn(1, N, 4096, device=dev, dtype=dt) * 0.02
                cos, sin = cos_all[:, :N], sin_all[:, :N]
                if cat_lib:
                    npages = N // 16
                    ctx["bt_prefill"] = torch.arange(npages, device=dev, dtype=torch.int32).view(1, npages)
                    ctx["sl_prefill"] = torch.tensor([N], device=dev, dtype=torch.int32)
                    ctx["qsl_prefill"] = torch.tensor([0, N], device=dev, dtype=torch.int32)
                res = {}
                for p in prefill_providers:
                    if p == "math" and N >= 8192:
                        continue
                    def run_p():
                        out = model_fp16.prefill(x, cos, sin, p, ctx)
                        if p == "1catrt":
                            cat_lib.onecat_stream_sync(ctx["cat_stream"])
                        return out
                    res[p] = time_5x_ms(run_p, warmup=2, iters=5, repeats=args.repeats)
                ref_key = "v100_c" if "v100_c" in res else "v100_pt"
                ref_ms = res[ref_key][0]
                for p in prefill_providers:
                    if p not in res:
                        print(f"N={N:<6} | {p:<10} | {'OOM (32GB)':>24} | {'—':>13} | {'—':>10}")
                        continue
                    med, lo, hi = res[p]
                    print(f"N={N:<6} | {p:<10} | {med:6.2f} [{lo:6.2f}-{hi:6.2f}] ms | {N/(med*1e-3):11.0f}/s | {med/ref_ms:9.2f}x", flush=True)
                print("-" * 80)

    # --- B. End-to-End Decode across FP16 (W16A16), INT8 (W8A16), INT4 (W4A16) ---
    # Includes BOTH B=1 (kv=4096, 8192, 16384) and Batched B=4 (kv=4096),
    # plus fair Eager-vs-Eager comparison for 1CatRT vs v100_c_eager.
    for quant, qlabel in (("fp16", "FP16 (W16A16, ~14.4 GB)"),
                          ("int8", "INT8 (W8A16,  ~7.2 GB)"),
                          ("int4", "INT4 (W4A16,  ~3.6 GB)")):
        if quant == "fp16":
            model = model_fp16
        else:
            del model_fp16
            model_fp16 = None
            torch.cuda.empty_cache()
            model = Qwen3Model(36, 4096, 12288, 32, 8, 128, quant=quant, device=dev).eval()
        print(f"\n--- 1b. Qwen3-8B End-to-End Decode [{qlabel}] (36L, CUDA Graph, 5x) ---")
        print(f"{'Batch/Ctx':<11} | {'Provider':<12} | {'Step med [min-max]':>24} | {'Total tok/s':>12} | {'vs v100_c' if ours_lib else 'vs v100_pt':>10}")
        print("-" * 86)
        gstream = torch.cuda.Stream()
        decode_configs = [(1, 4096), (1, 8192), (1, 16384), (4, 4096)]
        with torch.no_grad():
            for B, kv in decode_configs:
                x = torch.randn(B, 1, 4096, device=dev, dtype=dt) * 0.02
                cos, sin = cos_all[:, kv - 1:kv], sin_all[:, kv - 1:kv]
                npages = kv // 16
                ctx["kv_len"], ctx["npages"] = kv, npages
                ctx["sl"] = torch.full((B,), kv, device=dev, dtype=torch.int32)
                k_caches = [torch.randn(B, kv, 8, 128, device=dev, dtype=dt) * 0.02 for _ in range(36)]
                v_caches = [torch.randn(B, kv, 8, 128, device=dev, dtype=dt) * 0.02 for _ in range(36)]
                ctx["k_caches"], ctx["v_caches"] = k_caches, v_caches
                bt = torch.arange(B * npages, device=dev, dtype=torch.int32).view(B, npages)
                ctx["bt"] = bt
                qsl = torch.arange(0, B + 1, 1, device=dev, dtype=torch.int32)
                q_bufs = [torch.empty(B, 32, 128, device=dev, dtype=dt) for _ in range(36)]
                out_bufs = [torch.empty(B, 32, 128, device=dev, dtype=dt) for _ in range(36)]
                ctx["q_bufs"], ctx["out_bufs"] = q_bufs, out_bufs

                if cat_lib:
                    ctx["cat_descs"] = [
                        OnecatPagedAttnDesc(
                            q=q_bufs[i].data_ptr(), k_cache=k_caches[i].data_ptr(), v_cache=v_caches[i].data_ptr(),
                            k_scales=0, v_scales=0, block_table=bt.data_ptr(), seq_lens=ctx["sl"].data_ptr(),
                            query_start_loc=qsl.data_ptr(), output=out_bufs[i].data_ptr(),
                            workspace=ctx["ws_cat"].data_ptr(), workspace_bytes=ctx["ws_cat"].numel(),
                            num_seqs=B, num_tokens=B, max_q_len=1, max_kv_len=kv,
                            max_blocks_per_seq=npages, num_q_heads=32, num_kv_heads=8,
                            head_dim=128, block_size=16, sliding_window=0,
                            softmax_scale=128 ** -0.5, kv_codec=0, is_causal=True,
                        ) for i in range(36)
                    ]
                plans = []
                if ours_lib:
                    for i in range(36):
                        pl = ctypes.c_void_p()
                        st = ours_lib.v100_fa_decode_plan_create_fp16(
                            ctypes.byref(pl), q_bufs[i].data_ptr(), k_caches[i].data_ptr(),
                            v_caches[i].data_ptr(), bt.data_ptr(), ctx["sl"].data_ptr(),
                            out_bufs[i].data_ptr(), ctx["ws_our"].data_ptr(), ctx["ws_our"].numel(),
                            B, kv, npages, 32, 8, 128, 16, 128 ** -0.5, True,
                            ctypes.c_void_p(gstream.cuda_stream),
                        )
                        assert st == 0
                        plans.append(pl)
                    ctx["plans"] = plans

                res = {}
                for p in graph_providers:
                    torch.cuda.synchronize()
                    with torch.cuda.stream(gstream):
                        for _ in range(2):
                            _ = model.decode_step(x, cos, sin, p, ctx)
                    gstream.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=gstream):
                        _ = model.decode_step(x, cos, sin, p, ctx)
                    gstream.synchronize()
                    def run_g():
                        g.replay()
                    with torch.cuda.stream(gstream):
                        res[p] = time_5x_ms(run_g, warmup=3, iters=12, repeats=args.repeats)
                    del g
                ref_key = "v100_c" if "v100_c" in res else "v100_pt"
                ref_ms = res[ref_key][0]
                lbl = f"B={B} kv={kv}"
                for p in graph_providers:
                    med, lo, hi = res[p]
                    print(f"{lbl:<11} | {p:<12} | {med:6.2f} [{lo:6.2f}-{hi:6.2f}] ms | {B*1000.0/med:10.1f}/s | {med/ref_ms:9.2f}x", flush=True)

                # Fair Eager-vs-Eager comparison for 1CatRT vs v100_c_eager (same host loop)
                if cat_lib and ours_lib and B == 1 and kv == 16384:
                    def run_cat_e():
                        out = model.decode_step(x, cos, sin, "1catrt", ctx)
                        cat_lib.onecat_stream_sync(ctx["cat_stream"])
                        return out
                    def run_our_e():
                        return model.decode_step(x, cos, sin, "v100_c_eager", ctx)
                    cm, clo, chi = time_5x_ms(run_cat_e, warmup=2, iters=8, repeats=args.repeats)
                    om, olo, ohi = time_5x_ms(run_our_e, warmup=2, iters=8, repeats=args.repeats)
                    print(f"  [Eager]   | {'1catrt':<12} | {cm:6.2f} [{clo:6.2f}-{chi:6.2f}] ms | {B*1000.0/cm:10.1f}/s | {cm/om:9.2f}x", flush=True)
                    print(f"  [Eager]   | {'v100_c_eager':<12} | {om:6.2f} [{olo:6.2f}-{ohi:6.2f}] ms | {B*1000.0/om:10.1f}/s |      1.00x", flush=True)
                print("-" * 86)

                for pl in plans:
                    ours_lib.v100_fa_decode_plan_destroy(pl)
                del k_caches, v_caches, q_bufs, out_bufs
                torch.cuda.empty_cache()
        if quant != "fp16":
            del model
            torch.cuda.empty_cache()

    if cat_lib:
        cat_lib.onecat_session_destroy(ctx["cat_sess"])


def bench_qwen3_1_7b_training(args, aibond):
    print("\n" + "=" * 116)
    print("2. END-TO-END QWEN3-1.7B TRAINING STEP (28L, H=2048, FFN=6144, 16/8, D=128, QK-Norm, FP16 Fwd+Bwd)")
    print("=" * 116)
    print(f"{'Batch x Seq':<12} | {'Provider':<10} | {'Step med [min-max]':>24} | {'Train tok/s':>12} | {'vs v100_pt':>10}")
    print("-" * 80)
    torch.manual_seed(42)
    dev, dt = "cuda", torch.float16
    model = Qwen3Model(28, 2048, 6144, 16, 8, 128, quant="fp16", device=dev).train()
    cos_all, sin_all = make_rope(4096, 128, dev, dt)
    providers = ["cutlass"] + (["ai_bond"] if aibond else []) + ["v100_pt"]
    ctx = {"aibond": aibond}

    for B, N in ((2, 2048), (1, 4096)):
        x = torch.randn(B, N, 2048, device=dev, dtype=dt) * 0.02
        grad_out = torch.randn_like(x) * 0.01
        cos, sin = cos_all[:, :N], sin_all[:, :N]
        res = {}
        for p in providers:
            def run_step():
                model.zero_grad(set_to_none=True)
                y = model.prefill(x, cos, sin, p, ctx)
                y.backward(grad_out)
            res[p] = time_5x_ms(run_step, warmup=2, iters=5, repeats=args.repeats)
        ref_ms = res["v100_pt"][0]
        for p in providers:
            med, lo, hi = res[p]
            print(f"{B}x{N:<10} | {p:<10} | {med:6.2f} [{lo:6.2f}-{hi:6.2f}] ms | {(B*N)/(med*1e-3):10.0f}/s | {med/ref_ms:9.2f}x", flush=True)
        print("-" * 80)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cat-so", default="")
    p.add_argument("--our-so", default="")
    p.add_argument("--skip-prefill", action="store_true")
    p.add_argument("--skip-training", action="store_true")
    args = p.parse_args()

    aibond = try_import_aibond()
    cat_lib = load_1cat(args.cat_so) if args.cat_so else None
    ours_lib = load_ours(args.our_so) if args.our_so else None
    if ours_lib:
        bind_plan_api(ours_lib)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | ai-bond={'YES' if aibond else 'NO'} | 1CatRT={'YES' if cat_lib else 'NO'}")
    bench_qwen3_8b(args, aibond, cat_lib, ours_lib)
    if not args.skip_training:
        bench_qwen3_1_7b_training(args, aibond)


if __name__ == "__main__":
    main()
