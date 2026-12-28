#include <torch/extension.h>
#include <torch/csrc/autograd/custom_function.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "v100_flash_attn_api.h"
#include <cmath>
#include <climits>
#include <cstdlib>
#include <charconv>
#include <cstring>
#include <tuple>
#include <vector>

static int pad_head_dim(int D) {
    if (D <= 32) return 32;
    if (D <= 64) return 64;
    if (D <= 128) return 128;
    return 256;
}

static bool is_supported_dim(int D) {
    return (D == 32 || D == 64 || D == 128 || D == 256 ||
            (D > 64 && D < 128 && (D % 8 == 0)) ||
            (D > 128 && D < 256 && (D % 8 == 0)));
}

#ifndef V100_FA_BUILD_BWD
#define V100_FA_BUILD_BWD 1
#endif

#ifndef V100_FA_BUILD_MLA
#define V100_FA_BUILD_MLA 1
#endif

// Default decode scratch budget is 0 B unless set at build time
// (V100_FA_DECODE_SPLITK=1 or V100_FA_DECODE_SPLIT_BYTES) or runtime (V100_FA_SPLIT_BYTES).
#ifndef V100_FA_DECODE_SPLITK
#define V100_FA_DECODE_SPLITK 0
#endif

#ifndef V100_FA_DECODE_SPLIT_BYTES
#define V100_FA_DECODE_SPLIT_BYTES 0ULL
#endif

static int clamp_splits_to_budget(const v100_fa::FlashAttnFwdParams& p, int splits, uint64_t budget) {
    uint64_t rows = uint64_t(p.B) * p.H_q * p.N_q;
    while (splits > 1) {
        // Account for independent allocator rounding of the two tensors.
        uint64_t bytes = rows * splits * sizeof(float);
        uint64_t out = (bytes * pad_head_dim(p.D) + 511) & ~uint64_t(511);
        uint64_t lse = (bytes + 511) & ~uint64_t(511);
        if (out + lse <= budget) break;
        --splits;
    }
    return splits;
}

static int auto_splits(const v100_fa::FlashAttnFwdParams& p) {
    const char* cap = std::getenv("V100_FA_SPLIT_BYTES");
    if (cap) {
        uint64_t budget = 0;
        const char* end = cap + std::strlen(cap);
        auto parsed = std::from_chars(cap, end, budget);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return 1;
        return clamp_splits_to_budget(p, v100_fa::get_flash_decoding_splits(p, p.N_kv), budget);
    }
#if V100_FA_DECODE_SPLITK
    int splits = v100_fa::get_flash_decoding_splits(p, p.N_kv);
    if constexpr (V100_FA_DECODE_SPLIT_BYTES > 0ULL) {
        return clamp_splits_to_budget(p, splits, uint64_t(V100_FA_DECODE_SPLIT_BYTES));
    }
    return splits;
#elif V100_FA_DECODE_SPLIT_BYTES > 0ULL
    return clamp_splits_to_budget(
        p, v100_fa::get_flash_decoding_splits(p, p.N_kv), uint64_t(V100_FA_DECODE_SPLIT_BYTES));
#else
    return 1;
#endif
}

static void run_decode(const v100_fa::FlashAttnFwdParams& p, const torch::Tensor& q,
                       int splits, cudaStream_t stream) {
    torch::Tensor scratch;
    float* o_ptr = nullptr;
    float* lse_ptr = nullptr;
    if (splits > 1) {
        int64_t rows = int64_t(p.B) * p.H_q * p.N_q * splits;
        int64_t o_elems = rows * pad_head_dim(p.D);
        // Align LSE offset to 64 floats (256 bytes) in one single allocation.
        int64_t lse_off = (o_elems + 63) & ~int64_t(63);
        scratch = torch::empty({lse_off + rows}, q.options().dtype(torch::kFloat32));
        o_ptr = scratch.data_ptr<float>();
        lse_ptr = o_ptr + lse_off;
    }
    auto err = v100_fa::run_flash_decoding_sm70(p, o_ptr, lse_ptr, splits, stream);
    TORCH_CHECK(err == cudaSuccess, "V100 decode failed: ", cudaGetErrorString(err));
}

// Append returns new lengths. Keep the caller's cache_seqlens unchanged.
static torch::Tensor append_kv(torch::Tensor kc, torch::Tensor vc,
        torch::Tensor k, torch::Tensor v, torch::Tensor lengths,
        c10::optional<torch::Tensor> table) {
    TORCH_CHECK(k.is_cuda() && k.dim() == 4 && kc.dim() == 4 &&
                k.sizes() == v.sizes() && kc.sizes() == vc.sizes() &&
                k.size(2) == kc.size(2) && k.size(3) == kc.size(3), "Invalid KV append shapes");
    const c10::cuda::CUDAGuard guard(k.device());
    for (const auto& t : {k,v,kc,vc}) {
        TORCH_CHECK(t.device() == k.device() && t.scalar_type() == torch::kFloat16 &&
                    t.stride(3) == 1, "Append needs FP16 on one device, contiguous last dimension");
    }
    TORCH_CHECK(lengths.device() == k.device() && lengths.dim() == 1 &&
                lengths.numel() == k.size(0) && k.size(0) > 0 && k.size(0) <= 65535 &&
                kc.size(1) > 0 && k.size(1) <= INT_MAX && kc.size(0) <= INT_MAX &&
                k.size(2) > 0 && k.size(3) > 0 && k.size(2) <= INT_MAX / k.size(3),
                "Invalid append lengths or dimensions");
    auto lens = lengths.to(torch::kInt32).contiguous();
    if (!k.size(1)) return lens;
    auto updated = torch::empty_like(lens);
    v100_fa::CacheAppendParams a{};
    torch::Tensor bt;
    int64_t pages = 1;
    if (table.has_value()) {
        TORCH_CHECK(table->device() == k.device() && table->dim() == 2 &&
                    table->size(0) == k.size(0), "Invalid block_table");
        bt = table->to(torch::kInt32).contiguous();
        a.table = bt.data_ptr<int32_t>();
        pages = bt.size(1);
    } else {
        TORCH_CHECK(k.size(0) == kc.size(0), "Batch mismatch in KV append");
    }
    TORCH_CHECK(pages > 0 && kc.size(1) <= INT_MAX / pages &&
                k.size(1) <= pages * kc.size(1), "Invalid KV capacity");
    a.k = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
    a.v = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
    a.kc = reinterpret_cast<__half*>(kc.data_ptr<at::Half>());
    a.vc = reinterpret_cast<__half*>(vc.data_ptr<at::Half>());
    a.lengths = lens.data_ptr<int32_t>();
    a.updated = updated.data_ptr<int32_t>();
    a.batches = k.size(0); a.count = k.size(1); a.heads = k.size(2); a.dim = k.size(3);
    a.pages = kc.size(0); a.page_size = kc.size(1); a.capacity = pages * kc.size(1);
    for (int i = 0; i < 3; ++i) {
        a.k_stride[i] = k.stride(i); a.v_stride[i] = v.stride(i);
        a.kc_stride[i] = kc.stride(i); a.vc_stride[i] = vc.stride(i);
    }
    auto err = v100_fa::append_cache(a, at::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(err == cudaSuccess, "KV append failed: ", cudaGetErrorString(err));
    return updated;
}

static inline torch::Tensor ensure_i32_contig(const torch::Tensor& t) {
    if (t.scalar_type() == torch::kInt32 && t.is_contiguous()) return t;
    return t.to(torch::kInt32).contiguous();
}

static inline void bind_s_aux_and_prefix_lens(
    v100_fa::FlashAttnFwdParams& p,
    const torch::Tensor& q,
    const c10::optional<torch::Tensor>& s_aux_,
    const c10::optional<torch::Tensor>& prefix_lens_,
    torch::Tensor& s_aux_c,
    torch::Tensor& prefix_c
) {
    if (s_aux_.has_value() && s_aux_->defined()) {
        TORCH_CHECK(s_aux_->is_cuda() && s_aux_->device() == q.device() &&
                    s_aux_->dim() == 1 && s_aux_->size(0) == p.H_q,
                    "s_aux must be a 1D CUDA tensor of shape [H_q]");
        s_aux_c = (s_aux_->scalar_type() == torch::kFloat32 && s_aux_->is_contiguous())
                      ? *s_aux_
                      : s_aux_->to(torch::kFloat32).contiguous();
        p.s_aux = s_aux_c.data_ptr<float>();
    }
    if (prefix_lens_.has_value() && prefix_lens_->defined()) {
        TORCH_CHECK(prefix_lens_->is_cuda() && prefix_lens_->device() == q.device() &&
                    prefix_lens_->dim() == 1 && prefix_lens_->size(0) >= p.B,
                    "prefix_lens must be a 1D CUDA int32 tensor of shape [B]");
        prefix_c = ensure_i32_contig(*prefix_lens_);
        p.prefix_lens = prefix_c.data_ptr<int32_t>();
    }
}

static inline bool is_fp8_kv_dtype(torch::ScalarType dt) {
    return dt == torch::kFloat8_e4m3fn || dt == torch::kByte;
}

static inline bool is_quant_kv_dtype(torch::ScalarType dt) {
    return dt == torch::kInt8 || is_fp8_kv_dtype(dt);
}

// Dense forward (BHSD or BSHD) with optional Split-K decode dispatch.
std::tuple<torch::Tensor, torch::Tensor> v100_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    double softmax_scale,
    bool is_causal,
    bool layout_bshd,
    int window_size_left,
    int window_size_right,
    double softcap,
    c10::optional<torch::Tensor> alibi_slopes_,
    double dropout_p,
    int64_t philox_seed,
    int64_t philox_offset,
    bool return_lse,
    int num_splits_override,
    c10::optional<torch::Tensor> s_aux_ = c10::nullopt,
    c10::optional<torch::Tensor> prefix_lens_ = c10::nullopt
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat16 &&
                k.scalar_type() == torch::kFloat16 &&
                v.scalar_type() == torch::kFloat16, "FP16 required");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "4D tensors required");
    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1, "Last dim must be contiguous");

    const c10::cuda::CUDAGuard device_guard(q.device());

    v100_fa::FlashAttnFwdParams p{};
    if (!layout_bshd) {
        p.B = q.size(0); p.H_q = q.size(1); p.N_q = q.size(2); p.D = q.size(3);
        p.H_kv = k.size(1); p.N_kv = k.size(2);
        p.q_stride_b = q.stride(0); p.q_stride_h = q.stride(1); p.q_stride_n = q.stride(2);
        p.k_stride_b = k.stride(0); p.k_stride_h = k.stride(1); p.k_stride_n = k.stride(2);
        p.v_stride_b = v.stride(0); p.v_stride_h = v.stride(1); p.v_stride_n = v.stride(2);
    } else {
        p.B = q.size(0); p.N_q = q.size(1); p.H_q = q.size(2); p.D = q.size(3);
        p.N_kv = k.size(1); p.H_kv = k.size(2);
        p.q_stride_b = q.stride(0); p.q_stride_n = q.stride(1); p.q_stride_h = q.stride(2);
        p.k_stride_b = k.stride(0); p.k_stride_n = k.stride(1); p.k_stride_h = k.stride(2);
        p.v_stride_b = v.stride(0); p.v_stride_n = v.stride(1); p.v_stride_h = v.stride(2);
    }
    TORCH_CHECK(is_supported_dim(p.D), "Unsupported head_dim: ", p.D);
    TORCH_CHECK(p.H_kv > 0 && p.H_q % p.H_kv == 0, "H_q must be divisible by H_kv");

    torch::Tensor out = torch::empty_like(q);
    p.Q = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
    p.K = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
    p.V = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
    p.O = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    p.o_stride_b = out.stride(0);
    p.o_stride_h = layout_bshd ? out.stride(2) : out.stride(1);
    p.o_stride_n = layout_bshd ? out.stride(1) : out.stride(2);

    torch::Tensor lse;
    if (return_lse) {
        lse = torch::empty({p.B, p.H_q, p.N_q}, q.options().dtype(torch::kFloat32));
        p.L = lse.data_ptr<float>();
        p.l_stride_b = lse.stride(0); p.l_stride_h = lse.stride(1); p.l_stride_n = lse.stride(2);
    } else {
        lse = torch::empty({0}, q.options().dtype(torch::kFloat32));
        p.L = nullptr;
    }

    p.softmax_scale = (softmax_scale > 0.0) ? (float)softmax_scale : (1.0f / std::sqrt((float)p.D));
    p.softmax_scale_log2 = p.softmax_scale * 1.4426950408889634f;
    p.is_causal = is_causal;
    p.causal_bottom_right = layout_bshd; // BSHD (FA2/xF) = bottom-right, BHSD (PyTorch SDPA) = top-left
    p.window_size_left = window_size_left;
    p.window_size_right = window_size_right;
    p.softcap = (float)softcap;

    torch::Tensor alibi_c, s_aux_c, prefix_c;
    if (alibi_slopes_.has_value() && alibi_slopes_->defined()) {
        alibi_c = alibi_slopes_->to(torch::kFloat32).contiguous();
        p.alibi_slopes = alibi_c.data_ptr<float>();
        p.alibi_stride_b = (alibi_c.dim() == 2) ? alibi_c.stride(0) : 0;
    }
    bind_s_aux_and_prefix_lens(p, q, s_aux_, prefix_lens_, s_aux_c, prefix_c);

    p.dropout_p = (float)dropout_p;
    p.rp_dropout = (dropout_p > 0.0) ? (1.0f / (1.0f - (float)dropout_p)) : 1.0f;
    p.philox_seed = (uint64_t)philox_seed;
    p.philox_offset = (uint64_t)philox_offset;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // Auto-dispatch FlashDecoding Split-K for decode (N_q <= 16, N_kv >= 128, no dropout)
    bool use_decode = (p.N_q <= 16 && p.N_kv >= 128 && p.dropout_p == 0.0f && num_splits_override != 1);
    if (num_splits_override > 1 && p.dropout_p == 0.0f) use_decode = true;

    cudaError_t err;
    if (use_decode) {
        int num_splits = (num_splits_override > 0)
                             ? std::min(64, num_splits_override)
                             : auto_splits(p);
        run_decode(p, q, num_splits, stream);
        return {out, lse};
    }

    err = v100_fa::run_flash_attn_fwd_sm70(p, stream);
    TORCH_CHECK(err == cudaSuccess, "v100_flash_attn_fwd CUDA error: ", cudaGetErrorString(err));
    return {out, lse};
}

static inline void bind_quant_kv_scales(
    v100_fa::FlashAttnFwdParams& p,
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const c10::optional<torch::Tensor>& k_scale_,
    const c10::optional<torch::Tensor>& v_scale_
) {
    const auto dt = k_cache.scalar_type();
    TORCH_CHECK(v_cache.scalar_type() == dt, "v_cache dtype must match k_cache dtype");
    TORCH_CHECK(p.block_table != nullptr, "Quantized KV-cache requires block_table");
    TORCH_CHECK(p.D == 64 || p.D == 128 || p.D == 256, "Quantized KV-cache supports head_dim 64, 128 or 256, got ", p.D);
    TORCH_CHECK(k_scale_.has_value() && k_scale_->defined() && v_scale_.has_value() && v_scale_->defined(),
                "k_scale and v_scale are required for quantized KV-cache");
    const auto& ks = *k_scale_;
    const auto& vs = *v_scale_;
    TORCH_CHECK(ks.is_cuda() && vs.is_cuda() && ks.device() == q.device() && vs.device() == q.device(),
                "k_scale and v_scale must be on the same CUDA device as q");
    TORCH_CHECK(ks.scalar_type() == torch::kFloat32 && vs.scalar_type() == torch::kFloat32,
                "k_scale and v_scale must be float32");
    p.K = reinterpret_cast<const __half*>(k_cache.data_ptr());
    p.V = reinterpret_cast<const __half*>(v_cache.data_ptr());
    p.k_scales = ks.data_ptr<float>();
    p.v_scales = vs.data_ptr<float>();

    if (dt == torch::kInt8) {
        TORCH_CHECK(ks.dim() == 3 && vs.dim() == 3 &&
                    ks.size(0) == k_cache.size(0) && ks.size(1) == k_cache.size(1) && ks.size(2) == k_cache.size(2) &&
                    vs.sizes() == ks.sizes(),
                    "INT8 k_scale and v_scale must have shape [num_blocks, block_size, num_kv_heads]");
        p.kv_dtype = int(v100_fa::KVDtype::INT8_PTH);
        p.k_scale_stride_block = ks.stride(0);
        p.k_scale_stride_n     = ks.stride(1);
        p.k_scale_stride_h     = ks.stride(2);
        p.v_scale_stride_block = vs.stride(0);
        p.v_scale_stride_n     = vs.stride(1);
        p.v_scale_stride_h     = vs.stride(2);
    } else {
        // Software FP8 E4M3FN: per-tensor ([1] or 0D) or per-head ([H_kv]).
        const int64_t H_kv = k_cache.size(2);
        auto set_fp8_strides = [&](const torch::Tensor& s, int64_t& sb, int64_t& sn, int64_t& sh) {
            if (s.dim() == 0 || (s.dim() == 1 && s.size(0) == 1)) {
                sb = 0; sn = 0; sh = 0;
            } else if (s.dim() == 1 && s.size(0) == H_kv) {
                sb = 0; sn = 0; sh = s.stride(0);
            } else {
                TORCH_CHECK(false, "FP8 k_scale/v_scale must be scalar, [1], or [H_kv]");
            }
        };
        p.kv_dtype = int(v100_fa::KVDtype::FP8_E4M3);
        set_fp8_strides(ks, p.k_scale_stride_block, p.k_scale_stride_n, p.k_scale_stride_h);
        set_fp8_strides(vs, p.v_scale_stride_block, p.v_scale_stride_n, p.v_scale_stride_h);
    }
}

// Device-side prep for FULL CUDA Graph persistent varlen (1 CTA, zero host sync).
void v100_varlen_graph_prep(
    const torch::Tensor& cu_seqlens_q,
    c10::optional<torch::Tensor> num_seqs_,
    torch::Tensor cu_m_blocks_out,
    torch::Tensor total_tiles_out,
    torch::Tensor tile_counters,
    int num_heads,
    int block_m
) {
    TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.scalar_type() == torch::kInt32 &&
                cu_seqlens_q.is_contiguous() && cu_seqlens_q.dim() == 1 && cu_seqlens_q.size(0) >= 2,
                "cu_seqlens_q must be contiguous CUDA int32 1D [max_B + 1]");
    const c10::cuda::CUDAGuard device_guard(cu_seqlens_q.device());
    int max_B = (int)cu_seqlens_q.size(0) - 1;
    TORCH_CHECK(cu_m_blocks_out.is_cuda() && cu_m_blocks_out.scalar_type() == torch::kInt32 &&
                cu_m_blocks_out.is_contiguous() && cu_m_blocks_out.numel() >= max_B + 1,
                "cu_m_blocks_out must be contiguous CUDA int32 [>= max_B + 1]");
    TORCH_CHECK(total_tiles_out.is_cuda() && total_tiles_out.scalar_type() == torch::kInt32 &&
                total_tiles_out.is_contiguous() && total_tiles_out.numel() >= 1,
                "total_tiles_out must be contiguous CUDA int32 [>= 1]");
    TORCH_CHECK(tile_counters.is_cuda() && tile_counters.scalar_type() == torch::kInt32 &&
                tile_counters.is_contiguous() && tile_counters.numel() >= 1,
                "tile_counters must be contiguous CUDA int32 [>= 1]");
    TORCH_CHECK(num_heads > 0 && block_m > 0, "Invalid num_heads or block_m");

    const int32_t* ns_ptr = nullptr;
    if (num_seqs_.has_value() && num_seqs_->defined()) {
        TORCH_CHECK(num_seqs_->is_cuda() && num_seqs_->scalar_type() == torch::kInt32 &&
                    num_seqs_->is_contiguous() && num_seqs_->numel() >= 1,
                    "num_seqs must be contiguous CUDA int32 [>= 1]");
        ns_ptr = num_seqs_->data_ptr<int32_t>();
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = v100_fa::run_varlen_graph_prep_sm70(
        cu_seqlens_q.data_ptr<int32_t>(),
        ns_ptr,
        cu_m_blocks_out.data_ptr<int32_t>(),
        total_tiles_out.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(tile_counters.data_ptr<int32_t>()),
        (int)tile_counters.numel(),
        max_B,
        num_heads,
        block_m,
        stream
    );
    TORCH_CHECK(err == cudaSuccess, "v100_varlen_graph_prep CUDA error: ", cudaGetErrorString(err));
}

// Varlen forward: Q [total_q, H_q, D], K/V contiguous [total_k, H_kv, D] or paged [num_blocks, block_size, H_kv, D].
std::tuple<torch::Tensor, torch::Tensor> v100_varlen_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& cu_seqlens_q,
    c10::optional<torch::Tensor> cu_seqlens_k_,
    int max_seqlen_q,
    int max_seqlen_k,
    double softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    double softcap,
    c10::optional<torch::Tensor> alibi_slopes_,
    double dropout_p,
    int64_t philox_seed,
    int64_t philox_offset,
    bool return_lse,
    c10::optional<torch::Tensor> block_table_ = c10::nullopt,
    c10::optional<torch::Tensor> seqused_k_ = c10::nullopt,
    c10::optional<torch::Tensor> k_scale_ = c10::nullopt,
    c10::optional<torch::Tensor> v_scale_ = c10::nullopt,
    c10::optional<torch::Tensor> graph_cu_m_blocks_ = c10::nullopt,
    c10::optional<torch::Tensor> graph_total_tiles_ = c10::nullopt,
    c10::optional<torch::Tensor> graph_tile_counter_ = c10::nullopt,
    c10::optional<torch::Tensor> graph_num_seqs_ = c10::nullopt,
    c10::optional<torch::Tensor> s_aux_ = c10::nullopt,
    c10::optional<torch::Tensor> prefix_lens_ = c10::nullopt
) {
    const bool is_paged = block_table_.has_value() && block_table_->defined();
    TORCH_CHECK(q.dim() == 3 && q.stride(2) == 1 && q.is_cuda() && q.scalar_type() == torch::kHalf,
                "Varlen Q expects CUDA FP16 3D [total_q, H_q, D] with contiguous last dim");
    const c10::cuda::CUDAGuard device_guard(q.device());

    torch::Tensor cu_q = ensure_i32_contig(cu_seqlens_q);
    TORCH_CHECK(cu_q.is_cuda() && cu_q.device() == q.device() && cu_q.dim() == 1 && cu_q.size(0) >= 2,
                "Invalid cu_seqlens_q");
    int B = cu_q.size(0) - 1;
    int H_q = q.size(1), D = q.size(2);
    TORCH_CHECK(is_supported_dim(D), "Unsupported head_dim: ", D);

    torch::Tensor out = torch::empty_like(q);
    v100_fa::FlashAttnFwdParams p{};
    p.Q = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
    p.O = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    p.B = B; p.H_q = H_q; p.N_q = max_seqlen_q; p.N_kv = max_seqlen_k; p.D = D;
    p.q_stride_n = q.stride(0); p.q_stride_h = q.stride(1);
    p.o_stride_n = out.stride(0); p.o_stride_h = out.stride(1);
    p.cu_seqlens_q = cu_q.data_ptr<int32_t>();
    p.total_q = (int)q.size(0);

    torch::Tensor cu_k, bt_c, sk_c;
    if (is_paged) {
        TORCH_CHECK(k.dim() == 4 && v.dim() == 4 && k.sizes() == v.sizes() &&
                    k.is_cuda() && v.is_cuda() && k.device() == q.device() && v.device() == q.device() &&
                    k.stride(3) == 1 && v.stride(3) == 1 && k.size(3) == D && k.size(1) > 0,
                    "Paged varlen K/V expect 4D [num_blocks, block_size, H_kv, D] with contiguous last dim");
        int H_kv = k.size(2);
        TORCH_CHECK(H_kv > 0 && H_q % H_kv == 0, "Invalid varlen KV heads");
        p.H_kv = H_kv;

        bt_c = ensure_i32_contig(*block_table_);
        TORCH_CHECK(bt_c.is_cuda() && bt_c.device() == q.device() && bt_c.dim() == 2 &&
                    bt_c.size(0) >= B && bt_c.size(1) > 0, "Invalid block_table");
        p.block_table = bt_c.data_ptr<int32_t>();
        p.block_table_stride_b = bt_c.stride(0);
        p.page_block_size = k.size(1);
        p.k_stride_block = k.stride(0); p.k_stride_n = k.stride(1); p.k_stride_h = k.stride(2);
        p.v_stride_block = v.stride(0); p.v_stride_n = v.stride(1); p.v_stride_h = v.stride(2);
        p.total_k = 0;

        bool has_seqused = seqused_k_.has_value() && seqused_k_->defined();
        bool has_cu_k    = cu_seqlens_k_.has_value() && cu_seqlens_k_->defined();
        TORCH_CHECK(has_seqused || has_cu_k, "Paged varlen requires seqused_k or cu_seqlens_k");
        if (has_seqused) {
            sk_c = ensure_i32_contig(*seqused_k_);
            TORCH_CHECK(sk_c.is_cuda() && sk_c.device() == q.device() && sk_c.numel() >= B, "Invalid seqused_k");
            p.cache_seqlens = sk_c.data_ptr<int32_t>();
        }
        if (has_cu_k) {
            cu_k = ensure_i32_contig(*cu_seqlens_k_);
            TORCH_CHECK(cu_k.is_cuda() && cu_k.device() == q.device() && cu_k.size(0) >= B + 1, "Invalid cu_seqlens_k");
            p.cu_seqlens_k = cu_k.data_ptr<int32_t>();
        }
        if (is_quant_kv_dtype(k.scalar_type())) {
            bind_quant_kv_scales(p, q, k, v, k_scale_, v_scale_);
        } else {
            TORCH_CHECK(k.scalar_type() == torch::kHalf && v.scalar_type() == torch::kHalf,
                        "Paged varlen K/V must be float16, int8, float8_e4m3fn, or uint8");
            p.K = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
            p.V = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
        }
    } else {
        TORCH_CHECK(k.dim() == 3 && v.dim() == 3 && k.stride(2) == 1 && v.stride(2) == 1 &&
                    k.is_cuda() && v.is_cuda() && k.device() == q.device() && v.device() == q.device() &&
                    k.scalar_type() == torch::kHalf && v.scalar_type() == torch::kHalf,
                    "Contiguous varlen expects CUDA FP16 3D [total, H, D]");
        TORCH_CHECK(cu_seqlens_k_.has_value() && cu_seqlens_k_->defined(), "cu_seqlens_k required");
        cu_k = ensure_i32_contig(*cu_seqlens_k_);
        int H_kv = k.size(1);
        TORCH_CHECK(H_kv > 0 && H_q % H_kv == 0 && k.sizes() == v.sizes() && k.size(2) == D,
                    "Invalid varlen KV shapes");
        p.H_kv = H_kv;
        p.K = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
        p.V = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
        p.k_stride_n = k.stride(0); p.k_stride_h = k.stride(1);
        p.v_stride_n = v.stride(0); p.v_stride_h = v.stride(1);
        p.cu_seqlens_k = cu_k.data_ptr<int32_t>();
        p.total_k = (int)k.size(0);
    }

    torch::Tensor lse;
    if (return_lse) {
        lse = torch::empty({q.size(0), H_q}, q.options().dtype(torch::kFloat32));
        p.L = lse.data_ptr<float>();
        p.l_stride_n = lse.stride(0); p.l_stride_h = lse.stride(1);
    } else {
        lse = torch::empty({0}, q.options().dtype(torch::kFloat32));
        p.L = nullptr;
    }

    p.softmax_scale = (softmax_scale > 0.0) ? (float)softmax_scale : (1.0f / std::sqrt((float)D));
    p.softmax_scale_log2 = p.softmax_scale * 1.4426950408889634f;
    p.is_causal = is_causal;
    p.causal_bottom_right = true;
    p.window_size_left = window_size_left;
    p.window_size_right = window_size_right;
    p.softcap = (float)softcap;

    torch::Tensor alibi_c, s_aux_c, prefix_c;
    if (alibi_slopes_.has_value() && alibi_slopes_->defined()) {
        alibi_c = alibi_slopes_->to(torch::kFloat32).contiguous();
        p.alibi_slopes = alibi_c.data_ptr<float>();
        p.alibi_stride_b = (alibi_c.dim() == 2) ? alibi_c.stride(0) : 0;
    }
    bind_s_aux_and_prefix_lens(p, q, s_aux_, prefix_lens_, s_aux_c, prefix_c);
    p.dropout_p = (float)dropout_p;
    p.rp_dropout = (dropout_p > 0.0) ? (1.0f / (1.0f - (float)dropout_p)) : 1.0f;
    p.philox_seed = (uint64_t)philox_seed;
    p.philox_offset = (uint64_t)philox_offset;

    if (graph_cu_m_blocks_.has_value() && graph_cu_m_blocks_->defined()) {
        TORCH_CHECK(graph_total_tiles_.has_value() && graph_total_tiles_->defined() &&
                    graph_tile_counter_.has_value() && graph_tile_counter_->defined(),
                    "Graph-safe varlen requires graph_cu_m_blocks, graph_total_tiles, and graph_tile_counter");
        TORCH_CHECK(D == 64 || D == 128 || D == 256, "Graph-safe varlen supports head_dim 64, 128 or 256");
        TORCH_CHECK(graph_cu_m_blocks_->is_cuda() && graph_cu_m_blocks_->scalar_type() == torch::kInt32 &&
                    graph_cu_m_blocks_->is_contiguous() && graph_cu_m_blocks_->numel() >= B + 1,
                    "Invalid graph_cu_m_blocks");
        TORCH_CHECK(graph_total_tiles_->is_cuda() && graph_total_tiles_->scalar_type() == torch::kInt32 &&
                    graph_total_tiles_->is_contiguous() && graph_total_tiles_->numel() >= 1,
                    "Invalid graph_total_tiles");
        TORCH_CHECK(graph_tile_counter_->is_cuda() && graph_tile_counter_->scalar_type() == torch::kInt32 &&
                    graph_tile_counter_->is_contiguous() && graph_tile_counter_->numel() >= 1,
                    "Invalid graph_tile_counter");
        p.graph_cu_m_blocks  = graph_cu_m_blocks_->data_ptr<int32_t>();
        p.graph_total_tiles  = graph_total_tiles_->data_ptr<int32_t>();
        p.graph_tile_counter = reinterpret_cast<uint32_t*>(graph_tile_counter_->data_ptr<int32_t>());
        if (graph_num_seqs_.has_value() && graph_num_seqs_->defined()) {
            TORCH_CHECK(graph_num_seqs_->is_cuda() && graph_num_seqs_->scalar_type() == torch::kInt32 &&
                        graph_num_seqs_->is_contiguous() && graph_num_seqs_->numel() >= 1,
                        "Invalid graph_num_seqs");
            p.graph_num_seqs = graph_num_seqs_->data_ptr<int32_t>();
        }
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = v100_fa::run_flash_attn_fwd_sm70(p, stream);
    TORCH_CHECK(err == cudaSuccess, "v100_varlen_fwd CUDA error: ", cudaGetErrorString(err));
    return {out, lse};
}

// KV-cache forward (contiguous [B, max_len, H_kv, D] or paged [num_blocks, page, H_kv, D]).
std::tuple<torch::Tensor, torch::Tensor> v100_kvcache_append_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    c10::optional<torch::Tensor> cache_seqlens_,
    c10::optional<torch::Tensor> block_table_,
    double softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    double softcap,
    c10::optional<torch::Tensor> alibi_slopes_,
    bool return_lse,
    int num_splits_override,
    c10::optional<torch::Tensor> k, c10::optional<torch::Tensor> v,
    c10::optional<torch::Tensor> k_scale_ = c10::nullopt,
    c10::optional<torch::Tensor> v_scale_ = c10::nullopt,
    c10::optional<torch::Tensor> s_aux_ = c10::nullopt,
    c10::optional<torch::Tensor> prefix_lens_ = c10::nullopt
) {
    TORCH_CHECK(q.dim() == 4 && k_cache.dim() == 4 && v_cache.dim() == 4, "4D tensors required");
    const c10::cuda::CUDAGuard device_guard(q.device());

    int B = q.size(0), N_q = q.size(1), H_q = q.size(2), D = q.size(3);
    int H_kv = k_cache.size(2);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kHalf &&
                q.device() == k_cache.device() && q.device() == v_cache.device() &&
                k_cache.sizes() == v_cache.sizes() && k_cache.size(3) == D &&
                H_kv > 0 && H_q > 0 && H_q % H_kv == 0 && B > 0 && N_q > 0 &&
                q.stride(3) == 1 && k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
                "Invalid KV cache dimensions, strides or device");
    TORCH_CHECK(is_supported_dim(D), "Unsupported head_dim: ", D);

    torch::Tensor out = torch::empty_like(q);
    v100_fa::FlashAttnFwdParams p{};
    p.Q = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
    p.O = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    p.B = B; p.H_q = H_q; p.H_kv = H_kv; p.N_q = N_q; p.D = D;
    p.q_stride_b = q.stride(0); p.q_stride_n = q.stride(1); p.q_stride_h = q.stride(2);
    p.o_stride_b = out.stride(0); p.o_stride_n = out.stride(1); p.o_stride_h = out.stride(2);

    torch::Tensor bt_c, csl_c;
    bool is_paged = block_table_.has_value() && block_table_->defined();
    if (is_paged) {
        TORCH_CHECK(block_table_->device() == q.device() && block_table_->dim() == 2 &&
                    block_table_->size(0) >= B && block_table_->size(1) > 0 &&
                    k_cache.size(1) > 0 && k_cache.size(1) <= INT_MAX / block_table_->size(1),
                    "Invalid block_table dimensions");
        bt_c = ensure_i32_contig(*block_table_);
        p.block_table = bt_c.data_ptr<int32_t>();
        p.block_table_stride_b = bt_c.stride(0);
        p.page_block_size = k_cache.size(1);
        p.k_stride_block = k_cache.stride(0); p.k_stride_n = k_cache.stride(1); p.k_stride_h = k_cache.stride(2);
        p.v_stride_block = v_cache.stride(0); p.v_stride_n = v_cache.stride(1); p.v_stride_h = v_cache.stride(2);
        p.N_kv = bt_c.size(1) * p.page_block_size;
    } else {
        TORCH_CHECK(k_cache.size(0) == B, "Invalid KV batch");
        p.k_stride_b = k_cache.stride(0); p.k_stride_n = k_cache.stride(1); p.k_stride_h = k_cache.stride(2);
        p.v_stride_b = v_cache.stride(0); p.v_stride_n = v_cache.stride(1); p.v_stride_h = v_cache.stride(2);
        p.N_kv = k_cache.size(1);
    }

    if (is_quant_kv_dtype(k_cache.scalar_type())) {
        TORCH_CHECK(!k.has_value() && !v.has_value(), "In-place append not supported for quantized KV-cache");
        bind_quant_kv_scales(p, q, k_cache, v_cache, k_scale_, v_scale_);
    } else {
        TORCH_CHECK(k_cache.scalar_type() == torch::kHalf && v_cache.scalar_type() == torch::kHalf,
                    "KV-cache must be float16, int8, float8_e4m3fn, or uint8");
        p.K = reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>());
        p.V = reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>());
    }

    if (cache_seqlens_.has_value() && cache_seqlens_->defined()) {
        TORCH_CHECK(cache_seqlens_->device() == q.device() && cache_seqlens_->numel() >= B,
                    "Invalid cache_seqlens");
        csl_c = ensure_i32_contig(*cache_seqlens_);
        p.cache_seqlens = csl_c.data_ptr<int32_t>();
    }

    torch::Tensor lse;
    if (return_lse) {
        lse = torch::empty({B, H_q, N_q}, q.options().dtype(torch::kFloat32));
        p.L = lse.data_ptr<float>();
        p.l_stride_b = lse.stride(0); p.l_stride_h = lse.stride(1); p.l_stride_n = lse.stride(2);
    } else {
        lse = torch::empty({0}, q.options().dtype(torch::kFloat32));
        p.L = nullptr;
    }

    p.softmax_scale = (softmax_scale > 0.0) ? (float)softmax_scale : (1.0f / std::sqrt((float)D));
    p.softmax_scale_log2 = p.softmax_scale * 1.4426950408889634f;
    p.is_causal = is_causal;
    p.causal_bottom_right = true;
    p.window_size_left = window_size_left;
    p.window_size_right = window_size_right;
    p.softcap = (float)softcap;

    torch::Tensor alibi_c, s_aux_c, prefix_c;
    if (alibi_slopes_.has_value() && alibi_slopes_->defined()) {
        alibi_c = alibi_slopes_->to(torch::kFloat32).contiguous();
        p.alibi_slopes = alibi_c.data_ptr<float>();
        p.alibi_stride_b = (alibi_c.dim() == 2) ? alibi_c.stride(0) : 0;
    }
    bind_s_aux_and_prefix_lens(p, q, s_aux_, prefix_lens_, s_aux_c, prefix_c);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (k.has_value() || v.has_value()) {
        TORCH_CHECK(k && v && p.cache_seqlens && N_q == 1 && k->dim() == 4 &&
                    k->sizes() == v->sizes() && k->size(0) == B && k->size(1) == 1 &&
                    k->size(2) == H_kv && k->size(3) == D && k->stride(3) == 1 && v->stride(3) == 1 &&
                    k->device() == q.device() && v->device() == q.device() && num_splits_override == 0,
                    "Invalid one-token append");
        v100_fa::CacheAppendParams a{};
        a.k = reinterpret_cast<const __half*>(k->data_ptr<at::Half>());
        a.v = reinterpret_cast<const __half*>(v->data_ptr<at::Half>());
        a.kc = reinterpret_cast<__half*>(k_cache.data_ptr<at::Half>());
        a.vc = reinterpret_cast<__half*>(v_cache.data_ptr<at::Half>());
        a.pages = k_cache.size(0);
        a.kc_stride[0] = k_cache.stride(0);
        a.vc_stride[0] = v_cache.stride(0);
        for (int i : {0, 2}) {
            a.k_stride[i] = k->stride(i);
            a.v_stride[i] = v->stride(i);
        }
        auto err = v100_fa::decode_append_one(p, a, stream);
        TORCH_CHECK(err == cudaSuccess, "V100 decode append failed: ", cudaGetErrorString(err));
        return {out, lse};
    }

    // Auto FlashDecoding Split-K for decode (N_q <= 16)
    if ((N_q <= 16 && num_splits_override != 1) || num_splits_override > 1) {
        int num_splits = (num_splits_override > 0)
                             ? std::min(64, num_splits_override)
                             : auto_splits(p);
        run_decode(p, q, num_splits, stream);
        return {out, lse};
    }

    cudaError_t err = v100_fa::run_flash_attn_fwd_sm70(p, stream);
    TORCH_CHECK(err == cudaSuccess, "v100_kvcache_fwd CUDA error: ", cudaGetErrorString(err));
    return {out, lse};
}

std::tuple<torch::Tensor, torch::Tensor> v100_kvcache_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    c10::optional<torch::Tensor> cache_seqlens_,
    c10::optional<torch::Tensor> block_table_,
    double softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    double softcap,
    c10::optional<torch::Tensor> alibi_slopes_,
    bool return_lse,
    int num_splits_override,
    c10::optional<torch::Tensor> k_scale_ = c10::nullopt,
    c10::optional<torch::Tensor> v_scale_ = c10::nullopt,
    c10::optional<torch::Tensor> s_aux_ = c10::nullopt,
    c10::optional<torch::Tensor> prefix_lens_ = c10::nullopt
) {
    return v100_kvcache_append_fwd(q,k_cache,v_cache,cache_seqlens_,block_table_,softmax_scale,
        is_causal,window_size_left,window_size_right,softcap,alibi_slopes_,return_lse,
        num_splits_override,c10::nullopt,c10::nullopt,k_scale_,v_scale_,s_aux_,prefix_lens_);
}

// Dense backward (BHSD or BSHD).
template<bool FUSED>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v100_bwd(
    const torch::Tensor& dout,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& out,
    const torch::Tensor& lse,
    double softmax_scale,
    bool is_causal,
    bool layout_bshd,
    int window_size_left,
    int window_size_right,
    double softcap,
    c10::optional<torch::Tensor> alibi_slopes_,
    double dropout_p,
    int64_t philox_seed,
    int64_t philox_offset
) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    // Packed gradients have exactly the source strides. Keep the standard
    // allocation policy for expanded, sliced and otherwise irregular views.
    auto allocate = [](const at::Tensor& x) {
        if (x.is_non_overlapping_and_dense() && !x.has_names())
            return at::empty_strided(x.sizes(), x.strides(), x.options());
        return at::empty_like(x);
    };
    at::Tensor dq = allocate(q);
    at::Tensor dk = allocate(k);
    at::Tensor dv = allocate(v);
    at::Tensor delta = allocate(lse);

    v100_fa::FlashAttnBwdParams p{};
    if (!layout_bshd) {
        p.B = q.size(0); p.H_q = q.size(1); p.N_q = q.size(2); p.D = q.size(3);
        p.H_kv = k.size(1); p.N_kv = k.size(2);
        p.q_stride_b = q.stride(0); p.q_stride_h = q.stride(1); p.q_stride_n = q.stride(2);
        p.k_stride_b = k.stride(0); p.k_stride_h = k.stride(1); p.k_stride_n = k.stride(2);
        p.v_stride_b = v.stride(0); p.v_stride_h = v.stride(1); p.v_stride_n = v.stride(2);
        p.o_stride_b = out.stride(0); p.o_stride_h = out.stride(1); p.o_stride_n = out.stride(2);
        p.do_stride_b = dout.stride(0); p.do_stride_h = dout.stride(1); p.do_stride_n = dout.stride(2);
        p.dq_stride_b = dq.stride(0); p.dq_stride_h = dq.stride(1); p.dq_stride_n = dq.stride(2);
        p.dk_stride_b = dk.stride(0); p.dk_stride_h = dk.stride(1); p.dk_stride_n = dk.stride(2);
        p.dv_stride_b = dv.stride(0); p.dv_stride_h = dv.stride(1); p.dv_stride_n = dv.stride(2);
    } else {
        p.B = q.size(0); p.N_q = q.size(1); p.H_q = q.size(2); p.D = q.size(3);
        p.N_kv = k.size(1); p.H_kv = k.size(2);
        p.q_stride_b = q.stride(0); p.q_stride_n = q.stride(1); p.q_stride_h = q.stride(2);
        p.k_stride_b = k.stride(0); p.k_stride_n = k.stride(1); p.k_stride_h = k.stride(2);
        p.v_stride_b = v.stride(0); p.v_stride_n = v.stride(1); p.v_stride_h = v.stride(2);
        p.o_stride_b = out.stride(0); p.o_stride_n = out.stride(1); p.o_stride_h = out.stride(2);
        p.do_stride_b = dout.stride(0); p.do_stride_n = dout.stride(1); p.do_stride_h = dout.stride(2);
        p.dq_stride_b = dq.stride(0); p.dq_stride_n = dq.stride(1); p.dq_stride_h = dq.stride(2);
        p.dk_stride_b = dk.stride(0); p.dk_stride_n = dk.stride(1); p.dk_stride_h = dk.stride(2);
        p.dv_stride_b = dv.stride(0); p.dv_stride_n = dv.stride(1); p.dv_stride_h = dv.stride(2);
    }

    p.Q  = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
    p.K  = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
    p.V  = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
    p.O  = reinterpret_cast<const __half*>(out.data_ptr<at::Half>());
    p.dO = reinterpret_cast<const __half*>(dout.data_ptr<at::Half>());
    p.L  = lse.data_ptr<float>();
    p.Delta = delta.data_ptr<float>();
    p.dQ = reinterpret_cast<__half*>(dq.data_ptr<at::Half>());
    p.dK = reinterpret_cast<__half*>(dk.data_ptr<at::Half>());
    p.dV = reinterpret_cast<__half*>(dv.data_ptr<at::Half>());
    p.l_stride_b = lse.stride(0); p.l_stride_h = lse.stride(1); p.l_stride_n = lse.stride(2);

    p.softmax_scale = (softmax_scale > 0.0) ? (float)softmax_scale : (1.0f / std::sqrt((float)p.D));
    p.is_causal = is_causal;
    p.causal_bottom_right = layout_bshd;
    p.window_size_left = window_size_left;
    p.window_size_right = window_size_right;
    p.softcap = (float)softcap;

    torch::Tensor alibi_c;
    if (alibi_slopes_.has_value() && alibi_slopes_->defined()) {
        alibi_c = alibi_slopes_->to(torch::kFloat32).contiguous();
        p.alibi_slopes = alibi_c.data_ptr<float>();
        p.alibi_stride_b = (alibi_c.dim() == 2) ? alibi_c.stride(0) : 0;
    }
    p.dropout_p = (float)dropout_p;
    p.rp_dropout = (dropout_p > 0.0) ? (1.0f / (1.0f - (float)dropout_p)) : 1.0f;
    p.philox_seed = (uint64_t)philox_seed;
    p.philox_offset = (uint64_t)philox_offset;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
#if V100_FA_BUILD_BWD
    cudaError_t err = FUSED ? v100_fa::run_fused_bwd_sm70(p, stream)
                            : v100_fa::run_flash_attn_bwd_sm70(p, stream);
    TORCH_CHECK(err == cudaSuccess, "v100_flash_attn_bwd CUDA error: ", cudaGetErrorString(err));
    return {dq, dk, dv};
#else
    (void)stream;
    TORCH_CHECK(false, "Backward pass disabled at build time (V100_FA_BUILD_BWD=0)");
    return {dq, dk, dv};
#endif
}

// Varlen backward.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v100_varlen_bwd(
    const torch::Tensor& dout,
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& out,
    const torch::Tensor& lse,
    const torch::Tensor& cu_seqlens_q,
    const torch::Tensor& cu_seqlens_k,
    int max_seqlen_q,
    int max_seqlen_k,
    double softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    double softcap,
    c10::optional<torch::Tensor> alibi_slopes_,
    double dropout_p,
    int64_t philox_seed,
    int64_t philox_offset
) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto cu_q = cu_seqlens_q.to(torch::kInt32).contiguous();
    auto cu_k = cu_seqlens_k.to(torch::kInt32).contiguous();
    auto dq = torch::empty_like(q);
    auto dk = torch::empty_like(k);
    auto dv = torch::empty_like(v);
    auto delta = torch::empty_like(lse);

    v100_fa::FlashAttnBwdParams p{};
    p.B = cu_q.size(0) - 1;
    p.H_q = q.size(1); p.H_kv = k.size(1); p.D = q.size(2);
    p.N_q = max_seqlen_q; p.N_kv = max_seqlen_k;
    p.Q  = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
    p.K  = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
    p.V  = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
    p.O  = reinterpret_cast<const __half*>(out.data_ptr<at::Half>());
    p.dO = reinterpret_cast<const __half*>(dout.data_ptr<at::Half>());
    p.L  = lse.data_ptr<float>();
    p.Delta = delta.data_ptr<float>();
    p.dQ = reinterpret_cast<__half*>(dq.data_ptr<at::Half>());
    p.dK = reinterpret_cast<__half*>(dk.data_ptr<at::Half>());
    p.dV = reinterpret_cast<__half*>(dv.data_ptr<at::Half>());

    p.q_stride_n = q.stride(0); p.q_stride_h = q.stride(1);
    p.k_stride_n = k.stride(0); p.k_stride_h = k.stride(1);
    p.v_stride_n = v.stride(0); p.v_stride_h = v.stride(1);
    p.o_stride_n = out.stride(0); p.o_stride_h = out.stride(1);
    p.do_stride_n = dout.stride(0); p.do_stride_h = dout.stride(1);
    p.dq_stride_n = dq.stride(0); p.dq_stride_h = dq.stride(1);
    p.dk_stride_n = dk.stride(0); p.dk_stride_h = dk.stride(1);
    p.dv_stride_n = dv.stride(0); p.dv_stride_h = dv.stride(1);
    p.l_stride_n = lse.stride(0); p.l_stride_h = lse.stride(1);
    p.cu_seqlens_q = cu_q.data_ptr<int32_t>();
    p.cu_seqlens_k = cu_k.data_ptr<int32_t>();

    p.softmax_scale = (softmax_scale > 0.0) ? (float)softmax_scale : (1.0f / std::sqrt((float)p.D));
    p.is_causal = is_causal;
    p.causal_bottom_right = true;
    p.window_size_left = window_size_left;
    p.window_size_right = window_size_right;
    p.softcap = (float)softcap;

    torch::Tensor alibi_c;
    if (alibi_slopes_.has_value() && alibi_slopes_->defined()) {
        alibi_c = alibi_slopes_->to(torch::kFloat32).contiguous();
        p.alibi_slopes = alibi_c.data_ptr<float>();
        p.alibi_stride_b = (alibi_c.dim() == 2) ? alibi_c.stride(0) : 0;
    }
    p.dropout_p = (float)dropout_p;
    p.rp_dropout = (dropout_p > 0.0) ? (1.0f / (1.0f - (float)dropout_p)) : 1.0f;
    p.philox_seed = (uint64_t)philox_seed;
    p.philox_offset = (uint64_t)philox_offset;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
#if V100_FA_BUILD_BWD
    cudaError_t err = v100_fa::run_flash_attn_bwd_sm70(p, stream);
    TORCH_CHECK(err == cudaSuccess, "v100_varlen_bwd CUDA error: ", cudaGetErrorString(err));
    return {dq, dk, dv};
#else
    (void)stream;
    TORCH_CHECK(false, "Backward pass disabled at build time (V100_FA_BUILD_BWD=0)");
    return {dq, dk, dv};
#endif
}

// Keep the ordinary dense training step on the C++ autograd engine.
// Only the output is differentiable. Save LSE internally and avoid a
// Python callback, an auxiliary return value and its placeholder gradient.
class DenseAttention : public torch::autograd::Function<DenseAttention> {
    using Context = torch::autograd::AutogradContext;
    using Variables = torch::autograd::variable_list;

public:
    static torch::Tensor forward(Context* ctx, const torch::Tensor& q, const torch::Tensor& k,
                                 const torch::Tensor& v, double scale, bool causal, bool bshd) {
        auto [out, lse] = v100_fwd(q,k,v,scale,causal,bshd,-1,-1,0.0,c10::nullopt,0.0,0,0,true,0);
        ctx->save_for_backward({q,k,v,out,lse});
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["causal"] = causal;
        ctx->saved_data["bshd"] = bshd;
        return out;
    }

    static Variables backward(Context* ctx, Variables grads) {
        auto xs = ctx->get_saved_variables();
        auto dy = grads[0].stride(-1) == 1 ? grads[0] : grads[0].contiguous();
        auto [dq,dk,dv] = v100_bwd<false>(
            dy,xs[0],xs[1],xs[2],xs[3],xs[4],ctx->saved_data["scale"].toDouble(),
            ctx->saved_data["causal"].toBool(),ctx->saved_data["bshd"].toBool(),
            -1,-1,0.0,c10::nullopt,0.0,0,0);
        return {dq,dk,dv,{},{},{}};
    }
};

static torch::Tensor dense_train(const torch::Tensor& q, const torch::Tensor& k,
                                 const torch::Tensor& v, double scale, bool causal, bool bshd) {
    return DenseAttention::apply(q,k,v,scale,causal,bshd);
}

// Asymmetric MLA Prefill (D_QK=192, D_V=128): dense BSHD [B, N, H, D] or varlen [total, H, D].
std::tuple<torch::Tensor, torch::Tensor> v100_mla_prefill(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    double softmax_scale,
    bool is_causal,
    bool return_lse,
    c10::optional<torch::Tensor> cu_seqlens_q_ = c10::nullopt,
    c10::optional<torch::Tensor> cu_seqlens_k_ = c10::nullopt,
    int max_seqlen_q = 0,
    int max_seqlen_k = 0
) {
#if V100_FA_BUILD_MLA
    const bool is_varlen = cu_seqlens_q_.has_value() && cu_seqlens_q_->defined();
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() &&
                q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf && v.scalar_type() == torch::kHalf,
                "MLA prefill expects CUDA FP16 Q, K, V");
    const c10::cuda::CUDAGuard device_guard(q.device());

    v100_fa::MLAPrefillParams p{};
    torch::Tensor out, lse, cu_q, cu_k;
    if (is_varlen) {
        TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 &&
                    q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 &&
                    q.size(2) == 192 && k.size(2) == 192 && v.size(2) == 128 &&
                    k.size(0) == v.size(0) && k.size(1) == v.size(1) &&
                    cu_seqlens_k_.has_value() && cu_seqlens_k_->defined(),
                    "Varlen MLA prefill expects 3D [total, H, 192/192/128] and cu_seqlens_q/k");
        cu_q = ensure_i32_contig(*cu_seqlens_q_);
        cu_k = ensure_i32_contig(*cu_seqlens_k_);
        p.B = cu_q.size(0) - 1;
        p.H_q = q.size(1); p.H_kv = k.size(1);
        p.N_q = max_seqlen_q; p.N_kv = max_seqlen_k;
        p.D_qk = 192; p.D_v = 128;
        out = torch::empty({q.size(0), p.H_q, 128}, q.options());
        p.q_stride_n = q.stride(0); p.q_stride_h = q.stride(1);
        p.k_stride_n = k.stride(0); p.k_stride_h = k.stride(1);
        p.v_stride_n = v.stride(0); p.v_stride_h = v.stride(1);
        p.o_stride_n = out.stride(0); p.o_stride_h = out.stride(1);
        p.cu_seqlens_q = cu_q.data_ptr<int32_t>();
        p.cu_seqlens_k = cu_k.data_ptr<int32_t>();
        if (return_lse) {
            lse = torch::empty({q.size(0), p.H_q}, q.options().dtype(torch::kFloat32));
            p.L = lse.data_ptr<float>();
            p.l_stride_n = lse.stride(0); p.l_stride_h = lse.stride(1);
        } else {
            lse = torch::empty({0}, q.options().dtype(torch::kFloat32));
        }
    } else {
        TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 &&
                    q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1 &&
                    q.size(3) == 192 && k.size(3) == 192 && v.size(3) == 128 &&
                    q.size(0) == k.size(0) && k.size(0) == v.size(0) &&
                    k.size(1) == v.size(1) && k.size(2) == v.size(2),
                    "Dense MLA prefill expects 4D BSHD [B, N, H, 192/192/128]");
        p.B = q.size(0); p.N_q = q.size(1); p.H_q = q.size(2);
        p.N_kv = k.size(1); p.H_kv = k.size(2);
        p.D_qk = 192; p.D_v = 128;
        out = torch::empty({p.B, p.N_q, p.H_q, 128}, q.options());
        p.q_stride_b = q.stride(0); p.q_stride_n = q.stride(1); p.q_stride_h = q.stride(2);
        p.k_stride_b = k.stride(0); p.k_stride_n = k.stride(1); p.k_stride_h = k.stride(2);
        p.v_stride_b = v.stride(0); p.v_stride_n = v.stride(1); p.v_stride_h = v.stride(2);
        p.o_stride_b = out.stride(0); p.o_stride_n = out.stride(1); p.o_stride_h = out.stride(2);
        if (return_lse) {
            lse = torch::empty({p.B, p.H_q, p.N_q}, q.options().dtype(torch::kFloat32));
            p.L = lse.data_ptr<float>();
            p.l_stride_b = lse.stride(0); p.l_stride_h = lse.stride(1); p.l_stride_n = lse.stride(2);
        } else {
            lse = torch::empty({0}, q.options().dtype(torch::kFloat32));
        }
    }
    TORCH_CHECK(p.H_kv > 0 && p.H_q % p.H_kv == 0, "H_q must be divisible by H_kv");
    p.Q = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
    p.K = reinterpret_cast<const __half*>(k.data_ptr<at::Half>());
    p.V = reinterpret_cast<const __half*>(v.data_ptr<at::Half>());
    p.O = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    p.softmax_scale = (softmax_scale > 0.0) ? (float)softmax_scale : (1.0f / std::sqrt(192.0f));
    p.is_causal = is_causal;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = v100_fa::run_mla_prefill_sm70(p, stream);
    TORCH_CHECK(err == cudaSuccess, "v100_mla_prefill CUDA error: ", cudaGetErrorString(err));
    return {out, lse};
#else
    TORCH_CHECK(false, "MLA kernels disabled at build time (V100_FA_BUILD_MLA=0)");
    return {torch::empty({0}), torch::empty({0})};
#endif
}

// Absorbed MLA Decode (D_QK=576=512+64, D_V=512, H_kv=1 MQA, paged KV-cache).
std::tuple<torch::Tensor, torch::Tensor> v100_mla_decode(
    const torch::Tensor& q_nope,
    const torch::Tensor& q_pe,
    const torch::Tensor& kv_c_cache,
    const torch::Tensor& k_pe_cache,
    const torch::Tensor& block_table,
    const torch::Tensor& cache_seqlens,
    double softmax_scale,
    bool return_lse,
    int num_splits_override
) {
#if V100_FA_BUILD_MLA
    TORCH_CHECK(q_nope.is_cuda() && q_pe.is_cuda() && kv_c_cache.is_cuda() && k_pe_cache.is_cuda() &&
                q_nope.scalar_type() == torch::kHalf && q_pe.scalar_type() == torch::kHalf &&
                kv_c_cache.scalar_type() == torch::kHalf && k_pe_cache.scalar_type() == torch::kHalf,
                "MLA decode expects CUDA FP16 tensors");
    TORCH_CHECK(q_nope.dim() == 3 && q_pe.dim() == 3 &&
                q_nope.size(0) == q_pe.size(0) && q_nope.size(1) == q_pe.size(1) &&
                q_nope.size(2) == 512 && q_pe.size(2) == 64 &&
                q_nope.stride(2) == 1 && q_pe.stride(2) == 1,
                "MLA decode expects q_nope [B, H_q, 512] and q_pe [B, H_q, 64]");
    TORCH_CHECK(kv_c_cache.dim() == 3 && k_pe_cache.dim() == 3 &&
                kv_c_cache.size(0) == k_pe_cache.size(0) && kv_c_cache.size(1) == k_pe_cache.size(1) &&
                kv_c_cache.size(2) == 512 && k_pe_cache.size(2) == 64 &&
                kv_c_cache.stride(2) == 1 && k_pe_cache.stride(2) == 1,
                "MLA decode expects kv_c_cache [blocks, page, 512] and k_pe_cache [blocks, page, 64]");
    const c10::cuda::CUDAGuard device_guard(q_nope.device());

    int B = q_nope.size(0), H_q = q_nope.size(1);
    auto bt = ensure_i32_contig(block_table);
    auto csl = ensure_i32_contig(cache_seqlens);
    TORCH_CHECK(bt.dim() == 2 && bt.size(0) >= B && csl.numel() >= B, "Invalid block_table or cache_seqlens");

    torch::Tensor out = torch::empty({B, H_q, 512}, q_nope.options());
    torch::Tensor lse = return_lse
        ? torch::empty({B, H_q}, q_nope.options().dtype(torch::kFloat32))
        : torch::empty({0}, q_nope.options().dtype(torch::kFloat32));

    v100_fa::MLADecodeParams p{};
    p.Q_nope = reinterpret_cast<const __half*>(q_nope.data_ptr<at::Half>());
    p.Q_pe   = reinterpret_cast<const __half*>(q_pe.data_ptr<at::Half>());
    p.KV_c_cache = reinterpret_cast<const __half*>(kv_c_cache.data_ptr<at::Half>());
    p.K_pe_cache = reinterpret_cast<const __half*>(k_pe_cache.data_ptr<at::Half>());
    p.O = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    p.L = return_lse ? lse.data_ptr<float>() : nullptr;
    p.block_table = bt.data_ptr<int32_t>();
    p.cache_seqlens = csl.data_ptr<int32_t>();
    p.B = B; p.H_q = H_q; p.D_nope = 512; p.D_pe = 64;
    p.page_block_size = kv_c_cache.size(1);
    p.block_table_stride_b = bt.stride(0);
    p.qn_stride_b = q_nope.stride(0); p.qn_stride_h = q_nope.stride(1);
    p.qp_stride_b = q_pe.stride(0);   p.qp_stride_h = q_pe.stride(1);
    p.kvc_stride_block = kv_c_cache.stride(0); p.kvc_stride_n = kv_c_cache.stride(1);
    p.kpe_stride_block = k_pe_cache.stride(0); p.kpe_stride_n = k_pe_cache.stride(1);
    p.o_stride_b = out.stride(0); p.o_stride_h = out.stride(1);
    p.softmax_scale = (softmax_scale > 0.0) ? (float)softmax_scale : (1.0f / std::sqrt(192.0f));

    int num_splits = num_splits_override;
    if (num_splits <= 0) {
        int base_ctas = B * ((H_q + 15) / 16);
        int max_kv_cap = (int)(bt.size(1) * p.page_block_size);
        int max_useful = std::max(1, max_kv_cap / 64);
        num_splits = std::min(32, std::min(max_useful, std::max(1, (80 + base_ctas - 1) / base_ctas)));
    }
    num_splits = std::max(1, std::min(64, num_splits));

    torch::Tensor scratch;
    float* o_part = nullptr;
    float* lse_part = nullptr;
    if (num_splits > 1) {
        int64_t rows = (int64_t)B * H_q * num_splits;
        int64_t o_elems = rows * 512;
        int64_t lse_off = (o_elems + 63) & ~int64_t(63);
        scratch = torch::empty({lse_off + rows}, q_nope.options().dtype(torch::kFloat32));
        o_part = scratch.data_ptr<float>();
        lse_part = o_part + lse_off;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = v100_fa::run_mla_decode_sm70(p, o_part, lse_part, num_splits, stream);
    TORCH_CHECK(err == cudaSuccess, "v100_mla_decode CUDA error: ", cudaGetErrorString(err));
    return {out, lse};
#else
    TORCH_CHECK(false, "MLA kernels disabled at build time (V100_FA_BUILD_MLA=0)");
    return {torch::empty({0}), torch::empty({0})};
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dense_train", &dense_train, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("kvcache_append_fwd", &v100_kvcache_append_fwd,
          pybind11::arg("q"), pybind11::arg("k_cache"), pybind11::arg("v_cache"),
          pybind11::arg("cache_seqlens"), pybind11::arg("block_table"),
          pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
          pybind11::arg("window_size_left"), pybind11::arg("window_size_right"),
          pybind11::arg("softcap"), pybind11::arg("alibi_slopes"),
          pybind11::arg("return_lse"), pybind11::arg("num_splits_override"),
          pybind11::arg("k") = c10::nullopt, pybind11::arg("v") = c10::nullopt,
          pybind11::arg("k_scale") = c10::nullopt, pybind11::arg("v_scale") = c10::nullopt,
          pybind11::arg("s_aux") = c10::nullopt, pybind11::arg("prefix_lens") = c10::nullopt);
    m.def("append_kv", &append_kv);
    m.def("fwd",         &v100_fwd,         "V100 SM_70 FlashAttention-2/3 forward (+ FlashDecoding)",
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
          pybind11::arg("softmax_scale"), pybind11::arg("is_causal"), pybind11::arg("layout_bshd"),
          pybind11::arg("window_size_left"), pybind11::arg("window_size_right"), pybind11::arg("softcap"),
          pybind11::arg("alibi_slopes"), pybind11::arg("dropout_p"),
          pybind11::arg("philox_seed"), pybind11::arg("philox_offset"),
          pybind11::arg("return_lse"), pybind11::arg("num_splits_override"),
          pybind11::arg("s_aux") = c10::nullopt, pybind11::arg("prefix_lens") = c10::nullopt);
    m.def("varlen_graph_prep", &v100_varlen_graph_prep, "Device-side prep for FULL CUDA Graph persistent varlen",
          pybind11::arg("cu_seqlens_q"), pybind11::arg("num_seqs"),
          pybind11::arg("cu_m_blocks_out"), pybind11::arg("total_tiles_out"),
          pybind11::arg("tile_counters"), pybind11::arg("num_heads"), pybind11::arg("block_m"));
    m.def("varlen_fwd",  &v100_varlen_fwd,  "V100 SM_70 FlashAttention-2/3 varlen forward",
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
          pybind11::arg("cu_seqlens_q"), pybind11::arg("cu_seqlens_k"),
          pybind11::arg("max_seqlen_q"), pybind11::arg("max_seqlen_k"),
          pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
          pybind11::arg("window_size_left"), pybind11::arg("window_size_right"),
          pybind11::arg("softcap"), pybind11::arg("alibi_slopes"),
          pybind11::arg("dropout_p"), pybind11::arg("philox_seed"),
          pybind11::arg("philox_offset"), pybind11::arg("return_lse"),
          pybind11::arg("block_table") = c10::nullopt,
          pybind11::arg("seqused_k") = c10::nullopt,
          pybind11::arg("k_scale") = c10::nullopt,
          pybind11::arg("v_scale") = c10::nullopt,
          pybind11::arg("graph_cu_m_blocks") = c10::nullopt,
          pybind11::arg("graph_total_tiles") = c10::nullopt,
          pybind11::arg("graph_tile_counter") = c10::nullopt,
          pybind11::arg("graph_num_seqs") = c10::nullopt,
          pybind11::arg("s_aux") = c10::nullopt,
          pybind11::arg("prefix_lens") = c10::nullopt);
    m.def("kvcache_fwd", &v100_kvcache_fwd, "V100 SM_70 FlashAttention-2/3 KV-cache / Paged forward",
          pybind11::arg("q"), pybind11::arg("k_cache"), pybind11::arg("v_cache"),
          pybind11::arg("cache_seqlens"), pybind11::arg("block_table"),
          pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
          pybind11::arg("window_size_left"), pybind11::arg("window_size_right"),
          pybind11::arg("softcap"), pybind11::arg("alibi_slopes"),
          pybind11::arg("return_lse"), pybind11::arg("num_splits_override"),
          pybind11::arg("k_scale") = c10::nullopt,
          pybind11::arg("v_scale") = c10::nullopt,
          pybind11::arg("s_aux") = c10::nullopt,
          pybind11::arg("prefix_lens") = c10::nullopt);
    m.def("bwd_fused",   &v100_bwd<true>);
    m.def("bwd",         &v100_bwd<false>,         "V100 SM_70 FlashAttention-2/3 backward");
    m.def("varlen_bwd",  &v100_varlen_bwd,  "V100 SM_70 FlashAttention-2/3 varlen backward");
    m.def("mla_prefill", &v100_mla_prefill, "V100 SM_70 DeepSeek MLA asymmetric prefill (192/128)",
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
          pybind11::arg("softmax_scale"), pybind11::arg("is_causal"), pybind11::arg("return_lse"),
          pybind11::arg("cu_seqlens_q") = c10::nullopt, pybind11::arg("cu_seqlens_k") = c10::nullopt,
          pybind11::arg("max_seqlen_q") = 0, pybind11::arg("max_seqlen_k") = 0);
    m.def("mla_decode",  &v100_mla_decode,  "V100 SM_70 DeepSeek MLA absorbed decode (576/512, MQA)",
          pybind11::arg("q_nope"), pybind11::arg("q_pe"),
          pybind11::arg("kv_c_cache"), pybind11::arg("k_pe_cache"),
          pybind11::arg("block_table"), pybind11::arg("cache_seqlens"),
          pybind11::arg("softmax_scale"), pybind11::arg("return_lse"),
          pybind11::arg("num_splits_override") = 0);
}
