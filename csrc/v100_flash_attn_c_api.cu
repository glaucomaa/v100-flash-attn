#include "v100_flash_attn_c_api.h"
#include "v100_flash_attn_api.h"
#include <cuda_runtime.h>
#include <cmath>
#include <new>

struct v100_fa_decode_plan {
    v100_fa::FlashAttnFwdParams p{};
    float* partial = nullptr;
    float* lse = nullptr;
    uint32_t* counters = nullptr;
    int splits = 1;
    cudaStream_t stream = nullptr;
};

namespace {

inline int pad_dim_c(int D) {
    if (D <= 32) return 32;
    if (D <= 64) return 64;
    if (D <= 128) return 128;
    return 256;
}

inline int clamp_splits_c(int B, int H_q, int D, int splits, size_t budget) {
    const int d_pad = pad_dim_c(D);
    while (splits > 1) {
        size_t o_elems = size_t(B) * H_q * splits * d_pad;
        size_t lse_off = (o_elems + 63) & ~size_t(63);
        size_t total_bytes = (lse_off + size_t(B) * H_q * splits) * sizeof(float);
        if (total_bytes <= budget) break;
        --splits;
    }
    return splits;
}

} // namespace

extern "C" {

int32_t v100_fa_fwd_fp16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t B,
    int32_t N_q,
    int32_t N_kv,
    int32_t H_q,
    int32_t H_kv,
    int32_t D,
    float softmax_scale,
    bool is_causal,
    void* cuda_stream
) {
    v100_fa::FlashAttnFwdParams p{};
    p.Q = reinterpret_cast<const __half*>(q);
    p.K = reinterpret_cast<const __half*>(k);
    p.V = reinterpret_cast<const __half*>(v);
    p.O = reinterpret_cast<__half*>(out);
    p.B = B;
    p.H_q = H_q;
    p.H_kv = H_kv;
    p.N_q = N_q;
    p.N_kv = N_kv;
    p.D = D;
    p.q_stride_n = int64_t(H_q) * D;
    p.q_stride_h = D;
    p.q_stride_b = int64_t(N_q) * H_q * D;
    p.k_stride_n = int64_t(H_kv) * D;
    p.k_stride_h = D;
    p.k_stride_b = int64_t(N_kv) * H_kv * D;
    p.v_stride_n = int64_t(H_kv) * D;
    p.v_stride_h = D;
    p.v_stride_b = int64_t(N_kv) * H_kv * D;
    p.o_stride_n = int64_t(H_q) * D;
    p.o_stride_h = D;
    p.o_stride_b = int64_t(N_q) * H_q * D;
    float sc = (softmax_scale > 0.0f) ? softmax_scale : (1.0f / std::sqrt(float(D)));
    p.softmax_scale = sc;
    p.softmax_scale_log2 = sc * 1.4426950408889634f;
    p.is_causal = is_causal;
    p.causal_bottom_right = true;
    p.window_size_left = -1;
    p.window_size_right = -1;
    return static_cast<int32_t>(
        v100_fa::run_flash_attn_fwd_sm70(p, static_cast<cudaStream_t>(cuda_stream)));
}

static inline void bind_decode(
    v100_fa_decode_plan& plan,
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* seq_lens,
    void* out,
    void* workspace,
    size_t workspace_bytes,
    int32_t B,
    int32_t max_kv_len,
    int32_t max_blocks_per_seq,
    int32_t H_q,
    int32_t H_kv,
    int32_t D,
    int32_t block_size,
    float softmax_scale,
    bool is_causal,
    void* cuda_stream
) {
    auto& p = plan.p;
    plan.stream = static_cast<cudaStream_t>(cuda_stream);
    p.Q = reinterpret_cast<const __half*>(q);
    p.K = reinterpret_cast<const __half*>(k_cache);
    p.V = reinterpret_cast<const __half*>(v_cache);
    p.O = reinterpret_cast<__half*>(out);
    p.B = B;
    p.H_q = H_q;
    p.H_kv = H_kv;
    p.N_q = 1;
    p.N_kv = max_kv_len;
    p.D = D;
    p.q_stride_n = int64_t(H_q) * D;
    p.q_stride_h = D;
    p.q_stride_b = int64_t(H_q) * D;
    p.o_stride_n = int64_t(H_q) * D;
    p.o_stride_h = D;
    p.o_stride_b = int64_t(H_q) * D;
    p.k_stride_h = D;
    p.k_stride_n = int64_t(H_kv) * D;
    p.k_stride_block = int64_t(block_size) * H_kv * D;
    p.v_stride_h = D;
    p.v_stride_n = int64_t(H_kv) * D;
    p.v_stride_block = int64_t(block_size) * H_kv * D;
    p.block_table = block_table;
    p.block_table_stride_b = max_blocks_per_seq;
    p.page_block_size = block_size;
    p.cache_seqlens = seq_lens;
    float sc = (softmax_scale > 0.0f) ? softmax_scale : (1.0f / std::sqrt(float(D)));
    p.softmax_scale = sc;
    p.softmax_scale_log2 = sc * 1.4426950408889634f;
    p.is_causal = is_causal;
    p.causal_bottom_right = true;
    p.window_size_left = -1;
    p.window_size_right = -1;

    if (workspace && workspace_bytes) {
        int desired = v100_fa::get_flash_decoding_splits(p, max_kv_len);
        plan.splits = clamp_splits_c(B, H_q, D, desired, workspace_bytes);
        if (plan.splits > 1) {
            size_t o_elems = size_t(B) * H_q * plan.splits * pad_dim_c(D);
            plan.partial = reinterpret_cast<float*>(workspace);
            plan.lse = plan.partial + ((o_elems + 63) & ~size_t(63));
        }
    }
}

int32_t v100_fa_decode_paged_fp16(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table,
    const int32_t* seq_lens,
    void* out,
    void* workspace,
    size_t workspace_bytes,
    int32_t B,
    int32_t max_kv_len,
    int32_t max_blocks_per_seq,
    int32_t H_q,
    int32_t H_kv,
    int32_t D,
    int32_t block_size,
    float softmax_scale,
    bool is_causal,
    void* cuda_stream
) {
    v100_fa_decode_plan plan;
    bind_decode(plan, q, k_cache, v_cache, block_table, seq_lens, out,
                    workspace, workspace_bytes, B, max_kv_len, max_blocks_per_seq,
                    H_q, H_kv, D, block_size, softmax_scale, is_causal, cuda_stream);
    return static_cast<int32_t>(v100_fa::run_flash_decoding_sm70(
        plan.p, plan.partial, plan.lse, plan.splits, plan.stream));
}

int32_t v100_fa_decode_plan_create_fp16(
    v100_fa_decode_plan** plan,
    const void* q, const void* k_cache, const void* v_cache,
    const int32_t* block_table, const int32_t* seq_lens, void* out,
    void* workspace, size_t workspace_bytes,
    int32_t B, int32_t max_kv_len, int32_t max_blocks_per_seq,
    int32_t H_q, int32_t H_kv, int32_t D, int32_t block_size,
    float softmax_scale, bool is_causal, void* cuda_stream
) {
    if (!plan) return cudaErrorInvalidValue;
    *plan = nullptr;
    if (!q || !k_cache || !v_cache || !block_table || !out || B <= 0 ||
        H_kv <= 0 || H_q <= 0 || H_q % H_kv || max_kv_len <= 0 ||
        block_size <= 0 || max_kv_len > int64_t(block_size) * max_blocks_per_seq ||
        (reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k_cache) |
         reinterpret_cast<uintptr_t>(v_cache) | reinterpret_cast<uintptr_t>(out) |
         reinterpret_cast<uintptr_t>(workspace)) % 16)
        return cudaErrorInvalidValue;
    const int ratio = H_q / H_kv;
    if ((D != 128 && D != 256) || (ratio != 4 && ratio != 8) ||
        int64_t(B) * H_kv > v100_fa::kMaxFusedDecodeGroups)
        return cudaErrorNotSupported;

    auto* bound = new (std::nothrow) v100_fa_decode_plan;
    if (!bound) return cudaErrorMemoryAllocation;
    bind_decode(*bound, q, k_cache, v_cache, block_table, seq_lens, out,
                    workspace, workspace_bytes, B, max_kv_len, max_blocks_per_seq,
                    H_q, H_kv, D, block_size, softmax_scale, is_causal, cuda_stream);
    if (bound->partial) {
        // FP16 partials leave the second half of the FP32 allocation free.
        // The last CTA resets each counter on every successful invocation.
        size_t elements = size_t(B) * H_q * bound->splits * D;
        bound->counters = v100_fa::decode_workspace_counters(bound->partial, elements);
        auto err = cudaMemsetAsync(bound->counters, 0, size_t(B) * H_kv * sizeof(uint32_t), bound->stream);
        if (err != cudaSuccess) {
            delete bound;
            return err;
        }
    }
    *plan = bound;
    return cudaSuccess;
}

int32_t v100_fa_decode_plan_run(const v100_fa_decode_plan* plan) {
    if (!plan) return cudaErrorInvalidValue;
    return static_cast<int32_t>(v100_fa::run_prepared_decode_sm70(
        plan->p, plan->partial, plan->lse, plan->splits, plan->stream, plan->counters));
}

void v100_fa_decode_plan_destroy(v100_fa_decode_plan* plan) {
    delete plan;
}

} // extern "C"
