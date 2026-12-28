#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace v100_fa {

inline constexpr int kMaxFusedDecodeGroups = 16384;

// HMMA stores FP16 partials in the first half of the FP32 scratch slots.
inline uint32_t* decode_workspace_counters(float* partial, size_t elements) {
    return reinterpret_cast<uint32_t*>(partial + elements / 2);
}

enum class KVDtype : int {
    FP16 = 0,
    INT8_PTH = 1,
    FP8_E4M3 = 2,
};

struct FlashAttnFwdParams {
    const __half* __restrict__ Q;
    const __half* __restrict__ K;
    const __half* __restrict__ V;
    __half* __restrict__ O;
    float* __restrict__ L; // Optional LSE output: [B, H_q, N_q] or [total_q, H_q] (natural log)

    int B;
    int H_q;
    int H_kv;
    int N_q;      // max_seqlen_q in varlen mode
    int N_kv;     // max_seqlen_k in varlen mode
    int D;        // actual head_dim (32, 64, 80, 96, 128, 256)

    int64_t q_stride_b, q_stride_h, q_stride_n;
    int64_t k_stride_b, k_stride_h, k_stride_n;
    int64_t v_stride_b, v_stride_h, v_stride_n;
    int64_t o_stride_b, o_stride_h, o_stride_n;
    int64_t l_stride_b, l_stride_h, l_stride_n;

    float softmax_scale;       // 1 / sqrt(D) or custom
    float softmax_scale_log2;  // softmax_scale * log2(e)
    bool is_causal;
    bool causal_bottom_right;  // true = FA2 (col <= row + N_kv - N_q), false = PyTorch SDPA (col <= row)

    // FA-2 / FA-3 features
    int window_size_left;      // -1 = infinite
    int window_size_right;     // -1 = infinite (0 when is_causal)
    float softcap;             // 0.0f = disabled
    const float* __restrict__ alibi_slopes; // nullptr or [H_q] or [B, H_q]
    int64_t alibi_stride_b;    // 0 if [H_q], H_q if [B, H_q]

    // Philox Dropout
    float dropout_p;           // 0.0f = disabled
    float rp_dropout;          // 1.0f / (1.0f - dropout_p)
    uint64_t philox_seed;
    uint64_t philox_offset;

    // Varlen (Ragged batching)
    const int32_t* __restrict__ cu_seqlens_q; // nullptr if fixed-length
    const int32_t* __restrict__ cu_seqlens_k; // nullptr if fixed-length
    int total_q;                              // optional total Q tokens in varlen mode (0 = unknown)
    int total_k;                              // optional total K tokens in varlen mode (0 = unknown)

    // Paged KV-cache (vLLM / SGLang)
    const int32_t* __restrict__ block_table;  // nullptr if contiguous; [B, max_num_blocks_per_seq]
    int64_t block_table_stride_b;
    int page_block_size;
    int64_t k_stride_block;    // stride between physical pages in K_cache
    int64_t v_stride_block;    // stride between physical pages in V_cache
    const int32_t* __restrict__ cache_seqlens; // nullptr or [B]

    // Optional INT8 per-token-head KV-cache scales (when non-null, K/V point to int8_t)
    const float* __restrict__ k_scales; // [num_blocks, page_size, H_kv] FP32
    const float* __restrict__ v_scales; // [num_blocks, page_size, H_kv] FP32
    int64_t k_scale_stride_block;
    int64_t k_scale_stride_n;
    int64_t k_scale_stride_h;
    int64_t v_scale_stride_block;
    int64_t v_scale_stride_n;
    int64_t v_scale_stride_h;

    // Optional Graph-Safe persistent varlen metadata (device pointers; fixed grid, zero host sync)
    const int32_t* __restrict__ graph_cu_m_blocks;  // [max_B + 1] prefix sum of ceil_div(seqlen_q[b], BR)
    const int32_t* __restrict__ graph_total_tiles;  // [1] total active (b, q_blk, h_q) tiles
    uint32_t*      __restrict__ graph_tile_counter; // [1] per-layer atomic work counter
    const int32_t* __restrict__ graph_num_seqs;     // [1] actual batch size B (<= max_B)

    // Optional Attention Sinks (s_aux [H_q] FP32), Prefix-LM (prefix_lens [B] INT32), and KV dtype
    const float*   __restrict__ s_aux;       // nullptr or [H_q] FP32 sink logit per head
    const int32_t* __restrict__ prefix_lens; // nullptr or [B] INT32 bidirectional prefix length
    int kv_dtype;                            // 0 = FP16, 1 = INT8_PTH, 2 = FP8_E4M3
};

struct FlashAttnBwdParams {
    const __half* __restrict__ Q;
    const __half* __restrict__ K;
    const __half* __restrict__ V;
    const __half* __restrict__ O;
    const __half* __restrict__ dO;
    const float*  __restrict__ L;      // Saved LSE from forward (natural log)
    float*        __restrict__ Delta;  // Workspace [B, H_q, N_q] or [total_q, H_q]: rowsum(O * dO)
    __half*       __restrict__ dQ;
    __half*       __restrict__ dK;
    __half*       __restrict__ dV;

    int B;
    int H_q;
    int H_kv;
    int N_q;
    int N_kv;
    int D;

    int64_t q_stride_b,  q_stride_h,  q_stride_n;
    int64_t k_stride_b,  k_stride_h,  k_stride_n;
    int64_t v_stride_b,  v_stride_h,  v_stride_n;
    int64_t o_stride_b,  o_stride_h,  o_stride_n;
    int64_t do_stride_b, do_stride_h, do_stride_n;
    int64_t dq_stride_b, dq_stride_h, dq_stride_n;
    int64_t dk_stride_b, dk_stride_h, dk_stride_n;
    int64_t dv_stride_b, dv_stride_h, dv_stride_n;
    int64_t l_stride_b,  l_stride_h,  l_stride_n;

    float softmax_scale;
    bool is_causal;
    bool causal_bottom_right;

    int window_size_left;
    int window_size_right;
    float softcap;
    const float* __restrict__ alibi_slopes;
    int64_t alibi_stride_b;

    float dropout_p;
    float rp_dropout;
    uint64_t philox_seed;
    uint64_t philox_offset;

    const int32_t* __restrict__ cu_seqlens_q;
    const int32_t* __restrict__ cu_seqlens_k;
};

struct MLAPrefillParams {
    const __half* __restrict__ Q; // [B, N_q, H_q, 192] or [total_q, H_q, 192]
    const __half* __restrict__ K; // [B, N_kv, H_kv, 192] or [total_k, H_kv, 192]
    const __half* __restrict__ V; // [B, N_kv, H_kv, 128] or [total_k, H_kv, 128]
    __half* __restrict__ O;       // [B, N_q, H_q, 128] or [total_q, H_q, 128]
    float* __restrict__ L;        // optional [B, H_q, N_q] or [total_q, H_q]

    int B, H_q, H_kv, N_q, N_kv, D_qk, D_v;
    int64_t q_stride_b, q_stride_h, q_stride_n;
    int64_t k_stride_b, k_stride_h, k_stride_n;
    int64_t v_stride_b, v_stride_h, v_stride_n;
    int64_t o_stride_b, o_stride_h, o_stride_n;
    int64_t l_stride_b, l_stride_h, l_stride_n;

    float softmax_scale;
    bool is_causal;
    const int32_t* __restrict__ cu_seqlens_q;
    const int32_t* __restrict__ cu_seqlens_k;
};

struct MLADecodeParams {
    const __half* __restrict__ Q_nope;     // [B, H_q, 512]
    const __half* __restrict__ Q_pe;       // [B, H_q, 64]
    const __half* __restrict__ KV_c_cache; // [num_blocks, page_size, 512]
    const __half* __restrict__ K_pe_cache; // [num_blocks, page_size, 64]
    __half* __restrict__ O;                // [B, H_q, 512]
    float* __restrict__ L;                 // optional [B, H_q]

    const int32_t* __restrict__ block_table;
    const int32_t* __restrict__ cache_seqlens;
    int B, H_q, D_nope, D_pe, page_block_size;
    int64_t block_table_stride_b;
    int64_t qn_stride_b, qn_stride_h;
    int64_t qp_stride_b, qp_stride_h;
    int64_t kvc_stride_block, kvc_stride_n;
    int64_t kpe_stride_block, kpe_stride_n;
    int64_t o_stride_b, o_stride_h;
    float softmax_scale;
};

cudaError_t run_mla_prefill_sm70(const MLAPrefillParams& p, cudaStream_t stream = 0);
cudaError_t run_mla_decode_sm70(
    const MLADecodeParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream = 0
);

cudaError_t run_flash_attn_fwd_sm70(const FlashAttnFwdParams& p, cudaStream_t stream = 0);
cudaError_t run_flash_attn_fwd_d64_sm70(const FlashAttnFwdParams& p, cudaStream_t stream = 0);
cudaError_t run_flash_attn_fwd_d128_sm70(const FlashAttnFwdParams& p, cudaStream_t stream = 0);
cudaError_t run_flash_attn_fwd_d256_sm70(const FlashAttnFwdParams& p, cudaStream_t stream = 0);
cudaError_t run_flash_decoding_fp16_sm70(const FlashAttnFwdParams& p, float* O_partial, float* LSE_partial,
                                         int num_splits, cudaStream_t stream = 0, uint32_t* counters = nullptr);
cudaError_t run_flash_decoding_quant_sm70(const FlashAttnFwdParams& p, float* O_partial, float* LSE_partial,
                                          int num_splits, cudaStream_t stream = 0);

cudaError_t run_varlen_graph_prep_sm70(
    const int32_t* cu_seqlens_q,
    const int32_t* num_seqs,
    int32_t* cu_m_blocks_out,
    int32_t* total_tiles_out,
    uint32_t* tile_counters,
    int num_layers,
    int max_batch_size,
    int num_heads,
    int block_m,
    cudaStream_t stream = 0
);

cudaError_t run_flash_decoding_sm70(
    const FlashAttnFwdParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream = 0
);

// Repeated launches on one stream may reuse initialized workspace counters.
cudaError_t run_prepared_decode_sm70(
    const FlashAttnFwdParams& p, float* out, float* lse, int splits,
    cudaStream_t stream, uint32_t* counters);

int get_flash_decoding_splits(int B, int H_q, int N_q, int N_kv);

int get_flash_decoding_splits(const FlashAttnFwdParams& p, int available);

struct CacheAppendParams {
    const __half *k, *v;
    __half *kc, *vc;
    const int32_t *lengths, *table;
    int32_t *updated;
    int batches, count, heads, dim, pages, page_size, capacity;
    int64_t k_stride[3], v_stride[3], kc_stride[3], vc_stride[3];
};

cudaError_t decode_append_one(const FlashAttnFwdParams& p, const CacheAppendParams& a,
                             cudaStream_t stream);

cudaError_t append_cache(const CacheAppendParams& p, cudaStream_t stream);

cudaError_t run_flash_attn_bwd_sm70(const FlashAttnBwdParams& p, cudaStream_t stream = 0);
cudaError_t run_flash_attn_bwd_d64_sm70(const FlashAttnBwdParams& p, bool has_feat, cudaStream_t stream = 0);
cudaError_t run_flash_attn_bwd_d128_sm70(const FlashAttnBwdParams& p, bool has_feat, cudaStream_t stream = 0);
cudaError_t run_flash_attn_bwd_d256_sm70(const FlashAttnBwdParams& p, bool has_feat, cudaStream_t stream = 0);
cudaError_t run_fused_bwd_d64_sm70(const FlashAttnBwdParams& p, cudaStream_t stream = 0);
cudaError_t run_fused_bwd_d128_sm70(const FlashAttnBwdParams& p, cudaStream_t stream = 0);

cudaError_t run_fused_bwd_sm70(const FlashAttnBwdParams& p, cudaStream_t stream);

} // namespace v100_fa
