#pragma once

#include "v100_flash_attn_api.h"
#include "v100_ptx_utils.cuh"

namespace v100_fa {

// ============================================================================
// 1. Asymmetric Prefill Kernel: D_QK = 192, D_V = 128 (DeepSeek-V2/V3/R1 MLA)
//    4 warps (128 threads), BR = 64, BC = 16, smem = 36,352 B (< 48 KB),
//    O_acc = 64 FP32 regs/thread (identical to D=128), 0 register spills.
// ============================================================================
template <bool IS_CAUSAL>
__global__ void __launch_bounds__(128, 2)
flash_attn_mla_prefill_192_128_sm70_kernel(const MLAPrefillParams p) {
    constexpr int NUM_THREADS = 128;
    constexpr int BR = 64;
    constexpr int BC = 16;
    constexpr int D_QK = 192;
    constexpr int D_V = 128;
    constexpr int SMEM_QK = 200; // 192 + 8 padding
    constexpr int SMEM_V  = 136; // 128 + 8 padding
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __half Q_smem[BR * SMEM_QK];
    __shared__ __half K_smem[BC * SMEM_QK];
    __shared__ __half V_smem[BC * SMEM_V];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int half_id = lane_id >> 4;
    const int qp = (lane_id >> 2) & 3;
    const int qp_m = qp >> 1;
    const int qp_k = qp & 1;
    const int t = lane_id & 3;
    const bool is_hi_t = (t & 2) != 0;

    const int q_blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / p.H_q;
    const int h_q = bh - b * p.H_q;
    const int h_kv = h_q / (p.H_q / p.H_kv);

    int cur_Nq = p.N_q;
    int cur_Nkv = p.N_kv;
    int64_t q_base = (int64_t)b * p.q_stride_b + (int64_t)h_q * p.q_stride_h;
    int64_t k_base = (int64_t)b * p.k_stride_b + (int64_t)h_kv * p.k_stride_h;
    int64_t v_base = (int64_t)b * p.v_stride_b + (int64_t)h_kv * p.v_stride_h;
    int64_t o_base = (int64_t)b * p.o_stride_b + (int64_t)h_q * p.o_stride_h;
    int64_t l_base = (int64_t)b * p.l_stride_b + (int64_t)h_q * p.l_stride_h;

    if (p.cu_seqlens_q != nullptr) {
        int q_off = p.cu_seqlens_q[b];
        int k_off = p.cu_seqlens_k[b];
        cur_Nq  = p.cu_seqlens_q[b + 1] - q_off;
        cur_Nkv = p.cu_seqlens_k[b + 1] - k_off;
        q_base = (int64_t)q_off * p.q_stride_n + (int64_t)h_q * p.q_stride_h;
        k_base = (int64_t)k_off * p.k_stride_n + (int64_t)h_kv * p.k_stride_h;
        v_base = (int64_t)k_off * p.v_stride_n + (int64_t)h_kv * p.v_stride_h;
        o_base = (int64_t)q_off * p.o_stride_n + (int64_t)h_q * p.o_stride_h;
        l_base = (int64_t)q_off * p.l_stride_n + (int64_t)h_q * p.l_stride_h;
    }

    const int q_start = q_blk * BR;
    if (q_start >= cur_Nq) return;

    const __half* Q_ptr = p.Q + q_base;
    const __half* K_ptr = p.K + k_base;
    const __half* V_ptr = p.V + v_base;
    __half* O_ptr = p.O + o_base;

    // Load Q[64, 192] into Q_smem
    {
        float4 q_regs[(BR * (D_QK / 8)) / NUM_THREADS];
        load_tile_g2r<BR, D_QK, NUM_THREADS, true>(q_regs, Q_ptr, p.q_stride_n, q_start, cur_Nq, D_QK, tid);
        store_tile_r2s<BR, D_QK, SMEM_QK, NUM_THREADS, false>(Q_smem, q_regs, tid);
    }

    const int causal_offset = cur_Nkv - cur_Nq;
    int kv_end = cur_Nkv;
    if constexpr (IS_CAUSAL) {
        int max_k = q_start + BR - 1 + causal_offset + 1;
        if (max_k < kv_end) kv_end = max_k;
    }
    const int kv_blk_end = (kv_end > 0) ? ((kv_end + BC - 1) / BC) : 0;

    const int qp_q_row_base = warp_id * 16 + qp_m * 8;
    const int q_load_row = qp_q_row_base + half_id * 4 + t;
    const int k_load_row = qp_k * 8 + half_id * 4 + t;
    const __half* q_row_ptr = Q_smem + q_load_row * SMEM_QK;

    auto d_tile_col = [&](int dt) -> int {
        return (dt >> 2) * 64 + qp_k * 32 + (dt & 3) * 8;
    };

    float O_acc[8][8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) O_acc[dt][i] = 0.0f;
    }
    float m_r0 = -1e30f, m_r1 = -1e30f;
    float l_r0 = 0.0f,   l_r1 = 0.0f;
    const float scale_log2 = p.softmax_scale * LOG2E;

    __syncthreads();

    for (int kv_blk = 0; kv_blk < kv_blk_end; ++kv_blk) {
        const int kv_start = kv_blk * BC;

        // Load K[16, 192] and V[16, 128]
        {
            float4 k_regs[(BC * (D_QK / 8)) / NUM_THREADS];
            float4 v_regs[(BC * (D_V / 8)) / NUM_THREADS];
            load_tile_g2r<BC, D_QK, NUM_THREADS, true>(k_regs, K_ptr, p.k_stride_n, kv_start, cur_Nkv, D_QK, tid);
            load_tile_g2r<BC, D_V,  NUM_THREADS, true>(v_regs, V_ptr, p.v_stride_n, kv_start, cur_Nkv, D_V,  tid);
            store_tile_r2s<BC, D_QK, SMEM_QK, NUM_THREADS, false>(K_smem, k_regs, tid);
            store_tile_r2s<BC, D_V,  SMEM_V,  NUM_THREADS, false>(V_smem, v_regs, tid);
        }
        __syncthreads();

        // S[8 x 8] = Q[8 x 192] @ K[8 x 192]^T
        float S[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const __half* k_row_ptr = K_smem + k_load_row * SMEM_QK;
        #pragma unroll
        for (int k = 0; k < D_QK; k += 8) {
            uint4 q_v = *reinterpret_cast<const uint4*>(q_row_ptr + k);
            uint4 k_v = *reinterpret_cast<const uint4*>(k_row_ptr + k);
            mma_m8n8k4_row_col(S, q_v.x, q_v.y, k_v.x, k_v.y);
            mma_m8n8k4_row_col(S, q_v.z, q_v.w, k_v.z, k_v.w);
        }

        // Masking
        const int acc_r0 = qp_q_row_base + half_id * 4 + (t & 1);
        const int g_r0 = q_start + acc_r0;
        const int g_r1 = g_r0 + 2;
        const int c_off = (t & 2);
        const int col_base = kv_start + qp_k * 8 + c_off;

        if (kv_start + BC > cur_Nkv || (IS_CAUSAL && kv_start + BC > q_start + causal_offset)) {
            const int rlim0 = IS_CAUSAL ? min(cur_Nkv - 1, g_r0 + causal_offset) : (cur_Nkv - 1);
            const int rlim1 = IS_CAUSAL ? min(cur_Nkv - 1, g_r1 + causal_offset) : (cur_Nkv - 1);
            if (col_base     > rlim0) S[0] = -1e30f;
            if (col_base + 1 > rlim0) S[1] = -1e30f;
            if (col_base + 4 > rlim0) S[4] = -1e30f;
            if (col_base + 5 > rlim0) S[5] = -1e30f;
            if (col_base     > rlim1) S[2] = -1e30f;
            if (col_base + 1 > rlim1) S[3] = -1e30f;
            if (col_base + 4 > rlim1) S[6] = -1e30f;
            if (col_base + 5 > rlim1) S[7] = -1e30f;
        }

        // Online softmax
        float m0_new = fmaxf(m_r0, fmaxf(fmaxf(S[0], S[1]), fmaxf(S[4], S[5])));
        float m1_new = fmaxf(m_r1, fmaxf(fmaxf(S[2], S[3]), fmaxf(S[6], S[7])));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 2));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 4));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 4));

        const float a0_s = (m0_new > -1e29f) ? fast_exp2((m_r0 - m0_new) * scale_log2) : 1.0f;
        const float a1_s = (m1_new > -1e29f) ? fast_exp2((m_r1 - m1_new) * scale_log2) : 1.0f;
        m_r0 = m0_new;
        m_r1 = m1_new;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            O_acc[dt][0] *= a0_s; O_acc[dt][1] *= a0_s; O_acc[dt][4] *= a0_s; O_acc[dt][5] *= a0_s;
            O_acc[dt][2] *= a1_s; O_acc[dt][3] *= a1_s; O_acc[dt][6] *= a1_s; O_acc[dt][7] *= a1_s;
        }

        const float neg_m0 = (m_r0 > -1e29f) ? (-m_r0 * scale_log2) : 0.0f;
        const float neg_m1 = (m_r1 > -1e29f) ? (-m_r1 * scale_log2) : 0.0f;
        S[0] = fast_exp2(fmaf(S[0], scale_log2, neg_m0));
        S[1] = fast_exp2(fmaf(S[1], scale_log2, neg_m0));
        S[4] = fast_exp2(fmaf(S[4], scale_log2, neg_m0));
        S[5] = fast_exp2(fmaf(S[5], scale_log2, neg_m0));
        S[2] = fast_exp2(fmaf(S[2], scale_log2, neg_m1));
        S[3] = fast_exp2(fmaf(S[3], scale_log2, neg_m1));
        S[6] = fast_exp2(fmaf(S[6], scale_log2, neg_m1));
        S[7] = fast_exp2(fmaf(S[7], scale_log2, neg_m1));

        l_r0 = fmaf(l_r0, a0_s, (S[0] + S[1]) + (S[4] + S[5]));
        l_r1 = fmaf(l_r1, a1_s, (S[2] + S[3]) + (S[6] + S[7]));

        // P @ V (D_V = 128)
        #pragma unroll
        for (int slice = 0; slice < 2; ++slice) {
            int i = 4 * slice;
            uint32_t r0 = pack_f32_to_h2(S[i], S[i + 1]);
            uint32_t r1 = pack_f32_to_h2(S[i + 2], S[i + 3]);
            uint32_t other = __shfl_xor_sync(0xffffffff, is_hi_t ? r0 : r1, 2);
            uint32_t pa0 = is_hi_t ? other : r0;
            uint32_t pa1 = is_hi_t ? r1 : other;
            #pragma unroll
            for (int peer = 0; peer < 2; ++peer) {
                if (peer) {
                    pa0 = __shfl_xor_sync(0xffffffff, pa0, 4);
                    pa1 = __shfl_xor_sync(0xffffffff, pa1, 4);
                }
                int row = (qp_k ^ peer) * 8 + t + i;
                const __half* vp = V_smem + row * SMEM_V + half_id * 4;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    uint2 v2 = *reinterpret_cast<const uint2*>(vp + d_tile_col(dt));
                    mma_m8n8k4_row_row(O_acc[dt], pa0, pa1, v2.x, v2.y);
                }
            }
        }
        __syncthreads();
    }

    // Finalize l_r0, l_r1 across warp
    l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 2);
    l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 2);
    l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 4);
    l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 4);

    const float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    const float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
    const int acc_r0 = qp_q_row_base + half_id * 4 + (t & 1);
    const int g_r0 = q_start + acc_r0;
    const int g_r1 = g_r0 + 2;
    const int c_off = (t & 2);

    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int col = d_tile_col(dt) + c_off;
        if (g_r0 < cur_Nq) {
            __half* dst = O_ptr + (int64_t)g_r0 * p.o_stride_n + col;
            *reinterpret_cast<__half2*>(dst)     = __float22half2_rn(make_float2(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0));
            *reinterpret_cast<__half2*>(dst + 4) = __float22half2_rn(make_float2(O_acc[dt][4] * inv_l0, O_acc[dt][5] * inv_l0));
        }
        if (g_r1 < cur_Nq) {
            __half* dst = O_ptr + (int64_t)g_r1 * p.o_stride_n + col;
            *reinterpret_cast<__half2*>(dst)     = __float22half2_rn(make_float2(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1));
            *reinterpret_cast<__half2*>(dst + 4) = __float22half2_rn(make_float2(O_acc[dt][6] * inv_l1, O_acc[dt][7] * inv_l1));
        }
    }

    if (p.L != nullptr && qp_k == 0 && c_off == 0) {
        if (g_r0 < cur_Nq) p.L[l_base + (int64_t)g_r0 * p.l_stride_n] = (l_r0 > 0.0f) ? (m_r0 * p.softmax_scale + logf(l_r0)) : -1e30f;
        if (g_r1 < cur_Nq) p.L[l_base + (int64_t)g_r1 * p.l_stride_n] = (l_r1 > 0.0f) ? (m_r1 * p.softmax_scale + logf(l_r1)) : -1e30f;
    }
}

// ============================================================================
// 2. Absorbed MLA Decode Kernel: D_QK = 576 (512 + 64), D_V = 512, H_kv = 1
//    16 query heads processed simultaneously per CTA via HMMA.884 Tensor Cores.
//    4 warps split D_V=512 into 4x128 cols (64 FP32 O_acc regs/thread, 0 spills).
//    Total SMEM = 41,984 B (< 48 KB default, 2 blocks/SM).
// ============================================================================
__global__ void __launch_bounds__(128, 2)
flash_decoding_mla_576_512_sm70_kernel(
    const MLADecodeParams p,
    float* __restrict__ O_partial,   // [B * H_q * num_splits, 512] when num_splits > 1
    float* __restrict__ LSE_partial, // [B * H_q * num_splits]      when num_splits > 1
    int num_splits
) {
    constexpr int NUM_THREADS = 128;
    constexpr int G_Q = 16;
    constexpr int BC = 16;
    constexpr int D_NOPE = 512;
    constexpr int D_PE = 64;
    constexpr int SMEM_NOPE = 520; // 512 + 8 padding
    constexpr int SMEM_PE   = 72;  // 64 + 8 padding
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __half sQ_nope[G_Q * SMEM_NOPE];
    __shared__ __half sQ_pe[G_Q * SMEM_PE];
    __shared__ __half sKV_c[BC * SMEM_NOPE];
    __shared__ __half sK_pe[BC * SMEM_PE];
    __shared__ float  sS_part[4][G_Q][BC];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int half_id = lane_id >> 4;
    const int qp = (lane_id >> 2) & 3;
    const int qp_m = qp >> 1;
    const int qp_k = qp & 1;
    const int t = lane_id & 3;
    const bool is_hi_t = (t & 2) != 0;

    const int split_id = blockIdx.x;
    const int h_group = blockIdx.y;
    const int b = blockIdx.z;
    const int h_start = h_group * G_Q;
    const int cur_Nkv = p.cache_seqlens[b];

    const int total_blks = (cur_Nkv + BC - 1) / BC;
    const int blk_start = (int)((int64_t)total_blks * split_id / num_splits);
    const int blk_end   = (int)((int64_t)total_blks * (split_id + 1) / num_splits);

    // Early exit for empty split
    if (blk_start >= blk_end) {
        if (num_splits > 1) {
            for (int r = tid; r < G_Q; r += NUM_THREADS) {
                int h_q = h_start + r;
                if (h_q < p.H_q) {
                    int64_t bh_s = ((int64_t)b * p.H_q + h_q) * num_splits + split_id;
                    LSE_partial[bh_s] = -1e30f;
                }
            }
        } else {
            for (int idx = tid; idx < G_Q * (D_NOPE / 8); idx += NUM_THREADS) {
                int r = idx / (D_NOPE / 8);
                int c8 = idx % (D_NOPE / 8);
                int h_q = h_start + r;
                if (h_q < p.H_q) {
                    __half* dst = p.O + (int64_t)b * p.o_stride_b + (int64_t)h_q * p.o_stride_h + c8 * 8;
                    *reinterpret_cast<float4*>(dst) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            if (p.L != nullptr) {
                for (int r = tid; r < G_Q; r += NUM_THREADS) {
                    int h_q = h_start + r;
                    if (h_q < p.H_q) p.L[(int64_t)b * p.H_q + h_q] = -1e30f;
                }
            }
        }
        return;
    }

    // Load Q_nope[16, 512] and Q_pe[16, 64] into SMEM
    const __half* Qn_base = p.Q_nope + (int64_t)b * p.qn_stride_b;
    const __half* Qp_base = p.Q_pe   + (int64_t)b * p.qp_stride_b;
    for (int idx = tid; idx < G_Q * (D_NOPE / 8); idx += NUM_THREADS) {
        int r = idx / (D_NOPE / 8);
        int c8 = idx % (D_NOPE / 8);
        int h_q = h_start + r;
        float4 v = (h_q < p.H_q)
            ? *reinterpret_cast<const float4*>(Qn_base + (int64_t)h_q * p.qn_stride_h + c8 * 8)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(sQ_nope + r * SMEM_NOPE + c8 * 8) = v;
    }
    for (int idx = tid; idx < G_Q * (D_PE / 8); idx += NUM_THREADS) {
        int r = idx / (D_PE / 8);
        int c8 = idx % (D_PE / 8);
        int h_q = h_start + r;
        float4 v = (h_q < p.H_q)
            ? *reinterpret_cast<const float4*>(Qp_base + (int64_t)h_q * p.qp_stride_h + c8 * 8)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(sQ_pe + r * SMEM_PE + c8 * 8) = v;
    }

    const int32_t* bt_b = p.block_table + (int64_t)b * p.block_table_stride_b;
    const int d_warp_off = warp_id * 128;

    const int qp_q_row_base = qp_m * 8;
    const int q_load_row = qp_q_row_base + half_id * 4 + t;
    const int k_load_row = qp_k * 8 + half_id * 4 + t;
    const int acc_r0 = qp_q_row_base + half_id * 4 + (t & 1);
    const int acc_r1 = acc_r0 + 2;
    const int c_off = (t & 2);
    const int s_col_base = qp_k * 8 + c_off;

    auto d_tile_col = [&](int dt) -> int {
        return d_warp_off + (dt >> 2) * 64 + qp_k * 32 + (dt & 3) * 8;
    };

    float O_acc[8][8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) O_acc[dt][i] = 0.0f;
    }
    float m_r0 = -1e30f, m_r1 = -1e30f;
    float l_r0 = 0.0f,   l_r1 = 0.0f;
    const float scale_log2 = p.softmax_scale * LOG2E;

    __syncthreads();

    for (int kv_blk = blk_start; kv_blk < blk_end; ++kv_blk) {
        const int kv_start = kv_blk * BC;

        // Cooperative paged load of kv_c[16, 512] and k_pe[16, 64]
        for (int idx = tid; idx < BC * (D_NOPE / 8); idx += NUM_THREADS) {
            int r = idx / (D_NOPE / 8);
            int c8 = idx % (D_NOPE / 8);
            int tok = kv_start + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < cur_Nkv) {
                int phys = bt_b[tok / p.page_block_size];
                int off  = tok % p.page_block_size;
                v = *reinterpret_cast<const float4*>(
                    p.KV_c_cache + (int64_t)phys * p.kvc_stride_block + (int64_t)off * p.kvc_stride_n + c8 * 8
                );
            }
            *reinterpret_cast<float4*>(sKV_c + r * SMEM_NOPE + c8 * 8) = v;
        }
        for (int idx = tid; idx < BC * (D_PE / 8); idx += NUM_THREADS) {
            int r = idx / (D_PE / 8);
            int c8 = idx % (D_PE / 8);
            int tok = kv_start + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < cur_Nkv) {
                int phys = bt_b[tok / p.page_block_size];
                int off  = tok % p.page_block_size;
                v = *reinterpret_cast<const float4*>(
                    p.K_pe_cache + (int64_t)phys * p.kpe_stride_block + (int64_t)off * p.kpe_stride_n + c8 * 8
                );
            }
            *reinterpret_cast<float4*>(sK_pe + r * SMEM_PE + c8 * 8) = v;
        }
        __syncthreads();

        // Each warp computes partial S[16, 16] over its 128-col slice of kv_c (+ warp 0 adds 64-col k_pe)
        float S[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const __half* qn_row = sQ_nope + q_load_row * SMEM_NOPE + d_warp_off;
        const __half* kn_row = sKV_c   + k_load_row * SMEM_NOPE + d_warp_off;
        #pragma unroll
        for (int k = 0; k < 128; k += 8) {
            uint4 qv = *reinterpret_cast<const uint4*>(qn_row + k);
            uint4 kv = *reinterpret_cast<const uint4*>(kn_row + k);
            mma_m8n8k4_row_col(S, qv.x, qv.y, kv.x, kv.y);
            mma_m8n8k4_row_col(S, qv.z, qv.w, kv.z, kv.w);
        }
        if (warp_id == 0) {
            const __half* qp_row = sQ_pe + q_load_row * SMEM_PE;
            const __half* kp_row = sK_pe + k_load_row * SMEM_PE;
            #pragma unroll
            for (int k = 0; k < D_PE; k += 8) {
                uint4 qv = *reinterpret_cast<const uint4*>(qp_row + k);
                uint4 kv = *reinterpret_cast<const uint4*>(kp_row + k);
                mma_m8n8k4_row_col(S, qv.x, qv.y, kv.x, kv.y);
                mma_m8n8k4_row_col(S, qv.z, qv.w, kv.z, kv.w);
            }
        }

        // Write partial S to SMEM and sum across all 4 warps
        sS_part[warp_id][acc_r0][s_col_base]     = S[0];
        sS_part[warp_id][acc_r0][s_col_base + 1] = S[1];
        sS_part[warp_id][acc_r0][s_col_base + 4] = S[4];
        sS_part[warp_id][acc_r0][s_col_base + 5] = S[5];
        sS_part[warp_id][acc_r1][s_col_base]     = S[2];
        sS_part[warp_id][acc_r1][s_col_base + 1] = S[3];
        sS_part[warp_id][acc_r1][s_col_base + 4] = S[6];
        sS_part[warp_id][acc_r1][s_col_base + 5] = S[7];
        __syncthreads();

        S[0] = (sS_part[0][acc_r0][s_col_base]     + sS_part[1][acc_r0][s_col_base])     + (sS_part[2][acc_r0][s_col_base]     + sS_part[3][acc_r0][s_col_base]);
        S[1] = (sS_part[0][acc_r0][s_col_base + 1] + sS_part[1][acc_r0][s_col_base + 1]) + (sS_part[2][acc_r0][s_col_base + 1] + sS_part[3][acc_r0][s_col_base + 1]);
        S[4] = (sS_part[0][acc_r0][s_col_base + 4] + sS_part[1][acc_r0][s_col_base + 4]) + (sS_part[2][acc_r0][s_col_base + 4] + sS_part[3][acc_r0][s_col_base + 4]);
        S[5] = (sS_part[0][acc_r0][s_col_base + 5] + sS_part[1][acc_r0][s_col_base + 5]) + (sS_part[2][acc_r0][s_col_base + 5] + sS_part[3][acc_r0][s_col_base + 5]);
        S[2] = (sS_part[0][acc_r1][s_col_base]     + sS_part[1][acc_r1][s_col_base])     + (sS_part[2][acc_r1][s_col_base]     + sS_part[3][acc_r1][s_col_base]);
        S[3] = (sS_part[0][acc_r1][s_col_base + 1] + sS_part[1][acc_r1][s_col_base + 1]) + (sS_part[2][acc_r1][s_col_base + 1] + sS_part[3][acc_r1][s_col_base + 1]);
        S[6] = (sS_part[0][acc_r1][s_col_base + 4] + sS_part[1][acc_r1][s_col_base + 4]) + (sS_part[2][acc_r1][s_col_base + 4] + sS_part[3][acc_r1][s_col_base + 4]);
        S[7] = (sS_part[0][acc_r1][s_col_base + 5] + sS_part[1][acc_r1][s_col_base + 5]) + (sS_part[2][acc_r1][s_col_base + 5] + sS_part[3][acc_r1][s_col_base + 5]);

        // Bounds mask for tail KV block
        if (kv_start + BC > cur_Nkv) {
            const int g_col = kv_start + s_col_base;
            if (g_col     >= cur_Nkv) { S[0] = -1e30f; S[2] = -1e30f; }
            if (g_col + 1 >= cur_Nkv) { S[1] = -1e30f; S[3] = -1e30f; }
            if (g_col + 4 >= cur_Nkv) { S[4] = -1e30f; S[6] = -1e30f; }
            if (g_col + 5 >= cur_Nkv) { S[5] = -1e30f; S[7] = -1e30f; }
        }

        // Online softmax
        float m0_new = fmaxf(m_r0, fmaxf(fmaxf(S[0], S[1]), fmaxf(S[4], S[5])));
        float m1_new = fmaxf(m_r1, fmaxf(fmaxf(S[2], S[3]), fmaxf(S[6], S[7])));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 2));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 4));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 4));

        const float a0_s = (m0_new > -1e29f) ? fast_exp2((m_r0 - m0_new) * scale_log2) : 1.0f;
        const float a1_s = (m1_new > -1e29f) ? fast_exp2((m_r1 - m1_new) * scale_log2) : 1.0f;
        m_r0 = m0_new;
        m_r1 = m1_new;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            O_acc[dt][0] *= a0_s; O_acc[dt][1] *= a0_s; O_acc[dt][4] *= a0_s; O_acc[dt][5] *= a0_s;
            O_acc[dt][2] *= a1_s; O_acc[dt][3] *= a1_s; O_acc[dt][6] *= a1_s; O_acc[dt][7] *= a1_s;
        }

        const float neg_m0 = (m_r0 > -1e29f) ? (-m_r0 * scale_log2) : 0.0f;
        const float neg_m1 = (m_r1 > -1e29f) ? (-m_r1 * scale_log2) : 0.0f;
        S[0] = fast_exp2(fmaf(S[0], scale_log2, neg_m0));
        S[1] = fast_exp2(fmaf(S[1], scale_log2, neg_m0));
        S[4] = fast_exp2(fmaf(S[4], scale_log2, neg_m0));
        S[5] = fast_exp2(fmaf(S[5], scale_log2, neg_m0));
        S[2] = fast_exp2(fmaf(S[2], scale_log2, neg_m1));
        S[3] = fast_exp2(fmaf(S[3], scale_log2, neg_m1));
        S[6] = fast_exp2(fmaf(S[6], scale_log2, neg_m1));
        S[7] = fast_exp2(fmaf(S[7], scale_log2, neg_m1));

        l_r0 = fmaf(l_r0, a0_s, (S[0] + S[1]) + (S[4] + S[5]));
        l_r1 = fmaf(l_r1, a1_s, (S[2] + S[3]) + (S[6] + S[7]));

        // P[16, 16] @ sKV_c[16, warp_id*128 .. warp_id*128+127]
        #pragma unroll
        for (int slice = 0; slice < 2; ++slice) {
            int i = 4 * slice;
            uint32_t r0 = pack_f32_to_h2(S[i], S[i + 1]);
            uint32_t r1 = pack_f32_to_h2(S[i + 2], S[i + 3]);
            uint32_t other = __shfl_xor_sync(0xffffffff, is_hi_t ? r0 : r1, 2);
            uint32_t pa0 = is_hi_t ? other : r0;
            uint32_t pa1 = is_hi_t ? r1 : other;
            #pragma unroll
            for (int peer = 0; peer < 2; ++peer) {
                if (peer) {
                    pa0 = __shfl_xor_sync(0xffffffff, pa0, 4);
                    pa1 = __shfl_xor_sync(0xffffffff, pa1, 4);
                }
                int row = (qp_k ^ peer) * 8 + t + i;
                const __half* vp = sKV_c + row * SMEM_NOPE + half_id * 4;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    uint2 v2 = *reinterpret_cast<const uint2*>(vp + d_tile_col(dt));
                    mma_m8n8k4_row_row(O_acc[dt], pa0, pa1, v2.x, v2.y);
                }
            }
        }
        __syncthreads();
    }

    // Finalize l_r0, l_r1
    l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 2);
    l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 2);
    l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 4);
    l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 4);

    const float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    const float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
    const float lse0 = (l_r0 > 0.0f) ? (m_r0 * p.softmax_scale + logf(l_r0)) : -1e30f;
    const float lse1 = (l_r1 > 0.0f) ? (m_r1 * p.softmax_scale + logf(l_r1)) : -1e30f;

    const int h0 = h_start + acc_r0;
    const int h1 = h_start + acc_r1;

    if (num_splits == 1) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int col = d_tile_col(dt) + c_off;
            if (h0 < p.H_q) {
                __half* dst = p.O + (int64_t)b * p.o_stride_b + (int64_t)h0 * p.o_stride_h + col;
                *reinterpret_cast<__half2*>(dst)     = __float22half2_rn(make_float2(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0));
                *reinterpret_cast<__half2*>(dst + 4) = __float22half2_rn(make_float2(O_acc[dt][4] * inv_l0, O_acc[dt][5] * inv_l0));
            }
            if (h1 < p.H_q) {
                __half* dst = p.O + (int64_t)b * p.o_stride_b + (int64_t)h1 * p.o_stride_h + col;
                *reinterpret_cast<__half2*>(dst)     = __float22half2_rn(make_float2(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1));
                *reinterpret_cast<__half2*>(dst + 4) = __float22half2_rn(make_float2(O_acc[dt][6] * inv_l1, O_acc[dt][7] * inv_l1));
            }
        }
        if (p.L != nullptr && warp_id == 0 && qp_k == 0 && c_off == 0) {
            if (h0 < p.H_q) p.L[(int64_t)b * p.H_q + h0] = lse0;
            if (h1 < p.H_q) p.L[(int64_t)b * p.H_q + h1] = lse1;
        }
    } else {
        const int64_t bh0_s = ((int64_t)b * p.H_q + h0) * num_splits + split_id;
        const int64_t bh1_s = ((int64_t)b * p.H_q + h1) * num_splits + split_id;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int col = d_tile_col(dt) + c_off;
            if (h0 < p.H_q) {
                float* dst = O_partial + bh0_s * D_NOPE + col;
                dst[0] = O_acc[dt][0] * inv_l0; dst[1] = O_acc[dt][1] * inv_l0;
                dst[4] = O_acc[dt][4] * inv_l0; dst[5] = O_acc[dt][5] * inv_l0;
            }
            if (h1 < p.H_q) {
                float* dst = O_partial + bh1_s * D_NOPE + col;
                dst[0] = O_acc[dt][2] * inv_l1; dst[1] = O_acc[dt][3] * inv_l1;
                dst[4] = O_acc[dt][6] * inv_l1; dst[5] = O_acc[dt][7] * inv_l1;
            }
        }
        if (warp_id == 0 && qp_k == 0 && c_off == 0) {
            if (h0 < p.H_q) LSE_partial[bh0_s] = lse0;
            if (h1 < p.H_q) LSE_partial[bh1_s] = lse1;
        }
    }
}

__global__ void flash_decoding_mla_combine_kernel(
    const MLADecodeParams p,
    const float* __restrict__ O_partial,
    const float* __restrict__ LSE_partial,
    int num_splits
) {
    constexpr int D_NOPE = 512;
    const int bh = blockIdx.x;
    const int b = bh / p.H_q;
    const int h_q = bh - b * p.H_q;
    const int tid = threadIdx.x; // 128 threads, each handles 4 floats (512 / 128 = 4)

    const float* lse_row = LSE_partial + (int64_t)bh * num_splits;
    float max_lse = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        max_lse = fmaxf(max_lse, lse_row[s]);
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float sum_w = 0.0f;
    if (max_lse > -1e29f) {
        for (int s = 0; s < num_splits; ++s) {
            float lse_s = lse_row[s];
            if (lse_s > -1e29f) {
                float w = expf(lse_s - max_lse);
                sum_w += w;
                const float* o_s = O_partial + ((int64_t)bh * num_splits + s) * D_NOPE + tid * 4;
                float4 v = *reinterpret_cast<const float4*>(o_s);
                acc[0] = fmaf(w, v.x, acc[0]);
                acc[1] = fmaf(w, v.y, acc[1]);
                acc[2] = fmaf(w, v.z, acc[2]);
                acc[3] = fmaf(w, v.w, acc[3]);
            }
        }
    }
    const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    __half* dst = p.O + (int64_t)b * p.o_stride_b + (int64_t)h_q * p.o_stride_h + tid * 4;
    *reinterpret_cast<__half2*>(dst)     = __float22half2_rn(make_float2(acc[0] * inv_w, acc[1] * inv_w));
    *reinterpret_cast<__half2*>(dst + 2) = __float22half2_rn(make_float2(acc[2] * inv_w, acc[3] * inv_w));

    if (p.L != nullptr && tid == 0) {
        p.L[bh] = (sum_w > 0.0f) ? (max_lse + logf(sum_w)) : -1e30f;
    }
}

} // namespace v100_fa
