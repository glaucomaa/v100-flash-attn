#pragma once

#include "v100_flash_attn_api.h"
#include "v100_ptx_utils.cuh"
#include "v100_packed_args.cuh"

namespace v100_fa {

// SM_70 2x2 quad-pair forward: register-to-register HMMA.884 (zero SMEM for S/P).
// Optional paired V reads (WIDE_V), separate K/V buffers (SEPARATE_KV), and GQA row packing (PACK_G).
template <
    int D_PAD,
    int BC,
    int NUM_WARPS,
    bool IS_CAUSAL,
    bool EXACT_D,
    bool HAS_FEATURES,
    bool IS_PAGED,
    bool SEPARATE_KV = false,
    bool WIDE_V = false,
    bool SWIZZLE_K = true,
    int PACK_G = 0,
    bool COMPACT = (D_PAD == 256 && BC == 16),
    bool FULL_INT = false,
    KVDtype KV_DTYPE = KVDtype::FP16
>
__device__ __forceinline__ void flash_attn_fwd_tile_body(
    const FlashAttnFwdParams& p,
    __half* __restrict__ smem,
    int b,
    int h_q,
    int q_block_idx,
    float* partial,
    float* partial_lse
) {
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int BR = NUM_WARPS * (COMPACT ? 8 : 16);
    constexpr int SMEM_STRIDE = D_PAD + 8;
    // Four quad pairs cover disjoint 8-column score fragments at D256.
    constexpr int GROUPS = (COMPACT && BC == 32) ? 4 : 2;
    constexpr int BC_HALF = BC / GROUPS;
    constexpr int D_HALF = D_PAD / 2;
    constexpr int N_HALF_TILES = BC_HALF / 8;  // 2 (BC=32) or 4 (BC=64)
    constexpr int D_HALF_TILES = COMPACT ? 8 : D_HALF / 8;
    constexpr int KV_REGS = (BC * (D_PAD / 8)) / NUM_THREADS;
    constexpr float LOG2E = 1.4426950408889634f;

    constexpr int G = PACK_G > 0 ? PACK_G : 1;
    static_assert(!WIDE_V || (D_HALF_TILES % 2 == 0));
    static_assert(PACK_G == 0 || (EXACT_D && !HAS_FEATURES));
    __half* Q_smem  = smem;
    __half* KV_smem = Q_smem + BR * SMEM_STRIDE;

    __half* V_smem = KV_smem + (SEPARATE_KV ? BC * SMEM_STRIDE : 0);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int qp_m = qp >> 1;  // 0 or 1
    const int qp_k = qp % GROUPS;
    const int half_id = lane >> 4;
    const int t = lane & 3;

    const int bh = b * p.H_q + h_q;
    const int h_kv = h_q / (p.H_q / p.H_kv);

    // Resolve per-batch sequence lengths & base pointers (fixed / varlen / paged)
    int cur_Nq = p.N_q;
    int cur_Nkv = p.N_kv;
    int64_t q_off = (int64_t)b * p.q_stride_b + (int64_t)h_q * p.q_stride_h;
    int64_t k_off = IS_PAGED ? ((int64_t)h_kv * p.k_stride_h) : ((int64_t)b * p.k_stride_b + (int64_t)h_kv * p.k_stride_h);
    int64_t v_off = IS_PAGED ? ((int64_t)h_kv * p.v_stride_h) : ((int64_t)b * p.v_stride_b + (int64_t)h_kv * p.v_stride_h);

    if (p.cu_seqlens_q != nullptr) {
        int q_s = p.cu_seqlens_q[b];
        cur_Nq = p.cu_seqlens_q[b + 1] - q_s;
        q_off = (int64_t)q_s * p.q_stride_n + (int64_t)h_q * p.q_stride_h;
    }
    if (p.cache_seqlens != nullptr) {
        cur_Nkv = p.cache_seqlens[b];
    } else if (p.cu_seqlens_k != nullptr) {
        int k_s = p.cu_seqlens_k[b];
        cur_Nkv = p.cu_seqlens_k[b + 1] - k_s;
        if constexpr (!IS_PAGED) {
            k_off = (int64_t)k_s * p.k_stride_n + (int64_t)h_kv * p.k_stride_h;
            v_off = (int64_t)k_s * p.v_stride_n + (int64_t)h_kv * p.v_stride_h;
        }
    }

    const int q_start = PACK_G ? 0 : q_block_idx * BR;
    if (q_start >= cur_Nq) return;

    constexpr bool IS_Q8_KV = (KV_DTYPE != KVDtype::FP16);
    constexpr bool IS_FP8_KV = (KV_DTYPE == KVDtype::FP8_E4M3);
    const __half* Q_ptr = p.Q + q_off;
    const __half* K_ptr = p.K + k_off;
    const __half* V_ptr = p.V + v_off;
    const int8_t* K_i8_ptr = IS_Q8_KV ? (reinterpret_cast<const int8_t*>(p.K) + k_off) : nullptr;
    const int8_t* V_i8_ptr = IS_Q8_KV ? (reinterpret_cast<const int8_t*>(p.V) + v_off) : nullptr;
    const float* K_sc_ptr = IS_Q8_KV ? (p.k_scales + (int64_t)h_kv * p.k_scale_stride_h) : nullptr;
    const float* V_sc_ptr = IS_Q8_KV ? (p.v_scales + (int64_t)h_kv * p.v_scale_stride_h) : nullptr;
    const int32_t* block_table_b = IS_PAGED ? (p.block_table + (int64_t)b * p.block_table_stride_b) : nullptr;

    // Load Q tile [BR x D_PAD] into SMEM once
    if constexpr (PACK_G) {
        // Row r belongs to token r/G and query head h_q + r%G.
        for (int i = tid; i < BR * (D_PAD / 8); i += NUM_THREADS) {
            int r = i / (D_PAD / 8);
            int col = (i % (D_PAD / 8)) * 8;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (r / G < cur_Nq) {
                val = *reinterpret_cast<const uint4*>(Q_ptr + (r / G) * p.q_stride_n +
                                                       (r % G) * p.q_stride_h + col);
            }
            *reinterpret_cast<uint4*>(Q_smem + r * SMEM_STRIDE + col) = val;
        }
    } else {
        load_tile_g2s<BR, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D>(
            Q_smem, Q_ptr, p.q_stride_n, q_start, cur_Nq, p.D, tid);
    }

    const int causal_offset = p.causal_bottom_right ? (cur_Nkv - cur_Nq) : 0;
    const int win_left  = HAS_FEATURES ? p.window_size_left : -1;
    const int win_right = IS_CAUSAL ? 0 : (HAS_FEATURES ? p.window_size_right : -1);
    const int prefix_len = (HAS_FEATURES && p.prefix_lens != nullptr) ? p.prefix_lens[b] : 0;

    int kv_blk_start = 0;
    if constexpr (HAS_FEATURES) {
        if (win_left >= 0) {
            int min_k = q_start + causal_offset - win_left;
            if (min_k > 0) kv_blk_start = min_k / BC;
        }
    }
    int kv_end = cur_Nkv;
    if (IS_CAUSAL || (HAS_FEATURES && win_right >= 0)) {
        int max_k_blk = q_start + BR - 1 + causal_offset + (IS_CAUSAL ? 0 : win_right) + 1;
        if constexpr (HAS_FEATURES) {
            if (IS_CAUSAL && prefix_len > max_k_blk) max_k_blk = prefix_len;
        }
        if (max_k_blk < kv_end) kv_end = max_k_blk;
    }
    int kv_blk_end = (kv_end > 0) ? ((kv_end + BC - 1) / BC) : 0;
    if constexpr (PACK_G) {
        int tiles = kv_blk_end;
        kv_blk_start = int(int64_t(tiles) * blockIdx.x / gridDim.x);
        kv_blk_end = int(int64_t(tiles) * (blockIdx.x + 1) / gridDim.x);
    }

    // Preload first K tile
    if (kv_blk_start < kv_blk_end) {
        float4 k0_regs[KV_REGS];
        if constexpr (IS_Q8_KV) {
            static_assert(IS_PAGED && EXACT_D);
            load_paged_q8_tile_g2r<BC, D_PAD, NUM_THREADS, IS_FP8_KV>(
                k0_regs, K_i8_ptr, K_sc_ptr, block_table_b, p.page_block_size,
                p.k_stride_block, p.k_stride_n, p.k_scale_stride_block, p.k_scale_stride_n,
                kv_blk_start * BC, cur_Nkv, tid
            );
        } else if constexpr (IS_PAGED) {
            load_paged_tile_g2r<BC, D_PAD, NUM_THREADS, EXACT_D>(
                k0_regs, K_ptr, block_table_b, p.page_block_size, p.k_stride_block, p.k_stride_n,
                kv_blk_start * BC, cur_Nkv, p.D, tid
            );
        } else {
            load_tile_g2r<BC, D_PAD, NUM_THREADS, EXACT_D, FULL_INT>(
                k0_regs, K_ptr, p.k_stride_n, kv_blk_start * BC, cur_Nkv, p.D, tid
            );
        }
        store_tile_r2s<BC, D_PAD, SMEM_STRIDE, NUM_THREADS, SWIZZLE_K>(KV_smem, k0_regs, tid);
    }
    __syncthreads();

    // At D256 use the second pair for output columns 128..255.
    const int qp_q_row_base = COMPACT ? warp_id * 8 : warp_id * 16 + qp_m * 8;
    const int q_load_row = qp_q_row_base + half_id * 4 + t;
    const int k_load_row_base = qp_k * BC_HALF + (half_id ^ (SWIZZLE_K ? qp_k / (GROUPS / 2) : 0)) * 4 + t;

    // Bank-conflict-free D-tile column mapping (works in pairs of dt for LDS.128 on V!)
    // For D_PAD=32  (D_HALF_TILES=2):  dt=0..1 -> qp_k*16 + dt*8
    // For D_PAD=64  (D_HALF_TILES=4):  dt=0..3 -> qp_k*32 + dt*8
    // For D_PAD=128 (D_HALF_TILES=8):  dt=0..3 -> qp_k*32 + dt*8, dt=4..7 -> 64 + qp_k*32 + (dt-4)*8
    // D256 distributes the 256 output columns over all four quad pairs.
    auto d_tile_col = [&](int dt) -> int {
        if constexpr (GROUPS == 4) {
            return qp * 64 + dt * 8;
        } else if constexpr (D_PAD >= 128) {
            return (COMPACT ? qp_m * 128 : 0) + (dt >> 2) * 64 + qp_k * 32 + (dt & 3) * 8;
        } else {
            return qp_k * D_HALF + dt * 8;
        }
    };

    float O_acc[D_HALF_TILES][8];
    #pragma unroll
    for (int dt = 0; dt < D_HALF_TILES; ++dt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) O_acc[dt][i] = 0.0f;
    }

    float m_r0 = -1e30f, m_r1 = -1e30f;
    float l_r0 = 0.0f,   l_r1 = 0.0f;
    const float scale_log2 = p.softmax_scale_log2;
    const __half* q_row_ptr = Q_smem + q_load_row * SMEM_STRIDE;

    const float alibi_slope = (HAS_FEATURES && p.alibi_slopes != nullptr)
                                  ? p.alibi_slopes[(int64_t)b * p.alibi_stride_b + h_q]
                                  : 0.0f;
    const bool use_softcap = HAS_FEATURES && (p.softcap > 0.0f);
    const float inv_softcap = use_softcap ? (1.0f / p.softcap) : 0.0f;
    const bool use_dropout = HAS_FEATURES && (p.dropout_p > 0.0f);

    const bool is_hi_t = (t & 2) != 0;

    for (int kv_blk = kv_blk_start; kv_blk < kv_blk_end; ++kv_blk) {
        const int kv_start = kv_blk * BC;

        // Prefetch V[kv_blk] into registers (overlapped with QK^T!)
        float4 prefetch_regs[KV_REGS];
        if constexpr (IS_Q8_KV) {
            load_paged_q8_tile_g2r<BC, D_PAD, NUM_THREADS, IS_FP8_KV>(
                prefetch_regs, V_i8_ptr, V_sc_ptr, block_table_b, p.page_block_size,
                p.v_stride_block, p.v_stride_n, p.v_scale_stride_block, p.v_scale_stride_n,
                kv_start, cur_Nkv, tid
            );
        } else if constexpr (IS_PAGED) {
            load_paged_tile_g2r<BC, D_PAD, NUM_THREADS, EXACT_D>(
                prefetch_regs, V_ptr, block_table_b, p.page_block_size, p.v_stride_block, p.v_stride_n,
                kv_start, cur_Nkv, p.D, tid
            );
        } else {
            load_tile_g2r<BC, D_PAD, NUM_THREADS, EXACT_D, FULL_INT>(
                prefetch_regs, V_ptr, p.v_stride_n, kv_start, cur_Nkv, p.D, tid
            );
        }

        // S_half = Q[8 x D_PAD] @ K_half[BC/2 x D_PAD]^T
        float S[N_HALF_TILES][8];
        #pragma unroll
        for (int nt = 0; nt < N_HALF_TILES; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) S[nt][i] = 0.0f;
        }

        // At D256 each pair contributes half the dot product.
        constexpr bool SPLIT_D = COMPACT && GROUPS == 2;
        constexpr int K_WIDTH = SPLIT_D ? D_PAD / 2 : D_PAD;
        #pragma unroll
        for (int off = 0; off < K_WIDTH; off += 8) {
            int k = off + (SPLIT_D ? qp_m * K_WIDTH : 0);
            uint4 q_v = *reinterpret_cast<const uint4*>(q_row_ptr + k);
            #pragma unroll
            for (int nt = 0; nt < N_HALF_TILES; nt += 2) {
                uint4 k_v0 = *reinterpret_cast<const uint4*>(KV_smem + (k_load_row_base + nt * 8) * SMEM_STRIDE + k);
                if constexpr (N_HALF_TILES == 1) {
                    mma_m8n8k4_row_col(S[nt], q_v.x, q_v.y, k_v0.x, k_v0.y);
                    mma_m8n8k4_row_col(S[nt], q_v.z, q_v.w, k_v0.z, k_v0.w);
                } else {
                    uint4 k_v1 = *reinterpret_cast<const uint4*>(KV_smem + (k_load_row_base + (nt + 1) * 8) * SMEM_STRIDE + k);
                    mma_m8n8k4_row_col(S[nt],     q_v.x, q_v.y, k_v0.x, k_v0.y);
                    mma_m8n8k4_row_col(S[nt + 1], q_v.x, q_v.y, k_v1.x, k_v1.y);
                    mma_m8n8k4_row_col(S[nt],     q_v.z, q_v.w, k_v0.z, k_v0.w);
                    mma_m8n8k4_row_col(S[nt + 1], q_v.z, q_v.w, k_v1.z, k_v1.w);
                }
            }
        }

        if constexpr (SPLIT_D) {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                S[0][i] += __shfl_xor_sync(0xffffffff, S[0][i], 8);
        }

        // Barrier before overwriting K in shared SMEM with prefetched V.
        if constexpr (!SEPARATE_KV) __syncthreads();
        if constexpr (WIDE_V) {
            store_v_tile_r2s_lds128<BC, D_PAD, SMEM_STRIDE, NUM_THREADS>(V_smem, prefetch_regs, tid);
        } else {
            store_tile_r2s<BC, D_PAD, SMEM_STRIDE, NUM_THREADS>(V_smem, prefetch_regs, tid);
        }

        // The V store releases the prefetch registers. At D256 overlap
        // the next K load with both the softmax and the PV product.
        if constexpr (FULL_INT) {
            if (kv_blk + 1 < kv_blk_end) {
                load_tile_g2r<BC,D_PAD,NUM_THREADS,true,true>(
                    prefetch_regs, K_ptr, p.k_stride_n,
                    (kv_blk + 1) * BC, cur_Nkv, p.D, tid);
            }
        }

        // Online softmax (optional softcap, ALiBi, causal/window mask).
        const int acc_r0 = qp_q_row_base + half_id * 4 + (t & 1);
        const int g_r0 = q_start + acc_r0 / G;
        const int g_r1 = q_start + (acc_r0 + 2) / G;

        // If softcap or ALiBi is active, convert S to scaled space first
        float eff_scale_log2 = scale_log2;
        if constexpr (HAS_FEATURES) {
            if (use_softcap) {
                const float sc_factor = p.softmax_scale * inv_softcap;
                #pragma unroll
                for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        S[nt][i] = p.softcap * fast_tanh(S[nt][i] * sc_factor);
                    }
                }
                eff_scale_log2 = LOG2E;
            }
            if (alibi_slope != 0.0f) {
                const int c_off = (t & 2);
                const float s_mult = use_softcap ? 1.0f : p.softmax_scale;
                #pragma unroll
                for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                    const int col_base = kv_start + qp_k * BC_HALF + nt * 8 + c_off;
                    S[nt][0] = S[nt][0] * s_mult + alibi_slope * (float)(col_base     - g_r0 - causal_offset);
                    S[nt][1] = S[nt][1] * s_mult + alibi_slope * (float)(col_base + 1 - g_r0 - causal_offset);
                    S[nt][4] = S[nt][4] * s_mult + alibi_slope * (float)(col_base + 4 - g_r0 - causal_offset);
                    S[nt][5] = S[nt][5] * s_mult + alibi_slope * (float)(col_base + 5 - g_r0 - causal_offset);

                    S[nt][2] = S[nt][2] * s_mult + alibi_slope * (float)(col_base     - g_r1 - causal_offset);
                    S[nt][3] = S[nt][3] * s_mult + alibi_slope * (float)(col_base + 1 - g_r1 - causal_offset);
                    S[nt][6] = S[nt][6] * s_mult + alibi_slope * (float)(col_base + 4 - g_r1 - causal_offset);
                    S[nt][7] = S[nt][7] * s_mult + alibi_slope * (float)(col_base + 5 - g_r1 - causal_offset);
                }
                eff_scale_log2 = LOG2E;
            }
        }

        const bool need_bound_mask = !FULL_INT && (kv_start + BC > cur_Nkv);
        const bool need_right_mask = (IS_CAUSAL || (HAS_FEATURES && win_right >= 0)) &&
                                     (kv_start + BC > q_start + causal_offset + (IS_CAUSAL ? 0 : win_right));
        const bool need_left_mask  = HAS_FEATURES && (win_left >= 0) &&
                                     (kv_start < q_start + BR - 1 + causal_offset - win_left);

        if (need_bound_mask || need_right_mask || need_left_mask) {
            const int c_off = (t & 2);
            const int pref_lim = (HAS_FEATURES && IS_CAUSAL) ? (prefix_len - 1) : -1;
            const int rlim_r0 = (IS_CAUSAL || (HAS_FEATURES && win_right >= 0))
                                    ? min(cur_Nkv - 1, max(g_r0 + causal_offset + (IS_CAUSAL ? 0 : win_right), pref_lim))
                                    : (cur_Nkv - 1);
            const int rlim_r1 = (IS_CAUSAL || (HAS_FEATURES && win_right >= 0))
                                    ? min(cur_Nkv - 1, max(g_r1 + causal_offset + (IS_CAUSAL ? 0 : win_right), pref_lim))
                                    : (cur_Nkv - 1);
            const int llim_r0 = (HAS_FEATURES && win_left >= 0) ? (g_r0 + causal_offset - win_left) : 0;
            const int llim_r1 = (HAS_FEATURES && win_left >= 0) ? (g_r1 + causal_offset - win_left) : 0;

            #pragma unroll
            for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                const int col_base = kv_start + qp_k * BC_HALF + nt * 8 + c_off;
                if (col_base     > rlim_r0 || (HAS_FEATURES && col_base     < llim_r0)) S[nt][0] = -1e30f;
                if (col_base + 1 > rlim_r0 || (HAS_FEATURES && col_base + 1 < llim_r0)) S[nt][1] = -1e30f;
                if (col_base + 4 > rlim_r0 || (HAS_FEATURES && col_base + 4 < llim_r0)) S[nt][4] = -1e30f;
                if (col_base + 5 > rlim_r0 || (HAS_FEATURES && col_base + 5 < llim_r0)) S[nt][5] = -1e30f;

                if (col_base     > rlim_r1 || (HAS_FEATURES && col_base     < llim_r1)) S[nt][2] = -1e30f;
                if (col_base + 1 > rlim_r1 || (HAS_FEATURES && col_base + 1 < llim_r1)) S[nt][3] = -1e30f;
                if (col_base + 4 > rlim_r1 || (HAS_FEATURES && col_base + 4 < llim_r1)) S[nt][6] = -1e30f;
                if (col_base + 5 > rlim_r1 || (HAS_FEATURES && col_base + 5 < llim_r1)) S[nt][7] = -1e30f;
            }
        }

        float m_r0_new = m_r0;
        float m_r1_new = m_r1;
        #pragma unroll
        for (int nt = 0; nt < N_HALF_TILES; ++nt) {
            m_r0_new = fmaxf(m_r0_new, fmaxf(fmaxf(S[nt][0], S[nt][1]), fmaxf(S[nt][4], S[nt][5])));
            m_r1_new = fmaxf(m_r1_new, fmaxf(fmaxf(S[nt][2], S[nt][3]), fmaxf(S[nt][6], S[nt][7])));
        }
        m_r0_new = fmaxf(m_r0_new, __shfl_xor_sync(0xffffffff, m_r0_new, 2));
        m_r1_new = fmaxf(m_r1_new, __shfl_xor_sync(0xffffffff, m_r1_new, 2));
        m_r0_new = fmaxf(m_r0_new, __shfl_xor_sync(0xffffffff, m_r0_new, 4));
        m_r1_new = fmaxf(m_r1_new, __shfl_xor_sync(0xffffffff, m_r1_new, 4));

        if constexpr (GROUPS == 4) {
            m_r0_new = fmaxf(m_r0_new, __shfl_xor_sync(0xffffffff, m_r0_new, 8));
            m_r1_new = fmaxf(m_r1_new, __shfl_xor_sync(0xffffffff, m_r1_new, 8));
        }
        const float alpha_r0 = (m_r0_new > -1e29f) ? fast_exp2((m_r0 - m_r0_new) * eff_scale_log2) : 1.0f;
        const float alpha_r1 = (m_r1_new > -1e29f) ? fast_exp2((m_r1 - m_r1_new) * eff_scale_log2) : 1.0f;
        m_r0 = m_r0_new;
        m_r1 = m_r1_new;

        // Skip 64 FP32 multiplies per lane if the warp kept its maxima.
        if (!FULL_INT || __any_sync(0xffffffff, alpha_r0 != 1.f || alpha_r1 != 1.f)) {
            #pragma unroll
            for (int dt = 0; dt < D_HALF_TILES; ++dt) {
                O_acc[dt][0] *= alpha_r0;
                O_acc[dt][1] *= alpha_r0;
                O_acc[dt][4] *= alpha_r0;
                O_acc[dt][5] *= alpha_r0;
                O_acc[dt][2] *= alpha_r1;
                O_acc[dt][3] *= alpha_r1;
                O_acc[dt][6] *= alpha_r1;
                O_acc[dt][7] *= alpha_r1;
            }
        }

        const float neg_m0_s = (m_r0 > -1e29f) ? (-m_r0 * eff_scale_log2) : 0.0f;
        const float neg_m1_s = (m_r1 > -1e29f) ? (-m_r1 * eff_scale_log2) : 0.0f;
        float sum_r0 = 0.0f;
        float sum_r1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_HALF_TILES; ++nt) {
            S[nt][0] = fast_exp2(fmaf(S[nt][0], eff_scale_log2, neg_m0_s));
            S[nt][1] = fast_exp2(fmaf(S[nt][1], eff_scale_log2, neg_m0_s));
            S[nt][4] = fast_exp2(fmaf(S[nt][4], eff_scale_log2, neg_m0_s));
            S[nt][5] = fast_exp2(fmaf(S[nt][5], eff_scale_log2, neg_m0_s));
            sum_r0 += (S[nt][0] + S[nt][1]) + (S[nt][4] + S[nt][5]);

            S[nt][2] = fast_exp2(fmaf(S[nt][2], eff_scale_log2, neg_m1_s));
            S[nt][3] = fast_exp2(fmaf(S[nt][3], eff_scale_log2, neg_m1_s));
            S[nt][6] = fast_exp2(fmaf(S[nt][6], eff_scale_log2, neg_m1_s));
            S[nt][7] = fast_exp2(fmaf(S[nt][7], eff_scale_log2, neg_m1_s));
            sum_r1 += (S[nt][2] + S[nt][3]) + (S[nt][6] + S[nt][7]);

            if constexpr (HAS_FEATURES) {
                if (use_dropout) {
                    const uint32_t col_blk = (kv_start + qp_k * BC_HALF + nt * 8) / 4 + ((t & 2) >> 1);
                    float4 u0 = philox_uniform4(p.philox_seed, p.philox_offset, bh, g_r0, col_blk);
                    float4 u1 = philox_uniform4(p.philox_seed, p.philox_offset, bh, g_r1, col_blk);
                    S[nt][0] = (u0.x < p.dropout_p) ? 0.0f : (S[nt][0] * p.rp_dropout);
                    S[nt][1] = (u0.y < p.dropout_p) ? 0.0f : (S[nt][1] * p.rp_dropout);
                    S[nt][4] = (u0.z < p.dropout_p) ? 0.0f : (S[nt][4] * p.rp_dropout);
                    S[nt][5] = (u0.w < p.dropout_p) ? 0.0f : (S[nt][5] * p.rp_dropout);

                    S[nt][2] = (u1.x < p.dropout_p) ? 0.0f : (S[nt][2] * p.rp_dropout);
                    S[nt][3] = (u1.y < p.dropout_p) ? 0.0f : (S[nt][3] * p.rp_dropout);
                    S[nt][6] = (u1.z < p.dropout_p) ? 0.0f : (S[nt][6] * p.rp_dropout);
                    S[nt][7] = (u1.w < p.dropout_p) ? 0.0f : (S[nt][7] * p.rp_dropout);
                }
            }
        }
        // The reduced max (hence alpha) is common to all four lanes.
        l_r0 = fmaf(l_r0, alpha_r0, sum_r0);
        l_r1 = fmaf(l_r1, alpha_r1, sum_r1);

        __syncthreads();

        // Prefetch K[kv_blk + 1] into registers (overlapped with PV!)
        if (!FULL_INT && kv_blk + 1 < kv_blk_end) {
            if constexpr (IS_Q8_KV) {
                load_paged_q8_tile_g2r<BC, D_PAD, NUM_THREADS, IS_FP8_KV>(
                    prefetch_regs, K_i8_ptr, K_sc_ptr, block_table_b, p.page_block_size,
                    p.k_stride_block, p.k_stride_n, p.k_scale_stride_block, p.k_scale_stride_n,
                    (kv_blk + 1) * BC, cur_Nkv, tid
                );
            } else if constexpr (IS_PAGED) {
                load_paged_tile_g2r<BC, D_PAD, NUM_THREADS, EXACT_D>(
                    prefetch_regs, K_ptr, block_table_b, p.page_block_size, p.k_stride_block, p.k_stride_n,
                    (kv_blk + 1) * BC, cur_Nkv, p.D, tid
                );
            } else {
                load_tile_g2r<BC, D_PAD, NUM_THREADS, EXACT_D>(
                    prefetch_regs, K_ptr, p.k_stride_n, (kv_blk + 1) * BC, cur_Nkv, p.D, tid
                );
            }
        }

        // P @ V accumulation; barriers protect K/V SMEM reuse across iterations.
        #pragma unroll
        for (int nt = 0; nt < N_HALF_TILES; ++nt) {
            #pragma unroll
            for (int slice = 0; slice < 2; ++slice) {
                int i = 4 * slice;
                uint32_t r0 = pack_f32_to_h2(S[nt][i], S[nt][i + 1]);
                uint32_t r1 = pack_f32_to_h2(S[nt][i + 2], S[nt][i + 3]);
                uint32_t other = __shfl_xor_sync(0xffffffff, is_hi_t ? r0 : r1, 2);
                uint32_t a0 = is_hi_t ? other : r0;
                uint32_t a1 = is_hi_t ? r1 : other;
                #pragma unroll
                for (int peer = 0; peer < GROUPS; ++peer) {
                    if (peer) {
                        a0 = __shfl_xor_sync(0xffffffff, a0, 4 * (peer ^ (peer-1)));
                        a1 = __shfl_xor_sync(0xffffffff, a1, 4 * (peer ^ (peer-1)));
                    }
                    int row = (qp_k ^ peer) * BC_HALF + t + nt * 8 + i;
                    const __half* vp = V_smem + row * SMEM_STRIDE + half_id * (WIDE_V ? 8 : 4);
                    #pragma unroll
                    for (int dt = 0; dt < D_HALF_TILES; dt += WIDE_V ? 2 : 1) {
                        if constexpr (WIDE_V) {
                            uint4 v = *reinterpret_cast<const uint4*>(vp + d_tile_col(dt));
                            mma_m8n8k4_row_row(O_acc[dt], a0, a1, v.x, v.y);
                            mma_m8n8k4_row_row(O_acc[dt + 1], a0, a1, v.z, v.w);
                        } else {
                            uint2 v = *reinterpret_cast<const uint2*>(vp + d_tile_col(dt));
                            mma_m8n8k4_row_row(O_acc[dt], a0, a1, v.x, v.y);
                        }
                    }
                }
            }
        }
        if (kv_blk + 1 < kv_blk_end) {
            if constexpr (!SEPARATE_KV) __syncthreads();
            store_tile_r2s<BC, D_PAD, SMEM_STRIDE, NUM_THREADS, SWIZZLE_K>(KV_smem, prefetch_regs, tid);
            __syncthreads();
        }
    }

    l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 2);
    l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 2);
    l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 4);
    l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 4);

    if constexpr (GROUPS == 4) {
        l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 8);
        l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 8);
    }

    // Epilogue: normalize O_acc, store O and optional LSE.
    const int acc_r0 = qp_q_row_base + half_id * 4 + (t & 1);
    const int g_r0 = q_start + acc_r0;
    const int g_r1 = g_r0 + 2;
    const int c_off = (t & 2);

    const float eff_scale = (HAS_FEATURES && (use_softcap || alibi_slope != 0.0f)) ? 1.0f : p.softmax_scale;
    float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
    float lse_r0 = (l_r0 > 0.0f) ? (m_r0 * eff_scale + logf(l_r0)) : -1e30f;
    float lse_r1 = (l_r1 > 0.0f) ? (m_r1 * eff_scale + logf(l_r1)) : -1e30f;
    if constexpr (HAS_FEATURES) {
        if (p.s_aux != nullptr) {
            const float sink = p.s_aux[h_q];
            float m0_nat = (l_r0 > 0.0f) ? (m_r0 * eff_scale) : -1e30f;
            float m0_new = fmaxf(m0_nat, sink);
            float a0 = (l_r0 > 0.0f) ? expf(m0_nat - m0_new) : 0.0f;
            float l0_new = l_r0 * a0 + expf(sink - m0_new);
            inv_l0 = (l0_new > 0.0f) ? (a0 / l0_new) : 0.0f;
            lse_r0 = (l0_new > 0.0f) ? (m0_new + logf(l0_new)) : -1e30f;

            float m1_nat = (l_r1 > 0.0f) ? (m_r1 * eff_scale) : -1e30f;
            float m1_new = fmaxf(m1_nat, sink);
            float a1 = (l_r1 > 0.0f) ? expf(m1_nat - m1_new) : 0.0f;
            float l1_new = l_r1 * a1 + expf(sink - m1_new);
            inv_l1 = (l1_new > 0.0f) ? (a1 / l1_new) : 0.0f;
            lse_r1 = (l1_new > 0.0f) ? (m1_new + logf(l1_new)) : -1e30f;
        }
    }

    if constexpr (PACK_G) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int row = acc_r0 + r * 2;
            int token = row / G;
            if (token >= cur_Nq) continue;
            int head = h_q + row % G;
            int64_t idx = (((int64_t)b * p.H_q + head) * p.N_q + token) * gridDim.x + blockIdx.x;
            float inv = r ? inv_l1 : inv_l0;
            if (qp_k == 0 && !is_hi_t) {
                float l = r ? l_r1 : l_r0;
                float m = r ? m_r1 : m_r0;
                float lse = l > 0 ? m * p.softmax_scale + logf(l) : -1e30f;
                if (partial) partial_lse[idx] = lse;
                else if (p.L) p.L[b*p.l_stride_b + head*p.l_stride_h + token*p.l_stride_n] = lse;
            }
            #pragma unroll
            for (int dt = 0; dt < D_HALF_TILES; ++dt) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int col = d_tile_col(dt) + c_off + j * 4;
                    int i = r * 2 + j * 4;
                    float x = O_acc[dt][i] * inv, y = O_acc[dt][i + 1] * inv;
                    if (partial) {
                        *reinterpret_cast<float2*>(partial + idx * D_PAD + col) = make_float2(x, y);
                    } else {
                        __half* out = p.O + b*p.o_stride_b + head*p.o_stride_h + token*p.o_stride_n;
                        *reinterpret_cast<uint32_t*>(out + col) = pack_f32_to_h2(x, y);
                    }
                }
            }
        }
        return;
    }

    int64_t o_off = (p.cu_seqlens_q != nullptr)
                        ? ((int64_t)p.cu_seqlens_q[b] * p.o_stride_n + (int64_t)h_q * p.o_stride_h)
                        : ((int64_t)b * p.o_stride_b + (int64_t)h_q * p.o_stride_h);
    __half* O_ptr = p.O + o_off;

    if (g_r0 < cur_Nq) {
        __half* out_r0 = O_ptr + (int64_t)g_r0 * p.o_stride_n;
        #pragma unroll
        for (int dt = 0; dt < D_HALF_TILES; ++dt) {
            int col = d_tile_col(dt) + c_off;
            if (EXACT_D || col + 1 < p.D) {
                *reinterpret_cast<uint32_t*>(out_r0 + col) = pack_f32_to_h2(O_acc[dt][0] * inv_l0, O_acc[dt][1] * inv_l0);
            }
            if (EXACT_D || col + 5 < p.D) {
                *reinterpret_cast<uint32_t*>(out_r0 + col + 4) = pack_f32_to_h2(O_acc[dt][4] * inv_l0, O_acc[dt][5] * inv_l0);
            }
        }
    }
    if (g_r1 < cur_Nq) {
        __half* out_r1 = O_ptr + (int64_t)g_r1 * p.o_stride_n;
        #pragma unroll
        for (int dt = 0; dt < D_HALF_TILES; ++dt) {
            int col = d_tile_col(dt) + c_off;
            if (EXACT_D || col + 1 < p.D) {
                *reinterpret_cast<uint32_t*>(out_r1 + col) = pack_f32_to_h2(O_acc[dt][2] * inv_l1, O_acc[dt][3] * inv_l1);
            }
            if (EXACT_D || col + 5 < p.D) {
                *reinterpret_cast<uint32_t*>(out_r1 + col + 4) = pack_f32_to_h2(O_acc[dt][6] * inv_l1, O_acc[dt][7] * inv_l1);
            }
        }
    }

    // Store LSE = m_r * eff_scale + logf(l_r) once per row (only qp_k==0 and (t&2)==0!)
    if (p.L != nullptr && qp_k == 0 && !is_hi_t && (!COMPACT || qp_m == 0)) {
        int64_t l_off = (p.cu_seqlens_q != nullptr)
                            ? ((int64_t)p.cu_seqlens_q[b] * p.l_stride_n + (int64_t)h_q * p.l_stride_h)
                            : ((int64_t)b * p.l_stride_b + (int64_t)h_q * p.l_stride_h);
        float* L_ptr = p.L + l_off;
        if (g_r0 < cur_Nq) {
            L_ptr[(int64_t)g_r0 * p.l_stride_n] = lse_r0;
        }
        if (g_r1 < cur_Nq) {
            L_ptr[(int64_t)g_r1 * p.l_stride_n] = lse_r1;
        }
    }
}

template <
    int D_PAD,
    int BC,
    int NUM_WARPS,
    bool IS_CAUSAL,
    bool EXACT_D,
    bool HAS_FEATURES,
    bool IS_PAGED,
    int MIN_BLOCKS,
    bool SEPARATE_KV = false,
    bool WIDE_V = false,
    bool SWIZZLE_K = true,
    int PACK_G = 0,
    bool COMPACT = (D_PAD == 256 && BC == 16),
    typename Payload = FlashAttnFwdParams,
    KVDtype KV_DTYPE = KVDtype::FP16
>
__global__ void __launch_bounds__(NUM_WARPS * 32, MIN_BLOCKS)
flash_attn_fwd_sm70_kernel(const Payload args, float* partial = nullptr, float* partial_lse = nullptr) {
    const FlashAttnFwdParams p = args;
    constexpr bool FULL_INT = D_PAD == 256 && std::is_same_v<Payload, DenseFwdArgs>;
    constexpr int G = PACK_G > 0 ? PACK_G : 1;
    extern __shared__ __half smem[];
    const int q_block_idx = IS_CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int bh = blockIdx.y * G;
    const int b = bh / p.H_q;
    const int h_q = bh % p.H_q;
    flash_attn_fwd_tile_body<D_PAD, BC, NUM_WARPS, IS_CAUSAL, EXACT_D, HAS_FEATURES,
                             IS_PAGED, SEPARATE_KV, WIDE_V, SWIZZLE_K, PACK_G, COMPACT, FULL_INT, KV_DTYPE>(
        p, smem, b, h_q, q_block_idx, partial, partial_lse
    );
}

} // namespace v100_fa

#include "v100_persistent_fwd.cuh"

namespace v100_fa {

// Forward host dispatcher.
template <int D_PAD, int BC, int NUM_WARPS, bool EXACT_D, bool HAS_FEATURES, bool IS_PAGED, int MIN_BLOCKS,
          bool SEPARATE_KV = false, bool WIDE_V = false, bool WIDE_CAUSAL = WIDE_V, KVDtype KV_DTYPE = KVDtype::FP16>
inline cudaError_t dispatch_fwd_causal(const FlashAttnFwdParams& p, cudaStream_t stream) {
    constexpr bool IS_Q8_KV = (KV_DTYPE != KVDtype::FP16);
    constexpr int BR = NUM_WARPS * (D_PAD == 256 && BC == 16 ? 8 : 16);
    constexpr int SMEM_BYTES = (BR + (SEPARATE_KV ? 2 : 1) * BC) * (D_PAD + 8) * sizeof(__half);
    const int max_q_blks = (p.N_q + BR - 1) / BR;
    dim3 block(NUM_WARPS * 32);

    // Graph-Safe persistent varlen path (fixed grid, zero host metadata/sync, CUDA Graph replayable).
    if constexpr (EXACT_D && (D_PAD == 64 || D_PAD == 128 || D_PAD == 256)) {
        if (p.graph_cu_m_blocks != nullptr && p.graph_total_tiles != nullptr && p.graph_tile_counter != nullptr) {
            constexpr bool compact = D_PAD == 256 && BC == 16;
            constexpr int graph_min_blocks = (IS_Q8_KV && D_PAD == 64 && MIN_BLOCKS >= 3)
                ? 2 : ((MIN_BLOCKS >= 6) ? 4 : ((MIN_BLOCKS >= 4 && D_PAD <= 80) ? 3 : MIN_BLOCKS));
            const int ctas = 80 * graph_min_blocks;
            auto gk = p.is_causal
                ? flash_attn_fwd_graph_varlen_kernel<D_PAD,BC,NUM_WARPS,true,EXACT_D,HAS_FEATURES,
                      IS_PAGED,MIN_BLOCKS,SEPARATE_KV,WIDE_CAUSAL,true,compact,KV_DTYPE>
                : flash_attn_fwd_graph_varlen_kernel<D_PAD,BC,NUM_WARPS,false,EXACT_D,HAS_FEATURES,
                      IS_PAGED,MIN_BLOCKS,SEPARATE_KV,WIDE_V,true,compact,KV_DTYPE>;
            if constexpr (SMEM_BYTES > 49152)
                cudaFuncSetAttribute(gk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            gk<<<dim3(ctas), block, SMEM_BYTES, stream>>>(p);
            return cudaGetLastError();
        }
    }

    // Persistent longest-KV-first work-stealing scheduler for unbalanced / mixed varlen batches.
    if constexpr (!IS_Q8_KV) {
        const int pv_mode = persistent_varlen_mode();
        const bool varlen_unbalanced =
            (p.total_q > 0 && int64_t(p.B) * p.N_q * 4 > int64_t(p.total_q) * 5) ||
            (p.total_k > 0 && int64_t(p.B) * p.N_kv * 4 > int64_t(p.total_k) * 5) ||
            (p.total_q == 0 && p.total_k == 0);
        if (p.cu_seqlens_q != nullptr && p.B >= 2 && max_q_blks > 0 &&
            p.B <= 65535 && max_q_blks <= 65535 &&
            int64_t(p.B) * max_q_blks <= kPersistentFwdMaxItems &&
            (pv_mode == 1 || (pv_mode < 0 && varlen_unbalanced))) {
            uint32_t* sched = nullptr;
            uint32_t gen = 0;
            if (get_persistent_fwd_sched(sched, gen)) {
                constexpr bool compact = D_PAD == 256 && BC == 16;
                int64_t max_work = int64_t(p.B) * max_q_blks * p.H_q;
                int ctas = 80 * MIN_BLOCKS;
                if (max_work < ctas) ctas = int(max_work);
                if (ctas < 1) ctas = 1;
                auto pk = p.is_causal
                    ? flash_attn_fwd_persistent_varlen_kernel<D_PAD,BC,NUM_WARPS,true,EXACT_D,HAS_FEATURES,
                          IS_PAGED,MIN_BLOCKS,SEPARATE_KV,WIDE_CAUSAL,true,compact>
                    : flash_attn_fwd_persistent_varlen_kernel<D_PAD,BC,NUM_WARPS,false,EXACT_D,HAS_FEATURES,
                          IS_PAGED,MIN_BLOCKS,SEPARATE_KV,WIDE_V,true,compact>;
                if constexpr (SMEM_BYTES > 49152)
                    cudaFuncSetAttribute(pk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
                pk<<<dim3(ctas), block, SMEM_BYTES, stream>>>(p, sched, gen);
                return cudaGetLastError();
            }
        }
    }

    dim3 grid(max_q_blks, p.B * p.H_q);
    auto run = [&](const auto& args) {
        using Payload = std::decay_t<decltype(args)>;
        constexpr bool compact = D_PAD == 256 && BC == 16;
        auto k = p.is_causal
            ? flash_attn_fwd_sm70_kernel<D_PAD,BC,NUM_WARPS,true,EXACT_D,HAS_FEATURES,
                  IS_PAGED,MIN_BLOCKS,SEPARATE_KV,WIDE_CAUSAL,true,0,compact,Payload,KV_DTYPE>
            : flash_attn_fwd_sm70_kernel<D_PAD,BC,NUM_WARPS,false,EXACT_D,HAS_FEATURES,
                  IS_PAGED,MIN_BLOCKS,SEPARATE_KV,WIDE_V,true,0,compact,Payload,KV_DTYPE>;
        if constexpr (SMEM_BYTES > 49152)
            cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        k<<<grid,block,SMEM_BYTES,stream>>>(args,nullptr,nullptr);
    };
    if constexpr (EXACT_D && !HAS_FEATURES && !IS_PAGED && !IS_Q8_KV) {
        const bool full_offsets = D_PAD != 256 ||
            (p.N_q > 0 && p.N_q % BC == 0 && p.q_stride_n >= 0 &&
             p.q_stride_n <= (INT32_MAX - D_PAD) / p.N_q);
        if (full_offsets && DenseFwdArgs::supports(p)) run(DenseFwdArgs(p));
        else run(p);
    } else {
        run(p);
    }
    return cudaGetLastError();
}

inline bool fwd_has_features(const FlashAttnFwdParams& p) {
    return (p.window_size_left >= 0) ||
           (!p.is_causal && p.window_size_right >= 0) ||
           (p.softcap > 0.0f) ||
           (p.alibi_slopes != nullptr) ||
           (p.dropout_p > 0.0f) ||
           (p.s_aux != nullptr) ||
           (p.prefix_lens != nullptr);
}

inline KVDtype resolve_kv_dtype(const FlashAttnFwdParams& p) {
    if (p.kv_dtype == int(KVDtype::FP8_E4M3)) return KVDtype::FP8_E4M3;
    if (p.kv_dtype == int(KVDtype::INT8_PTH) || p.k_scales != nullptr) return KVDtype::INT8_PTH;
    return KVDtype::FP16;
}

inline cudaError_t launch_flash_attn_fwd_d64_sm70(const FlashAttnFwdParams& p, cudaStream_t stream = 0) {
    const bool has_feat = fwd_has_features(p);
    const bool is_paged = (p.block_table != nullptr);
    const KVDtype kv_dt = resolve_kv_dtype(p);
    if (kv_dt != KVDtype::FP16) {
        if (!is_paged || p.k_scales == nullptr || p.v_scales == nullptr || p.D != 64) return cudaErrorNotSupported;
        if (kv_dt == KVDtype::FP8_E4M3) {
            if (!has_feat) return dispatch_fwd_causal<64, 32, 4, true, false, true, 2, false, false, true,  KVDtype::FP8_E4M3>(p, stream);
            return                dispatch_fwd_causal<64, 32, 4, true, true,  true, 2, false, false, false, KVDtype::FP8_E4M3>(p, stream);
        }
        if (!has_feat) return dispatch_fwd_causal<64, 32, 4, true, false, true, 3, false, false, true,  KVDtype::INT8_PTH>(p, stream);
        return                dispatch_fwd_causal<64, 32, 4, true, true,  true, 2, false, false, false, KVDtype::INT8_PTH>(p, stream);
    }
    if (p.D == 32) {
        if (!has_feat && !is_paged) return dispatch_fwd_causal<32, 64, 4, true, false, false, 3>(p, stream);
        if (is_paged)               return dispatch_fwd_causal<32, 64, 4, true, true,  true,  2>(p, stream);
        return                             dispatch_fwd_causal<32, 64, 4, true, true,  false, 2>(p, stream);
    }
    if (p.D == 64) {
#if defined(V100_FA_SEPARATE_KV)
        if (!has_feat && !is_paged) return dispatch_fwd_causal<64,32,8,true,false,false,2,true,true>(p, stream);
#elif defined(V100_FA_WIDE_V)
        if (!has_feat && !is_paged) return dispatch_fwd_causal<64,64,8,true,false,false,2,false,true>(p, stream);
#endif
        if (!has_feat && !is_paged) return dispatch_fwd_causal<64,32,4,true,false,false,4,false,false,true>(p, stream);
        if (!has_feat && is_paged)  return dispatch_fwd_causal<64, 32, 4, true, false, true,  3, false, false, true>(p, stream);
        if (is_paged)               return dispatch_fwd_causal<64, 32, 4, true, true,  true,  2>(p, stream);
        return                             dispatch_fwd_causal<64, 32, 4, true, true,  false, 2>(p, stream);
    }
    return cudaErrorNotSupported;
}

inline cudaError_t launch_flash_attn_fwd_d128_sm70(const FlashAttnFwdParams& p, cudaStream_t stream = 0) {
    const bool has_feat = fwd_has_features(p);
    const bool is_paged = (p.block_table != nullptr);
    const KVDtype kv_dt = resolve_kv_dtype(p);
    if (kv_dt != KVDtype::FP16) {
        if (!is_paged || p.k_scales == nullptr || p.v_scales == nullptr || p.D != 128) return cudaErrorNotSupported;
        if (kv_dt == KVDtype::FP8_E4M3) {
            if (!has_feat) return dispatch_fwd_causal<128, 16, 4, true, false, true, 2, false, false, false, KVDtype::FP8_E4M3>(p, stream);
            return                dispatch_fwd_causal<128, 16, 4, true, true,  true, 2, false, false, false, KVDtype::FP8_E4M3>(p, stream);
        }
        if (!has_feat) return dispatch_fwd_causal<128, 16, 4, true, false, true, 3, false, false, false, KVDtype::INT8_PTH>(p, stream);
        return                dispatch_fwd_causal<128, 16, 4, true, true,  true, 2, false, false, false, KVDtype::INT8_PTH>(p, stream);
    }
    if (p.D == 80 || p.D == 96) {
        auto native = [&](auto tag) {
            constexpr int D = decltype(tag)::value;
            constexpr int N = D == 80 ? 64 : 32;
            if (is_paged) return dispatch_fwd_causal<D, N, 4, true, true, true, 2>(p, stream);
            if (has_feat) return dispatch_fwd_causal<D, N, 4, true, true, false, 2>(p, stream);
            if constexpr (D == 80)
                return dispatch_fwd_causal<80,32,2,true,false,false,6>(p, stream);
            else
                return dispatch_fwd_causal<96,32,4,true,false,false,3>(p, stream);
        };
        return p.D == 80 ? native(std::integral_constant<int, 80>{})
                         : native(std::integral_constant<int, 96>{});
    }
    if (p.D == 128) {
#if defined(V100_FA_WIDE_V)
        if (!has_feat && !is_paged) return dispatch_fwd_causal<128,32,8,true,false,false,2,false,true>(p, stream);
#endif
        if (!has_feat && !is_paged) return dispatch_fwd_causal<128, 16, 4, true, false, false, 3>(p, stream);
        if (!has_feat && is_paged)  return dispatch_fwd_causal<128, 16, 4, true, false, true,  3>(p, stream);
        if (is_paged)               return dispatch_fwd_causal<128, 16, 4, true, true,  true,  2>(p, stream);
        return                             dispatch_fwd_causal<128, 16, 4, true, true,  false, 2>(p, stream);
    }
    if (p.D > 64 && p.D < 128 && (p.D % 8 == 0)) {
        // Covers D=72, 88, 104, 112, 120 via padded SMEM D_PAD=128
        if (is_paged) return dispatch_fwd_causal<128, 16, 4, false, true, true,  2>(p, stream);
        if (!has_feat) return dispatch_fwd_causal<128, 16, 4, false, false, false, 2>(p, stream);
        return               dispatch_fwd_causal<128, 16, 4, false, true, false, 2>(p, stream);
    }
    return cudaErrorNotSupported;
}

inline cudaError_t launch_flash_attn_fwd_d256_sm70(const FlashAttnFwdParams& p, cudaStream_t stream = 0) {
    const bool has_feat = fwd_has_features(p);
    const bool is_paged = (p.block_table != nullptr);
    const KVDtype kv_dt = resolve_kv_dtype(p);
    if (kv_dt != KVDtype::FP16) {
        if (!is_paged || p.k_scales == nullptr || p.v_scales == nullptr || p.D != 256) return cudaErrorNotSupported;
        if (kv_dt == KVDtype::FP8_E4M3) {
            if (!has_feat) return dispatch_fwd_causal<256, 16, 4, true, false, true, 2, false, true,  true,  KVDtype::FP8_E4M3>(p, stream);
            return                dispatch_fwd_causal<256, 16, 4, true, true,  true, 1, false, false, false, KVDtype::FP8_E4M3>(p, stream);
        }
        if (!has_feat) return dispatch_fwd_causal<256, 16, 4, true, false, true, 2, false, true,  true,  KVDtype::INT8_PTH>(p, stream);
        return                dispatch_fwd_causal<256, 16, 4, true, true,  true, 1, false, false, false, KVDtype::INT8_PTH>(p, stream);
    }
    if (p.D == 256) {
        if (!has_feat && is_paged)  return dispatch_fwd_causal<256, 16, 4, true, false, true,  2, false, true>(p, stream);
        if (is_paged)               return dispatch_fwd_causal<256, 16, 4, true, true,  true,  1>(p, stream);
        if (!has_feat)              return dispatch_fwd_causal<256, 16, 4, true, false, false, 3, false, true>(p, stream);
        return                             dispatch_fwd_causal<256, 16, 4, true, true,  false, 1>(p, stream);
    }
    if (p.D > 128 && p.D < 256 && (p.D % 8 == 0)) {
        // Zero-copy padding for D=160, 192 (and any 136..248 multiple of 8) via D_PAD=256
        if (is_paged)  return dispatch_fwd_causal<256, 16, 4, false, true,  true,  1>(p, stream);
        if (!has_feat) return dispatch_fwd_causal<256, 16, 4, false, false, false, 2>(p, stream);
        return                dispatch_fwd_causal<256, 16, 4, false, true,  false, 1>(p, stream);
    }
    return cudaErrorNotSupported;
}

inline cudaError_t launch_flash_attn_fwd_sm70(const FlashAttnFwdParams& p, cudaStream_t stream = 0) {
    if (p.D <= 64)  return launch_flash_attn_fwd_d64_sm70(p, stream);
    if (p.D <= 128) return launch_flash_attn_fwd_d128_sm70(p, stream);
    if (p.D <= 256) return launch_flash_attn_fwd_d256_sm70(p, stream);
    return cudaErrorNotSupported;
}

} // namespace v100_fa
