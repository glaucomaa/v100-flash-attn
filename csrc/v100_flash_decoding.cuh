#pragma once

#include "v100_flash_attn_fwd.cuh"
#ifndef V100_FA_NO_HMMA_DECODE
#include "v100_flash_decoding_hmma.cuh"
#endif
#include "v100_ptx_utils.cuh"

namespace v100_fa {

// Sub-warp 128-bit LDG GQA split-K decode: one CTA serves G=H_q/H_kv query heads,
// reading K/V once per KV head (D=64: 8 thr/tok, D=128: 16 thr/tok, D=256: 32 thr/tok).
template <int D_PAD, int GQA_G, bool IS_PAGED, int NUM_THREADS = 128, int CHUNK = 1, bool APPEND = false,
          class Payload = FlashAttnFwdParams, class Token = int, KVDtype KV_DTYPE = KVDtype::FP16>
__global__ void flash_decoding_gqa_splitk_kernel(
    const Payload args,
    float* __restrict__ O_partial,   // [B, H_q, N_q, num_splits, D_PAD]
    float* __restrict__ LSE_partial, // [B, H_q, N_q, num_splits]
    int num_splits, Token append = {}
) {
    const FlashAttnFwdParams p = args;
    constexpr int THREADS_PER_TOK = D_PAD / 8; // 4 (D=32), 8 (D=64), 16 (D=128), 32 (D=256)
    constexpr int GROUPS_PER_BLK  = NUM_THREADS / THREADS_PER_TOK; // 32, 16, 8, 4
    constexpr float LOG2E = 1.4426950408889634f;

    const int split_id = blockIdx.x;
    const int bh_kv_grp = blockIdx.y; // covers B * (H_q / GQA_G)
    const int q_idx = blockIdx.z;

    const int num_groups_per_b = p.H_q / GQA_G;
    const int b = bh_kv_grp / num_groups_per_b;
    const int grp_idx = bh_kv_grp % num_groups_per_b;
    const int h_q_base = grp_idx * GQA_G;
    const int h_kv = h_q_base / (p.H_q / p.H_kv);

    int cur_Nq = p.N_q;
    int cur_Nkv = p.N_kv;
    int64_t q_base_b = (int64_t)b * p.q_stride_b;
    int64_t k_off = IS_PAGED ? ((int64_t)h_kv * p.k_stride_h) : ((int64_t)b * p.k_stride_b + (int64_t)h_kv * p.k_stride_h);
    int64_t v_off = IS_PAGED ? ((int64_t)h_kv * p.v_stride_h) : ((int64_t)b * p.v_stride_b + (int64_t)h_kv * p.v_stride_h);

    if (p.cu_seqlens_q != nullptr) {
        int q_s = p.cu_seqlens_q[b];
        cur_Nq = p.cu_seqlens_q[b + 1] - q_s;
        q_base_b = (int64_t)q_s * p.q_stride_n;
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
    if (q_idx >= cur_Nq) return;

    // Only read old cache rows. Every query head obtains the last token
    // directly from the input, independent of the other CTAs' store order.
    if constexpr (APPEND) {
        CUDA_KERNEL_ASSERT(cur_Nkv >= 0 && cur_Nkv < p.N_kv);
    }
    const int causal_offset = p.causal_bottom_right ? (cur_Nkv + int(APPEND) - cur_Nq) : 0;
    const int win_left = p.window_size_left;
    const int win_right = p.is_causal ? 0 : p.window_size_right;

    const int prefix_len = (p.prefix_lens != nullptr) ? p.prefix_lens[b] : 0;
    int k_min = (win_left >= 0) ? max(0, q_idx + causal_offset - win_left) : 0;
    int k_max = (p.is_causal || win_right >= 0)
                    ? min(cur_Nkv, max(q_idx + causal_offset + win_right + 1, p.is_causal ? prefix_len : 0))
                    : cur_Nkv;
    if (k_max < k_min) k_max = k_min;

    const int total_k = k_max - k_min;
    // The allocation may cover a much longer sequence than this row.
    // Partition whole sub-warp groups. Mark empty partitions before loading Q.
    const int groups = (total_k + GROUPS_PER_BLK - 1) / GROUPS_PER_BLK;
    int active = min(num_splits, max(1, total_k / 64));
    if (O_partial && (split_id >= active || !total_k)) {
        if (threadIdx.x < GQA_G) {
            int64_t h = int64_t(b) * p.H_q + h_q_base + threadIdx.x;
            LSE_partial[(h * p.N_q + q_idx) * num_splits + split_id] = -1e30f;
        }
        return;
    }
    const int k_start = k_min + (groups * split_id / active) * GROUPS_PER_BLK;
    const int k_end = min(k_max, k_min + (groups * (split_id + 1) / active) * GROUPS_PER_BLK);

    const int tid = threadIdx.x;
    const int tok_grp = tid / THREADS_PER_TOK;      // 0 .. GROUPS_PER_BLK - 1
    const int lane_in_grp = tid % THREADS_PER_TOK;  // 0 .. THREADS_PER_TOK - 1
    const int d_base = lane_in_grp * 8;
    // Exact sub-warp mask so Volta SM_70 independent thread scheduling never deadlocks
    // when different sub-warps in the same warp exit the k_pos loop on different iterations!
    const unsigned sub_mask = (THREADS_PER_TOK == 32)
        ? 0xffffffffu
        : (((1u << THREADS_PER_TOK) - 1u) << ((tid & 31) & ~(THREADS_PER_TOK - 1)));

    // Load all GQA_G query heads into compact __half2 registers (4 regs/head!)
    uint4 q_h2[GQA_G];
    #pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
        const __half* q_row = p.Q + q_base_b + (int64_t)(h_q_base + g) * p.q_stride_h + (int64_t)q_idx * p.q_stride_n;
        q_h2[g] = d_base < p.D ? *reinterpret_cast<const uint4*>(q_row + d_base)
                               : make_uint4(0,0,0,0);
    }

    constexpr bool IS_Q8_KV = (KV_DTYPE != KVDtype::FP16);
    constexpr bool IS_FP8_KV = (KV_DTYPE == KVDtype::FP8_E4M3);
    const __half* K_base = p.K + k_off;
    const __half* V_base = p.V + v_off;
    const int8_t* K_i8_base = IS_Q8_KV ? (reinterpret_cast<const int8_t*>(p.K) + k_off) : nullptr;
    const int8_t* V_i8_base = IS_Q8_KV ? (reinterpret_cast<const int8_t*>(p.V) + v_off) : nullptr;
    const float* K_sc_base  = IS_Q8_KV ? (p.k_scales + (int64_t)h_kv * p.k_scale_stride_h) : nullptr;
    const float* V_sc_base  = IS_Q8_KV ? (p.v_scales + (int64_t)h_kv * p.v_scale_stride_h) : nullptr;
    const float fp8_ks_head = IS_FP8_KV ? K_sc_base[0] : 1.0f;
    const float fp8_vs_head = IS_FP8_KV ? V_sc_base[0] : 1.0f;
    const int32_t* block_table_b = IS_PAGED ? (p.block_table + (int64_t)b * p.block_table_stride_b) : nullptr;
    const bool pow2_page = IS_PAGED && ((p.page_block_size & (p.page_block_size - 1)) == 0);
    const int page_shift = pow2_page ? (__ffs(p.page_block_size) - 1) : 0;
    const int page_mask  = p.page_block_size - 1;
    const bool has_alibi = (p.alibi_slopes != nullptr);

    auto load_kv_pair_q8 = [&](int row_idx, uint2& out_k, uint2& out_v, float& out_ks, float& out_vs) {
        if (d_base < p.D) {
            int phys_blk = pow2_page ? block_table_b[row_idx >> page_shift] : block_table_b[row_idx / p.page_block_size];
            int blk_off  = pow2_page ? (row_idx & page_mask) : (row_idx % p.page_block_size);
            const int8_t* k_row = K_i8_base + (int64_t)phys_blk * p.k_stride_block + (int64_t)blk_off * p.k_stride_n;
            const int8_t* v_row = V_i8_base + (int64_t)phys_blk * p.v_stride_block + (int64_t)blk_off * p.v_stride_n;
            out_k = *reinterpret_cast<const uint2*>(k_row + d_base);
            out_v = *reinterpret_cast<const uint2*>(v_row + d_base);
            out_ks = IS_FP8_KV ? fp8_ks_head : K_sc_base[(int64_t)phys_blk * p.k_scale_stride_block + (int64_t)blk_off * p.k_scale_stride_n];
            out_vs = IS_FP8_KV ? fp8_vs_head : V_sc_base[(int64_t)phys_blk * p.v_scale_stride_block + (int64_t)blk_off * p.v_scale_stride_n];
        } else {
            out_k = make_uint2(0, 0);
            out_v = make_uint2(0, 0);
            out_ks = 0.0f;
            out_vs = 0.0f;
        }
    };
    auto unpack_q8x4 = [&](uint32_t v, float& f0, float& f1, float& f2, float& f3) {
        if constexpr (IS_FP8_KV) unpack_fp8x4_to_f4(v, f0, f1, f2, f3);
        else unpack_i8x4_to_f4(v, f0, f1, f2, f3);
    };

    auto load_kv_pair = [&](int row_idx, uint4& out_k, uint4& out_v) {
        if (d_base < p.D) {
            const __half* k_row;
            const __half* v_row;
            if constexpr (IS_PAGED) {
                int phys_blk = pow2_page ? block_table_b[row_idx >> page_shift] : block_table_b[row_idx / p.page_block_size];
                int blk_off  = pow2_page ? (row_idx & page_mask) : (row_idx % p.page_block_size);
                k_row = K_base + (int64_t)phys_blk * p.k_stride_block + (int64_t)blk_off * p.k_stride_n;
                v_row = V_base + (int64_t)phys_blk * p.v_stride_block + (int64_t)blk_off * p.v_stride_n;
            } else {
                k_row = K_base + (int64_t)row_idx * p.k_stride_n;
                v_row = V_base + (int64_t)row_idx * p.v_stride_n;
            }
            out_k = *reinterpret_cast<const uint4*>(k_row + d_base);
            out_v = *reinterpret_cast<const uint4*>(v_row + d_base);
        } else {
            out_k = make_uint4(0, 0, 0, 0);
            out_v = make_uint4(0, 0, 0, 0);
        }
    };

    const float scale = p.softmax_scale;
    const bool use_softcap = (p.softcap > 0.0f);
    const float inv_softcap = use_softcap ? (1.0f / p.softcap) : 0.0f;
    float alibi_s[GQA_G];
    #pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
        alibi_s[g] = (p.alibi_slopes != nullptr) ? p.alibi_slopes[(int64_t)b * p.alibi_stride_b + (h_q_base + g)] : 0.0f;
    }

    float m_w[GQA_G];
    float l_w[GQA_G];
    float o_w[GQA_G][8];
    #pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
        m_w[g] = -1e30f;
        l_w[g] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) o_w[g][e] = 0.0f;
    }

    if constexpr (APPEND) {
        static_assert(GQA_G == 1 && (D_PAD == 64 || D_PAD == 128));
        if (tok_grp == 0) {
            const __half* k = append.k + b*append.kb + h_kv*append.kh + d_base;
            const __half* v = append.v + b*append.vb + h_kv*append.vh + d_base;
            const __half2* qh = reinterpret_cast<const __half2*>(&q_h2[0]);
            float dot = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 q = __half22float2(qh[i]);
                dot = fmaf(q.x, __half2float(k[2*i]), dot);
                dot = fmaf(q.y, __half2float(k[2*i+1]), dot);
                o_w[0][2*i] = __half2float(v[2*i]);
                o_w[0][2*i+1] = __half2float(v[2*i+1]);
            }
            #pragma unroll
            for (int i = THREADS_PER_TOK / 2; i; i >>= 1)
                dot += __shfl_xor_sync(sub_mask, dot, i);
            m_w[0] = use_softcap ? p.softcap * fast_tanh(dot * scale * inv_softcap) : dot * scale;
            l_w[0] = 1.f;
            if (h_q_base % (p.H_q / p.H_kv) == 0) {
                int page = IS_PAGED ? block_table_b[cur_Nkv / p.page_block_size] : b;
                int row = IS_PAGED ? cur_Nkv % p.page_block_size : cur_Nkv;
                CUDA_KERNEL_ASSERT(page >= 0 && page < append.pages);
                __half* kc = append.kc + page*append.kcb + h_kv*p.k_stride_h + row*p.k_stride_n + d_base;
                __half* vc = append.vc + page*append.vcb + h_kv*p.v_stride_h + row*p.v_stride_n + d_base;
                #pragma unroll
                for (int i = 0; i < 8; ++i) { kc[i] = k[i]; vc[i] = v[i]; }
            }
        }
    }
    // Process several independent tokens per lane before rescaling once.
    // Keep the tail in the scalar loop to avoid speculative cache accesses.
    int pos = k_start + tok_grp;
    if constexpr (IS_Q8_KV) {
        static_assert(IS_PAGED && !APPEND);
        if constexpr (CHUNK > 1) {
            static_assert(GQA_G == 1 && NUM_THREADS == 128);
            const __half2* qh = reinterpret_cast<const __half2*>(&q_h2[0]);
            for (; pos + (CHUNK - 1) * GROUPS_PER_BLK < k_end; pos += CHUNK * GROUPS_PER_BLK) {
                uint2 keys[CHUNK], values[CHUNK];
                float k_sc[CHUNK], v_sc[CHUNK], scores[CHUNK];
                #pragma unroll
                for (int j = 0; j < CHUNK; ++j) {
                    int row = pos + j * GROUPS_PER_BLK;
                    load_kv_pair_q8(row, keys[j], values[j], k_sc[j], v_sc[j]);
                }
                #pragma unroll
                for (int j = 0; j < CHUNK; ++j) {
                    float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
                    unpack_q8x4(keys[j].x, kf0, kf1, kf2, kf3);
                    unpack_q8x4(keys[j].y, kf4, kf5, kf6, kf7);
                    float2 q0 = __half22float2(qh[0]), q1 = __half22float2(qh[1]);
                    float2 q2 = __half22float2(qh[2]), q3 = __half22float2(qh[3]);
                    float dot = fmaf(q0.x, kf0, fmaf(q0.y, kf1, fmaf(q1.x, kf2, fmaf(q1.y, kf3,
                                fmaf(q2.x, kf4, fmaf(q2.y, kf5, fmaf(q3.x, kf6, q3.y * kf7)))))));
                    #pragma unroll
                    for (int mask = THREADS_PER_TOK / 2; mask; mask >>= 1)
                        dot += __shfl_xor_sync(sub_mask, dot, mask);
                    float score = dot * (scale * k_sc[j]);
                    if (use_softcap) score = p.softcap * fast_tanh(score * inv_softcap);
                    scores[j] = score + alibi_s[0] * float(pos + j * GROUPS_PER_BLK - q_idx - causal_offset);
                }
                float m = m_w[0];
                #pragma unroll
                for (int j = 0; j < CHUNK; ++j) m = fmaxf(m, scores[j]);
                float alpha = fast_exp2((m_w[0] - m) * LOG2E);
                m_w[0] = m;
                l_w[0] *= alpha;
                #pragma unroll
                for (int e = 0; e < 8; ++e) o_w[0][e] *= alpha;
                #pragma unroll
                for (int j = 0; j < CHUNK; ++j) {
                    float w = fast_exp2((scores[j] - m) * LOG2E);
                    l_w[0] += w;
                    float wv = w * v_sc[j];
                    float vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7;
                    unpack_q8x4(values[j].x, vf0, vf1, vf2, vf3);
                    unpack_q8x4(values[j].y, vf4, vf5, vf6, vf7);
                    o_w[0][0] = fmaf(wv, vf0, o_w[0][0]); o_w[0][1] = fmaf(wv, vf1, o_w[0][1]);
                    o_w[0][2] = fmaf(wv, vf2, o_w[0][2]); o_w[0][3] = fmaf(wv, vf3, o_w[0][3]);
                    o_w[0][4] = fmaf(wv, vf4, o_w[0][4]); o_w[0][5] = fmaf(wv, vf5, o_w[0][5]);
                    o_w[0][6] = fmaf(wv, vf6, o_w[0][6]); o_w[0][7] = fmaf(wv, vf7, o_w[0][7]);
                }
            }
        }
        if (pos < k_end) {
            uint2 kv_cur, vv_cur;
            float ks_cur, vs_cur;
            load_kv_pair_q8(pos, kv_cur, vv_cur, ks_cur, vs_cur);
            for (int k_pos = pos; k_pos < k_end; k_pos += GROUPS_PER_BLK) {
                uint2 kv_next, vv_next;
                float ks_next, vs_next;
                const int next_pos = k_pos + GROUPS_PER_BLK;
                if (next_pos < k_end) {
                    load_kv_pair_q8(next_pos, kv_next, vv_next, ks_next, vs_next);
                }
                float kf[8], vf[8];
                unpack_q8x4(kv_cur.x, kf[0], kf[1], kf[2], kf[3]);
                unpack_q8x4(kv_cur.y, kf[4], kf[5], kf[6], kf[7]);
                unpack_q8x4(vv_cur.x, vf[0], vf[1], vf[2], vf[3]);
                unpack_q8x4(vv_cur.y, vf[4], vf[5], vf[6], vf[7]);
                const float eff_k_scale = scale * ks_cur;

                #pragma unroll
                for (int g = 0; g < GQA_G; ++g) {
                    const __half2* qh = reinterpret_cast<const __half2*>(&q_h2[g]);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 qf = __half22float2(qh[i]);
                        dot = fmaf(qf.x, kf[2 * i], dot);
                        dot = fmaf(qf.y, kf[2 * i + 1], dot);
                    }
                    #pragma unroll
                    for (int mask = THREADS_PER_TOK / 2; mask > 0; mask >>= 1) {
                        dot += __shfl_xor_sync(sub_mask, dot, mask);
                    }
                    float score = dot * eff_k_scale;
                    if (use_softcap) {
                        score = p.softcap * fast_tanh(score * inv_softcap);
                    }
                    if (has_alibi && alibi_s[g] != 0.0f) {
                        score += alibi_s[g] * (float)(k_pos - q_idx - causal_offset);
                    }
                    float m_new = fmaxf(m_w[g], score);
                    float alpha = (m_w[g] > -1e29f) ? fast_exp2((m_w[g] - m_new) * LOG2E) : 0.0f;
                    float w = fast_exp2((score - m_new) * LOG2E);
                    l_w[g] = l_w[g] * alpha + w;
                    m_w[g] = m_new;
                    float wv = w * vs_cur;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        o_w[g][e] = fmaf(o_w[g][e], alpha, wv * vf[e]);
                    }
                }
                kv_cur = kv_next; vv_cur = vv_next;
                ks_cur = ks_next; vs_cur = vs_next;
            }
        }
    } else {
    if constexpr (CHUNK > 1) {
        static_assert(GQA_G == 1 && NUM_THREADS == 128);
        const __half2* qh = reinterpret_cast<const __half2*>(&q_h2[0]);
        for (; pos + (CHUNK-1) * GROUPS_PER_BLK < k_end; pos += CHUNK * GROUPS_PER_BLK) {
            uint4 keys[CHUNK], values[CHUNK];
            float scores[CHUNK];
            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) {
                int row = pos + j * GROUPS_PER_BLK;
                load_kv_pair(row, keys[j], values[j]);
            }
            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) {
                const __half2* kh = reinterpret_cast<const __half2*>(&keys[j]);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 q = __half22float2(qh[i]), k = __half22float2(kh[i]);
                    dot = fmaf(q.x, k.x, dot);
                    dot = fmaf(q.y, k.y, dot);
                }
                #pragma unroll
                for (int mask = THREADS_PER_TOK / 2; mask; mask >>= 1)
                    dot += __shfl_xor_sync(sub_mask, dot, mask);
                float score = dot * scale;
                if (use_softcap) score = p.softcap * fast_tanh(score * inv_softcap);
                scores[j] = score + alibi_s[0] * float(pos + j * GROUPS_PER_BLK - q_idx - causal_offset);
            }
            float m = m_w[0];
            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) m = fmaxf(m, scores[j]);
            float alpha = fast_exp2((m_w[0] - m) * LOG2E);
            m_w[0] = m;
            l_w[0] *= alpha;
            #pragma unroll
            for (int e = 0; e < 8; ++e) o_w[0][e] *= alpha;
            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) {
                float w = fast_exp2((scores[j] - m) * LOG2E);
                l_w[0] += w;
                const __half2* vh = reinterpret_cast<const __half2*>(&values[j]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 v = __half22float2(vh[i]);
                    o_w[0][2*i] = fmaf(w, v.x, o_w[0][2*i]);
                    o_w[0][2*i+1] = fmaf(w, v.y, o_w[0][2*i+1]);
                }
            }
        }
    }
    if (pos < k_end) {
        uint4 kv_cur, vv_cur;
        load_kv_pair(pos, kv_cur, vv_cur);
        for (int k_pos = pos; k_pos < k_end; k_pos += GROUPS_PER_BLK) {
            uint4 kv_next, vv_next;
            const int next_pos = k_pos + GROUPS_PER_BLK;
            if (next_pos < k_end) {
                load_kv_pair(next_pos, kv_next, vv_next);
            }

            // Unpack V once for all GQA_G heads; keep K in compact __half2 for HFMA2 dot!
            const __half2* kh = reinterpret_cast<const __half2*>(&kv_cur);
            const __half2* vh = reinterpret_cast<const __half2*>(&vv_cur);
            float vf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fv = __half22float2(vh[i]);
                vf[2 * i] = fv.x; vf[2 * i + 1] = fv.y;
            }

            #pragma unroll
            for (int g = 0; g < GQA_G; ++g) {
                const __half2* qh = reinterpret_cast<const __half2*>(&q_h2[g]);
                __half2 acc2 = __hmul2(qh[0], kh[0]);
                acc2 = __hfma2(qh[1], kh[1], acc2);
                acc2 = __hfma2(qh[2], kh[2], acc2);
                acc2 = __hfma2(qh[3], kh[3], acc2);
                float2 accf = __half22float2(acc2);
                float dot = accf.x + accf.y;
                // Sub-warp butterfly reduction across THREADS_PER_TOK (exact sub_mask!)
                #pragma unroll
                for (int mask = THREADS_PER_TOK / 2; mask > 0; mask >>= 1) {
                    dot += __shfl_xor_sync(sub_mask, dot, mask);
                }

                float score = dot * scale;
                if (use_softcap) {
                    score = p.softcap * fast_tanh(score * inv_softcap);
                }
                if (has_alibi && alibi_s[g] != 0.0f) {
                    score += alibi_s[g] * (float)(k_pos - q_idx - causal_offset);
                }

                float m_new = fmaxf(m_w[g], score);
                float alpha = (m_w[g] > -1e29f) ? fast_exp2((m_w[g] - m_new) * LOG2E) : 0.0f;
                float w = fast_exp2((score - m_new) * LOG2E);
                l_w[g] = l_w[g] * alpha + w;
                m_w[g] = m_new;

                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    o_w[g][e] = fmaf(o_w[g][e], alpha, w * vf[e]);
                }
            }
            kv_cur = kv_next;
            vv_cur = vv_next;
        }
    }
    } // end if constexpr (IS_INT8_KV)

    // Combine GROUPS_PER_BLK sub-warps per query head via compact SMEM
    __shared__ float smem_m[GROUPS_PER_BLK];
    __shared__ float smem_l[GROUPS_PER_BLK];
    __shared__ __align__(16) float smem_o[GROUPS_PER_BLK][D_PAD];

    if constexpr (CHUNK > 1) {
        // No global scratch. Reduce the local token groups cooperatively
        // across the entire block, with one lane per output column.
        static_assert(GQA_G == 1 && GROUPS_PER_BLK <= 64);
        if (lane_in_grp == 0) {
            smem_m[tok_grp] = m_w[0];
            smem_l[tok_grp] = l_w[0];
        }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            *reinterpret_cast<float4*>(&smem_o[tok_grp][d_base+i]) =
                make_float4(o_w[0][i],o_w[0][i+1],o_w[0][i+2],o_w[0][i+3]);
        }
        __syncthreads();
        if (tid < 32) {
            float a = tid < GROUPS_PER_BLK ? smem_m[tid] : -1e30f;
            float c = GROUPS_PER_BLK == 64 ? smem_m[tid+32] : -1e30f;
            float m = fmaxf(a, c);
            if (p.s_aux != nullptr) m = fmaxf(m, p.s_aux[h_q_base]);
            #pragma unroll
            for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
            float u = (tid < GROUPS_PER_BLK && smem_l[tid] > 0.f) ? expf(a - m) : 0.f;
            float w = (GROUPS_PER_BLK == 64 && smem_l[tid+32] > 0.f) ? expf(c - m) : 0.f;
            float sum = tid < GROUPS_PER_BLK ? smem_l[tid] * u : 0.f;
            if constexpr (GROUPS_PER_BLK == 64) sum += smem_l[tid+32] * w;
            if (tid == 0 && p.s_aux != nullptr) sum += expf(p.s_aux[h_q_base] - m);
            #pragma unroll
            for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, i);
            float inv = sum > 0.f ? 1.f / sum : 0.f;
            if (tid < GROUPS_PER_BLK) smem_m[tid] = u * inv;
            if constexpr (GROUPS_PER_BLK == 64) smem_m[tid+32] = w * inv;
            if (tid == 0 && p.L) {
                p.L[b*p.l_stride_b + h_q_base*p.l_stride_h + q_idx*p.l_stride_n] =
                    sum > 0.f ? m + logf(sum) : -1e30f;
            }
        }
        __syncthreads();
        for (int col = tid; col < p.D; col += NUM_THREADS) {
            float acc = 0.f;
            #pragma unroll 8
            for (int i = 0; i < GROUPS_PER_BLK; ++i)
                acc = fmaf(smem_m[i], smem_o[i][col], acc);
            p.O[b*p.o_stride_b + h_q_base*p.o_stride_h + q_idx*p.o_stride_n + col] = __float2half(acc);
        }
        return;
    }

    #pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
        if (lane_in_grp == 0) {
            smem_m[tok_grp] = m_w[g];
            smem_l[tok_grp] = l_w[g];
        }
        #pragma unroll
        for (int e = 0; e < 8; e += 4) {
            *reinterpret_cast<float4*>(&smem_o[tok_grp][d_base + e]) =
                make_float4(o_w[g][e], o_w[g][e + 1], o_w[g][e + 2], o_w[g][e + 3]);
        }
        __syncthreads();

        if (tok_grp == 0) {
            float m_blk = -1e30f;
            #pragma unroll
            for (int w = 0; w < GROUPS_PER_BLK; ++w) {
                if (smem_l[w] > 0.0f) m_blk = fmaxf(m_blk, smem_m[w]);
            }
            if (!O_partial && p.s_aux != nullptr) {
                m_blk = fmaxf(m_blk, p.s_aux[h_q_base + g]);
            }
            float l_blk = (!O_partial && p.s_aux != nullptr) ? expf(p.s_aux[h_q_base + g] - m_blk) : 0.0f;
            float sw[GROUPS_PER_BLK];
            #pragma unroll
            for (int w = 0; w < GROUPS_PER_BLK; ++w) {
                if (smem_l[w] > 0.0f) {
                    sw[w] = expf(smem_m[w] - m_blk);
                    l_blk += smem_l[w] * sw[w];
                } else {
                    sw[w] = 0.0f;
                }
            }

            const int bh_q = b * p.H_q + (h_q_base + g);
            const int64_t part_idx = (((int64_t)bh_q * p.N_q + q_idx) * num_splits + split_id);
            int h = h_q_base + g;
            if (lane_in_grp == 0) {
                float lse = l_blk > 0.0f ? m_blk + logf(l_blk) : -1e30f;
                if (O_partial) LSE_partial[part_idx] = lse;
                else if (p.L) p.L[b*p.l_stride_b + h*p.l_stride_h + q_idx*p.l_stride_n] = lse;
            }
            float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
            float out_acc[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < GROUPS_PER_BLK; ++w) {
                    acc = fmaf(smem_o[w][d_base + e], sw[w], acc);
                }
                out_acc[e] = acc * inv_l;
            }
            if (O_partial) {
                *reinterpret_cast<float4*>(&O_partial[part_idx * D_PAD + d_base]) =
                    make_float4(out_acc[0], out_acc[1], out_acc[2], out_acc[3]);
                *reinterpret_cast<float4*>(&O_partial[part_idx * D_PAD + d_base + 4]) =
                    make_float4(out_acc[4], out_acc[5], out_acc[6], out_acc[7]);
            } else if (d_base < p.D) {
                __half* dst = p.O + b*p.o_stride_b + h*p.o_stride_h + q_idx*p.o_stride_n + d_base;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (d_base + e < p.D) dst[e] = __float2half(out_acc[e]);
                }
            }
        }
        if (g + 1 < GQA_G) __syncthreads();
    }
}

// Merge num_splits partial outputs via LSE.
template <int D_PAD>
__global__ void flash_decoding_combine_kernel(
    const FlashAttnFwdParams p,
    const float* __restrict__ O_partial,   // [B, H_q, N_q, num_splits, D_PAD]
    const float* __restrict__ LSE_partial, // [B, H_q, N_q, num_splits]
    int num_splits
) {
    const int bh = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int b = bh / p.H_q;
    const int h_q = bh % p.H_q;

    int cur_Nq = p.N_q;
    int64_t o_off = (int64_t)b * p.o_stride_b + (int64_t)h_q * p.o_stride_h;
    int64_t l_off = (int64_t)b * p.l_stride_b + (int64_t)h_q * p.l_stride_h;
    if (p.cu_seqlens_q != nullptr) {
        int q_s = p.cu_seqlens_q[b];
        cur_Nq = p.cu_seqlens_q[b + 1] - q_s;
        o_off = (int64_t)q_s * p.o_stride_n + (int64_t)h_q * p.o_stride_h;
        l_off = (int64_t)q_s * p.l_stride_n + (int64_t)h_q * p.l_stride_h;
    }
    if (q_idx >= cur_Nq) return;

    const int64_t base_part = ((int64_t)bh * p.N_q + q_idx) * num_splits;
    const float* lse_ptr = LSE_partial + base_part;

    __shared__ float smem_weights[64];
    __shared__ float smem_global_lse;

    // Up to 64 partitions. Each lane owns at most two LSEs.
    if (threadIdx.x < 32) {
        int i = threadIdx.x;
        float a = i < num_splits ? lse_ptr[i] : -1e30f;
        float b_lse = i + 32 < num_splits ? lse_ptr[i + 32] : -1e30f;
        float m = fmaxf(a, b_lse);
        if (p.s_aux != nullptr) m = fmaxf(m, p.s_aux[h_q]);
        #pragma unroll
        for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        constexpr float LOG2E = 1.4426950408889634f;
        float x = a > -1e29f ? fast_exp2((a - m) * LOG2E) : 0.f;
        float y = b_lse > -1e29f ? fast_exp2((b_lse - m) * LOG2E) : 0.f;
        float sum = x + y;
        if (i == 0 && p.s_aux != nullptr) sum += expf(p.s_aux[h_q] - m);
        #pragma unroll
        for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
        float inv = sum > 0.f ? 1.f / sum : 0.f;
        smem_weights[i] = x * inv;
        smem_weights[i + 32] = y * inv;
        if (!i && p.L) smem_global_lse = sum > 0.f ? m + logf(sum) : -1e30f;
    }
    __syncthreads();

    // Vectorized float4 (LDG.128) accumulation across splits (32 threads cover D=128 in 1 LDG.128!)
    __half* o_out = p.O + o_off + (int64_t)q_idx * p.o_stride_n;
    const int d_vecs = p.D / 4;
    for (int v = threadIdx.x; v < d_vecs; v += blockDim.x) {
        const int d4 = v * 4;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < num_splits; ++s) {
            float w = smem_weights[s];
            if (w > 0.0f) {
                float4 p4 = *reinterpret_cast<const float4*>(O_partial + (base_part + s) * D_PAD + d4);
                acc.x = fmaf(w, p4.x, acc.x);
                acc.y = fmaf(w, p4.y, acc.y);
                acc.z = fmaf(w, p4.z, acc.z);
                acc.w = fmaf(w, p4.w, acc.w);
            }
        }
        __half2 h01 = __float22half2_rn(make_float2(acc.x, acc.y));
        __half2 h23 = __float22half2_rn(make_float2(acc.z, acc.w));
        *reinterpret_cast<uint2*>(o_out + d4) = make_uint2(
            *reinterpret_cast<uint32_t*>(&h01), *reinterpret_cast<uint32_t*>(&h23));
    }
    for (int d = d_vecs * 4 + threadIdx.x; d < p.D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float w = smem_weights[s];
            if (w > 0.0f) {
                acc = fmaf(w, O_partial[(base_part + s) * D_PAD + d], acc);
            }
        }
        o_out[d] = __float2half(acc);
    }

    if (p.L != nullptr && threadIdx.x == 0) {
        p.L[l_off + (int64_t)q_idx * p.l_stride_n] = smem_global_lse;
    }
}

inline int select_gqa_group(int H_q, int H_kv) {
    int g = H_q / H_kv;
    if (g >= 8 && (g % 8 == 0)) return 8;
    if (g >= 4 && (g % 4 == 0)) return 4;
    if (g >= 2 && (g % 2 == 0)) return 2;
    return 1;
}

// Preserve the previous workspace ceiling, even for large GQA ratios.
inline int compute_flash_decoding_splits(int B, int H_q, int N_q, int N_kv) {
    int64_t blocks = int64_t(B) * max(1, H_q / 4) * N_q;
    if (blocks <= 0 || N_kv < 128) return 1;
    return min(64, min(int((479 / blocks) + 1), N_kv / 64));
}

inline int packed_decode_group(const FlashAttnFwdParams& p) {
    if (p.k_scales != nullptr || p.s_aux != nullptr || p.prefix_lens != nullptr || p.kv_dtype != 0) return 0;
    if (p.N_q < 4 || p.N_q > 16 || (p.D != 64 && p.D != 128) ||
        p.window_size_left >= 0 || (!p.is_causal && p.window_size_right >= 0) ||
        p.alibi_slopes || p.softcap > 0 || p.dropout_p > 0 ||
        p.cu_seqlens_q || p.cu_seqlens_k || (p.is_causal && !p.causal_bottom_right)) return 0;
    int g = min(4, select_gqa_group(p.H_q, p.H_kv));
    return p.N_q * g >= 16 ? g : 0;
}

inline int choose_decode_splits(const FlashAttnFwdParams& p, int available) {
    int length = min(p.N_kv, available);
    if (p.is_causal && !p.causal_bottom_right) length = min(length, p.N_q);
    if (p.window_size_left >= 0 && (p.is_causal || p.window_size_right >= 0)) {
        int64_t width = int64_t(p.window_size_left) + (p.is_causal ? 0 : p.window_size_right) + 1;
        if (width < length) length = int(width);
    }
    int packed = packed_decode_group(p);
    int g = packed ? packed : select_gqa_group(p.H_q, p.H_kv);
    if (p.D == 32) g = min(4, g);
    int64_t blocks = int64_t(p.B) * (p.H_q / g) * (packed ? 1 : p.N_q);
    int max_splits = compute_flash_decoding_splits(p.B, p.H_q, p.N_q, length);
#ifndef V100_FA_NO_HMMA_DECODE
    if (p.k_scales == nullptr && p.s_aux == nullptr && p.prefix_lens == nullptr && p.kv_dtype == 0 && can_use_hmma_gqa_decode(p)) {
        int64_t kv_blocks = int64_t(p.B) * p.H_kv;
        if (kv_blocks >= 128) return 1;
        if (regular_paged_gqa(p)) {
            // With four warps per CTA, 64 independent KV groups
            // already saturate bandwidth on the D128 streaming path.
            if (p.D == 128 && kv_blocks >= 64) return 1;
            int target = 160;
            if (kv_blocks <= 8) {
                if (p.D == 256 || length <= 4096 || p.H_q / p.H_kv == 8) target = 64;
                else if (length <= 8192) target = 80;
                else target = 128;
            }
            const int splits = int((target + kv_blocks - 1) / kv_blocks);
            return min(32, min(splits, max(1, length / 64)));
        }
        // Exact 80-SM wave quantization: choose splits so (splits * kv_blocks)
        // is an exact multiple of 80 SMs (zero tail-wave stalls!).
        auto gcd_fn = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
        int wave_step = 80 / gcd_fn(80, int(kv_blocks));
        int cap = min(64, max(1, length / 64));
        // 4-warp D128 / 2-warp D256: 1-2 waves (80-160 CTAs) on small B=1 minimizes
        // last-block reduction & atomic latency; 4 waves (320 CTAs) on B>=4 saturates HBM2.
        int target_ctas = (kv_blocks <= 8)
            ? ((length <= 2048) ? 80 : ((length <= 8192) ? 160 : 240))
            : ((length >= 4096) ? 320 : 160);
        int desired = int((target_ctas + kv_blocks - 1) / kv_blocks);
        // Round desired to nearest multiple of wave_step <= cap
        int splits = (desired / wave_step) * wave_step;
        if (splits < wave_step) splits = wave_step;
        while (splits > cap && splits > wave_step) splits -= wave_step;
        if (splits > cap) splits = cap;
        return max(1, min(64, splits));
    }
#endif
    // Wave-aware 80-SM split heuristic for SIMT / packed decode.
    const int min_kv_per_split = packed ? 128 : 64;
    const int max_useful = max(1, length / min_kv_per_split);
    const int cap = min(min(max_splits, 32), max_useful);
    if (cap <= 1 || blocks <= 0) return 1;

    constexpr int NUM_SMS = 80;
    auto wave_eff = [&](int s) -> float {
        int64_t total = blocks * s;
        int64_t waves = (total + NUM_SMS - 1) / NUM_SMS;
        return float(total) / float(waves * NUM_SMS);
    };

    if (blocks < NUM_SMS) {
        int desired = int((2 * NUM_SMS + blocks - 1) / blocks);
        if (desired > cap) desired = cap;
        int best_s = desired;
        float best_eff = wave_eff(desired);
        for (int s = max(2, desired); s <= min(cap, 16); ++s) {
            if (length / s < 128 && s > desired) break;
            int64_t total = blocks * s;
            float eff = wave_eff(s);
            if (eff > best_eff + 0.05f && total <= 4 * NUM_SMS) {
                best_eff = eff;
                best_s = s;
            }
        }
        return max(1, best_s);
    }

    // blocks >= 80: split only when wave-tail gain > 15% and each split has >= 256 KV tokens.
    float best_eff = wave_eff(1);
    int best_s = 1;
    int max_tail_s = min(cap, min(4, max(1, length / 256)));
    for (int s = 2; s <= max_tail_s; ++s) {
        float eff = wave_eff(s);
        if (eff > best_eff + 0.15f) {
            best_eff = eff;
            best_s = s;
        }
    }
    return best_s;
}

// A packed HMMA CTA shares each K/V tile across tokens and heads.
// Use the standard forward epilogue precision until the final merge.
template <int D, int G, int W, bool PAGED>
inline cudaError_t packed_decode(const FlashAttnFwdParams& p, float* out, float* lse,
                                 int splits, cudaStream_t stream) {
    constexpr int bytes = (W * 16 + 32) * (D + 8) * sizeof(__half);
    dim3 grid(splits, p.B * (p.H_q / G));
    auto run = [&](const auto& args) {
        using Payload = std::decay_t<decltype(args)>;
        auto fn = p.is_causal
            ? flash_attn_fwd_sm70_kernel<D,32,W,true,true,false,PAGED,2,false,false,true,G,false,Payload>
            : flash_attn_fwd_sm70_kernel<D,32,W,false,true,false,PAGED,2,false,false,true,G,false,Payload>;
        fn<<<grid,W*32,bytes,stream>>>(args,out,lse);
    };
    if (PackedFwdArgs::supports(p)) run(PackedFwdArgs(p));
    else run(p);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || !out) return err;
    flash_decoding_combine_kernel<D><<<dim3(p.B*p.H_q,p.N_q),128,0,stream>>>(p,out,lse,splits);
    return cudaGetLastError();
}

template <int D, int G>
inline cudaError_t dispatch_packed(const FlashAttnFwdParams& p, float* out, float* lse,
                                   int splits, cudaStream_t stream) {
    constexpr int W = G == 4 ? 4 : 2;
    if (p.block_table) return packed_decode<D,G,W,true>(p,out,lse,splits,stream);
    return packed_decode<D,G,W,false>(p,out,lse,splits,stream);
}

template <int D_PAD, int GQA_G, KVDtype KV_DTYPE = KVDtype::FP16>
inline cudaError_t dispatch_gqa_paged(
    const FlashAttnFwdParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream
) {
    dim3 grid1(num_splits, p.B * (p.H_q / GQA_G), p.N_q);
    dim3 block1(128);
    dim3 grid2(p.B * p.H_q, p.N_q);
    dim3 block2(128);

    if constexpr (KV_DTYPE != KVDtype::FP16) {
        flash_decoding_gqa_splitk_kernel<D_PAD, GQA_G, true, 128, 1, false, FlashAttnFwdParams, int, KV_DTYPE>
            <<<grid1, block1, 0, stream>>>(p, O_partial, LSE_partial, num_splits);
    } else if (p.block_table != nullptr) {
        flash_decoding_gqa_splitk_kernel<D_PAD, GQA_G, true><<<grid1, block1, 0, stream>>>(p, O_partial, LSE_partial, num_splits);
    } else {
        flash_decoding_gqa_splitk_kernel<D_PAD, GQA_G, false><<<grid1, block1, 0, stream>>>(p, O_partial, LSE_partial, num_splits);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || !O_partial) return err;
    flash_decoding_combine_kernel<D_PAD><<<grid2, block2, 0, stream>>>(p, O_partial, LSE_partial, num_splits);
    return cudaGetLastError();
}

inline cudaError_t launch_flash_decoding_quant_sm70(
    const FlashAttnFwdParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream = 0
) {
    if (p.D < 8 || p.D % 8 != 0 || num_splits < 1 || num_splits > 64 || (!O_partial && (num_splits > 1 || p.cu_seqlens_q)) ||
        (O_partial && !LSE_partial)) return cudaErrorInvalidValue;
    if (!p.block_table || !p.k_scales || !p.v_scales || (p.D != 64 && p.D != 128 && p.D != 256)) return cudaErrorNotSupported;
    const KVDtype kv_dt = resolve_kv_dtype(p);
    const int g = select_gqa_group(p.H_q, p.H_kv);
    auto launch_q = [&](auto d_tag, auto kv_tag) -> cudaError_t {
        constexpr int D_PAD = decltype(d_tag)::value;
        constexpr KVDtype KDT = decltype(kv_tag)::value;
        if (!O_partial) {
            constexpr int threads = 128;
            dim3 grid(1, p.B * p.H_q, p.N_q);
            auto run = [&](const auto& args) {
                using Payload = std::decay_t<decltype(args)>;
                auto fn = flash_decoding_gqa_splitk_kernel<D_PAD, 1, true, threads, 4, false, Payload, int, KDT>;
                fn<<<grid, threads, 0, stream>>>(args, nullptr, nullptr, 1, 0);
            };
            if (PackedFwdArgsInt8::supports(p)) run(PackedFwdArgsInt8(p));
            else run(p);
            return cudaGetLastError();
        }
        if (g == 8) return dispatch_gqa_paged<D_PAD, 8, KDT>(p, O_partial, LSE_partial, num_splits, stream);
        if (g == 4) return dispatch_gqa_paged<D_PAD, 4, KDT>(p, O_partial, LSE_partial, num_splits, stream);
        if (g == 2) return dispatch_gqa_paged<D_PAD, 2, KDT>(p, O_partial, LSE_partial, num_splits, stream);
        return dispatch_gqa_paged<D_PAD, 1, KDT>(p, O_partial, LSE_partial, num_splits, stream);
    };
    auto dispatch_dt = [&](auto kv_tag) -> cudaError_t {
        if (p.D == 64)  return launch_q(std::integral_constant<int, 64>{}, kv_tag);
        if (p.D == 128) return launch_q(std::integral_constant<int, 128>{}, kv_tag);
        return launch_q(std::integral_constant<int, 256>{}, kv_tag);
    };
    if (kv_dt == KVDtype::FP8_E4M3) return dispatch_dt(std::integral_constant<KVDtype, KVDtype::FP8_E4M3>{});
    return dispatch_dt(std::integral_constant<KVDtype, KVDtype::INT8_PTH>{});
}

#ifndef V100_FA_NO_HMMA_DECODE
inline cudaError_t launch_flash_decoding_fp16_sm70(
    const FlashAttnFwdParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream = 0,
    uint32_t* counters = nullptr
) {
    if (p.D < 8 || p.D % 8 != 0 || num_splits < 1 || num_splits > 64 || (!O_partial && (num_splits > 1 || p.cu_seqlens_q)) ||
        (O_partial && !LSE_partial)) return cudaErrorInvalidValue;
    if (p.s_aux == nullptr && p.prefix_lens == nullptr && can_use_hmma_gqa_decode(p)) {
        // Single-launch fused Split-K + last-block reduction (no 2nd kernel launch!)
        return (p.D == 128)
            ? launch_hmma_gqa_decode_d<128>(p, O_partial, LSE_partial, num_splits, stream, counters)
            : launch_hmma_gqa_decode_d<256>(p, O_partial, LSE_partial, num_splits, stream, counters);
    }
    int packed = packed_decode_group(p);
    if (packed) {
        auto run = [&](auto tag) {
            constexpr int D = decltype(tag)::value;
            if (packed == 4) return dispatch_packed<D,4>(p,O_partial,LSE_partial,num_splits,stream);
            if (packed == 2) return dispatch_packed<D,2>(p,O_partial,LSE_partial,num_splits,stream);
            return dispatch_packed<D,1>(p,O_partial,LSE_partial,num_splits,stream);
        };
        return p.D == 64 ? run(std::integral_constant<int,64>{})
                         : run(std::integral_constant<int,128>{});
    }
    const int g = select_gqa_group(p.H_q, p.H_kv);
    auto launch_d = [&](auto d_tag) -> cudaError_t {
        constexpr int D_PAD = decltype(d_tag)::value;
        if (!O_partial) {
            constexpr int threads = 128;
            dim3 grid(1, p.B * p.H_q, p.N_q);
            auto run = [&](const auto& args) {
                using Payload = std::decay_t<decltype(args)>;
                auto fn = p.block_table
                    ? flash_decoding_gqa_splitk_kernel<D_PAD,1,true,threads,4,false,Payload>
                    : flash_decoding_gqa_splitk_kernel<D_PAD,1,false,threads,4,false,Payload>;
                fn<<<grid,threads,0,stream>>>(args,nullptr,nullptr,1,0);
            };
            if (PackedFwdArgs::supports(p)) run(PackedFwdArgs(p));
            else run(p);
            return cudaGetLastError();
        }
        if constexpr (D_PAD > 32) {
            if (g == 8) return dispatch_gqa_paged<D_PAD,8>(p,O_partial,LSE_partial,num_splits,stream);
        }
        if (g == 4 || g == 8) return dispatch_gqa_paged<D_PAD, 4>(p, O_partial, LSE_partial, num_splits, stream);
        if (g == 2) return dispatch_gqa_paged<D_PAD, 2>(p, O_partial, LSE_partial, num_splits, stream);
        return dispatch_gqa_paged<D_PAD, 1>(p, O_partial, LSE_partial, num_splits, stream);
    };

    if (p.D <= 32)       return launch_d(std::integral_constant<int, 32>{});
    else if (p.D <= 64)  return launch_d(std::integral_constant<int, 64>{});
    else if (p.D <= 128) return launch_d(std::integral_constant<int, 128>{});
    else if (p.D <= 256) return launch_d(std::integral_constant<int, 256>{});
    return cudaErrorNotSupported;
}
#endif

} // namespace v100_fa
