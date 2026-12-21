#pragma once

#include "v100_flash_attn_api.h"
#include "v100_ptx_utils.cuh"
#include "v100_dense_bwd.cuh"

namespace v100_fa {

// Preprocess: Delta[b, h, i] = sum_d (O[i, d] * dO[i, d]).
__global__ void flash_attn_bwd_preprocess_kernel(const FlashAttnBwdParams p) {
    const int lane = threadIdx.x & 31;
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int bh = blockIdx.y;
    const int b = bh / p.H_q;
    const int h_q = bh % p.H_q;

    int cur_Nq = p.N_q;
    int64_t o_off  = (int64_t)b * p.o_stride_b  + (int64_t)h_q * p.o_stride_h;
    int64_t do_off = (int64_t)b * p.do_stride_b + (int64_t)h_q * p.do_stride_h;
    int64_t l_off  = (int64_t)b * p.l_stride_b  + (int64_t)h_q * p.l_stride_h;
    if (p.cu_seqlens_q != nullptr) {
        int q_s = p.cu_seqlens_q[b];
        cur_Nq = p.cu_seqlens_q[b + 1] - q_s;
        o_off  = (int64_t)q_s * p.o_stride_n  + (int64_t)h_q * p.o_stride_h;
        do_off = (int64_t)q_s * p.do_stride_n + (int64_t)h_q * p.do_stride_h;
        l_off  = (int64_t)q_s * p.l_stride_n  + (int64_t)h_q * p.l_stride_h;
    }
    // Grid-stride over rows also accepts the old one-thread-per-row grid.
    for (int row = first; row < cur_Nq; row += (gridDim.x * blockDim.x) >> 5) {
        const __half* o_ptr  = p.O  + o_off  + (int64_t)row * p.o_stride_n;
        const __half* do_ptr = p.dO + do_off + (int64_t)row * p.do_stride_n;
        float sum = 0.f;
        // Avoid misaligned vector accesses on views, including expanded gradients.
        if (((uintptr_t(o_ptr) | uintptr_t(do_ptr)) & 15) == 0) {
            if (lane * 8 < p.D) {
                uint4 x = reinterpret_cast<const uint4*>(o_ptr)[lane];
                uint4 y = reinterpret_cast<const uint4*>(do_ptr)[lane];
                float a = 0.f, b1 = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __half22float2(reinterpret_cast<const __half2*>(&x)[i]);
                    float2 g = __half22float2(reinterpret_cast<const __half2*>(&y)[i]);
                    a = fmaf(f.x, g.x, a);
                    b1 = fmaf(f.y, g.y, b1);
                }
                sum = a + b1;
            }
        } else {
            for (int i = lane; i < p.D; i += 32)
                sum = fmaf(__half2float(o_ptr[i]), __half2float(do_ptr[i]), sum);
        }
        #pragma unroll
        for (int i = 16; i > 0; i /= 2) sum += __shfl_down_sync(0xffffffff, sum, i);
        if (lane == 0) p.Delta[l_off + (int64_t)row * p.l_stride_n] = sum;
    }
}

// Pass 1 (dQ): zero-atomic deterministic HMMA.884 2x2 QP; CTA owns BR Q/dO rows, streams KV tiles.
template <int D_PAD, int BC, int NUM_WARPS, bool IS_CAUSAL, bool EXACT_D, bool HAS_FEATURES>
__global__ void __launch_bounds__(NUM_WARPS * 32, (D_PAD <= 64 && !HAS_FEATURES ? 4 : (D_PAD == 256 ? 3 : 2)))
flash_attn_bwd_dq_sm70_kernel(const FlashAttnBwdParams p) {
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr bool SPLIT_D = D_PAD == 256 && BC == 16;
    constexpr int BR = NUM_WARPS * (SPLIT_D ? 8 : 16);
    constexpr int SMEM_STRIDE = D_PAD + 8;
    constexpr int BC_HALF = BC / 2;
    constexpr int D_HALF = D_PAD / (SPLIT_D ? 4 : 2);
    constexpr int N_HALF_TILES = BC_HALF / 8;
    constexpr int D_HALF_TILES = D_HALF / 8;
    constexpr float LOG2E = 1.4426950408889634f;

    // SMEM: Q_smem [BR] + dO_smem [BR] + KV_smem [BC]
    //   D=64,  W=4 (BR=64), BC=32: (64+64+32)*72*2  = 23,040 B <= 48 KB
    //   D=128, W=4 (BR=64), BC=32: (64+64+32)*136*2 = 43,520 B <= 48 KB
    //   D=256, W=4 (BR=32), BC=16: (32+32+16)*264*2 = 42,240 B
    extern __shared__ __half smem[];
    __half* Q_smem  = smem;
    __half* dO_smem = Q_smem + BR * SMEM_STRIDE;
    __half* KV_smem = dO_smem + BR * SMEM_STRIDE;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int qp_m = qp >> 1;
    const int qp_k = qp & 1;
    const int half_id = lane >> 4;
    const int t = lane & 3;
    const bool is_hi_t = (t & 2) != 0;

    const int q_block_idx = IS_CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / p.H_q;
    const int h_q = bh % p.H_q;
    const int h_kv = h_q / (p.H_q / p.H_kv);

    int cur_Nq = p.N_q;
    int cur_Nkv = p.N_kv;
    int64_t q_off  = (int64_t)b * p.q_stride_b  + (int64_t)h_q  * p.q_stride_h;
    int64_t do_off = (int64_t)b * p.do_stride_b + (int64_t)h_q  * p.do_stride_h;
    int64_t dq_off = (int64_t)b * p.dq_stride_b + (int64_t)h_q  * p.dq_stride_h;
    int64_t l_off  = (int64_t)b * p.l_stride_b  + (int64_t)h_q  * p.l_stride_h;
    int64_t k_off  = (int64_t)b * p.k_stride_b  + (int64_t)h_kv * p.k_stride_h;
    int64_t v_off  = (int64_t)b * p.v_stride_b  + (int64_t)h_kv * p.v_stride_h;

    if (p.cu_seqlens_q != nullptr) {
        int q_s = p.cu_seqlens_q[b];
        cur_Nq = p.cu_seqlens_q[b + 1] - q_s;
        q_off  = (int64_t)q_s * p.q_stride_n  + (int64_t)h_q * p.q_stride_h;
        do_off = (int64_t)q_s * p.do_stride_n + (int64_t)h_q * p.do_stride_h;
        dq_off = (int64_t)q_s * p.dq_stride_n + (int64_t)h_q * p.dq_stride_h;
        l_off  = (int64_t)q_s * p.l_stride_n  + (int64_t)h_q * p.l_stride_h;
    }
    if (p.cu_seqlens_k != nullptr) {
        int k_s = p.cu_seqlens_k[b];
        cur_Nkv = p.cu_seqlens_k[b + 1] - k_s;
        k_off = (int64_t)k_s * p.k_stride_n + (int64_t)h_kv * p.k_stride_h;
        v_off = (int64_t)k_s * p.v_stride_n + (int64_t)h_kv * p.v_stride_h;
    }

    const int q_start = q_block_idx * BR;
    if (q_start >= cur_Nq) return;

    load_tile_g2s<BR, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D>(Q_smem,  p.Q  + q_off,  p.q_stride_n,  q_start, cur_Nq, p.D, tid);
    load_tile_g2s<BR, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D>(dO_smem, p.dO + do_off, p.do_stride_n, q_start, cur_Nq, p.D, tid);
    __syncthreads();

    // Reuse the first KV rows for the row-wise dot products. The following
    // dKV launch consumes Delta from global memory in stream order.
    constexpr int WIDTH = D_PAD <= 32 ? 4 : D_PAD <= 64 ? 8 : D_PAD <= 128 ? 16 : 32;
    constexpr int ROWS = NUM_THREADS / WIDTH;
    float* delta = reinterpret_cast<float*>(KV_smem);
    int64_t o_base = p.cu_seqlens_q ? int64_t(p.cu_seqlens_q[b])*p.o_stride_n : int64_t(b)*p.o_stride_b;
    o_base += int64_t(h_q)*p.o_stride_h;
    #pragma unroll 1
    for (int row = tid / WIDTH; row < BR; row += ROWS) {
        int col = tid % WIDTH * 8;
        int qr = q_start + row;
        float a = 0.f, z = 0.f;
        if (qr < cur_Nq && col < p.D) {
            uint4 x = *reinterpret_cast<const uint4*>(p.O + o_base + qr*p.o_stride_n + col);
            uint4 y = *reinterpret_cast<const uint4*>(dO_smem + row * SMEM_STRIDE + col);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(reinterpret_cast<const __half2*>(&x)[j]);
                float2 g = __half22float2(reinterpret_cast<const __half2*>(&y)[j]);
                a = fmaf(f.x, g.x, a);
                z = fmaf(f.y, g.y, z);
            }
        }
        a += z;
        #pragma unroll
        for (int i = WIDTH / 2; i; i >>= 1)
            a += __shfl_down_sync(0xffffffff, a, i, WIDTH);
        if (col == 0) delta[row] = a;
    }
    __syncthreads();
    if (tid < BR && q_start + tid < cur_Nq)
        p.Delta[l_off + (q_start + tid) * p.l_stride_n] = delta[tid];

    const int qp_q_row_base = SPLIT_D ? warp_id * 8 : warp_id * 16 + qp_m * 8;
    const int q_load_row = qp_q_row_base + half_id * 4 + t;
    const int k_load_row_base = qp_k * BC_HALF + (half_id ^ qp_k) * 4 + t;
    const int acc_r0 = qp_q_row_base + half_id * 4 + (t & 1);
    const int g_r0 = q_start + acc_r0;
    const int g_r1 = g_r0 + 2;

    const float L_r0 = (g_r0 < cur_Nq) ? p.L[l_off + (int64_t)g_r0 * p.l_stride_n] : 0.0f;
    const float L_r1 = (g_r1 < cur_Nq) ? p.L[l_off + (int64_t)g_r1 * p.l_stride_n] : 0.0f;
    const float D_r0 = delta[acc_r0];
    const float D_r1 = delta[acc_r0+2];
    __syncthreads();

    auto d_tile_col = [&](int dt) -> int {
        if constexpr (D_PAD >= 128) return (SPLIT_D ? qp_m * 128 : 0) + (dt >> 2) * 64 + qp_k * 32 + (dt & 3) * 8;
        else if constexpr (D_PAD == 96) {
            // Use the D64 mapping for the first 64 columns, then a 32-column tail.
            return dt < 4 ? qp_k * 32 + dt * 8 : 64 + qp_k * 16 + (dt-4) * 8;
        } else return qp_k * D_HALF + dt * 8;
    };

    float dQ_acc[D_HALF_TILES][8];
    #pragma unroll
    for (int dt = 0; dt < D_HALF_TILES; ++dt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dQ_acc[dt][i] = 0.0f;
    }

    const int causal_offset = p.causal_bottom_right ? (cur_Nkv - cur_Nq) : 0;
    const int win_left  = HAS_FEATURES ? p.window_size_left : -1;
    const int win_right = IS_CAUSAL ? 0 : (HAS_FEATURES ? p.window_size_right : -1);

    int kv_blk_start = 0;
    if constexpr (HAS_FEATURES) {
        if (win_left >= 0) {
            int min_k = q_start + causal_offset - win_left;
            if (min_k > 0) kv_blk_start = min_k / BC;
        }
    }
    int kv_end = cur_Nkv;
    if (IS_CAUSAL || (HAS_FEATURES && win_right >= 0)) {
        int max_k = q_start + BR - 1 + causal_offset + (IS_CAUSAL ? 0 : win_right) + 1;
        if (max_k < kv_end) kv_end = max_k;
    }
    const int kv_blk_end = (kv_end > 0) ? ((kv_end + BC - 1) / BC) : 0;

    const __half* K_ptr = p.K + k_off;
    const __half* V_ptr = p.V + v_off;
    const __half* q_row_ptr  = Q_smem  + q_load_row * SMEM_STRIDE;
    const __half* do_row_ptr = dO_smem + q_load_row * SMEM_STRIDE;

    const float scale = p.softmax_scale;
    const bool use_softcap = HAS_FEATURES && (p.softcap > 0.0f);
    const float inv_softcap = use_softcap ? (1.0f / p.softcap) : 0.0f;
    const float alibi_slope = (HAS_FEATURES && p.alibi_slopes != nullptr)
                                  ? p.alibi_slopes[(int64_t)b * p.alibi_stride_b + h_q] : 0.0f;
    const bool use_dropout = HAS_FEATURES && (p.dropout_p > 0.0f);

    const int k_own_row_base   = qp_k * BC_HALF + t;
    const int k_other_row_base = (1 - qp_k) * BC_HALF + t;

    for (int kv_blk = kv_blk_start; kv_blk < kv_blk_end; ++kv_blk) {
        const int kv_start = kv_blk * BC;

        // 1. Load V into KV_smem and compute dP = dO @ V^T
        load_tile_g2s<BC, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D, true>(KV_smem, V_ptr, p.v_stride_n, kv_start, cur_Nkv, p.D, tid);
        __syncthreads();

        float dP[N_HALF_TILES][8];
        #pragma unroll
        for (int nt = 0; nt < N_HALF_TILES; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dP[nt][i] = 0.0f;
        }
        #pragma unroll
        for (int off = 0; off < D_PAD / (SPLIT_D ? 2 : 1); off += 8) {
            int k = off + (SPLIT_D ? qp_m * (D_PAD / 2) : 0);
            uint4 do_v = *reinterpret_cast<const uint4*>(do_row_ptr + k);
            #pragma unroll
            for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                uint4 v_v = *reinterpret_cast<const uint4*>(KV_smem + (k_load_row_base + nt * 8) * SMEM_STRIDE + k);
                mma_m8n8k4_row_col(dP[nt], do_v.x, do_v.y, v_v.x, v_v.y);
                mma_m8n8k4_row_col(dP[nt], do_v.z, do_v.w, v_v.z, v_v.w);
            }
        }
        __syncthreads();

        // 2. Load K into KV_smem and compute S = Q @ K^T
        load_tile_g2s<BC, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D, true>(KV_smem, K_ptr, p.k_stride_n, kv_start, cur_Nkv, p.D, tid);
        __syncthreads();

        float S[N_HALF_TILES][8];
        #pragma unroll
        for (int nt = 0; nt < N_HALF_TILES; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) S[nt][i] = 0.0f;
        }
        #pragma unroll
        for (int off = 0; off < D_PAD / (SPLIT_D ? 2 : 1); off += 8) {
            int k = off + (SPLIT_D ? qp_m * (D_PAD / 2) : 0);
            uint4 q_v = *reinterpret_cast<const uint4*>(q_row_ptr + k);
            #pragma unroll
            for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                uint4 k_v = *reinterpret_cast<const uint4*>(KV_smem + (k_load_row_base + nt * 8) * SMEM_STRIDE + k);
                mma_m8n8k4_row_col(S[nt], q_v.x, q_v.y, k_v.x, k_v.y);
                mma_m8n8k4_row_col(S[nt], q_v.z, q_v.w, k_v.z, k_v.w);
            }
        }

        if constexpr (SPLIT_D) {
            static_assert(N_HALF_TILES == 1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dP[0][i] += __shfl_xor_sync(0xffffffff, dP[0][i], 8);
                S[0][i] += __shfl_xor_sync(0xffffffff, S[0][i], 8);
            }
        }
        // 3. Reconstruct P = exp(S_eff - L) and compute dS = P * (dP - Delta)
        const int c_off = (t & 2);
        const int rlim_r0 = (IS_CAUSAL || (HAS_FEATURES && win_right >= 0))
                                ? min(cur_Nkv - 1, g_r0 + causal_offset + (IS_CAUSAL ? 0 : win_right)) : (cur_Nkv - 1);
        const int rlim_r1 = (IS_CAUSAL || (HAS_FEATURES && win_right >= 0))
                                ? min(cur_Nkv - 1, g_r1 + causal_offset + (IS_CAUSAL ? 0 : win_right)) : (cur_Nkv - 1);
        const int llim_r0 = (HAS_FEATURES && win_left >= 0) ? (g_r0 + causal_offset - win_left) : 0;
        const int llim_r1 = (HAS_FEATURES && win_left >= 0) ? (g_r1 + causal_offset - win_left) : 0;

        #pragma unroll
        for (int nt = 0; nt < N_HALF_TILES; ++nt) {
            const int col_base = kv_start + qp_k * BC_HALF + nt * 8 + c_off;
            int cols[4] = {col_base, col_base + 1, col_base + 4, col_base + 5};
            int r0_idx[4] = {0, 1, 4, 5};
            int r1_idx[4] = {2, 3, 6, 7};

            float4 u0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 u1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (HAS_FEATURES) {
                if (use_dropout) {
                    const uint32_t col_blk = (kv_start + qp_k * BC_HALF + nt * 8) / 4 + ((t & 2) >> 1);
                    u0 = philox_uniform4(p.philox_seed, p.philox_offset, bh, g_r0, col_blk);
                    u1 = philox_uniform4(p.philox_seed, p.philox_offset, bh, g_r1, col_blk);
                }
            }
            float u0_arr[4] = {u0.x, u0.y, u0.z, u0.w};
            float u1_arr[4] = {u1.x, u1.y, u1.z, u1.w};

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = cols[j];
                // Row r0
                {
                    int idx = r0_idx[j];
                    if (c > rlim_r0 || (HAS_FEATURES && c < llim_r0)) {
                        S[nt][idx] = 0.0f;
                    } else {
                        float s_val = S[nt][idx] * scale;
                        float sc_deriv = 1.0f;
                        if constexpr (HAS_FEATURES) {
                            if (use_softcap) {
                                float th = fast_tanh(s_val * inv_softcap);
                                s_val = p.softcap * th;
                                sc_deriv = 1.0f - th * th;
                            }
                            if (alibi_slope != 0.0f) {
                                s_val += alibi_slope * (float)(c - g_r0 - causal_offset);
                            }
                        }
                        float p_val = fast_exp2((s_val - L_r0) * LOG2E);
                        float dp_val = dP[nt][idx];
                        if constexpr (HAS_FEATURES) {
                            if (use_dropout) dp_val = (u0_arr[j] < p.dropout_p) ? 0.0f : (dp_val * p.rp_dropout);
                        }
                        S[nt][idx] = p_val * (dp_val - D_r0) * sc_deriv;
                    }
                }
                // Row r1
                {
                    int idx = r1_idx[j];
                    if (c > rlim_r1 || (HAS_FEATURES && c < llim_r1)) {
                        S[nt][idx] = 0.0f;
                    } else {
                        float s_val = S[nt][idx] * scale;
                        float sc_deriv = 1.0f;
                        if constexpr (HAS_FEATURES) {
                            if (use_softcap) {
                                float th = fast_tanh(s_val * inv_softcap);
                                s_val = p.softcap * th;
                                sc_deriv = 1.0f - th * th;
                            }
                            if (alibi_slope != 0.0f) {
                                s_val += alibi_slope * (float)(c - g_r1 - causal_offset);
                            }
                        }
                        float p_val = fast_exp2((s_val - L_r1) * LOG2E);
                        float dp_val = dP[nt][idx];
                        if constexpr (HAS_FEATURES) {
                            if (use_dropout) dp_val = (u1_arr[j] < p.dropout_p) ? 0.0f : (dp_val * p.rp_dropout);
                        }
                        S[nt][idx] = p_val * (dp_val - D_r1) * sc_deriv;
                    }
                }
            }
        }

        // 4. dQ_acc += dS @ K  (K is already in KV_smem!)
        #pragma unroll
        for (int nt = 0; nt < N_HALF_TILES; ++nt) {
            {
                uint32_t ds_r0 = pack_f32_to_h2(S[nt][0], S[nt][1]);
                uint32_t ds_r1 = pack_f32_to_h2(S[nt][2], S[nt][3]);
                uint32_t send_v = is_hi_t ? ds_r0 : ds_r1;
                uint32_t recv_v = __shfl_xor_sync(0xffffffff, send_v, 2);
                uint32_t a0_own = is_hi_t ? recv_v : ds_r0;
                uint32_t a1_own = is_hi_t ? ds_r1 : recv_v;
                uint32_t a0_oth = __shfl_xor_sync(0xffffffff, a0_own, 4);
                uint32_t a1_oth = __shfl_xor_sync(0xffffffff, a1_own, 4);

                const __half* k_own = KV_smem + ((k_own_row_base + nt * 8) ^ (qp_k * 4)) * SMEM_STRIDE + half_id * 4;
                const __half* k_oth = KV_smem + ((k_other_row_base + nt * 8) ^ ((1 - qp_k) * 4)) * SMEM_STRIDE + half_id * 4;
                #pragma unroll
                for (int dt = 0; dt < D_HALF_TILES; ++dt) {
                    uint2 kv0 = *reinterpret_cast<const uint2*>(k_own + d_tile_col(dt));
                    mma_m8n8k4_row_row(dQ_acc[dt], a0_own, a1_own, kv0.x, kv0.y);
                }
                #pragma unroll
                for (int dt = 0; dt < D_HALF_TILES; ++dt) {
                    uint2 kv1 = *reinterpret_cast<const uint2*>(k_oth + d_tile_col(dt));
                    mma_m8n8k4_row_row(dQ_acc[dt], a0_oth, a1_oth, kv1.x, kv1.y);
                }
            }
            {
                uint32_t ds_r0 = pack_f32_to_h2(S[nt][4], S[nt][5]);
                uint32_t ds_r1 = pack_f32_to_h2(S[nt][6], S[nt][7]);
                uint32_t send_v = is_hi_t ? ds_r0 : ds_r1;
                uint32_t recv_v = __shfl_xor_sync(0xffffffff, send_v, 2);
                uint32_t a0_own = is_hi_t ? recv_v : ds_r0;
                uint32_t a1_own = is_hi_t ? ds_r1 : recv_v;
                uint32_t a0_oth = __shfl_xor_sync(0xffffffff, a0_own, 4);
                uint32_t a1_oth = __shfl_xor_sync(0xffffffff, a1_own, 4);

                const __half* k_own = KV_smem + ((k_own_row_base + nt * 8 + 4) ^ (qp_k * 4)) * SMEM_STRIDE + half_id * 4;
                const __half* k_oth = KV_smem + ((k_other_row_base + nt * 8 + 4) ^ ((1 - qp_k) * 4)) * SMEM_STRIDE + half_id * 4;
                #pragma unroll
                for (int dt = 0; dt < D_HALF_TILES; ++dt) {
                    uint2 kv0 = *reinterpret_cast<const uint2*>(k_own + d_tile_col(dt));
                    mma_m8n8k4_row_row(dQ_acc[dt], a0_own, a1_own, kv0.x, kv0.y);
                }
                #pragma unroll
                for (int dt = 0; dt < D_HALF_TILES; ++dt) {
                    uint2 kv1 = *reinterpret_cast<const uint2*>(k_oth + d_tile_col(dt));
                    mma_m8n8k4_row_row(dQ_acc[dt], a0_oth, a1_oth, kv1.x, kv1.y);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: dQ = dQ_acc * scale
    const int c_off = (t & 2);
    __half* dQ_ptr = p.dQ + dq_off;
    if (g_r0 < cur_Nq) {
        __half* out_r0 = dQ_ptr + (int64_t)g_r0 * p.dq_stride_n;
        #pragma unroll
        for (int dt = 0; dt < D_HALF_TILES; ++dt) {
            int col = d_tile_col(dt) + c_off;
            if (EXACT_D || col + 1 < p.D)
                *reinterpret_cast<uint32_t*>(out_r0 + col)     = pack_f32_to_h2(dQ_acc[dt][0] * scale, dQ_acc[dt][1] * scale);
            if (EXACT_D || col + 5 < p.D)
                *reinterpret_cast<uint32_t*>(out_r0 + col + 4) = pack_f32_to_h2(dQ_acc[dt][4] * scale, dQ_acc[dt][5] * scale);
        }
    }
    if (g_r1 < cur_Nq) {
        __half* out_r1 = dQ_ptr + (int64_t)g_r1 * p.dq_stride_n;
        #pragma unroll
        for (int dt = 0; dt < D_HALF_TILES; ++dt) {
            int col = d_tile_col(dt) + c_off;
            if (EXACT_D || col + 1 < p.D)
                *reinterpret_cast<uint32_t*>(out_r1 + col)     = pack_f32_to_h2(dQ_acc[dt][2] * scale, dQ_acc[dt][3] * scale);
            if (EXACT_D || col + 5 < p.D)
                *reinterpret_cast<uint32_t*>(out_r1 + col + 4) = pack_f32_to_h2(dQ_acc[dt][6] * scale, dQ_acc[dt][7] * scale);
        }
    }
}

// Pass 2 (dK/dV): zero-atomic deterministic HMMA.884 2x2 QP; CTA owns KV rows, loops GQA heads & Q tiles.
template <int D_PAD, int Q_TILE, int NUM_WARPS, bool IS_CAUSAL, bool EXACT_D, bool HAS_FEATURES, bool FUSED = false>
__global__ void __launch_bounds__(NUM_WARPS * 32, (FUSED || HAS_FEATURES ? 1 : (D_PAD >= 80 ? 2 : (D_PAD == 64 && IS_CAUSAL ? 3 : 4))))
flash_attn_bwd_dkv_sm70_kernel(const FlashAttnBwdParams p, float* dq_accum = nullptr) {
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    // Legacy callers launch 32-query tiles with 16 KV rows per warp.
    // Iterate those as two 16-query subtiles, preserving the original grid.
    static_assert(Q_TILE == 16 || Q_TILE == 32);
    constexpr int N_BLK = 16;
    constexpr int PARTS = Q_TILE == 16 && (D_PAD == 256 || (D_PAD <= 64 && EXACT_D && !HAS_FEATURES && !FUSED)) ? 2 : 1;
    // Each quad pair owns an 8-column Q segment and a disjoint part
    // of dK and dV. Four pairs share scores without recomputing QK or dP.
    constexpr int GROUPS = N_BLK / 8;
    constexpr int M_KV = NUM_WARPS * 32 / (GROUPS * PARTS);
    constexpr int SMEM_STRIDE = D_PAD == 256 ? D_PAD : D_PAD + 8;
    constexpr int N_HALF = 8;
    constexpr int D_HALF = D_PAD / (GROUPS * PARTS);
    constexpr int N_HALF_TILES = 1;
    constexpr int D_HALF_TILES = D_HALF / 8;
    static_assert(!FUSED || (GROUPS == 2 && D_PAD >= M_KV && D_PAD % M_KV == 0));
    constexpr float LOG2E = 1.4426950408889634f;

    extern __shared__ __half smem[];
    __half* K_smem = smem;
    __half* V_smem = K_smem + M_KV * SMEM_STRIDE;
    __half* Q_smem = V_smem + M_KV * SMEM_STRIDE;
    __half* dO_smem = Q_smem + N_BLK * SMEM_STRIDE;
    float* L_smem = reinterpret_cast<float*>(dO_smem + N_BLK * SMEM_STRIDE);
    float* D_smem = D_PAD == 256 ? nullptr : L_smem + N_BLK;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int qp_m = qp >> 1;
    const int qp_k = qp % GROUPS;
    const int half_id = lane >> 4;
    const int t = lane & 3;
    const bool is_hi_t = (t & 2) != 0;

    const int kv_block_idx = blockIdx.x;
    const int bh_kv = blockIdx.y;
    const int b = bh_kv / p.H_kv;
    const int h_kv = bh_kv % p.H_kv;
    const int gqa_group = p.H_q / p.H_kv;

    int cur_Nq = p.N_q;
    int cur_Nkv = p.N_kv;
    int64_t k_off  = (int64_t)b * p.k_stride_b  + (int64_t)h_kv * p.k_stride_h;
    int64_t v_off  = (int64_t)b * p.v_stride_b  + (int64_t)h_kv * p.v_stride_h;
    int64_t dk_off = (int64_t)b * p.dk_stride_b + (int64_t)h_kv * p.dk_stride_h;
    int64_t dv_off = (int64_t)b * p.dv_stride_b + (int64_t)h_kv * p.dv_stride_h;

    if (p.cu_seqlens_q != nullptr) {
        cur_Nq = p.cu_seqlens_q[b + 1] - p.cu_seqlens_q[b];
    }
    if (p.cu_seqlens_k != nullptr) {
        int k_s = p.cu_seqlens_k[b];
        cur_Nkv = p.cu_seqlens_k[b + 1] - k_s;
        k_off  = (int64_t)k_s * p.k_stride_n  + (int64_t)h_kv * p.k_stride_h;
        v_off  = (int64_t)k_s * p.v_stride_n  + (int64_t)h_kv * p.v_stride_h;
        dk_off = (int64_t)k_s * p.dk_stride_n + (int64_t)h_kv * p.dk_stride_h;
        dv_off = (int64_t)k_s * p.dv_stride_n + (int64_t)h_kv * p.dv_stride_h;
    }

    const int kv_start = kv_block_idx * M_KV;
    if (kv_start >= cur_Nkv) return;

    load_tile_g2s<M_KV, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D>(K_smem, p.K + k_off, p.k_stride_n, kv_start, cur_Nkv, p.D, tid);
    load_tile_g2s<M_KV, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D>(V_smem, p.V + v_off, p.v_stride_n, kv_start, cur_Nkv, p.D, tid);
    __syncthreads();

    const int qp_row_base = PARTS == 2 ? warp_id * 8 : warp_id * 16 + qp_m * 8;
    const int kv_load_row = qp_row_base + half_id * 4 + t;
    const int q_load_row_base = qp_k * N_HALF + (half_id ^ (qp_k / (GROUPS / 2))) * 4 + t;
    const int acc_r0 = qp_row_base + half_id * 4 + (t & 1);
    const int g_k0 = kv_start + acc_r0;
    const int g_k1 = g_k0 + 2;

    auto d_tile_col = [&](int dt) -> int {
        if constexpr (PARTS == 2) return qp_m * (D_PAD / 2) + qp_k * D_HALF + dt * 8;
        else if constexpr (D_PAD >= 128) return (dt >> 2) * 64 + qp_k * 32 + (dt & 3) * 8;
        else if constexpr (D_PAD == 96) {
            // Use the D64 mapping for the first 64 columns, then a 32-column tail.
            return dt < 4 ? qp_k * 32 + dt * 8 : 64 + qp_k * 16 + (dt-4) * 8;
        } else return qp_k * D_HALF + dt * 8;
    };

    float dK_acc[D_HALF_TILES][8];
    float dV_acc[D_HALF_TILES][8];
    #pragma unroll
    for (int dt = 0; dt < D_HALF_TILES; ++dt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dK_acc[dt][i] = 0.0f;
            dV_acc[dt][i] = 0.0f;
        }
    }

    const int causal_offset = p.causal_bottom_right ? (cur_Nkv - cur_Nq) : 0;
    const int win_left  = HAS_FEATURES ? p.window_size_left : -1;
    const int win_right = IS_CAUSAL ? 0 : (HAS_FEATURES ? p.window_size_right : -1);

    // Valid q range for this kv_block [kv_start, kv_start + M_KV - 1]:
    // k <= q + causal_offset + win_right  =>  q >= kv_start - causal_offset - win_right
    // k >= q + causal_offset - win_left   =>  q <= kv_start + M_KV - 1 - causal_offset + win_left
    int q_blk_start = 0;
    if (IS_CAUSAL || (HAS_FEATURES && win_right >= 0)) {
        int min_q = kv_start - causal_offset - (IS_CAUSAL ? 0 : win_right);
        if (min_q > 0) q_blk_start = min_q / N_BLK;
    }
    int q_end = cur_Nq;
    if constexpr (HAS_FEATURES) {
        if (win_left >= 0) {
            int max_q = kv_start + M_KV - 1 - causal_offset + win_left + 1;
            if (max_q < q_end) q_end = max_q;
        }
    }
    // Every dQ row, including a fully masked one, needs an owner.
    if (FUSED && !dq_accum) { q_blk_start = 0; q_end = cur_Nq; }
    const int q_blk_end = (q_end > 0) ? ((q_end + N_BLK - 1) / N_BLK) : 0;

    const int kv_xor = D_PAD == 256 ? (kv_load_row & 7) * 8 : 0;
    const __half* k_row_ptr = K_smem + kv_load_row * SMEM_STRIDE;
    const __half* v_row_ptr = V_smem + kv_load_row * SMEM_STRIDE;
    const float scale = p.softmax_scale;
    const bool use_softcap = HAS_FEATURES && (p.softcap > 0.0f);
    const float inv_softcap = use_softcap ? (1.0f / p.softcap) : 0.0f;
    const bool use_dropout = HAS_FEATURES && (p.dropout_p > 0.0f);

    const int q_xor = D_PAD == 256 ? (q_load_row_base & 7) * 8 : 0;

    for (int g = 0; g < gqa_group; ++g) {
        const int h_q = h_kv * gqa_group + g;
        const int bh = b * p.H_q + h_q;
        int64_t q_off  = (p.cu_seqlens_q != nullptr)
                             ? ((int64_t)p.cu_seqlens_q[b] * p.q_stride_n  + (int64_t)h_q * p.q_stride_h)
                             : ((int64_t)b * p.q_stride_b  + (int64_t)h_q * p.q_stride_h);
        int64_t do_off = (p.cu_seqlens_q != nullptr)
                             ? ((int64_t)p.cu_seqlens_q[b] * p.do_stride_n + (int64_t)h_q * p.do_stride_h)
                             : ((int64_t)b * p.do_stride_b + (int64_t)h_q * p.do_stride_h);
        int64_t l_off  = (p.cu_seqlens_q != nullptr)
                             ? ((int64_t)p.cu_seqlens_q[b] * p.l_stride_n  + (int64_t)h_q * p.l_stride_h)
                             : ((int64_t)b * p.l_stride_b  + (int64_t)h_q * p.l_stride_h);

        const __half* Q_ptr  = p.Q  + q_off;
        const __half* dO_ptr = p.dO + do_off;
        const float*  L_ptr  = p.L  + l_off;
        const float*  D_ptr  = p.Delta + l_off;
        const float alibi_slope = (HAS_FEATURES && p.alibi_slopes != nullptr)
                                      ? p.alibi_slopes[(int64_t)b * p.alibi_stride_b + h_q] : 0.0f;

        for (int q_blk = q_blk_start; q_blk < q_blk_end; ++q_blk) {
            const int q_start = q_blk * N_BLK;

            // Load L and Delta for this Q block into tiny SMEM
            if (D_PAD != 256 && tid < N_BLK) {
                int q_pos = q_start + tid;
                L_smem[tid] = (q_pos < cur_Nq) ? L_ptr[(int64_t)q_pos * p.l_stride_n] : 0.0f;
                D_smem[tid] = (q_pos < cur_Nq) ? D_ptr[(int64_t)q_pos * p.l_stride_n] : 0.0f;
            }

            // Load dO once for both dP and dV. Q remains available through dK.
            load_tile_g2s<N_BLK, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D, true>(Q_smem, Q_ptr, p.q_stride_n, q_start, cur_Nq, p.D, tid);
            load_tile_g2s<N_BLK, D_PAD, SMEM_STRIDE, NUM_THREADS, EXACT_D, true>(dO_smem, dO_ptr, p.do_stride_n, q_start, cur_Nq, p.D, tid);
            __syncthreads();

            float dPT[N_HALF_TILES][8];
            #pragma unroll
            for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dPT[nt][i] = 0.0f;
            }
            #pragma unroll (D_PAD >= 96 ? 4 : D_PAD / 8)
            for (int off = 0; off < D_PAD / PARTS; off += 8) {
                int k = off + (PARTS == 2 ? qp_m * (D_PAD / 2) : 0);
                uint4 v_v = *reinterpret_cast<const uint4*>(v_row_ptr + (k ^ kv_xor));
                #pragma unroll
                for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                    uint4 do_v = *reinterpret_cast<const uint4*>(dO_smem + (q_load_row_base + nt * 8) * SMEM_STRIDE + (k ^ q_xor));
                    mma_m8n8k4_row_col(dPT[nt], v_v.x, v_v.y, do_v.x, do_v.y);
                    mma_m8n8k4_row_col(dPT[nt], v_v.z, v_v.w, do_v.z, do_v.w);
                }
            }

            // S^T = K @ Q^T
            float ST[N_HALF_TILES][8];
            #pragma unroll
            for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) ST[nt][i] = 0.0f;
            }
            #pragma unroll (D_PAD >= 96 ? 4 : D_PAD / 8)
            for (int off = 0; off < D_PAD / PARTS; off += 8) {
                int k = off + (PARTS == 2 ? qp_m * (D_PAD / 2) : 0);
                uint4 k_v = *reinterpret_cast<const uint4*>(k_row_ptr + (k ^ kv_xor));
                #pragma unroll
                for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                    uint4 q_v = *reinterpret_cast<const uint4*>(Q_smem + (q_load_row_base + nt * 8) * SMEM_STRIDE + (k ^ q_xor));
                    mma_m8n8k4_row_col(ST[nt], k_v.x, k_v.y, q_v.x, q_v.y);
                    mma_m8n8k4_row_col(ST[nt], k_v.z, k_v.w, q_v.z, q_v.w);
                }
            }

            if constexpr (PARTS == 2) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dPT[0][i] += __shfl_xor_sync(0xffffffff, dPT[0][i], 8);
                    ST[0][i] += __shfl_xor_sync(0xffffffff, ST[0][i], 8);
                }
            }
            // 3. Reconstruct P^T_drop (in dPT) and dS^T (in ST) in registers!
            const int c_off = (t & 2);
            #pragma unroll
            for (int nt = 0; nt < N_HALF_TILES; ++nt) {
                const int q_local_base = qp_k * N_HALF + nt * 8 + c_off;
                int ql[4] = {q_local_base, q_local_base + 1, q_local_base + 4, q_local_base + 5};
                int r0_idx[4] = {0, 1, 4, 5};
                int r1_idx[4] = {2, 3, 6, 7};

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q_pos = q_start + ql[j];
                    // The D256 tile occupies exactly 48 KiB. Direct scalar
                    // reads leave room for a second resident CTA.
                    const float l_q = D_PAD == 256 ? (q_pos < cur_Nq ? L_ptr[q_pos*p.l_stride_n] : 0.f) : L_smem[ql[j]];
                    const float d_q = D_PAD == 256 ? (q_pos < cur_Nq ? D_ptr[q_pos*p.l_stride_n] : 0.f) : D_smem[ql[j]];
                    const int rlim = (IS_CAUSAL || (HAS_FEATURES && win_right >= 0))
                                         ? min(cur_Nkv - 1, q_pos + causal_offset + (IS_CAUSAL ? 0 : win_right)) : (cur_Nkv - 1);
                    const int llim = (HAS_FEATURES && win_left >= 0) ? (q_pos + causal_offset - win_left) : 0;

                    // Row g_k0
                    {
                        int idx = r0_idx[j];
                        if (q_pos >= cur_Nq || g_k0 > rlim || (HAS_FEATURES && g_k0 < llim)) {
                            ST[nt][idx] = 0.0f;
                            dPT[nt][idx] = 0.0f;
                        } else {
                            float s_val = ST[nt][idx] * scale;
                            float sc_deriv = 1.0f;
                            if constexpr (HAS_FEATURES) {
                                if (use_softcap) {
                                    float th = fast_tanh(s_val * inv_softcap);
                                    s_val = p.softcap * th;
                                    sc_deriv = 1.0f - th * th;
                                }
                                if (alibi_slope != 0.0f) {
                                    s_val += alibi_slope * (float)(g_k0 - q_pos - causal_offset);
                                }
                            }
                            float p_val = fast_exp2((s_val - l_q) * LOG2E);
                            float z_mult = 1.0f;
                            if constexpr (HAS_FEATURES) {
                                if (use_dropout) {
                                    // Match forward Philox coordinate (bh, row=q_pos, col_blk)
                                    uint32_t col_blk = (g_k0 / 8) * 2 + ((g_k0 & 2) >> 1);
                                    float4 u = philox_uniform4(p.philox_seed, p.philox_offset, bh, q_pos, col_blk);
                                    int sub = ((g_k0 & 4) ? 2 : 0) + (g_k0 & 1);
                                    float uv = (sub == 0) ? u.x : ((sub == 1) ? u.y : ((sub == 2) ? u.z : u.w));
                                    z_mult = (uv < p.dropout_p) ? 0.0f : p.rp_dropout;
                                }
                            }
                            float dp_val = dPT[nt][idx] * z_mult;
                            ST[nt][idx]  = p_val * (dp_val - d_q) * sc_deriv; // dS^T
                            dPT[nt][idx] = p_val * z_mult;                    // P^T_drop
                        }
                    }
                    // Row g_k1
                    {
                        int idx = r1_idx[j];
                        if (q_pos >= cur_Nq || g_k1 > rlim || (HAS_FEATURES && g_k1 < llim)) {
                            ST[nt][idx] = 0.0f;
                            dPT[nt][idx] = 0.0f;
                        } else {
                            float s_val = ST[nt][idx] * scale;
                            float sc_deriv = 1.0f;
                            if constexpr (HAS_FEATURES) {
                                if (use_softcap) {
                                    float th = fast_tanh(s_val * inv_softcap);
                                    s_val = p.softcap * th;
                                    sc_deriv = 1.0f - th * th;
                                }
                                if (alibi_slope != 0.0f) {
                                    s_val += alibi_slope * (float)(g_k1 - q_pos - causal_offset);
                                }
                            }
                            float p_val = fast_exp2((s_val - l_q) * LOG2E);
                            float z_mult = 1.0f;
                            if constexpr (HAS_FEATURES) {
                                if (use_dropout) {
                                    uint32_t col_blk = (g_k1 / 8) * 2 + ((g_k1 & 2) >> 1);
                                    float4 u = philox_uniform4(p.philox_seed, p.philox_offset, bh, q_pos, col_blk);
                                    int sub = ((g_k1 & 4) ? 2 : 0) + (g_k1 & 1);
                                    float uv = (sub == 0) ? u.x : ((sub == 1) ? u.y : ((sub == 2) ? u.z : u.w));
                                    z_mult = (uv < p.dropout_p) ? 0.0f : p.rp_dropout;
                                }
                            }
                            float dp_val = dPT[nt][idx] * z_mult;
                            ST[nt][idx]  = p_val * (dp_val - d_q) * sc_deriv;
                            dPT[nt][idx] = p_val * z_mult;
                        }
                    }
                }
            }

            // Feed each fragment to all output column groups, first
            // dS^T @ Q then P^T @ dO. Preserve FP32 accumulators.
            #pragma unroll
            for (int grad = 0; grad < 2; ++grad) {
                const float* frag = grad ? dPT[0] : ST[0];
                const __half* tile = grad ? dO_smem : Q_smem;
                #pragma unroll
                for (int i = 0; i < 8; i += 4) {
                    uint32_t r0 = pack_f32_to_h2(frag[i], frag[i+1]);
                    uint32_t r1 = pack_f32_to_h2(frag[i+2], frag[i+3]);
                    uint32_t other = __shfl_xor_sync(0xffffffff, is_hi_t ? r0 : r1, 2);
                    uint32_t a0 = is_hi_t ? other : r0;
                    uint32_t a1 = is_hi_t ? r1 : other;
                    #pragma unroll
                    for (int peer = 0; peer < GROUPS; ++peer) {
                        if (peer) {
                            int mask = (peer ^ (peer - 1)) * 4;
                            a0 = __shfl_xor_sync(0xffffffff, a0, mask);
                            a1 = __shfl_xor_sync(0xffffffff, a1, mask);
                        }
                        int gq = qp_k ^ peer;
                        int row = (gq * 8 + t + i) ^ (gq / (GROUPS / 2) * 4);
                        int sw = D_PAD == 256 ? (row & 7) * 8 : 0;
                        #pragma unroll
                        for (int dt = 0; dt < D_HALF_TILES; ++dt) {
                            const __half* ptr = tile + row * SMEM_STRIDE + half_id * 4;
                            uint2 b = *reinterpret_cast<const uint2*>(ptr + (d_tile_col(dt) ^ sw));
                            if (grad) mma_m8n8k4_row_row(dV_acc[dt], a0, a1, b.x, b.y);
                            else      mma_m8n8k4_row_row(dK_acc[dt], a0, a1, b.x, b.y);
                        }
                    }
                }
            }
            __syncthreads();
            if constexpr (FUSED) {
                // Reuse the dead Q buffer
                // for dS[q,k], then distribute dQ columns across the warps.
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int ql = qp_k * 8 + c_off + (j & 1) + (j >> 1) * 4;
                    int si = (j & 1) + (j >> 1) * 4;
                    __half* ds = Q_smem + ql * SMEM_STRIDE + acc_r0;
                    ds[0] = __float2half(ST[0][si]);
                    ds[2] = __float2half(ST[0][si + 2]);
                }
                __syncthreads();
                int64_t dq_off = (p.cu_seqlens_q ? int64_t(p.cu_seqlens_q[b]) * p.dq_stride_n
                                                  : b * p.dq_stride_b) + h_q * p.dq_stride_h;
                #pragma unroll
                for (int col0 = warp_id * 16 + qp_k * 8; col0 < D_PAD; col0 += M_KV) {
                    float grad[8] = {};
                    #pragma unroll
                    for (int k = 0; k < M_KV; k += 4) {
                        auto ds = *reinterpret_cast<const uint2*>(Q_smem +
                            (qp_m * 8 + half_id * 4 + t) * SMEM_STRIDE + k);
                        auto kv = *reinterpret_cast<const uint2*>(K_smem +
                            (k + t) * SMEM_STRIDE + col0 + half_id * 4);
                        mma_m8n8k4_row_row(grad, ds.x, ds.y, kv.x, kv.y);
                    }
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        int row = q_start + qp_m * 8 + half_id * 4 + (t & 1) + r * 2;
                        if (row < cur_Nq) {
                            int64_t idx = dq_off + row * p.dq_stride_n + col0 + c_off;
                            if (dq_accum) {
                                #pragma unroll
                                for (int j = 0; j < 2; ++j) {
                                    atomicAdd(dq_accum + idx + j, grad[2*r+j]);
                                    atomicAdd(dq_accum + idx + j + 4, grad[2*r+j+4]);
                                }
                            } else {
                                __half* dst = p.dQ + idx;
                                *reinterpret_cast<uint32_t*>(dst) = pack_f32_to_h2(grad[2*r]*scale, grad[2*r+1]*scale);
                                *reinterpret_cast<uint32_t*>(dst+4) = pack_f32_to_h2(grad[2*r+4]*scale, grad[2*r+5]*scale);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Epilogue: store dK (= dK_acc * scale) and dV (= dV_acc)
    const int c_off = (t & 2);
    __half* dK_ptr = p.dK + dk_off;
    __half* dV_ptr = p.dV + dv_off;
    if (g_k0 < cur_Nkv) {
        __half* out_k0 = dK_ptr + (int64_t)g_k0 * p.dk_stride_n;
        __half* out_v0 = dV_ptr + (int64_t)g_k0 * p.dv_stride_n;
        #pragma unroll
        for (int dt = 0; dt < D_HALF_TILES; ++dt) {
            int col = d_tile_col(dt) + c_off;
            if (EXACT_D || col + 1 < p.D) {
                *reinterpret_cast<uint32_t*>(out_k0 + col) = pack_f32_to_h2(dK_acc[dt][0] * scale, dK_acc[dt][1] * scale);
                *reinterpret_cast<uint32_t*>(out_v0 + col) = pack_f32_to_h2(dV_acc[dt][0], dV_acc[dt][1]);
            }
            if (EXACT_D || col + 5 < p.D) {
                *reinterpret_cast<uint32_t*>(out_k0 + col + 4) = pack_f32_to_h2(dK_acc[dt][4] * scale, dK_acc[dt][5] * scale);
                *reinterpret_cast<uint32_t*>(out_v0 + col + 4) = pack_f32_to_h2(dV_acc[dt][4], dV_acc[dt][5]);
            }
        }
    }
    if (g_k1 < cur_Nkv) {
        __half* out_k1 = dK_ptr + (int64_t)g_k1 * p.dk_stride_n;
        __half* out_v1 = dV_ptr + (int64_t)g_k1 * p.dv_stride_n;
        #pragma unroll
        for (int dt = 0; dt < D_HALF_TILES; ++dt) {
            int col = d_tile_col(dt) + c_off;
            if (EXACT_D || col + 1 < p.D) {
                *reinterpret_cast<uint32_t*>(out_k1 + col) = pack_f32_to_h2(dK_acc[dt][2] * scale, dK_acc[dt][3] * scale);
                *reinterpret_cast<uint32_t*>(out_v1 + col) = pack_f32_to_h2(dV_acc[dt][2], dV_acc[dt][3]);
            }
            if (EXACT_D || col + 5 < p.D) {
                *reinterpret_cast<uint32_t*>(out_k1 + col + 4) = pack_f32_to_h2(dK_acc[dt][6] * scale, dK_acc[dt][7] * scale);
                *reinterpret_cast<uint32_t*>(out_v1 + col + 4) = pack_f32_to_h2(dV_acc[dt][6], dV_acc[dt][7]);
            }
        }
    }
}

// Backward host dispatcher.
template <int D_PAD, int BLK_N, int NUM_WARPS, bool EXACT_D, bool HAS_FEATURES>
inline cudaError_t dispatch_bwd_causal(const FlashAttnBwdParams& p, cudaStream_t stream) {
    constexpr int M_BLK = NUM_WARPS * (D_PAD == 256 && BLK_N == 16 ? 8 : 16);
    constexpr int SMEM_DQ  = (2 * M_BLK + BLK_N) * (D_PAD + 8) * sizeof(__half);
    constexpr int N_BLK = 16;
    constexpr int KV_WARPS = NUM_WARPS;
    constexpr int KV_ROWS = (D_PAD == 256 || (D_PAD <= 64 && EXACT_D && !HAS_FEATURES)) ? NUM_WARPS * 8 : M_BLK;
    constexpr int KV_STRIDE = D_PAD == 256 ? D_PAD : D_PAD + 8;
    constexpr int SMEM_DKV = 2 * (KV_ROWS + N_BLK) * KV_STRIDE * sizeof(__half) + (D_PAD == 256 ? 0 : 2 * N_BLK * sizeof(float));


    dim3 grid_dq((p.N_q + M_BLK - 1) / M_BLK, p.B * p.H_q);
    dim3 grid_dkv((p.N_kv + KV_ROWS - 1) / KV_ROWS, p.B * p.H_kv);
    dim3 block(NUM_WARPS * 32);

    if constexpr ((D_PAD == 64 || D_PAD == 128) && EXACT_D && !HAS_FEATURES) {
        if (p.N_kv <= M_BLK && !p.cu_seqlens_k) {
            constexpr int fused_bytes = (2 * M_BLK + 32) * (D_PAD + 8) * sizeof(__half) + 32 * sizeof(float);
            dim3 grid_pre((p.N_q + 3) / 4, p.B * p.H_q);
            flash_attn_bwd_preprocess_kernel<<<grid_pre, 128, 0, stream>>>(p);
            grid_dkv.x = 1;
            if (p.is_causal)
                flash_attn_bwd_dkv_sm70_kernel<D_PAD,16,NUM_WARPS,true,true,false,true>
                    <<<grid_dkv,block,fused_bytes,stream>>>(p, nullptr);
            else
                flash_attn_bwd_dkv_sm70_kernel<D_PAD,16,NUM_WARPS,false,true,false,true>
                    <<<grid_dkv,block,fused_bytes,stream>>>(p, nullptr);
            return cudaGetLastError();
        }
    }
    if (p.is_causal) {
        auto k_dq  = flash_attn_bwd_dq_sm70_kernel<D_PAD, BLK_N, NUM_WARPS, true, EXACT_D, HAS_FEATURES>;
        auto k_dkv = flash_attn_bwd_dkv_sm70_kernel<D_PAD, N_BLK, KV_WARPS, true, EXACT_D, HAS_FEATURES>;
        if constexpr (SMEM_DQ > 49152)  cudaFuncSetAttribute(k_dq,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_DQ);
        if constexpr (SMEM_DKV > 49152) cudaFuncSetAttribute(k_dkv, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_DKV);
        k_dq<<<grid_dq, block, SMEM_DQ, stream>>>(p);
        k_dkv<<<grid_dkv, KV_WARPS * 32, SMEM_DKV, stream>>>(p, nullptr);
    } else {
        auto k_dq  = flash_attn_bwd_dq_sm70_kernel<D_PAD, BLK_N, NUM_WARPS, false, EXACT_D, HAS_FEATURES>;
        auto k_dkv = flash_attn_bwd_dkv_sm70_kernel<D_PAD, N_BLK, KV_WARPS, false, EXACT_D, HAS_FEATURES>;
        if constexpr (SMEM_DQ > 49152)  cudaFuncSetAttribute(k_dq,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_DQ);
        if constexpr (SMEM_DKV > 49152) cudaFuncSetAttribute(k_dkv, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_DKV);
        k_dq<<<grid_dq, block, SMEM_DQ, stream>>>(p);
        k_dkv<<<grid_dkv, KV_WARPS * 32, SMEM_DKV, stream>>>(p, nullptr);
    }
    return cudaGetLastError();
}

inline cudaError_t launch_flash_attn_bwd_sm70(const FlashAttnBwdParams& p, cudaStream_t stream = 0) {
    const bool has_feat = (p.window_size_left >= 0) ||
                          (!p.is_causal && p.window_size_right >= 0) ||
                          (p.softcap > 0.0f) ||
                          (p.alibi_slopes != nullptr) ||
                          (p.dropout_p > 0.0f);

    if (!has_feat && dense_bwd::eligible(p)) return dense_bwd::launch(p, stream);
    if (p.D == 32) {
        return has_feat ? dispatch_bwd_causal<32, 32, 4, true, true>(p, stream)
                        : dispatch_bwd_causal<32, 32, 4, true, false>(p, stream);
    } else if (p.D == 64) {
        return has_feat ? dispatch_bwd_causal<64, 32, 4, true, true>(p, stream)
                        : dispatch_bwd_causal<64, 16, 4, true, false>(p, stream);
    } else if (p.D == 80) {
        return has_feat ? dispatch_bwd_causal<80, 32, 4, true, true>(p, stream)
                        : dispatch_bwd_causal<80, 32, 4, true, false>(p, stream);
    } else if (p.D == 96) {
        return has_feat ? dispatch_bwd_causal<96, 32, 4, true, true>(p, stream)
                        : dispatch_bwd_causal<96, 16, 4, true, false>(p, stream);
    } else if (p.D == 128) {
        return has_feat ? dispatch_bwd_causal<128, 32, 4, true, true>(p, stream)
                        : dispatch_bwd_causal<128, 32, 4, true, false>(p, stream);
    } else if (p.D > 64 && p.D < 128 && (p.D % 8 == 0)) {
        return has_feat ? dispatch_bwd_causal<128, 32, 4, false, true>(p, stream)
                        : dispatch_bwd_causal<128, 32, 4, false, false>(p, stream);
    } else if (p.D == 256) {
        return has_feat ? dispatch_bwd_causal<256, 16, 4, true, true>(p, stream)
                        : dispatch_bwd_causal<256, 16, 4, true, false>(p, stream);
    }
    return cudaErrorNotSupported;
}

// Optional multi-tile fusion. The unwritten tail of dQ is the only
// accumulator storage. Use stream order to finish each prefix before the
// next launch overwrites that storage. Never alias inputs or saved tensors.
__global__ void finish_dq(const float* src, __half* dst, int64_t n, float scale) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i] * scale);
}

template<int D>
inline cudaError_t launch_fused_prefix(FlashAttnBwdParams p, cudaStream_t stream) {
    constexpr int bytes = 160 * (D + 8) * sizeof(__half) + 32 * sizeof(float);
    while (p.B >= 3) {
        const int batches = p.B / 3;
        const int64_t n = batches * p.dq_stride_b;
        float* scratch = reinterpret_cast<float*>(p.dQ + n);
        auto err = cudaMemsetAsync(scratch, 0, n * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        dim3 pre((p.N_q + 3) / 4, batches * p.H_q);
        flash_attn_bwd_preprocess_kernel<<<pre,128,0,stream>>>(p);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        dim3 grid((p.N_kv + 63) / 64, batches * p.H_kv);
        if (p.is_causal)
            flash_attn_bwd_dkv_sm70_kernel<D,16,4,true,true,false,true>
                <<<grid,128,bytes,stream>>>(p,scratch);
        else
            flash_attn_bwd_dkv_sm70_kernel<D,16,4,false,true,false,true>
                <<<grid,128,bytes,stream>>>(p,scratch);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        finish_dq<<<(n + 255) / 256,256,0,stream>>>(scratch,p.dQ,n,p.softmax_scale);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        p.B -= batches;
        p.Q += batches*p.q_stride_b; p.K += batches*p.k_stride_b; p.V += batches*p.v_stride_b;
        p.O += batches*p.o_stride_b; p.dO += batches*p.do_stride_b;
        p.dQ += n; p.dK += batches*p.dk_stride_b; p.dV += batches*p.dv_stride_b;
        p.L += batches*p.l_stride_b; p.Delta += batches*p.l_stride_b;
    }
    return launch_flash_attn_bwd_sm70(p, stream);
}

} // namespace v100_fa
