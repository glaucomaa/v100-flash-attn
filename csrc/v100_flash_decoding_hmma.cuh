#pragma once

#include "v100_flash_attn_api.h"
#include "v100_packed_args.cuh"
#include "v100_ptx_utils.cuh"

namespace v100_fa {

// Default-stream launches are ordered. Other streams use private counters
// inside the caller's workspace so that overlapping requests stay independent.
__device__ uint32_t g_hmma_decode_counters[kMaxFusedDecodeGroups];

// Each CTA handles one KV head and one split. Its warps stream 16-token
// tiles independently, sharing K and V across the entire query group.
// PAGED_G != 0 specializes the packed, page-aligned case with <= 32 splits.
template <int D_PAD, bool IS_PAGED, int NUM_WARPS, class Payload, int PAGED_G = 0,
          int FIXED_KV_HEADS = 0>
__global__ void __launch_bounds__(NUM_WARPS * 32, PAGED_G ? (D_PAD == 128 ? 3 : 2) : 4)
flash_decoding_hmma_gqa_kernel(
    const Payload args,
    __half* __restrict__ O_partial,  // [B, H_q, num_splits, D_PAD] FP16 (or nullptr if num_splits == 1)
    float* __restrict__ LSE_partial, // [B, H_q, num_splits] FP32 (or nullptr if num_splits == 1)
    int num_splits,
    uint32_t* counters
) {
    constexpr bool REGULAR = PAGED_G != 0;
    FlashAttnFwdParams p = args;
    p.D = D_PAD;
    if constexpr (REGULAR) {
        if constexpr (FIXED_KV_HEADS) p.H_kv = FIXED_KV_HEADS;
        p.H_q = p.H_kv * PAGED_G;
        p.q_stride_h = p.o_stride_h = D_PAD;
    }
    constexpr int BC = 16;
    constexpr int SMEM_STRIDE = D_PAD + 8;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int D_TILES = D_PAD / 32;              // 4 for D=128, 8 for D=256
    constexpr int KV_REGS = (BC * (D_PAD / 8)) / 32; // 8 uint4 (D=128), 16 uint4 (D=256)
    constexpr int K_WIDTH = D_PAD / 2;

    const int split_id = blockIdx.x;
    const int bh_kv = blockIdx.y;
    const int b = bh_kv / p.H_kv;
    const int h_kv = bh_kv - b * p.H_kv;
    const int gqa_ratio = REGULAR ? PAGED_G : p.H_q / p.H_kv; // 4..8
    const int h_q_base = h_kv * gqa_ratio;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = lane & 3;
    const int qp_k = (lane >> 2) & 1;
    const int qp_m = (lane >> 3) & 1;
    const int half_id = (lane >> 4) & 1;
    const bool is_hi_t = (t & 2) != 0;

    int cur_Nkv = (p.cache_seqlens != nullptr) ? p.cache_seqlens[b] : p.N_kv;
    int k_min = 0, k_max = cur_Nkv;
    if constexpr (!REGULAR) {
        const int offset = p.causal_bottom_right ? cur_Nkv - 1 : 0;
        const int right = p.is_causal ? 0 : p.window_size_right;
        if (p.window_size_left >= 0) k_min = max(0, offset - p.window_size_left);
        if (right >= 0) k_max = max(k_min, min(cur_Nkv, offset + right + 1));
    }
    const int total_tiles = (k_max - k_min + BC - 1) / BC;
    // For D128, power-of-two splits can divide the pages into balanced
    // contiguous runs with a shift. For other split counts, interleave
    // four-warp tiles. At larger batch sizes D256 stripes adjacent pages
    // across different CTAs.
    int tile_start = split_id * NUM_WARPS, tile_end = total_tiles;
    int tile_step = NUM_WARPS * num_splits;
    int warp_step = 1;
    if constexpr (!REGULAR) {
        const int base = total_tiles / num_splits;
        const int rem = total_tiles - base * num_splits;
        tile_start = split_id * base + min(split_id, rem);
        tile_end = tile_start + base + (split_id < rem);
        tile_step = NUM_WARPS;
    } else if constexpr (D_PAD == 256) {
        if (gridDim.y > 8) {
            tile_start = split_id;
            warp_step = num_splits;
        }
    } else if ((num_splits & (num_splits - 1)) == 0) {
        const int base = total_tiles >> (__ffs(num_splits) - 1);
        const int rem = total_tiles & (num_splits - 1);
        tile_start = split_id * base + min(split_id, rem);
        tile_end = tile_start + base + (split_id < rem);
        tile_step = NUM_WARPS;
    }

    extern __shared__ __half smem_raw[];

    if (tile_start >= tile_end) {
        if (O_partial) {
            // A short sequence can have fewer tiles than the grid. The
            // branch-free final merge must never read stale FP16 values.
            for (int i = tid; i < gqa_ratio * (D_PAD / 8); i += NUM_THREADS) {
                int64_t h = int64_t(b) * p.H_q + h_q_base + i / (D_PAD / 8);
                int64_t vec = (h * num_splits + split_id) * (D_PAD / 8) + i % (D_PAD / 8);
                reinterpret_cast<uint4*>(O_partial)[vec] = make_uint4(0, 0, 0, 0);
            }
            if (tid < gqa_ratio) {
                int64_t bh_q = int64_t(b) * p.H_q + h_q_base + tid;
                LSE_partial[bh_q * num_splits + split_id] = -1e30f;
            }
        } else {
            for (int i = tid; i < gqa_ratio * p.D; i += NUM_THREADS) {
                int g = i / p.D, d = i % p.D;
                p.O[int64_t(b) * p.o_stride_b + int64_t(h_q_base + g) * p.o_stride_h + d] = __float2half(0.0f);
            }
            if (p.L && tid < gqa_ratio) {
                p.L[int64_t(b) * p.l_stride_b + int64_t(h_q_base + tid) * p.l_stride_h] = -1e30f;
            }
            return;
        }
    } else {
        __half* Q_smem = smem_raw; // [8][SMEM_STRIDE]
        __half* KV_all = Q_smem + 8 * SMEM_STRIDE; // [NUM_WARPS][BC][SMEM_STRIDE]
        __half* KV_smem = KV_all + warp * (BC * SMEM_STRIDE);

        const int64_t kv_base_off = REGULAR ? h_kv * D_PAD : IS_PAGED
            ? (int64_t(h_kv) * p.k_stride_h)
            : (int64_t(b) * p.k_stride_b + int64_t(h_kv) * p.k_stride_h);
        const int64_t v_base_off = REGULAR ? h_kv * D_PAD : IS_PAGED
            ? (int64_t(h_kv) * p.v_stride_h)
            : (int64_t(b) * p.v_stride_b + int64_t(h_kv) * p.v_stride_h);
        const __half* K_base = p.K + kv_base_off;
        const __half* V_base = p.V + v_base_off;
        const int32_t* block_table_b = IS_PAGED ? (p.block_table + int64_t(b) * p.block_table_stride_b) : nullptr;
        const bool pow2_page = IS_PAGED && ((p.page_block_size & (p.page_block_size - 1)) == 0);
        const int page_shift = (REGULAR || pow2_page) ? (__ffs(p.page_block_size) - 1) : 0;
        const int page_mask  = p.page_block_size - 1;
        const bool page_aligned_16 = pow2_page && (p.page_block_size >= BC) && ((k_min & (BC - 1)) == 0);

        // Packed K and V have identical strides. Resolve their common
        // physical page once, ahead of the next load.
        auto page_offset = [&](int tile) -> int64_t {
            if constexpr (REGULAR) {
                const int start = tile * BC;
                const int page = __ldg(block_table_b + (start >> page_shift));
                return int64_t(page) * args.kb + (start & page_mask) * p.H_kv * D_PAD;
            }
            return 0;
        };

        auto load_kv_16 = [&](uint4 regs[KV_REGS], const __half* base, int64_t stride_blk,
                              int64_t stride_n, int kv_start, int64_t offset) {
            if constexpr (REGULAR) {
                // Check once for a full tile. The partial tile still masks
                // every load, including unused rows in the last V page.
                const int d = (lane % (D_PAD / 8)) * 8;
                if (kv_start + BC <= k_max) {
                    #pragma unroll
                    for (int r = 0; r < KV_REGS; ++r) {
                        int tok = (r * 32 + lane) / (D_PAD / 8);
                        auto ptr = base + offset + tok * p.H_kv * D_PAD + d;
                        regs[r] = __ldcs(reinterpret_cast<const uint4*>(ptr));
                    }
                    return;
                }
                #pragma unroll
                for (int r = 0; r < KV_REGS; ++r) {
                    int tok = (r * 32 + lane) / (D_PAD / 8);
                    auto ptr = base + offset + tok * p.H_kv * D_PAD + d;
                    regs[r] = kv_start + tok < k_max
                        ? __ldcs(reinterpret_cast<const uint4*>(ptr)) : make_uint4(0, 0, 0, 0);
                }
            } else if constexpr (IS_PAGED) {
                if (page_aligned_16) {
                    int phys_blk = block_table_b[kv_start >> page_shift];
                    int blk_off0 = kv_start & page_mask;
                    const __half* page_ptr = base + int64_t(phys_blk) * stride_blk + int64_t(blk_off0) * stride_n;
                    #pragma unroll
                    for (int r = 0; r < KV_REGS; ++r) {
                        int idx = r * 32 + lane;
                        int tok = idx / (D_PAD / 8);
                        int d   = (idx % (D_PAD / 8)) * 8;
                        if (kv_start + tok < k_max) {
                            regs[r] = __ldcs(reinterpret_cast<const uint4*>(page_ptr + int64_t(tok) * stride_n + d));
                        } else {
                            regs[r] = make_uint4(0, 0, 0, 0);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < KV_REGS; ++r) {
                        int idx = r * 32 + lane;
                        int tok = idx / (D_PAD / 8);
                        int d   = (idx % (D_PAD / 8)) * 8;
                        int row = kv_start + tok;
                        if (row < k_max) {
                            int phys_blk = pow2_page ? block_table_b[row >> page_shift] : block_table_b[row / p.page_block_size];
                            int blk_off  = pow2_page ? (row & page_mask) : (row % p.page_block_size);
                            regs[r] = __ldcs(reinterpret_cast<const uint4*>(
                                base + int64_t(phys_blk) * stride_blk + int64_t(blk_off) * stride_n + d));
                        } else {
                            regs[r] = make_uint4(0, 0, 0, 0);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int r = 0; r < KV_REGS; ++r) {
                    int idx = r * 32 + lane;
                    int tok = idx / (D_PAD / 8);
                    int d   = (idx % (D_PAD / 8)) * 8;
                    int row = kv_start + tok;
                    if (row < k_max) {
                        regs[r] = __ldcs(reinterpret_cast<const uint4*>(base + int64_t(row) * stride_n + d));
                    } else {
                        regs[r] = make_uint4(0, 0, 0, 0);
                    }
                }
            }
        };

        auto store_kv_16 = [&](const uint4 regs[KV_REGS]) {
            #pragma unroll
            for (int r = 0; r < KV_REGS; ++r) {
                int idx = r * 32 + lane;
                int tok = idx / (D_PAD / 8);
                int d   = (idx % (D_PAD / 8)) * 8;
                *reinterpret_cast<uint4*>(KV_smem + tok * SMEM_STRIDE + d) = regs[r];
            }
        };

        float O_acc[D_TILES][8];
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) O_acc[dt][i] = 0.0f;
        }
        float m_r0 = -1e30f, m_r1 = -1e30f;
        float l_r0 = 0.0f,   l_r1 = 0.0f;

        const float scale_log2 = p.softmax_scale_log2;
        // For groups of four the upper half warp reuses the low query
        // rows. It still supplies K/V operands but its output rows are dead.
        const __half* q_row_ptr = Q_smem + ((PAGED_G == 4 ? 0 : half_id * 4) + t) * SMEM_STRIDE;
        const int k_load_row = qp_k * 8 + half_id * 4 + t;
        const int d_col_base = qp_m * (D_PAD / 2) + qp_k * (D_PAD / 4);

        const int my_tile = tile_start + warp * warp_step;
        uint4 prefetch_regs[KV_REGS];
        int64_t offset = 0;
        if (my_tile < tile_end) {
            offset = page_offset(my_tile);
            load_kv_16(prefetch_regs, K_base, p.k_stride_block, p.k_stride_n, k_min + my_tile * BC, offset);
        }

        // Load Q[0..gqa_ratio-1, 0..D_PAD-1] into Q_smem cooperatively
        {
            const __half* q_b = p.Q + int64_t(b) * p.q_stride_b;
            constexpr int Q_VECS = (PAGED_G == 4 ? 4 : 8) * (D_PAD / 8);
            for (int i = tid; i < Q_VECS; i += NUM_THREADS) {
                int g = i / (D_PAD / 8);
                int d = (i % (D_PAD / 8)) * 8;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (g < gqa_ratio) {
                    v = *reinterpret_cast<const uint4*>(q_b + int64_t(h_q_base + g) * p.q_stride_h + d);
                }
                *reinterpret_cast<uint4*>(Q_smem + g * SMEM_STRIDE + d) = v;
            }
        }
        __syncthreads();

        if (my_tile < tile_end) {
            store_kv_16(prefetch_regs);
            __syncwarp();

            for (int tile = my_tile; tile < tile_end; tile += tile_step) {
                const int kv_start = k_min + tile * BC;

                // 1. Prefetch V[tile] into registers (overlapped with QK^T HMMA!)
                load_kv_16(prefetch_regs, V_base, p.v_stride_block, p.v_stride_n, kv_start, offset);
                const int next_tile = tile + tile_step;
                if (next_tile < tile_end) offset = page_offset(next_tile);

                // 2. S[8 x 16] = Q[8 x D] @ K[16 x D]^T (Split-D across qp_m)
                float S[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int off = 0; off < K_WIDTH; off += 8) {
                    const int k = off + qp_m * K_WIDTH;
                    uint4 q_v = *reinterpret_cast<const uint4*>(q_row_ptr + k);
                    uint4 k_v = *reinterpret_cast<const uint4*>(KV_smem + k_load_row * SMEM_STRIDE + k);
                    mma_m8n8k4_row_col(S, q_v.x, q_v.y, k_v.x, k_v.y);
                    mma_m8n8k4_row_col(S, q_v.z, q_v.w, k_v.z, k_v.w);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    S[i] += __shfl_xor_sync(0xffffffff, S[i], 8);
                }

                // 3. Write V[tile] into KV_smem (freeing prefetch_regs!)
                __syncwarp();
                store_kv_16(prefetch_regs);

                // 4. Prefetch K[next_tile] into prefetch_regs (overlapped with Softmax + PV!)
                if (next_tile < tile_end) {
                    load_kv_16(prefetch_regs, K_base, p.k_stride_block, p.k_stride_n, k_min + next_tile * BC, offset);
                }

                // 5. Boundary mask for last partial tile
                if (kv_start + BC > k_max) {
                    const int col_base = kv_start + qp_k * 8 + (t & 2);
                    if (col_base     >= k_max) { S[0] = -1e30f; S[2] = -1e30f; }
                    if (col_base + 1 >= k_max) { S[1] = -1e30f; S[3] = -1e30f; }
                    if (col_base + 4 >= k_max) { S[4] = -1e30f; S[6] = -1e30f; }
                    if (col_base + 5 >= k_max) { S[5] = -1e30f; S[7] = -1e30f; }
                }

                // 6. Online Softmax across 16 tokens
                float m_r0_new = fmaxf(m_r0, fmaxf(fmaxf(S[0], S[1]), fmaxf(S[4], S[5])));
                float m_r1_new = fmaxf(m_r1, fmaxf(fmaxf(S[2], S[3]), fmaxf(S[6], S[7])));
                m_r0_new = fmaxf(m_r0_new, __shfl_xor_sync(0xffffffff, m_r0_new, 2));
                m_r1_new = fmaxf(m_r1_new, __shfl_xor_sync(0xffffffff, m_r1_new, 2));
                m_r0_new = fmaxf(m_r0_new, __shfl_xor_sync(0xffffffff, m_r0_new, 4));
                m_r1_new = fmaxf(m_r1_new, __shfl_xor_sync(0xffffffff, m_r1_new, 4));

                // Every active warp owns at least one valid token. On
                // its first tile both the numerator and sum are zero.
                const float alpha_r0 = fast_exp2((m_r0 - m_r0_new) * scale_log2);
                const float alpha_r1 = fast_exp2((m_r1 - m_r1_new) * scale_log2);
                m_r0 = m_r0_new;
                m_r1 = m_r1_new;

                if (REGULAR || __any_sync(0xffffffff, alpha_r0 != 1.0f || alpha_r1 != 1.0f)) {
                    #pragma unroll
                    for (int dt = 0; dt < D_TILES; ++dt) {
                        O_acc[dt][0] *= alpha_r0; O_acc[dt][1] *= alpha_r0;
                        O_acc[dt][4] *= alpha_r0; O_acc[dt][5] *= alpha_r0;
                        O_acc[dt][2] *= alpha_r1; O_acc[dt][3] *= alpha_r1;
                        O_acc[dt][6] *= alpha_r1; O_acc[dt][7] *= alpha_r1;
                    }
                }

                const float neg_m0_s = (-m_r0 * scale_log2);
                const float neg_m1_s = (-m_r1 * scale_log2);
                S[0] = fast_exp2(fmaf(S[0], scale_log2, neg_m0_s));
                S[1] = fast_exp2(fmaf(S[1], scale_log2, neg_m0_s));
                S[4] = fast_exp2(fmaf(S[4], scale_log2, neg_m0_s));
                S[5] = fast_exp2(fmaf(S[5], scale_log2, neg_m0_s));
                S[2] = fast_exp2(fmaf(S[2], scale_log2, neg_m1_s));
                S[3] = fast_exp2(fmaf(S[3], scale_log2, neg_m1_s));
                S[6] = fast_exp2(fmaf(S[6], scale_log2, neg_m1_s));
                S[7] = fast_exp2(fmaf(S[7], scale_log2, neg_m1_s));

                l_r0 = fmaf(l_r0, alpha_r0, (S[0] + S[1]) + (S[4] + S[5]));
                l_r1 = fmaf(l_r1, alpha_r1, (S[2] + S[3]) + (S[6] + S[7]));

                // 7. PV HMMA.884
                __syncwarp();
                #pragma unroll
                for (int slice = 0; slice < 2; ++slice) {
                    const int i = 4 * slice;
                    uint32_t r0 = pack_f32_to_h2(S[i],     S[i + 1]);
                    uint32_t r1 = pack_f32_to_h2(S[i + 2], S[i + 3]);
                    uint32_t other = __shfl_xor_sync(0xffffffff, is_hi_t ? r0 : r1, 2);
                    uint32_t a0 = is_hi_t ? other : r0;
                    uint32_t a1 = is_hi_t ? r1 : other;

                    #pragma unroll
                    for (int peer = 0; peer < 2; ++peer) {
                        if (peer) {
                            a0 = __shfl_xor_sync(0xffffffff, a0, 4);
                            a1 = __shfl_xor_sync(0xffffffff, a1, 4);
                        }
                        const int row = (qp_k ^ peer) * 8 + t + i;
                        const __half* vp = KV_smem + row * SMEM_STRIDE + half_id * 4 + d_col_base;
                        #pragma unroll
                        for (int dt = 0; dt < D_TILES; ++dt) {
                            uint2 v = *reinterpret_cast<const uint2*>(vp + dt * 8);
                            mma_m8n8k4_row_row(O_acc[dt], a0, a1, v.x, v.y);
                        }
                    }
                }

                if (next_tile < tile_end) {
                    __syncwarp();
                    store_kv_16(prefetch_regs);
                    __syncwarp();
                }
            }
        }

        // Complete warp-level l_r0, l_r1 reductions
        l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 2);
        l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 2);
        l_r0 += __shfl_xor_sync(0xffffffff, l_r0, 4);
        l_r1 += __shfl_xor_sync(0xffffffff, l_r1, 4);

        const int r0 = half_id * 4 + (t & 1);
        const int r1 = r0 + 2;

        // Reuse the KV buffer for the warp numerators. Normalize once
        // after the warp merge, keeping all intermediate sums in FP32.
        __syncthreads();
        float* smem_wo = reinterpret_cast<float*>(smem_raw);
        float* smem_wm = smem_wo + NUM_WARPS * 8 * D_PAD;
        float* smem_wl = smem_wm + NUM_WARPS * 8;

        if (qp_m == 0 && qp_k == 0 && (t & 2) == 0) {
            smem_wm[warp * 8 + r0] = (l_r0 > 0.0f) ? (m_r0 * p.softmax_scale) : -1e30f;
            smem_wm[warp * 8 + r1] = (l_r1 > 0.0f) ? (m_r1 * p.softmax_scale) : -1e30f;
            smem_wl[warp * 8 + r0] = l_r0;
            smem_wl[warp * 8 + r1] = l_r1;
        }

        // Spread the four HMMA column groups and the even/odd rows
        // across banks. The same XOR maps aligned float4 reads below.
        auto swizzle = [](int d, int row) {
            return (d / (D_PAD / 4)) * 4 ^ ((row & 1) * 16);
        };
        int mask = swizzle(d_col_base, r0);
        if (PAGED_G != 4 || !half_id) {
            float* row0 = smem_wo + (warp * 8 + r0) * D_PAD + d_col_base + (t & 2);
            float* row1 = smem_wo + (warp * 8 + r1) * D_PAD + d_col_base + (t & 2);
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                #pragma unroll
                for (int j = 0; j < 8; j += 4) {
                    int c = (dt * 8 + j) ^ mask;
                    row0[c]     = O_acc[dt][j];
                    row0[c + 1] = O_acc[dt][j + 1];
                    row1[c]     = O_acc[dt][j + 2];
                    row1[c + 1] = O_acc[dt][j + 3];
                }
            }
        }
        __syncthreads();

        constexpr float LOG2E = 1.4426950408889634f;
        for (int idx = tid; idx < gqa_ratio * (D_PAD / 4); idx += NUM_THREADS) {
            const int g = idx / (D_PAD / 4);
            const int d4 = (idx % (D_PAD / 4)) * 4;

            float m_blk = -1e30f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w)
                m_blk = fmaxf(m_blk, smem_wm[w * 8 + g]);

            float l_blk = 0.0f, weights[NUM_WARPS];
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                weights[w] = fast_exp2((smem_wm[w * 8 + g] - m_blk) * LOG2E);
                l_blk += smem_wl[w * 8 + g] * weights[w];
            }
            float inv_l = l_blk > 0.0f ? 1.0f / l_blk : 0.0f;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float ww = weights[w] * inv_l;
                int col = d4 ^ swizzle(d4, g);
                float4 v = *reinterpret_cast<const float4*>(smem_wo + (w * 8 + g) * D_PAD + col);
                acc.x = fmaf(v.x, ww, acc.x);
                acc.y = fmaf(v.y, ww, acc.y);
                acc.z = fmaf(v.z, ww, acc.z);
                acc.w = fmaf(v.w, ww, acc.w);
            }

            const int h = h_q_base + g;
            uint2 packed4 = make_uint2(pack_f32_to_h2(acc.x, acc.y), pack_f32_to_h2(acc.z, acc.w));
            float lse = l_blk > 0.0f ? m_blk + logf(l_blk) : -1e30f;
            if (O_partial) {
                int64_t part = (int64_t(b) * p.H_q + h) * num_splits + split_id;
                *reinterpret_cast<uint2*>(O_partial + part * D_PAD + d4) = packed4;
                if (d4 == 0) LSE_partial[part] = lse;
            } else {
                auto dst = p.O + int64_t(b) * p.o_stride_b + int64_t(h) * p.o_stride_h + d4;
                *reinterpret_cast<uint2*>(dst) = packed4;
                if (d4 == 0 && p.L)
                    p.L[int64_t(b) * p.l_stride_b + int64_t(h) * p.l_stride_h] = lse;
            }
        }
    }

    if (!O_partial) return;

    // The barriers relay all CTA stores and loads through the leader.
    // The device-scope acquire/release increment publishes the partials,
    // acquires earlier arrivals and wraps the last ticket back to zero.
    __shared__ int is_last;
    __syncthreads();
    if (tid == 0) {
        uint32_t limit = num_splits - 1;
        uint32_t* done = counters ? counters : g_hmma_decode_counters;
        uint32_t ticket;
        asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                     : "=r"(ticket) : "l"(done + bh_kv), "r"(limit) : "memory");
        is_last = ticket == limit;
    }
    __syncthreads();
    if (!is_last) return;

    // One warp owns one query head. Broadcast weights directly from
    // registers, with a second set of lanes for the 33..64 split fallback.
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int VEC = D_PAD / 32;
    using Vec = std::conditional_t<VEC == 4, uint2, uint4>;
    for (int g = warp; g < gqa_ratio; g += NUM_WARPS) {
        const int h = h_q_base + g;
        int64_t base = (int64_t(b) * p.H_q + h) * num_splits;
        float a = lane < num_splits ? LSE_partial[base + lane] : -1e30f;
        float other = (!REGULAR && lane + 32 < num_splits) ? LSE_partial[base + lane + 32] : -1e30f;
        float m = fmaxf(a, other);
        #pragma unroll
        for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        float x = a > -1e29f ? fast_exp2((a - m) * LOG2E) : 0.0f;
        float y = other > -1e29f ? fast_exp2((other - m) * LOG2E) : 0.0f;
        float sum = x + y;
        #pragma unroll
        for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
        float inv = sum > 0.0f ? fast_rcp(sum) : 0.0f;
        if (lane == 0 && p.L)
            p.L[int64_t(b) * p.l_stride_b + int64_t(h) * p.l_stride_h] =
                sum > 0.0f ? m + logf(sum) : -1e30f;

        // Issue several independent reads before starting the FMA chain.
        // A short final group repeats the last valid address. Its extra
        // lanes have zero weight, and never read beyond the scratch buffer.
        constexpr int BURST = D_PAD == 128 ? 8 : 4;
        const Vec* partial = reinterpret_cast<const Vec*>(O_partial) + base * 32 + lane;
        float acc[VEC] = {};
        #pragma unroll 1
        for (int start = 0; start < num_splits; start += BURST) {
            Vec raw[BURST];
            #pragma unroll
            for (int r = 0; r < BURST; ++r)
                raw[r] = partial[min(num_splits - 1, start + r) * 32];
            float weight = (REGULAR || start < 32) ? x : y;
            #pragma unroll
            for (int r = 0; r < BURST; ++r) {
                float w = __shfl_sync(0xffffffff, weight * inv, (start + r) & 31);
                #pragma unroll
                for (int j = 0; j < VEC / 2; ++j) {
                    float2 f = __half22float2(reinterpret_cast<const __half2*>(&raw[r])[j]);
                    acc[2*j] = fmaf(w, f.x, acc[2*j]);
                    acc[2*j+1] = fmaf(w, f.y, acc[2*j+1]);
                }
            }
        }
        Vec result;
        #pragma unroll
        for (int j = 0; j < VEC / 2; ++j)
            reinterpret_cast<__half2*>(&result)[j] = __floats2half2_rn(acc[2*j], acc[2*j+1]);
        auto dst = p.O + int64_t(b) * p.o_stride_b + int64_t(h) * p.o_stride_h;
        reinterpret_cast<Vec*>(dst)[lane] = result;
    }
}

inline bool can_use_hmma_gqa_decode(const FlashAttnFwdParams& p) {
    if (p.N_q != 1 || p.cu_seqlens_q != nullptr || p.cu_seqlens_k != nullptr) return false;
    if (p.D != 128 && p.D != 256) return false;
    if (p.softcap > 0.0f || p.alibi_slopes != nullptr || p.dropout_p > 0.0f) return false;
    const int g = p.H_q / p.H_kv;
    if (g < 4 || g > 8 || (p.H_q % p.H_kv) != 0) return false;
    if (int64_t(p.B) * p.H_kv > kMaxFusedDecodeGroups) return false;
    return true;
}

// A power-of-two page of at least 16 tokens contains every aligned tile.
// PackedFwdArgs also checks that K/V and Q/O share their respective strides.
inline bool regular_paged_gqa(const FlashAttnFwdParams& p) {
    int page = p.page_block_size;
    int g = p.H_q / p.H_kv;
    return p.block_table && page >= 16 && !(page & (page - 1)) &&
           (g == 4 || g == 8) && (!p.is_causal || p.causal_bottom_right) &&
           p.q_stride_h == p.D && p.k_stride_h == p.D && PackedFwdArgs::supports(p);
}

template <int D_PAD>
inline cudaError_t launch_hmma_gqa_decode_d(
    const FlashAttnFwdParams& p, float* O_partial_buf, float* LSE_partial,
    int num_splits, cudaStream_t stream, uint32_t* counters = nullptr
) {
    const int groups = p.B * p.H_kv;
    dim3 grid(num_splits, groups);
    auto partial = reinterpret_cast<__half*>(O_partial_buf);
    if (!counters && partial && stream != nullptr && stream != cudaStreamLegacy) {
        // The public scratch layout reserves FP32 output slots. The HMMA
        // kernel uses FP16, leaving the upper half available for counters.
        size_t elements = size_t(p.B) * p.H_q * num_splits * D_PAD;
        counters = decode_workspace_counters(O_partial_buf, elements);
        cudaError_t err = cudaMemsetAsync(counters, 0, groups * sizeof(uint32_t), stream);
        if (err != cudaSuccess) return err;
    }

    auto launch = [&](const auto& args, auto paged, auto group) {
        using Payload = std::decay_t<decltype(args)>;
        constexpr int G = decltype(group)::value;
        constexpr int W = (G || D_PAD == 128) ? 4 : 2;
        constexpr int smem = (8 + W * 16) * (D_PAD + 8) * sizeof(__half);
        static_assert(smem >= W * (8 * D_PAD + 16) * sizeof(float));
        // The eight-head D256 specialization folds the head division
        // and the token stride into constants, freeing registers.
        if constexpr (D_PAD == 256 && G == 4) {
            if (p.H_kv == 8) {
                flash_decoding_hmma_gqa_kernel<D_PAD, true, W, Payload, G, 8>
                    <<<grid, W * 32, smem, stream>>>(args, partial, LSE_partial, num_splits, counters);
                return;
            }
        }
        flash_decoding_hmma_gqa_kernel<D_PAD, decltype(paged)::value, W, Payload, G>
            <<<grid, W * 32, smem, stream>>>(args, partial, LSE_partial, num_splits, counters);
    };
    if (num_splits <= 32 && regular_paged_gqa(p)) {
        PackedFwdArgs args(p);
        if (p.H_q / p.H_kv == 4) launch(args, std::true_type{}, std::integral_constant<int, 4>{});
        else launch(args, std::true_type{}, std::integral_constant<int, 8>{});
    } else {
        auto run = [&](const auto& args) {
            if (p.block_table) launch(args, std::true_type{}, std::integral_constant<int, 0>{});
            else launch(args, std::false_type{}, std::integral_constant<int, 0>{});
        };
        if (PackedFwdArgs::supports(p)) run(PackedFwdArgs(p));
        else run(p);
    }
    return cudaGetLastError();
}

} // namespace v100_fa
