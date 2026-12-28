#pragma once

#include <cstdlib>
#include <mutex>
#include "v100_flash_attn_api.h"

namespace v100_fa {

// Persistent single-launch varlen / mixed-batch (chunked prefill + decode) forward scheduler.
// CTA 0 builds a 16-bucket descending (longest-KV-first) list of active (b, q_blk) tiles in L2
// without host sync, then all persistent CTAs work-steal (item, h_q) via L2 atomicAdd.
// Uses a monotonic generation counter so zero cudaMemsetAsync calls are needed between launches.

inline constexpr int kPersistentFwdMaxItems = 16384;

struct PersistentFwdSched {
    uint32_t* buf = nullptr; // [0]=ready_gen, [1]=total_work, [2]=next_work, [3..]=items
    uint32_t gen = 0;
    int device = -1;
};

inline int persistent_varlen_mode() {
    const char* v = std::getenv("V100_FA_PERSISTENT_VARLEN");
    if (!v) return -1; // auto: enable only for unbalanced / mixed varlen batches
    return std::atoi(v) != 0 ? 1 : 0;
}

inline bool get_persistent_fwd_sched(uint32_t*& out_buf, uint32_t& out_gen) {
    static std::mutex mu;
    static PersistentFwdSched per_dev[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    std::lock_guard<std::mutex> lock(mu);
    PersistentFwdSched& s = per_dev[dev];
    if (!s.buf) {
        size_t bytes = (3 + kPersistentFwdMaxItems) * sizeof(uint32_t);
        if (cudaMalloc(&s.buf, bytes) != cudaSuccess) {
            s.buf = nullptr;
            return false;
        }
        if (cudaMemset(s.buf, 0, 3 * sizeof(uint32_t)) != cudaSuccess) {
            cudaFree(s.buf);
            s.buf = nullptr;
            return false;
        }
        s.device = dev;
    }
    ++s.gen;
    if (s.gen == 0) s.gen = 1;
    out_buf = s.buf;
    out_gen = s.gen;
    return true;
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
    bool COMPACT = (D_PAD == 256 && BC == 16)
>
__global__ void __launch_bounds__(NUM_WARPS * 32, (MIN_BLOCKS >= 6) ? 4 : ((MIN_BLOCKS >= 4 && D_PAD <= 80) ? 3 : MIN_BLOCKS))
flash_attn_fwd_persistent_varlen_kernel(
    const FlashAttnFwdParams p,
    uint32_t* __restrict__ sched,
    uint32_t gen
) {
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int BR = NUM_WARPS * (COMPACT ? 8 : 16);
    constexpr int NUM_BUCKETS = 16;

    extern __shared__ __half smem[];
    // Reuse smem[0..65] for scheduler control between tile executions (0 extra SMEM bytes).
    uint32_t* s_ctrl = reinterpret_cast<uint32_t*>(smem);

    const int tid = threadIdx.x;
    uint32_t* items = sched + 3;

    // Phase 0: CTA 0 builds bucket-sorted (longest-KV-first) active (b, q_blk) queue.
    if (blockIdx.x == 0) {
        // s_ctrl[0..15] = bucket counts, s_ctrl[16..31] = bucket write offsets.
        if (tid < 2 * NUM_BUCKETS) s_ctrl[tid] = 0;
        __syncthreads();

        const int max_kv_blks = (p.N_kv + BC - 1) / BC;
        const int shift = (max_kv_blks > 16) ? (32 - __clz((unsigned)(max_kv_blks - 1)) - 4) : 0;

        auto bucket_of = [&](int kv_work) -> int {
            int bkt = (shift > 0) ? (kv_work >> shift) : kv_work;
            if (bkt < 0) bkt = 0;
            if (bkt >= NUM_BUCKETS) bkt = NUM_BUCKETS - 1;
            // Reverse so bucket 0 holds the longest KV-work tiles.
            return (NUM_BUCKETS - 1) - bkt;
        };

        auto tile_kv_work = [&](int b, int cur_Nq, int cur_Nkv, int q_blk) -> int {
            int q_start = q_blk * BR;
            int causal_off = p.causal_bottom_right ? (cur_Nkv - cur_Nq) : 0;
            int kv_start_blk = 0;
            if constexpr (HAS_FEATURES) {
                if (p.window_size_left >= 0) {
                    int min_k = q_start + causal_off - p.window_size_left;
                    if (min_k > 0) kv_start_blk = min_k / BC;
                }
            }
            int kv_end = cur_Nkv;
            if (IS_CAUSAL || (HAS_FEATURES && p.window_size_right >= 0)) {
                int max_k = q_start + BR - 1 + causal_off + (IS_CAUSAL ? 0 : p.window_size_right) + 1;
                if constexpr (HAS_FEATURES) {
                    if (IS_CAUSAL && p.prefix_lens != nullptr && p.prefix_lens[b] > max_k) {
                        max_k = p.prefix_lens[b];
                    }
                }
                if (max_k < kv_end) kv_end = max_k;
            }
            int kv_end_blk = (kv_end > 0) ? ((kv_end + BC - 1) / BC) : 0;
            return (kv_end_blk > kv_start_blk) ? (kv_end_blk - kv_start_blk) : 0;
        };

        // Pass 1: count active tiles per bucket across all batches b.
        for (int b = tid; b < p.B; b += NUM_THREADS) {
            int cur_Nq = p.cu_seqlens_q[b + 1] - p.cu_seqlens_q[b];
            if (cur_Nq <= 0) continue;
            int cur_Nkv = p.N_kv;
            if (p.cache_seqlens != nullptr) {
                cur_Nkv = p.cache_seqlens[b];
            } else if (p.cu_seqlens_k != nullptr) {
                cur_Nkv = p.cu_seqlens_k[b + 1] - p.cu_seqlens_k[b];
            }
            int n_q_blks = (cur_Nq + BR - 1) / BR;
            for (int qb = 0; qb < n_q_blks; ++qb) {
                int w = tile_kv_work(b, cur_Nq, cur_Nkv, qb);
                int bkt = bucket_of(w);
                atomicAdd(&s_ctrl[bkt], 1u);
            }
        }
        __syncthreads();

        // Exclusive prefix sum over 16 buckets (thread 0).
        if (tid == 0) {
            uint32_t sum = 0;
            for (int i = 0; i < NUM_BUCKETS; ++i) {
                s_ctrl[NUM_BUCKETS + i] = sum;
                sum += s_ctrl[i];
            }
            s_ctrl[2 * NUM_BUCKETS] = sum; // total active (b, q_blk) items
        }
        __syncthreads();

        // Pass 2: scatter packed (b << 16 | q_blk) into bucket-sorted global array.
        for (int b = tid; b < p.B; b += NUM_THREADS) {
            int cur_Nq = p.cu_seqlens_q[b + 1] - p.cu_seqlens_q[b];
            if (cur_Nq <= 0) continue;
            int cur_Nkv = p.N_kv;
            if (p.cache_seqlens != nullptr) {
                cur_Nkv = p.cache_seqlens[b];
            } else if (p.cu_seqlens_k != nullptr) {
                cur_Nkv = p.cu_seqlens_k[b + 1] - p.cu_seqlens_k[b];
            }
            int n_q_blks = (cur_Nq + BR - 1) / BR;
            for (int qb = n_q_blks - 1; qb >= 0; --qb) {
                int w = tile_kv_work(b, cur_Nq, cur_Nkv, qb);
                int bkt = bucket_of(w);
                uint32_t pos = atomicAdd(&s_ctrl[NUM_BUCKETS + bkt], 1u);
                if (pos < kPersistentFwdMaxItems) {
                    items[pos] = (uint32_t(b) << 16) | uint32_t(qb);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t n_items = s_ctrl[2 * NUM_BUCKETS];
            if (n_items > kPersistentFwdMaxItems) n_items = kPersistentFwdMaxItems;
            sched[1] = n_items * uint32_t(p.H_q);
            sched[2] = 0;
            __threadfence();
            atomicExch(&sched[0], gen);
        }
    } else {
        if (tid == 0) {
            while (atomicAdd(&sched[0], 0u) != gen) {}
            __threadfence();
        }
    }
    __syncthreads();

    const uint32_t total_work = sched[1];

    // Phase 1: persistent L2 work-stealing loop across all active (item, h_q).
    while (true) {
        if (tid == 0) {
            s_ctrl[0] = atomicAdd(&sched[2], 1u);
        }
        __syncthreads();
        uint32_t w = s_ctrl[0];
        __syncthreads();
        if (w >= total_work) break;

        uint32_t item = items[w / uint32_t(p.H_q)];
        int b = int(item >> 16);
        int q_blk = int(item & 0xFFFFu);
        int h_q = int(w % uint32_t(p.H_q));

        flash_attn_fwd_tile_body<D_PAD, BC, NUM_WARPS, IS_CAUSAL, EXACT_D, HAS_FEATURES,
                                 IS_PAGED, SEPARATE_KV, WIDE_V, SWIZZLE_K, 0, COMPACT, false>(
            p, smem, b, h_q, q_blk, nullptr, nullptr
        );
        __syncthreads();
    }
}

#ifdef V100_FA_DEFINE_GRAPH_PREP
// Lightweight 1-CTA device-side prep kernel for FULL CUDA Graph persistent varlen.
// Computes cu_m_blocks[0..B], total_tiles[0] = cu_m_blocks[B] * num_heads, and zeroes tile_counters[0..num_layers-1].
__global__ void prepare_persistent_varlen_metadata_kernel(
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ num_seqs,
    int32_t* __restrict__ cu_m_blocks_out,
    int32_t* __restrict__ total_tiles_out,
    uint32_t* __restrict__ tile_counters,
    int num_layers,
    int max_batch_size,
    int num_heads,
    int block_m
) {
    for (int i = threadIdx.x; i < num_layers; i += blockDim.x) {
        tile_counters[i] = 0u;
    }
    if (threadIdx.x == 0) {
        int B = num_seqs ? num_seqs[0] : max_batch_size;
        if (B < 0) B = 0;
        if (B > max_batch_size) B = max_batch_size;
        int32_t acc = 0;
        cu_m_blocks_out[0] = 0;
        for (int b = 0; b < B; ++b) {
            int32_t len = cu_seqlens_q[b + 1] - cu_seqlens_q[b];
            int32_t blks = (len > 0) ? ((len + block_m - 1) / block_m) : 0;
            acc += blks;
            cu_m_blocks_out[b + 1] = acc;
        }
        total_tiles_out[0] = acc * num_heads;
    }
}

inline cudaError_t launch_varlen_graph_prep_sm70(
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
) {
    prepare_persistent_varlen_metadata_kernel<<<1, 128, 0, stream>>>(
        cu_seqlens_q, num_seqs, cu_m_blocks_out, total_tiles_out, tile_counters,
        num_layers, max_batch_size, num_heads, block_m
    );
    return cudaGetLastError();
}
#endif

// Graph-Safe persistent varlen kernel: fixed grid (80 * MIN_BLOCKS), all dynamic metadata in device memory.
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
    bool COMPACT = (D_PAD == 256 && BC == 16),
    KVDtype KV_DTYPE = KVDtype::FP16
>
__global__ void __launch_bounds__(NUM_WARPS * 32, (KV_DTYPE != KVDtype::FP16 && D_PAD == 64 && MIN_BLOCKS >= 3) ? 2 : ((MIN_BLOCKS >= 6) ? 4 : ((MIN_BLOCKS >= 4 && D_PAD <= 80) ? 3 : MIN_BLOCKS)))
flash_attn_fwd_graph_varlen_kernel(const FlashAttnFwdParams p) {
    extern __shared__ __half smem[];
    uint32_t* s_ctrl = reinterpret_cast<uint32_t*>(smem);
    const int tid = threadIdx.x;

    if (tid == 0) {
        int tt = p.graph_total_tiles[0];
        int ns = p.graph_num_seqs ? p.graph_num_seqs[0] : p.B;
        s_ctrl[1] = (tt > 0) ? uint32_t(tt) : 0u;
        s_ctrl[2] = (ns > 0) ? uint32_t(ns) : 0u;
    }
    __syncthreads();
    const uint32_t total_tiles = s_ctrl[1];
    const int num_seqs = int(s_ctrl[2]);
    __syncthreads();

    if (total_tiles == 0u || num_seqs <= 0) return;

    while (true) {
        if (tid == 0) {
            s_ctrl[0] = atomicAdd(p.graph_tile_counter, 1u);
        }
        __syncthreads();
        uint32_t tile_id = s_ctrl[0];
        __syncthreads();
        if (tile_id >= total_tiles) break;

        int m_global = int(tile_id / uint32_t(p.H_q));
        int h_q      = int(tile_id % uint32_t(p.H_q));

        // Binary search cu_m_blocks[0..num_seqs] for largest b with cu_m_blocks[b] <= m_global.
        int lo = 0, hi = num_seqs;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (p.graph_cu_m_blocks[mid] <= m_global) lo = mid;
            else hi = mid;
        }
        int b = lo;
        int q_blk = m_global - p.graph_cu_m_blocks[b];

        flash_attn_fwd_tile_body<D_PAD, BC, NUM_WARPS, IS_CAUSAL, EXACT_D, HAS_FEATURES,
                                 IS_PAGED, SEPARATE_KV, WIDE_V, SWIZZLE_K, 0, COMPACT, false, KV_DTYPE>(
            p, smem, b, h_q, q_blk, nullptr, nullptr
        );
        __syncthreads();
    }
}

} // namespace v100_fa
