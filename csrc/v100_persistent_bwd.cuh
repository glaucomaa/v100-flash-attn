#pragma once

#include <cstdlib>
#include <mutex>

namespace v100_fa {
namespace dense_bwd {

// Persistent single-launch deterministic backward megakernel (Delta + dQ + dK/dV).
// Eliminates the global GPU barrier between dQ and dK/dV: as soon as all dQ tiles
// for head bh finish writing Delta[bh, :], free CTAs immediately steal dK/dV tiles
// for bh while other SMs finish tail dQ tiles of later heads. Zero atomics in gradients.

inline constexpr int kPersistentBwdMaxHeads = 4096;

struct PersistentBwdSched {
    uint32_t* buf = nullptr; // [0]=ready_gen, [1]=dq_ctr, [2]=dkv_ctr, [3..]=bh_dq_done[BH]
    uint32_t gen = 0;
    int device = -1;
};

inline int persistent_bwd_mode() {
    const char* v = std::getenv("V100_FA_PERSISTENT_BWD");
    if (!v) return -1; // auto
    return std::atoi(v) != 0 ? 1 : 0;
}

inline bool get_persistent_bwd_sched(uint32_t*& out_buf, uint32_t& out_gen) {
    static std::mutex mu;
    static PersistentBwdSched per_dev[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    std::lock_guard<std::mutex> lock(mu);
    PersistentBwdSched& s = per_dev[dev];
    if (!s.buf) {
        size_t bytes = (3 + kPersistentBwdMaxHeads) * sizeof(uint32_t);
        if (cudaMalloc(&s.buf, bytes) != cudaSuccess) {
            s.buf = nullptr;
            return false;
        }
        if (cudaMemset(s.buf, 0, bytes) != cudaSuccess) {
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

template<int D, int M_Q, int N_Q, int M_KV, int N_KV, int W, bool Causal, int MinBlocks, int Pad, int U_Q, int U_KV>
__global__ void __launch_bounds__(W * 32, MinBlocks)
persistent_grad(const Args p, uint32_t* __restrict__ sched, uint32_t gen, int total_bh) {
    constexpr int T = W * 32;
    extern __shared__ __half sm[];
    // Reuse sm[0..1] for work-index broadcast before each grad_tile() call (0 extra SMEM bytes).
    uint32_t* s_idx = reinterpret_cast<uint32_t*>(sm);

    const int tid = threadIdx.x;
    uint32_t* bh_done = sched + 3;

    // Phase 0: CTA 0 resets per-head completion counters and work queues, then signals gen.
    if (blockIdx.x == 0) {
        for (int i = tid; i < total_bh; i += T) bh_done[i] = 0u;
        if (tid == 0) {
            sched[1] = 0u;
            sched[2] = 0u;
        }
        __syncthreads();
        __threadfence();
        if (tid == 0) atomicExch(&sched[0], gen);
    } else {
        if (tid == 0) {
            while (atomicAdd(&sched[0], 0u) != gen) {}
            __threadfence();
        }
    }
    __syncthreads();

    const uint32_t num_q_tiles  = uint32_t(p.N_q / M_Q);
    const uint32_t num_kv_tiles = uint32_t(p.N_q / M_KV);
    const uint32_t total_dq  = uint32_t(total_bh) * num_q_tiles;
    const uint32_t total_dkv = uint32_t(total_bh) * num_kv_tiles;

    // Phase 1: steal dQ tiles (longest-first for causal), updating Delta and per-head done count.
    while (true) {
        if (tid == 0) s_idx[0] = atomicAdd(&sched[1], 1u);
        __syncthreads();
        uint32_t t = s_idx[0];
        __syncthreads();
        if (t >= total_dq) break;

        int bh = int(t / num_q_tiles);
        int q_idx = int(t % num_q_tiles);
        int m0 = (Causal ? (int(num_q_tiles) - 1 - q_idx) : q_idx) * M_Q;

        grad_tile<D, M_Q, N_Q, W, false, Causal, Pad, U_Q>(p, sm, bh, m0);
        __syncthreads();
        __threadfence();
        if (tid == 0) atomicAdd(&bh_done[bh], 1u);
    }

    // Phase 2: immediately steal dK/dV tiles, waiting only for head bh's Delta to be ready.
    while (true) {
        if (tid == 0) s_idx[0] = atomicAdd(&sched[2], 1u);
        __syncthreads();
        uint32_t k = s_idx[0];
        __syncthreads();
        if (k >= total_dkv) break;

        int bh = int(k / num_kv_tiles);
        int kv_idx = int(k % num_kv_tiles);
        int m0 = kv_idx * M_KV;

        // Software PDL: stage K/V into SMEM first, then wait for head bh's Delta inside grad_tile.
        grad_tile<D, M_KV, N_KV, W, true, Causal, Pad, U_KV>(p, sm, bh, m0, &bh_done[bh], num_q_tiles);
        __syncthreads();
    }
}

template<int D, int M_Q, int N_Q, int M_KV, int N_KV, int W, int MinBlocks, int Pad, int U_Q, int U_KV>
inline bool launch_persistent_pair(const FlashAttnBwdParams& p, cudaStream_t stream) {
    const int total_bh = p.B * p.H_q;
    if (total_bh <= 0 || total_bh > kPersistentBwdMaxHeads) return false;
    uint32_t* sched = nullptr;
    uint32_t gen = 0;
    if (!get_persistent_bwd_sched(sched, gen)) return false;

    constexpr int bytes_q  = 4 * (D + Pad) * (M_Q  + N_Q);
    constexpr int bytes_kv = 4 * (D + Pad) * (M_KV + N_KV);
    constexpr int bytes = bytes_q > bytes_kv ? bytes_q : bytes_kv;
    static_assert(bytes <= 49152);

    const int total_tiles = total_bh * (p.N_q / M_Q + p.N_q / M_KV);
    int ctas = 80 * MinBlocks;
    if (total_tiles < ctas) ctas = total_tiles;
    if (ctas < 1) ctas = 1;

    auto fn = p.is_causal
        ? persistent_grad<D, M_Q, N_Q, M_KV, N_KV, W, true,  MinBlocks, Pad, U_Q, U_KV>
        : persistent_grad<D, M_Q, N_Q, M_KV, N_KV, W, false, MinBlocks, Pad, U_Q, U_KV>;
    const Args args{p.Q, p.K, p.V, p.O, p.dO, p.L, p.Delta, p.dQ, p.dK, p.dV, p.H_q, p.N_q,
                    int(p.q_stride_b), int(p.q_stride_h), int(p.q_stride_n), p.softmax_scale};
    fn<<<dim3(ctas), W * 32, bytes, stream>>>(args, sched, gen, total_bh);
    return true;
}

} // namespace dense_bwd
} // namespace v100_fa
