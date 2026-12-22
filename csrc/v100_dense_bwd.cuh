#pragma once
#include "v100_flash_attn_api.h"
#include "v100_ptx_utils.cuh"

namespace v100_fa {
namespace dense_bwd {

// Only the common pitches and dense inputs cross the launch boundary.
// The public FlashAttnBwdParams retains the general 64-bit stride ABI.
struct Args {
    const __half *Q, *K, *V, *O, *dO;
    const float* L;
    float* Delta;
    __half *dQ, *dK, *dV;
    int H_q, N_q, q_stride_b, q_stride_h, q_stride_n;
    float softmax_scale;
};
static_assert(sizeof(Args) == 104);

// Exact tiles. The caller checks all eight tensor layouts and bounds.
template<int D, int Stride, int Rows, int Threads, bool Swap>
__device__ __forceinline__ void stage(__half* tile, const __half* base, int pitch) {
    #pragma unroll
    for (int i = threadIdx.x; i < Rows*(D/8); i += Threads) {
        int r = i/(D/8), c = i%(D/8)*8;
        int s = Swap ? (r ^ (r/(Rows/2)*4)) : r;
        const int sw = Stride == D ? (s&7)*8 : 0;
        *reinterpret_cast<uint4*>(tile + s*Stride + (c ^ sw)) =
            *reinterpret_cast<const uint4*>(base + r*pitch + c);
    }
}

template<int D, int Stride>
__device__ __forceinline__ const __half* at(const __half* tile, int row, int col) {
    return tile + row*Stride + (col ^ (Stride == D ? (row&7)*8 : 0));
}

// One block owns M complete gradient rows. Each pass streams N rows
// of the other sequence. For D >= 128, paired warps split dK and dV
// to keep only one FP32 accumulator per lane and output fragment.
template<int D, int M, int N, int W, bool KV, bool Causal, int Pad, int Unroll>
__device__ __forceinline__ void grad_tile_body(
    const Args p, __half* __restrict__ sm, int bh, int m0,
    uint32_t* wait_ptr = nullptr, uint32_t wait_target = 0u
) {
    constexpr bool PAIR = KV && D >= 128;
    constexpr bool Both = KV && !PAIR;
    constexpr bool Prefetch = D <= 64 || D == 128 || (D == 256 && KV);
    constexpr bool Early = PAIR && D == 128;
    constexpr int S = D + Pad;
    constexpr int T = W * 32;
    constexpr int WR = M * (PAIR ? 2 : 1) / W;
    constexpr int Parts = 16/WR;
    constexpr int NC = N / 16;
    constexpr int DC = D / (16*Parts);
    constexpr int X = D/Parts;
    static_assert(WR == 8 || WR == 16);
    static_assert(N == 16 || N == 32);
    static_assert(M%N == 0 && D%(16*Parts)==0 && (Pad != 0 || (D&(D-1)) == 0));
    const int tid = threadIdx.x, warp = tid>>5, t = tid&3;
    const int qk = (tid>>2)&1, qm = (tid>>3)&1, h = (tid>>4)&1;
    const bool v_only = PAIR && warp >= W/2;
    const int r = (warp % (M/WR))*WR + (WR == 16 ? qm*8 : 0) + h*4;
    const int rr = r + (t&1);
    const int panel = qk*(N/2);
    const int col0 = (Parts == 2 ? qm*X : 0);
    const int nc0 = panel + (t&2);
    auto col = [&](int j) {
        // Adjacent half-warps use interleaved 8-column groups.
        if constexpr (D != 96) return col0 + 8*qk + j*16;
        else return col0 + qk * (X/2) + j*8;
    };
    const int head = bh % p.H_q, batch = bh / p.H_q;
    const int pitch = int(p.q_stride_n);
    const int base = batch*int(p.q_stride_b) + head*int(p.q_stride_h);
    const int a0 = base + m0*pitch;
    const int ls = bh*p.N_q;
    __half* A = sm;
    __half* B = A + M*S;
    __half* U = B + M*S;
    __half* V = U + N*S;
    stage<D,S,M,T,false>(A, (KV ? p.K : p.Q) + a0, pitch);
    stage<D,S,M,T,false>(B, (KV ? p.V : p.dO) + a0, pitch);
    // Software PDL: overlap K/V HBM->SMEM staging with tail dQ writes to Delta[bh].
    if constexpr (KV) {
        if (wait_ptr != nullptr) {
            if (tid == 0) {
                while (atomicAdd(wait_ptr, 0u) < wait_target) {}
                __threadfence();
            }
        }
    }
    __syncthreads();
    float l[2], delta[2];
    if constexpr (!KV) {
        // U is free until all warps have read Delta for their query rows.
        constexpr int Width = D <= 64 ? 8 : D <= 128 ? 16 : 32;
        float* tmp = reinterpret_cast<float*>(U);
        #pragma unroll 1
        for (int row = tid/Width; row < M; row += T/Width) {
            const int c = (tid%Width)*8;
            float x = 0, y = 0;
            if (c < D) {
                uint4 a = *reinterpret_cast<const uint4*>(p.O + a0 + row*pitch + c);
                uint4 b = *reinterpret_cast<const uint4*>(at<D,S>(B,row,c));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 u = __half22float2(reinterpret_cast<const __half2*>(&a)[i]);
                    float2 v = __half22float2(reinterpret_cast<const __half2*>(&b)[i]);
                    x = fmaf(u.x,v.x,x);
                    y = fmaf(u.y,v.y,y);
                }
            }
            float sum = x+y;
            #pragma unroll
            for (int i=Width/2;i;i/=2) sum+=__shfl_down_sync(0xffffffff,sum,i,Width);
            if (!c) tmp[row] = sum;
        }
        __syncthreads();
        if (tid < M) p.Delta[ls+m0+tid] = tmp[tid];
        #pragma unroll
        for (int j=0;j<2;++j) {
            l[j] = p.L[ls+m0+rr+2*j];
            delta[j] = tmp[rr+2*j];
        }
        __syncthreads();
    }
    // Cache a strip of each stationary K/V tile. Its shared memory is
    // now available to pass P in FP32 from the V warps to the K warps.
    constexpr int Cached = PAIR ? 2/Parts : 1;
    uint4 station[Cached];
    if constexpr (PAIR) {
        static_assert(N == 16);
        #pragma unroll
        for (int i=0;i<Cached;++i)
            station[i] = *reinterpret_cast<const uint4*>(at<D,S>(v_only ? A : B, r+t, col0+i*8));
        __syncthreads();
    }
    float acc[DC][8] = {};
    float dv[Both ? DC : 1][8] = {};
    int begin = KV && Causal ? m0 : 0;
    int end = !KV && Causal ? m0+M : p.N_q;
    // Prefetch into registers while the current tile is still in use.
    // No second shared buffer or extra global workspace is needed.
    constexpr int Count = N*D/(8*T);
    uint4 u[Count], v[Count];
    auto prefetch = [&](int n) {
        if (n < end) {
            #pragma unroll
            for(int i=0;i<Count;++i) {
                int r=(tid+i*T)/(D/8), c=(tid+i*T)%(D/8)*8;
                int off=base+(n+r)*pitch+c;
                u[i]=*reinterpret_cast<const uint4*>((KV ? p.Q : p.K)+off);
                v[i]=*reinterpret_cast<const uint4*>((KV ? p.dO : p.V)+off);
            }
        }
    };
    if constexpr (Prefetch) prefetch(begin);
    for (int n=begin;n<end;n+=N) {
        if constexpr (Prefetch) {
            static_assert(N*D%(8*T)==0);
            #pragma unroll
            for(int i=0;i<Count;++i) {
                int row=(tid+i*T)/(D/8), c=(tid+i*T)%(D/8)*8;
                int sr=row ^ ((row/(N/2))*4);
                int off=sr*S+(c^(Pad==0?(sr&7)*8:0));
                *reinterpret_cast<uint4*>(U+off) = u[i];
                *reinterpret_cast<uint4*>(V+off) = v[i];
            }
        } else {
            stage<D,S,N,T,true>(U,(KV ? p.Q : p.K) + base + n*pitch,pitch);
            stage<D,S,N,T,true>(V,(KV ? p.dO : p.V) + base + n*pitch,pitch);
        }
        if constexpr (Early) prefetch(n+N);
        __syncthreads();
        float dp[NC][8] = {}, scores[NC][8] = {};
        if constexpr (PAIR) {
            const __half* fixed = v_only ? A : B;
            const __half* current = v_only ? U : V;
            float dot[8] = {};
            auto step = [&](int i, uint4 a) {
                uint4 b = *reinterpret_cast<const uint4*>(at<D,S>(current,panel+(h^qk)*4+t,i+col0));
                mma_m8n8k4_row_col(dot,a.x,a.y,b.x,b.y);
                mma_m8n8k4_row_col(dot,a.z,a.w,b.z,b.w);
            };
            #pragma unroll
            for (int i=0;i<Cached;++i) step(i*8,station[i]);
            #pragma unroll Unroll
            for (int i=Cached*8;i<X;i+=8)
                step(i,*reinterpret_cast<const uint4*>(at<D,S>(fixed,r+t,i+col0)));
            if constexpr (Parts == 2) {
                #pragma unroll
                for (int i=0;i<8;++i) dot[i] += __shfl_xor_sync(0xffffffff,dot[i],8);
            }
            const int pos = (r+t)*S + ((qk*(Parts == 2 ? X : 8)) ^ (Pad == 0 ? ((r+t)&7)*8 : 0));
            auto first = reinterpret_cast<float4*>(A + pos);
            auto second = reinterpret_cast<float4*>(B + pos);
            if (v_only) {
                #pragma unroll
                for (int i=0;i<8;++i) {
                    int q = n+nc0+(i&5);
                    int key = m0+rr+(i&2);
                    float prob = fast_exp2((dot[i]*p.softmax_scale-p.L[ls+q])*1.4426950408889634f);
                    scores[0][i] = Causal && key > q ? 0.f : prob;
                }
                if (Parts == 1 || !qm) {
                    *first = make_float4(scores[0][0],scores[0][1],scores[0][2],scores[0][3]);
                    *second = make_float4(scores[0][4],scores[0][5],scores[0][6],scores[0][7]);
                }
            } else {
                #pragma unroll
                for (int i=0;i<8;++i) dot[i] -= p.Delta[ls+n+nc0+(i&5)];
            }
            __syncthreads();
            if (!v_only) {
                float4 a = *first, b = *second;
                #pragma unroll
                for (int i=0;i<8;++i)
                    scores[0][i] = dot[i] * (i<4 ? reinterpret_cast<float*>(&a)[i] : reinterpret_cast<float*>(&b)[i-4]);
            }
        } else {
            auto dot_tile = [&](const __half* fixed, const __half* current, float (&dst)[NC][8]) {
                #pragma unroll Unroll
                for (int i=0;i<X;i+=8) {
                    uint4 a = *reinterpret_cast<const uint4*>(at<D,S>(fixed,r+t,i+col0));
                    #pragma unroll
                    for (int j=0;j<NC;++j) {
                        uint4 b = *reinterpret_cast<const uint4*>(at<D,S>(current,panel+(h^qk)*4+t+j*8,i+col0));
                        float* f = dst[j];
                        mma_m8n8k4_row_col(f,a.x,a.y,b.x,b.y);
                        mma_m8n8k4_row_col(f,a.z,a.w,b.z,b.w);
                    }
                }
            };
            dot_tile(B,V,dp);
            dot_tile(A,U,scores);
        }
        #pragma unroll
        for (int j=0;j<NC;++j) {
            if constexpr (!PAIR) {
                if constexpr (Parts == 2) {
                    #pragma unroll
                    for (int i=0;i<8;++i) {
                        scores[j][i] += __shfl_xor_sync(0xffffffff,scores[j][i],8);
                        dp[j][i] += __shfl_xor_sync(0xffffffff,dp[j][i],8);
                    }
                }
                #pragma unroll
                for (int cc=0;cc<4;++cc) {
                    int off = (cc&1) + (cc/2)*4;
                    int other = n+nc0+j*8+off;
                    #pragma unroll
                    for (int ii=0;ii<2;++ii) {
                        int i = off + ii*2;
                        int own = m0+rr+ii*2;
                        int q = KV ? other : own, key = KV ? own : other;
                        float L = KV ? p.L[ls+q] : l[ii];
                        float d = KV ? p.Delta[ls+q] : delta[ii];
                        float prob = fast_exp2((scores[j][i]*p.softmax_scale-L)*1.4426950408889634f);
                        if (Causal && key > q) prob = 0.f;
                        scores[j][i] = prob*(dp[j][i]-d);
                        if constexpr (Both) dp[j][i] = prob;
                    }
                }
            }
            if constexpr (Prefetch && !Early) {
                if (j == NC-1) prefetch(n+N);
            }
            #pragma unroll
            for (int g=0;g<(Both ? 2 : 1);++g) {
                const float* f = g ? dp[j] : scores[j];
                const __half* tile = (g || v_only) ? V : U;
                #pragma unroll
                for (int i=0;i<8;i+=4) {
                    uint32_t r0 = pack_f32_to_h2(f[i],f[i+1]);
                    uint32_t r1 = pack_f32_to_h2(f[i+2],f[i+3]);
                    uint32_t ex = __shfl_xor_sync(0xffffffff,(t&2) ? r0 : r1,2);
                    uint32_t x = (t&2) ? ex : r0;
                    uint32_t y = (t&2) ? r1 : ex;
                    #pragma unroll
                    for (int peer=0;peer<2;++peer) {
                        if (peer) {
                            x = __shfl_xor_sync(0xffffffff,x,4);
                            y = __shfl_xor_sync(0xffffffff,y,4);
                        }
                        const int part = qk ^ peer;
                        int row = (part*(N/2)+j*8+t+i) ^ (part*4);
                        #pragma unroll
                        for (int z=0;z<DC;++z) {
                            uint2 b = *reinterpret_cast<const uint2*>(at<D,S>(tile,row,col(z)+h*4));
                            if (g) mma_m8n8k4_row_row(dv[z],x,y,b.x,b.y);
                            else mma_m8n8k4_row_row(acc[z],x,y,b.x,b.y);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    __half* dst = KV ? (v_only ? p.dV : p.dK) : p.dQ;
    float scale = v_only ? 1.f : p.softmax_scale;
    #pragma unroll
    for (int z=0;z<DC;++z) {
        #pragma unroll
        for (int i=0;i<8;i+=2) {
            int o = a0 + (rr+(i&2))*pitch + col(z)+(t&2)+(i&4);
            *reinterpret_cast<uint32_t*>(dst+o) = pack_f32_to_h2(acc[z][i]*scale,acc[z][i+1]*scale);
            if constexpr (Both)
                *reinterpret_cast<uint32_t*>(p.dV+o) = pack_f32_to_h2(dv[z][i],dv[z][i+1]);
        }
    }
}

template<int D, int M, int N, int W, bool KV, bool Causal, int Pad, int Unroll>
__device__ __noinline__ void grad_tile(
    const Args p, __half* __restrict__ sm, int bh, int m0,
    uint32_t* wait_ptr = nullptr, uint32_t wait_target = 0u
) {
    grad_tile_body<D, M, N, W, KV, Causal, Pad, Unroll>(p, sm, bh, m0, wait_ptr, wait_target);
}

template<int D, int M, int N, int W, bool KV, bool Causal, int MinBlocks, int Pad, int Unroll>
__global__ void __launch_bounds__(W*32,MinBlocks)
grad(const Args p) {
    extern __shared__ __half sm[];
    const int bh = blockIdx.y;
    const int m0 = (Causal && !KV ? gridDim.x - 1 - blockIdx.x : blockIdx.x) * M;
    grad_tile_body<D, M, N, W, KV, Causal, Pad, Unroll>(p, sm, bh, m0);
}

} // namespace dense_bwd
} // namespace v100_fa

#include "v100_persistent_bwd.cuh"

namespace v100_fa {
namespace dense_bwd {

// Bound the int addressing in the kernel, including the final row, and
// require a common packed layout. Mixed strides keep the general kernel.
inline bool eligible(const FlashAttnBwdParams& p) {
    if (p.D != 32 && p.D != 64 && p.D != 96 && p.D != 128 && p.D != 256) return false;
    if (p.cu_seqlens_q || p.cu_seqlens_k || p.N_q != p.N_kv || p.N_q < 512 ||
        p.N_q % 64 || p.H_q != p.H_kv || p.B <= 0 || p.H_q <= 0) return false;
    const int64_t heads = int64_t(p.B)*p.H_q;
    if (heads > 65535 || heads*p.N_q*p.D > INT32_MAX) return false;
    const int64_t b = int64_t(p.N_q)*p.H_q*p.D;
    const int64_t n = p.q_stride_n, h = p.q_stride_h;
    if (!((n == p.D && h == p.N_q*p.D) || (h == p.D && n == p.H_q*p.D))) return false;
    if (p.l_stride_b != p.H_q*p.N_q || p.l_stride_h != p.N_q || p.l_stride_n != 1) return false;
    auto packed = [&](const __half* x, int64_t sb, int64_t sh, int64_t sn) {
        return (reinterpret_cast<uintptr_t>(x) & 15) == 0 && sb == b && sh == h && sn == n;
    };
    return packed(p.Q, p.q_stride_b, p.q_stride_h, p.q_stride_n) &&
           packed(p.K, p.k_stride_b, p.k_stride_h, p.k_stride_n) &&
           packed(p.V, p.v_stride_b, p.v_stride_h, p.v_stride_n) &&
           packed(p.O, p.o_stride_b, p.o_stride_h, p.o_stride_n) &&
           packed(p.dO, p.do_stride_b, p.do_stride_h, p.do_stride_n) &&
           packed(p.dQ, p.dq_stride_b, p.dq_stride_h, p.dq_stride_n) &&
           packed(p.dK, p.dk_stride_b, p.dk_stride_h, p.dk_stride_n) &&
           packed(p.dV, p.dv_stride_b, p.dv_stride_h, p.dv_stride_n);
}

template<int D, bool KV, int M, int N, int W, int MinBlocks, int Pad, int Unroll>
inline void launch_tile(const FlashAttnBwdParams& p, cudaStream_t stream) {
    constexpr int bytes = 4*(D+Pad)*(M+N);
    static_assert(bytes <= 49152);
    const dim3 grid(p.N_q/M, p.B*p.H_q);
    auto fn = p.is_causal ? grad<D,M,N,W,KV,true,MinBlocks,Pad,Unroll>
                          : grad<D,M,N,W,KV,false,MinBlocks,Pad,Unroll>;
    const Args args{p.Q,p.K,p.V,p.O,p.dO,p.L,p.Delta,p.dQ,p.dK,p.dV,p.H_q,p.N_q,
                    int(p.q_stride_b),int(p.q_stride_h),int(p.q_stride_n),p.softmax_scale};
    fn<<<grid,W*32,bytes,stream>>>(args);
}

inline cudaError_t launch(const FlashAttnBwdParams& p, cudaStream_t stream) {
    const int pmode = persistent_bwd_mode();
    const bool enough_heads = p.B * p.H_q >= 16;
    switch (p.D) {
        // D, KV, M, N, warps, min blocks, padding, dot unroll
        case 32:
            if ((pmode == 1 || (pmode < 0 && enough_heads && p.N_q >= 1024)) &&
                launch_persistent_pair<32, 64,32, 32,32, 4,4,8, 4,2>(p, stream)) break;
            launch_tile<32, false, 64,32,4,4,8,4>(p,stream);
            launch_tile<32, true,  32,32,4,4,8,2>(p,stream);
            break;
        case 64:
            if ((pmode == 1 || (pmode < 0 && enough_heads)) &&
                launch_persistent_pair<64, 64,16, 32,16, 4,4,8, 4,4>(p, stream)) break;
            launch_tile<64, false, 64,16,4,4,8,4>(p,stream);
            launch_tile<64, true,  32,16,4,4,8,4>(p,stream);
            break;
        case 96:
            launch_tile<96, false, 64,32,4,3,8,12>(p,stream);
            launch_tile<96, true,  64,32,4,2,8,6>(p,stream);
            break;
        case 128:
            if ((pmode == 1 || (pmode < 0 && enough_heads && p.N_q <= 1024)) &&
                launch_persistent_pair<128, 64,32, 64,16, 8,2,0, 4,7>(p, stream)) break;
            launch_tile<128,false, 64,32,8,2,0,4>(p,stream);
            launch_tile<128,true,  64,16,8,2,0,7>(p,stream);
            break;
        case 256:
            launch_tile<256,false, 32,16,4,4,0,4>(p,stream);
            launch_tile<256,true,  32,16,8,2,0,5>(p,stream);
            break;
        default: return cudaErrorNotSupported;
    }
    return cudaGetLastError();
}

} // namespace dense_bwd
} // namespace v100_fa
