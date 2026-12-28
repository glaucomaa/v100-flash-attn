#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace v100_fa {

// Volta SM_70 PTX primitives (ex2/rcp/HMMA.884).

__device__ __forceinline__ float fast_exp2(float x) {
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
}

__device__ __forceinline__ float fast_rcp(float x) {
    float res;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
}

__device__ __forceinline__ float fast_tanh(float x) {
    // Accurate fast tanh via exp2: tanh(x) = (e^(2x) - 1) / (e^(2x) + 1) = 1 - 2 / (e^(2x) + 1)
    // Clamp to avoid overflow/NaN in exp2
    x = fmaxf(-9.0f, fminf(9.0f, x));
    float e2x = fast_exp2(x * 2.8853900817779268f); // 2 * log2(e)
    return 1.0f - 2.0f * fast_rcp(e2x + 1.0f);
}

__device__ __forceinline__ uint32_t pack_f32_to_h2(float a, float b) {
    __half2 h2 = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<uint32_t*>(&h2);
}

// HMMA.884: D(8x8, f32) = A(8x4, row, f16) * B(4x8, col, f16) + C(8x8, f32)
__device__ __forceinline__ void mma_m8n8k4_row_col(
    float d[8], const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
}

// HMMA.884: D(8x8, f32) = A(8x4, row, f16) * B(4x8, row, f16) + C(8x8, f32)
__device__ __forceinline__ void mma_m8n8k4_row_row(
    float d[8], const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
}

// HMMA.884: D(8x8, f32) = A(8x4, col, f16) * B(4x8, row, f16) + C(8x8, f32)
__device__ __forceinline__ void mma_m8n8k4_col_row(
    float d[8], const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
}

// Stateless Philox-4x32-10 PRNG for reproducible fwd/bwd dropout.
__device__ __forceinline__ uint4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t seed) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, c0);
        uint32_t lo0 = M0 * c0;
        uint32_t hi1 = __umulhi(M1, c2);
        uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

// Returns 4 uniform floats in [0, 1) for a (bh, row, col_group) coordinate
__device__ __forceinline__ float4 philox_uniform4(uint64_t seed, uint64_t offset, uint32_t bh, uint32_t row, uint32_t col_blk) {
    uint4 u = philox4x32_10(col_blk, row, bh, static_cast<uint32_t>(offset), seed);
    constexpr float INV_2_32 = 2.3283064365386963e-10f; // 1 / 2^32
    return make_float4(u.x * INV_2_32, u.y * INV_2_32, u.z * INV_2_32, u.w * INV_2_32);
}

// Vectorized 128-bit tile loaders (contiguous and paged KV-cache).

// Contiguous / strided Global -> Register (float4 = 8 halfs)
template <int ROWS, int D_PAD, int NUM_THREADS, bool EXACT_D, bool FULL_INT = false>
__device__ __forceinline__ void load_tile_g2r(
    float4 regs[(ROWS * (D_PAD / 8)) / NUM_THREADS],
    const __half* __restrict__ gmem,
    int64_t g_stride_n,
    int row_start,
    int max_rows,
    int d_actual,
    int tid
) {
    constexpr int VECS_PER_ROW = D_PAD / 8;
    constexpr int TOTAL_VECS = ROWS * VECS_PER_ROW;
    static_assert(TOTAL_VECS % NUM_THREADS == 0, "Incomplete cooperative tile");
    constexpr int ITERS = TOTAL_VECS / NUM_THREADS;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        int idx = tid + i * NUM_THREADS;
        int r = idx / VECS_PER_ROW;
        int c8 = idx % VECS_PER_ROW;
        int g_r = row_start + r;
        int col = c8 * 8;
        if constexpr (FULL_INT) {
            static_assert(EXACT_D);
            regs[i] = *reinterpret_cast<const float4*>(gmem + (g_r * int(g_stride_n) + col));
        } else if (g_r < max_rows && (EXACT_D || col + 8 <= d_actual)) {
            regs[i] = *reinterpret_cast<const float4*>(gmem + (int64_t)g_r * g_stride_n + col);
        } else if (!EXACT_D && g_r < max_rows && col < d_actual) {
            __half tmp[8] = {};
            const __half* src = gmem + (int64_t)g_r * g_stride_n + col;
            for (int j = 0; j < 8 && col + j < d_actual; ++j) tmp[j] = src[j];
            regs[i] = *reinterpret_cast<const float4*>(tmp);
        } else {
            regs[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// Paged KV-cache Global -> Register (supports vLLM block_table: [num_blocks, page_size, H_kv, D] or strided)
template <int ROWS, int D_PAD, int NUM_THREADS, bool EXACT_D>
__device__ __forceinline__ void load_paged_tile_g2r(
    float4 regs[(ROWS * (D_PAD / 8)) / NUM_THREADS],
    const __half* __restrict__ kv_cache_head_base, // K_cache + h_kv * k_stride_h
    const int32_t* __restrict__ block_table_b,     // block_table[b]
    int page_block_size,
    int64_t kv_stride_block,                       // stride between physical pages
    int64_t kv_stride_token,                       // stride between tokens within a page
    int row_start,
    int max_rows,
    int d_actual,
    int tid
) {
    constexpr int VECS_PER_ROW = D_PAD / 8;
    constexpr int TOTAL_VECS = ROWS * VECS_PER_ROW;
    static_assert(TOTAL_VECS % NUM_THREADS == 0, "Incomplete cooperative tile");
    constexpr int ITERS = TOTAL_VECS / NUM_THREADS;

    const bool pow2 = (page_block_size & (page_block_size - 1)) == 0;
    const int page_shift = pow2 ? (__ffs(page_block_size) - 1) : 0;
    const int page_mask  = page_block_size - 1;

    if (pow2 && page_block_size >= ROWS) {
        // Fast path: entire tile fits inside one physical page (e.g. D=128 BC=16 page>=16, D=64 BC=32 page>=32).
        const int phys_blk = (row_start < max_rows) ? block_table_b[row_start >> page_shift] : 0;
        const __half* page_base = kv_cache_head_base + (int64_t)phys_blk * kv_stride_block
                                                     + (int64_t)(row_start & page_mask) * kv_stride_token;
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            int idx = tid + i * NUM_THREADS;
            int r = idx / VECS_PER_ROW;
            int col = (idx % VECS_PER_ROW) * 8;
            if (row_start + r < max_rows && (EXACT_D || col + 8 <= d_actual)) {
                regs[i] = *reinterpret_cast<const float4*>(page_base + (int64_t)r * kv_stride_token + col);
            } else if (!EXACT_D && row_start + r < max_rows && col < d_actual) {
                const __half* ptr = page_base + (int64_t)r * kv_stride_token + col;
                __half tmp[8] = {};
                for (int j = 0; j < 8 && col + j < d_actual; ++j) tmp[j] = ptr[j];
                regs[i] = *reinterpret_cast<const float4*>(tmp);
            } else {
                regs[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    if constexpr (ROWS == 32 && NUM_THREADS >= 128) {
        if (page_block_size == 16) {
            // Fast path: D=64 BC=32 with page_size=16 (2 physical pages per tile, zero division).
            const int p0 = (row_start < max_rows) ? block_table_b[row_start >> 4] : 0;
            const int p1 = (row_start + 16 < max_rows) ? block_table_b[(row_start >> 4) + 1] : p0;
            const __half* base0 = kv_cache_head_base + (int64_t)p0 * kv_stride_block;
            const __half* base1 = kv_cache_head_base + (int64_t)p1 * kv_stride_block;
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) {
                int idx = tid + i * NUM_THREADS;
                int r = idx / VECS_PER_ROW;
                int col = (idx % VECS_PER_ROW) * 8;
                const __half* bptr = (r < 16) ? base0 : base1;
                if (row_start + r < max_rows && (EXACT_D || col + 8 <= d_actual)) {
                    regs[i] = *reinterpret_cast<const float4*>(bptr + (int64_t)(r & 15) * kv_stride_token + col);
                } else if (!EXACT_D && row_start + r < max_rows && col < d_actual) {
                    const __half* ptr = bptr + (int64_t)(r & 15) * kv_stride_token + col;
                    __half tmp[8] = {};
                    for (int j = 0; j < 8 && col + j < d_actual; ++j) tmp[j] = ptr[j];
                    regs[i] = *reinterpret_cast<const float4*>(tmp);
                } else {
                    regs[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            return;
        }
    }

    // General path for arbitrary page_block_size.
    #pragma unroll 1
    for (int i = 0; i < ITERS; ++i) {
        int idx = tid + i * NUM_THREADS;
        int r = idx / VECS_PER_ROW;
        int col = (idx % VECS_PER_ROW) * 8;
        int g_r = row_start + r;
        if (g_r < max_rows && (EXACT_D || col + 8 <= d_actual)) {
            int phys_blk = pow2 ? block_table_b[g_r >> page_shift] : block_table_b[g_r / page_block_size];
            int blk_off  = pow2 ? (g_r & page_mask) : (g_r % page_block_size);
            const __half* ptr = kv_cache_head_base + (int64_t)phys_blk * kv_stride_block + (int64_t)blk_off * kv_stride_token + col;
            regs[i] = *reinterpret_cast<const float4*>(ptr);
        } else if (!EXACT_D && g_r < max_rows && col < d_actual) {
            int phys_blk = pow2 ? block_table_b[g_r >> page_shift] : block_table_b[g_r / page_block_size];
            int blk_off  = pow2 ? (g_r & page_mask) : (g_r % page_block_size);
            const __half* ptr = kv_cache_head_base + (int64_t)phys_blk * kv_stride_block + (int64_t)blk_off * kv_stride_token + col;
            __half tmp[8] = {};
            for (int j = 0; j < 8 && col + j < d_actual; ++j) tmp[j] = ptr[j];
            regs[i] = *reinterpret_cast<const float4*>(tmp);
        } else {
            regs[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// Unpack 4 signed int8 lanes from a packed uint32 into 4 FP32 values.
__device__ __forceinline__ void unpack_i8x4_to_f4(
    uint32_t v, float& f0, float& f1, float& f2, float& f3
) {
    f0 = static_cast<float>(static_cast<int8_t>(v & 0xFFu));
    f1 = static_cast<float>(static_cast<int8_t>((v >> 8) & 0xFFu));
    f2 = static_cast<float>(static_cast<int8_t>((v >> 16) & 0xFFu));
    f3 = static_cast<float>(static_cast<int8_t>((v >> 24) & 0xFFu));
}

// Software FP8 E4M3FN (torch.float8_e4m3fn) -> FP32 converter (exact for all 256 values incl. subnormals).
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t x) {
    uint32_t s = uint32_t(x & 0x80u) << 24;
    uint32_t em = x & 0x7Fu;
    if (em == 0u) return __uint_as_float(s);
    if (em == 0x7Fu) return __uint_as_float(s | 0x7FC00000u);
    uint32_t e = em >> 3;
    uint32_t m = em & 0x7u;
    if (e == 0u) {
        float val = static_cast<float>(m) * 0.001953125f; // m * 2^-9
        return s ? -val : val;
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void unpack_fp8x4_to_f4(
    uint32_t v, float& f0, float& f1, float& f2, float& f3
) {
    f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(v & 0xFFu));
    f1 = fp8_e4m3_to_f32(static_cast<uint8_t>((v >> 8) & 0xFFu));
    f2 = fp8_e4m3_to_f32(static_cast<uint8_t>((v >> 16) & 0xFFu));
    f3 = fp8_e4m3_to_f32(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

template <bool IS_FP8 = false>
__device__ __forceinline__ float4 dequant_q8x8_to_f4(uint2 packed, float s) {
    float f0, f1, f2, f3, f4, f5, f6, f7;
    if constexpr (IS_FP8) {
        unpack_fp8x4_to_f4(packed.x, f0, f1, f2, f3);
        unpack_fp8x4_to_f4(packed.y, f4, f5, f6, f7);
    } else {
        unpack_i8x4_to_f4(packed.x, f0, f1, f2, f3);
        unpack_i8x4_to_f4(packed.y, f4, f5, f6, f7);
    }
    uint4 out_h;
    out_h.x = pack_f32_to_h2(f0 * s, f1 * s);
    out_h.y = pack_f32_to_h2(f2 * s, f3 * s);
    out_h.z = pack_f32_to_h2(f4 * s, f5 * s);
    out_h.w = pack_f32_to_h2(f6 * s, f7 * s);
    return *reinterpret_cast<const float4*>(&out_h);
}

// Paged 8-bit KV-cache (INT8 per-token-head or FP8 E4M3FN) Global -> Register (dequantized to FP16 float4 on load).
template <int ROWS, int D_PAD, int NUM_THREADS, bool IS_FP8 = false>
__device__ __forceinline__ void load_paged_q8_tile_g2r(
    float4 regs[(ROWS * (D_PAD / 8)) / NUM_THREADS],
    const int8_t* __restrict__ kv_cache_head_base,  // K_cache + h_kv * k_stride_h
    const float* __restrict__ scale_head_base,      // k_scales + h_kv * k_scale_stride_h
    const int32_t* __restrict__ block_table_b,      // block_table[b]
    int page_block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_token,
    int64_t scale_stride_block,
    int64_t scale_stride_token,
    int row_start,
    int max_rows,
    int tid
) {
    constexpr int VECS_PER_ROW = D_PAD / 8;
    constexpr int TOTAL_VECS = ROWS * VECS_PER_ROW;
    static_assert(TOTAL_VECS % NUM_THREADS == 0, "Incomplete cooperative tile");
    constexpr int ITERS = TOTAL_VECS / NUM_THREADS;

    const bool pow2 = (page_block_size & (page_block_size - 1)) == 0;
    const int page_shift = pow2 ? (__ffs(page_block_size) - 1) : 0;
    const int page_mask  = page_block_size - 1;
    const float fp8_head_scale = IS_FP8 ? scale_head_base[0] : 1.0f;

    if (pow2 && page_block_size >= ROWS) {
        const int phys_blk = (row_start < max_rows) ? block_table_b[row_start >> page_shift] : 0;
        const int row_off = row_start & page_mask;
        const int8_t* kv_base = kv_cache_head_base + (int64_t)phys_blk * kv_stride_block + (int64_t)row_off * kv_stride_token;
        const float*  sc_base = IS_FP8 ? nullptr : (scale_head_base + (int64_t)phys_blk * scale_stride_block + (int64_t)row_off * scale_stride_token);
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            int idx = tid + i * NUM_THREADS;
            int r = idx / VECS_PER_ROW;
            int col = (idx % VECS_PER_ROW) * 8;
            if (row_start + r < max_rows) {
                uint2 packed = *reinterpret_cast<const uint2*>(kv_base + (int64_t)r * kv_stride_token + col);
                float s = IS_FP8 ? fp8_head_scale : sc_base[(int64_t)r * scale_stride_token];
                regs[i] = dequant_q8x8_to_f4<IS_FP8>(packed, s);
            } else {
                regs[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    if constexpr (ROWS == 32 && NUM_THREADS >= 128) {
        if (page_block_size == 16) {
            const int p0 = (row_start < max_rows) ? block_table_b[row_start >> 4] : 0;
            const int p1 = (row_start + 16 < max_rows) ? block_table_b[(row_start >> 4) + 1] : p0;
            const int8_t* kv0 = kv_cache_head_base + (int64_t)p0 * kv_stride_block;
            const int8_t* kv1 = kv_cache_head_base + (int64_t)p1 * kv_stride_block;
            const float*  sc0 = IS_FP8 ? nullptr : (scale_head_base + (int64_t)p0 * scale_stride_block);
            const float*  sc1 = IS_FP8 ? nullptr : (scale_head_base + (int64_t)p1 * scale_stride_block);
            #pragma unroll
            for (int i = 0; i < ITERS; ++i) {
                int idx = tid + i * NUM_THREADS;
                int r = idx / VECS_PER_ROW;
                int col = (idx % VECS_PER_ROW) * 8;
                if (row_start + r < max_rows) {
                    const int8_t* kvb = (r < 16) ? kv0 : kv1;
                    int off = r & 15;
                    uint2 packed = *reinterpret_cast<const uint2*>(kvb + (int64_t)off * kv_stride_token + col);
                    float s = IS_FP8 ? fp8_head_scale : ((r < 16) ? sc0 : sc1)[(int64_t)off * scale_stride_token];
                    regs[i] = dequant_q8x8_to_f4<IS_FP8>(packed, s);
                } else {
                    regs[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            return;
        }
    }

    #pragma unroll 1
    for (int i = 0; i < ITERS; ++i) {
        int idx = tid + i * NUM_THREADS;
        int r = idx / VECS_PER_ROW;
        int col = (idx % VECS_PER_ROW) * 8;
        int g_r = row_start + r;
        if (g_r < max_rows) {
            int phys_blk = pow2 ? block_table_b[g_r >> page_shift] : block_table_b[g_r / page_block_size];
            int blk_off  = pow2 ? (g_r & page_mask) : (g_r % page_block_size);
            const int8_t* ptr = kv_cache_head_base + (int64_t)phys_blk * kv_stride_block + (int64_t)blk_off * kv_stride_token + col;
            uint2 packed = *reinterpret_cast<const uint2*>(ptr);
            float s = IS_FP8 ? fp8_head_scale : scale_head_base[(int64_t)phys_blk * scale_stride_block + (int64_t)blk_off * scale_stride_token];
            regs[i] = dequant_q8x8_to_f4<IS_FP8>(packed, s);
        } else {
            regs[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <int ROWS, int D_PAD, int SMEM_STRIDE, int NUM_THREADS, bool SWIZZLE_K = false>
__device__ __forceinline__ void store_tile_r2s(
    __half* __restrict__ smem,
    const float4 regs[(ROWS * (D_PAD / 8)) / NUM_THREADS],
    int tid
) {
    constexpr int VECS_PER_ROW = D_PAD / 8;
    constexpr int TOTAL_VECS = ROWS * VECS_PER_ROW;
    static_assert(TOTAL_VECS % NUM_THREADS == 0, "Incomplete cooperative tile");
    constexpr int ITERS = TOTAL_VECS / NUM_THREADS;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        int idx = tid + i * NUM_THREADS;
        int r = idx / VECS_PER_ROW;
        int c8 = idx % VECS_PER_ROW;
        if constexpr (SWIZZLE_K) r ^= (r / (ROWS / 2)) * 4;
        *reinterpret_cast<float4*>(smem + r * SMEM_STRIDE + c8 * 8) = regs[i];
    }
}

// Swizzled V store for LDS.128: swaps upper 64b of even c8 with lower 64b of odd c8
// So even c8 holds [dt*8 + 0..3, (dt+1)*8 + 0..3] (for half_id=0)
// and odd c8 holds [dt*8 + 4..7, (dt+1)*8 + 4..7] (for half_id=1)
template <int ROWS, int D_PAD, int SMEM_STRIDE, int NUM_THREADS>
__device__ __forceinline__ void store_v_tile_r2s_lds128(
    __half* __restrict__ smem,
    const float4 regs[(ROWS * (D_PAD / 8)) / NUM_THREADS],
    int tid
) {
    constexpr int VECS_PER_ROW = D_PAD / 8;
    constexpr int TOTAL_VECS = ROWS * VECS_PER_ROW;
    static_assert(TOTAL_VECS % NUM_THREADS == 0, "Incomplete cooperative tile");
    constexpr int ITERS = TOTAL_VECS / NUM_THREADS;
    static_assert(VECS_PER_ROW % 2 == 0);
    const bool is_odd = (tid & 1) != 0;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        int idx = tid + i * NUM_THREADS;
        int r = idx / VECS_PER_ROW;
        int c8 = idx % VECS_PER_ROW;
        uint4 v = *reinterpret_cast<const uint4*>(&regs[i]);
        // Even thread sends (z, w); odd thread sends (x, y)
        uint32_t sx = is_odd ? v.x : v.z;
        uint32_t sy = is_odd ? v.y : v.w;
        uint32_t rx = __shfl_xor_sync(0xffffffff, sx, 1);
        uint32_t ry = __shfl_xor_sync(0xffffffff, sy, 1);
        uint4 out_v;
        if (!is_odd) {
            out_v = make_uint4(v.x, v.y, rx, ry);
        } else {
            out_v = make_uint4(rx, ry, v.z, v.w);
        }
        *reinterpret_cast<uint4*>(smem + r * SMEM_STRIDE + c8 * 8) = out_v;
    }
}

template <int ROWS, int D_PAD, int SMEM_STRIDE, int NUM_THREADS, bool EXACT_D, bool SWIZZLE = false>
__device__ __forceinline__ void load_tile_g2s(
    __half* __restrict__ smem,
    const __half* __restrict__ gmem,
    int64_t g_stride_n,
    int row_start,
    int max_rows,
    int d_actual,
    int tid
) {
    constexpr int VECS_PER_ROW = D_PAD / 8;
    constexpr int TOTAL_VECS = ROWS * VECS_PER_ROW;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_VECS; idx += NUM_THREADS) {
        int r = idx / VECS_PER_ROW;
        int c8 = idx % VECS_PER_ROW;
        int g_r = row_start + r;
        int col = c8 * 8;
        float4 val;
        if (g_r < max_rows && (EXACT_D || col + 8 <= d_actual)) {
            val = *reinterpret_cast<const float4*>(gmem + (int64_t)g_r * g_stride_n + col);
        } else if (!EXACT_D && g_r < max_rows && col < d_actual) {
            __half tmp[8] = {};
            const __half* src = gmem + (int64_t)g_r * g_stride_n + col;
            for (int j = 0; j < 8 && col + j < d_actual; ++j) tmp[j] = src[j];
            val = *reinterpret_cast<const float4*>(tmp);
        } else {
            val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if constexpr (SWIZZLE) r ^= (r / (ROWS / 2)) * 4;
        // Unpadded D256 stationary K/V rows use an XOR on 16-byte vectors.
        if constexpr (SMEM_STRIDE == D_PAD) col ^= (r & 7) * 8;
        *reinterpret_cast<float4*>(smem + r * SMEM_STRIDE + col) = val;
    }
}

} // namespace v100_fa
