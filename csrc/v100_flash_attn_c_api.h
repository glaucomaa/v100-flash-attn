#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Zero-PyTorch, Zero-Python C ABI for embedding v100_flash_attn (SM_70)
// directly into C/C++/Rust inference engines (llama.cpp, custom runtimes, etc.).
// Returns cudaError_t as int32_t (0 == cudaSuccess).

int32_t v100_fa_fwd_fp16(
    const void* q,          // [B, N_q, H_q, D] FP16 (BSHD)
    const void* k,          // [B, N_kv, H_kv, D] FP16 (BSHD)
    const void* v,          // [B, N_kv, H_kv, D] FP16 (BSHD)
    void* out,              // [B, N_q, H_q, D] FP16 (BSHD)
    int32_t B,
    int32_t N_q,
    int32_t N_kv,
    int32_t H_q,
    int32_t H_kv,
    int32_t D,
    float softmax_scale,
    bool is_causal,
    void* cuda_stream       // cudaStream_t (nullptr for default stream)
);

int32_t v100_fa_decode_paged_fp16(
    const void* q,                // [B, H_q, D] FP16
    const void* k_cache,          // [num_blocks, block_size, H_kv, D] FP16
    const void* v_cache,          // [num_blocks, block_size, H_kv, D] FP16
    const int32_t* block_table,   // [B, max_blocks_per_seq] INT32
    const int32_t* seq_lens,      // [B] INT32
    void* out,                    // [B, H_q, D] FP16
    void* workspace,              // Caller-owned scratch (nullptr => 0 B single-split mode)
    size_t workspace_bytes,
    int32_t B,
    int32_t max_kv_len,
    int32_t max_blocks_per_seq,
    int32_t H_q,
    int32_t H_kv,
    int32_t D,
    int32_t block_size,
    float softmax_scale,
    bool is_causal,
    void* cuda_stream             // cudaStream_t
);

// Optional fixed-buffer decode for D=128/256 and GQA groups of 4 or 8.
// Create once outside graph capture. Update Q, the cache, the page table
// and sequence lengths in place. Keep all addresses, dimensions and the
// stream fixed. Give each live plan exclusive use of its workspace.
// Calls enqueue on the creation stream and can be captured in a CUDA graph.
// Destroy frees only host state. Keep device buffers alive until all queued
// calls (including graph replays) have completed.
typedef struct v100_fa_decode_plan v100_fa_decode_plan;

int32_t v100_fa_decode_plan_create_fp16(
    v100_fa_decode_plan** plan,
    const void* q, const void* k_cache, const void* v_cache,
    const int32_t* block_table, const int32_t* seq_lens, void* out,
    void* workspace, size_t workspace_bytes,
    int32_t B, int32_t max_kv_len, int32_t max_blocks_per_seq,
    int32_t H_q, int32_t H_kv, int32_t D, int32_t block_size,
    float softmax_scale, bool is_causal, void* cuda_stream
);
int32_t v100_fa_decode_plan_run(const v100_fa_decode_plan* plan);
void v100_fa_decode_plan_destroy(v100_fa_decode_plan* plan);

#ifdef __cplusplus
}
#endif
