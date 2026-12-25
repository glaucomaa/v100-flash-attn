#include "v100_flash_attn_api.h"
#include <cassert>
#ifndef CUDA_KERNEL_ASSERT
#define CUDA_KERNEL_ASSERT(cond) assert(cond)
#endif
#include "v100_flash_attn_fwd.cuh"
#include "v100_flash_decoding.cuh"

namespace v100_fa {

cudaError_t run_flash_attn_fwd_sm70(const FlashAttnFwdParams& p, cudaStream_t stream) {
    return launch_flash_attn_fwd_sm70(p, stream);
}

cudaError_t run_varlen_graph_prep_sm70(
    const int32_t* cu_seqlens_q,
    const int32_t* num_seqs,
    int32_t* cu_m_blocks_out,
    int32_t* total_tiles_out,
    uint32_t* tile_counters,
    int num_layers,
    int max_batch_size,
    int num_heads,
    int block_m,
    cudaStream_t stream
) {
    return launch_varlen_graph_prep_sm70(
        cu_seqlens_q, num_seqs, cu_m_blocks_out, total_tiles_out, tile_counters,
        num_layers, max_batch_size, num_heads, block_m, stream
    );
}

cudaError_t run_flash_decoding_sm70(
    const FlashAttnFwdParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream
) {
    return launch_flash_decoding_sm70(p, O_partial, LSE_partial, num_splits, stream);
}

cudaError_t run_prepared_decode_sm70(
    const FlashAttnFwdParams& p, float* out, float* lse, int splits,
    cudaStream_t stream, uint32_t* counters) {
    return launch_flash_decoding_sm70(p, out, lse, splits, stream, counters);
}

int get_flash_decoding_splits(int B, int H_q, int N_q, int N_kv) {
    return compute_flash_decoding_splits(B, H_q, N_q, N_kv);
}

int get_flash_decoding_splits(const FlashAttnFwdParams& p, int available) {
    return choose_decode_splits(p, available);
}

cudaError_t decode_append_one(const FlashAttnFwdParams& p, const CacheAppendParams& a,
                             cudaStream_t stream) {
    dim3 grid(1, p.B * p.H_q);
    auto launch = [&](auto tag) {
        constexpr int D = decltype(tag)::value;
        auto run = [&](const auto& args) {
            using Payload = std::decay_t<decltype(args)>;
            auto fn = p.block_table
                ? flash_decoding_gqa_splitk_kernel<D,1,true,128,8,true,Payload,AppendOneArgs>
                : flash_decoding_gqa_splitk_kernel<D,1,false,128,8,true,Payload,AppendOneArgs>;
            fn<<<grid,128,0,stream>>>(args,nullptr,nullptr,1,AppendOneArgs(a));
        };
        if (PackedFwdArgs::supports(p)) run(PackedFwdArgs(p));
        else run(p);
        return cudaGetLastError();
    };
    if (p.D == 64) return launch(std::integral_constant<int, 64>{});
    if (p.D == 128) return launch(std::integral_constant<int, 128>{});
    return cudaErrorNotSupported;
}

__global__ void append_cache_kernel(CacheAppendParams p) {
    int b = blockIdx.y, token = blockIdx.x;
    int start = p.lengths[b];
    // Invalid input must never index the page table or write beyond capacity.
    CUDA_KERNEL_ASSERT(start >= 0 && start <= p.capacity - p.count);
    int pos = start + token;
    int page = p.table ? p.table[int64_t(b) * (p.capacity / p.page_size) + pos / p.page_size] : b;
    int offset = p.table ? pos % p.page_size : pos;
    CUDA_KERNEL_ASSERT(page >= 0 && page < p.pages);
    if (!threadIdx.x && !token) p.updated[b] = start + p.count;
    for (int i = threadIdx.x; i < p.heads * p.dim; i += blockDim.x) {
        int h = i / p.dim, d = i % p.dim;
        p.kc[page*p.kc_stride[0] + offset*p.kc_stride[1] + h*p.kc_stride[2] + d] =
            p.k[b*p.k_stride[0] + token*p.k_stride[1] + h*p.k_stride[2] + d];
        p.vc[page*p.vc_stride[0] + offset*p.vc_stride[1] + h*p.vc_stride[2] + d] =
            p.v[b*p.v_stride[0] + token*p.v_stride[1] + h*p.v_stride[2] + d];
    }
}

cudaError_t append_cache(const CacheAppendParams& p, cudaStream_t stream) {
    append_cache_kernel<<<dim3(p.count,p.batches),128,0,stream>>>(p);
    return cudaGetLastError();
}

} // namespace v100_fa
