#include "v100_flash_attn_api.h"
#include "v100_mla.cuh"

namespace v100_fa {

cudaError_t run_mla_prefill_sm70(const MLAPrefillParams& p, cudaStream_t stream) {
    if (p.D_qk != 192 || p.D_v != 128) return cudaErrorNotSupported;
    const int num_q_blks = (p.N_q + 63) / 64;
    if (num_q_blks <= 0 || p.B <= 0 || p.H_q <= 0) return cudaSuccess;
    dim3 grid(num_q_blks, p.B * p.H_q, 1);
    if (p.is_causal) {
        flash_attn_mla_prefill_192_128_sm70_kernel<true><<<grid, 128, 0, stream>>>(p);
    } else {
        flash_attn_mla_prefill_192_128_sm70_kernel<false><<<grid, 128, 0, stream>>>(p);
    }
    return cudaGetLastError();
}

cudaError_t run_mla_decode_sm70(
    const MLADecodeParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream
) {
    if (p.D_nope != 512 || p.D_pe != 64) return cudaErrorNotSupported;
    if (p.B <= 0 || p.H_q <= 0) return cudaSuccess;
    if (num_splits < 1) num_splits = 1;
    if (num_splits > 1 && (O_partial == nullptr || LSE_partial == nullptr)) {
        return cudaErrorInvalidValue;
    }
    const int num_head_groups = (p.H_q + 15) / 16;
    dim3 grid(num_splits, num_head_groups, p.B);
    flash_decoding_mla_576_512_sm70_kernel<<<grid, 128, 0, stream>>>(p, O_partial, LSE_partial, num_splits);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (num_splits > 1) {
        flash_decoding_mla_combine_kernel<<<p.B * p.H_q, 128, 0, stream>>>(p, O_partial, LSE_partial, num_splits);
        err = cudaGetLastError();
    }
    return err;
}

} // namespace v100_fa
