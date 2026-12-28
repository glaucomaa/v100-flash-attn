#include "v100_flash_attn_api.h"

#ifndef V100_FA_BUILD_D256
#define V100_FA_BUILD_D256 1
#endif

namespace v100_fa {

cudaError_t run_flash_attn_fwd_sm70(const FlashAttnFwdParams& p, cudaStream_t stream) {
    if (p.D <= 64)  return run_flash_attn_fwd_d64_sm70(p, stream);
    if (p.D <= 128) return run_flash_attn_fwd_d128_sm70(p, stream);
#if V100_FA_BUILD_D256
    if (p.D <= 256) return run_flash_attn_fwd_d256_sm70(p, stream);
#endif
    return cudaErrorNotSupported;
}

cudaError_t run_flash_decoding_sm70(
    const FlashAttnFwdParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream
) {
    if (p.k_scales != nullptr || p.kv_dtype != int(KVDtype::FP16)) {
        return run_flash_decoding_quant_sm70(p, O_partial, LSE_partial, num_splits, stream);
    }
    return run_flash_decoding_fp16_sm70(p, O_partial, LSE_partial, num_splits, stream, nullptr);
}

cudaError_t run_prepared_decode_sm70(
    const FlashAttnFwdParams& p, float* out, float* lse, int splits,
    cudaStream_t stream, uint32_t* counters) {
    if (p.k_scales != nullptr || p.kv_dtype != int(KVDtype::FP16)) {
        return run_flash_decoding_quant_sm70(p, out, lse, splits, stream);
    }
    return run_flash_decoding_fp16_sm70(p, out, lse, splits, stream, counters);
}

} // namespace v100_fa
