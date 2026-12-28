#include "v100_flash_attn_api.h"
#include "v100_dense_bwd.cuh"

#ifndef V100_FA_BUILD_D256
#define V100_FA_BUILD_D256 1
#endif

namespace v100_fa {

cudaError_t run_flash_attn_bwd_sm70(const FlashAttnBwdParams& p, cudaStream_t stream) {
    const bool has_feat = (p.window_size_left >= 0) ||
                          (!p.is_causal && p.window_size_right >= 0) ||
                          (p.softcap > 0.0f) ||
                          (p.alibi_slopes != nullptr) ||
                          (p.dropout_p > 0.0f);

    if (!has_feat && dense_bwd::eligible(p)) return dense_bwd::launch(p, stream);
    if (p.D <= 64)  return run_flash_attn_bwd_d64_sm70(p, has_feat, stream);
    if (p.D <= 128) return run_flash_attn_bwd_d128_sm70(p, has_feat, stream);
#if V100_FA_BUILD_D256
    if (p.D == 256) return run_flash_attn_bwd_d256_sm70(p, has_feat, stream);
#endif
    return cudaErrorNotSupported;
}

cudaError_t run_fused_bwd_sm70(const FlashAttnBwdParams& p, cudaStream_t stream) {
    if (!p.cu_seqlens_q && !p.cu_seqlens_k && !p.alibi_slopes && !p.dropout_p &&
        !p.softcap && p.window_size_left < 0 && (p.is_causal || p.window_size_right < 0) &&
        p.N_kv > 64 && p.B >= 3 && p.dq_stride_b == int64_t(p.H_q)*p.N_q*p.D &&
        ((p.dq_stride_h == p.D && p.dq_stride_n == int64_t(p.H_q)*p.D) ||
         (p.dq_stride_n == p.D && p.dq_stride_h == int64_t(p.N_q)*p.D))) {
        if (p.D == 64)  return run_fused_bwd_d64_sm70(p, stream);
        if (p.D == 128) return run_fused_bwd_d128_sm70(p, stream);
    }
    return run_flash_attn_bwd_sm70(p, stream);
}

} // namespace v100_fa
