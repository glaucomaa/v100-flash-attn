#include "v100_flash_attn_api.h"
#include "v100_flash_attn_bwd.cuh"

namespace v100_fa {

cudaError_t run_flash_attn_bwd_sm70(const FlashAttnBwdParams& p, cudaStream_t stream) {
    return launch_flash_attn_bwd_sm70(p, stream);
}

cudaError_t run_fused_bwd_sm70(const FlashAttnBwdParams& p, cudaStream_t stream) {
    if (!p.cu_seqlens_q && !p.cu_seqlens_k && !p.alibi_slopes && !p.dropout_p &&
        !p.softcap && p.window_size_left < 0 && (p.is_causal || p.window_size_right < 0) &&
        p.N_kv > 64 && p.B >= 3 && p.dq_stride_b == int64_t(p.H_q)*p.N_q*p.D &&
        ((p.dq_stride_h == p.D && p.dq_stride_n == int64_t(p.H_q)*p.D) ||
         (p.dq_stride_n == p.D && p.dq_stride_h == int64_t(p.N_q)*p.D))) {
        if (p.D == 64) return launch_fused_prefix<64>(p, stream);
        if (p.D == 128) return launch_fused_prefix<128>(p, stream);
    }
    return launch_flash_attn_bwd_sm70(p, stream);
}

} // namespace v100_fa
