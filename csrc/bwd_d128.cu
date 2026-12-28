#include "v100_flash_attn_api.h"
#include "v100_flash_attn_bwd.cuh"

namespace v100_fa {

cudaError_t run_flash_attn_bwd_d128_sm70(const FlashAttnBwdParams& p, bool has_feat, cudaStream_t stream) {
    return launch_flash_attn_bwd_d128_sm70(p, has_feat, stream);
}

cudaError_t run_fused_bwd_d128_sm70(const FlashAttnBwdParams& p, cudaStream_t stream) {
    return launch_fused_prefix<128>(p, stream);
}

} // namespace v100_fa
