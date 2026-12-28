#include "v100_flash_attn_api.h"
#include "v100_flash_attn_fwd.cuh"

namespace v100_fa {

cudaError_t run_flash_attn_fwd_d128_sm70(const FlashAttnFwdParams& p, cudaStream_t stream) {
    return launch_flash_attn_fwd_d128_sm70(p, stream);
}

} // namespace v100_fa
