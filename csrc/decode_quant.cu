#define V100_FA_NO_HMMA_DECODE 1
#include "v100_flash_attn_api.h"
#include <cassert>
#ifndef CUDA_KERNEL_ASSERT
#define CUDA_KERNEL_ASSERT(cond) assert(cond)
#endif
#include "v100_flash_decoding.cuh"

namespace v100_fa {

cudaError_t run_flash_decoding_quant_sm70(
    const FlashAttnFwdParams& p,
    float* O_partial,
    float* LSE_partial,
    int num_splits,
    cudaStream_t stream
) {
    return launch_flash_decoding_quant_sm70(p, O_partial, LSE_partial, num_splits, stream);
}

} // namespace v100_fa
