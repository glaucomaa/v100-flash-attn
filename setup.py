import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Default to Volta SM_70 when the user has not explicitly overridden TORCH_CUDA_ARCH_LIST.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")

build_bwd  = os.environ.get("V100_FA_BUILD_BWD", "1") != "0"
build_d256 = os.environ.get("V100_FA_BUILD_D256", "1") != "0"
build_mla  = os.environ.get("V100_FA_BUILD_MLA", "1") != "0"

cxx_flags = [
    "-O3",
    "-std=c++17",
    f"-DV100_FA_BUILD_BWD={1 if build_bwd else 0}",
    f"-DV100_FA_BUILD_D256={1 if build_d256 else 0}",
    f"-DV100_FA_BUILD_MLA={1 if build_mla else 0}",
]
if os.environ.get("V100_FA_DECODE_SPLITK") == "1":
    cxx_flags.append("-DV100_FA_DECODE_SPLITK=1")
split_bytes = os.environ.get("V100_FA_DECODE_SPLIT_BYTES")
if split_bytes:
    cxx_flags.append(f"-DV100_FA_DECODE_SPLIT_BYTES={int(split_bytes)}ULL")

nvcc_flags = [
    "-O3",
    *["-D" + opt for opt in ("V100_FA_WIDE_V", "V100_FA_SEPARATE_KV") if os.environ.get(opt) == "1"],
    f"-DV100_FA_BUILD_BWD={1 if build_bwd else 0}",
    f"-DV100_FA_BUILD_D256={1 if build_d256 else 0}",
    f"-DV100_FA_BUILD_MLA={1 if build_mla else 0}",
    "-std=c++17",
    "--use_fast_math",
    "-Xptxas=-v,-warn-spills",
    "-gencode=arch=compute_70,code=sm_70",
]

sources = [
    "csrc/torch_binding.cpp",
    "csrc/v100_flash_attn_fwd_api.cu",
    "csrc/fwd_d64.cu",
    "csrc/fwd_d128.cu",
    "csrc/decode_fp16.cu",
    "csrc/decode_quant.cu",
]
if build_d256:
    sources.append("csrc/fwd_d256.cu")
if build_mla:
    sources.append("csrc/mla.cu")
if build_bwd:
    sources.extend([
        "csrc/v100_flash_attn_bwd_api.cu",
        "csrc/bwd_d64.cu",
        "csrc/bwd_d128.cu",
    ])
    if build_d256:
        sources.append("csrc/bwd_d256.cu")

setup(
    name="v100_flash_attn",
    version="0.3.0",
    description="Volta SM_70 HMMA.884 FlashAttention, FlashDecoding, MLA, quantized KV-cache, and deterministic backward",
    packages=find_packages(),
    entry_points={
        "vllm.general_plugins": [
            "v100_flash_attn = v100_flash_attn.vllm_plugin:register",
        ],
    },
    ext_modules=[
        CUDAExtension(
            name="v100_flash_attn._C",
            sources=sources,
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
