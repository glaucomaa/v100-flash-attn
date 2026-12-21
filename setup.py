import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

cxx_flags = ["-O3", "-std=c++17"]
if os.environ.get("V100_FA_DECODE_SPLITK") == "1":
    cxx_flags.append("-DV100_FA_DECODE_SPLITK=1")
split_bytes = os.environ.get("V100_FA_DECODE_SPLIT_BYTES")
if split_bytes:
    cxx_flags.append(f"-DV100_FA_DECODE_SPLIT_BYTES={int(split_bytes)}ULL")

setup(
    name="v100_flash_attn",
    version="0.2.0",
    description="Volta SM_70 HMMA.884 FlashAttention, FlashDecoding, and deterministic backward",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="v100_flash_attn._C",
            sources=[
                "csrc/torch_binding.cpp",
                "csrc/v100_flash_attn_fwd_api.cu",
                "csrc/v100_flash_attn_bwd_api.cu",
            ],
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": [
                    "-O3",
                    *["-D" + opt for opt in ("V100_FA_WIDE_V", "V100_FA_SEPARATE_KV")
                      if os.environ.get(opt) == "1"],
                    "-std=c++17",
                    "--use_fast_math",
                    "-Xptxas=-v,-warn-spills",
                    "-gencode=arch=compute_70,code=sm_70",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
