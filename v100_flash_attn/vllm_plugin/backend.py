"""vLLM V1 AttentionBackend descriptor for Tesla V100 (sm_70)."""

from typing import List, Tuple, Type
import torch

from .impl import V100FlashAttentionImpl
from .metadata import V100FlashAttentionMetadata, V100FlashAttentionMetadataBuilder

try:
    from vllm.attention.backends.abstract import AttentionBackend as _BaseBackend
except Exception:
    class _BaseBackend:
        pass


def _resolve_cg_support():
    try:
        from vllm.v1.attention.backends.utils import AttentionCGSupport
        return AttentionCGSupport.FULL_AND_PIECEWISE
    except Exception:
        return "FULL_AND_PIECEWISE"


class V100FlashAttentionBackend(_BaseBackend):
    """Out-of-Tree vLLM V1 backend backed by v100_flash_attn SM_70 kernels."""

    accept_output_buffer: bool = True
    supported_dtypes: List[torch.dtype] = [torch.float16]
    supported_head_sizes: List[int] = [32, 64, 80, 96, 128, 160, 192, 256]
    supported_kv_cache_dtypes: List[str] = [
        "auto",
        "half",
        "fp16",
        "int8",
        "int8_per_token_head",
        "fp8",
        "fp8_e4m3",
    ]
    cudagraph_support = _resolve_cg_support()

    @staticmethod
    def get_name() -> str:
        return "V100_FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> Type[V100FlashAttentionImpl]:
        return V100FlashAttentionImpl

    @staticmethod
    def get_metadata_cls() -> Type[V100FlashAttentionMetadata]:
        return V100FlashAttentionMetadata

    @staticmethod
    def get_builder_cls() -> Type[V100FlashAttentionMetadataBuilder]:
        return V100FlashAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> Tuple[int, ...]:
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_supported_head_sizes() -> List[int]:
        return list(V100FlashAttentionBackend.supported_head_sizes)

    @staticmethod
    def supports_dtype(dtype: torch.dtype) -> bool:
        return dtype == torch.float16

    @staticmethod
    def supports_kv_cache_dtype(kv_cache_dtype: str) -> bool:
        return kv_cache_dtype in V100FlashAttentionBackend.supported_kv_cache_dtypes
