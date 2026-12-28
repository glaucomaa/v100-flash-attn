"""vLLM V1 AttentionBackend descriptor for Tesla V100 (sm_70)."""

from typing import List, Tuple, Type
import torch

from .impl import V100FlashAttentionImpl
from .metadata import V100FlashAttentionMetadata, V100FlashAttentionMetadataBuilder

try:
    from vllm.v1.attention.backend import (
        AttentionBackend as _BaseBackend,
        AttentionCGSupport as _AttentionCGSupport,
    )
except Exception:
    try:
        from vllm.attention.backends.abstract import AttentionBackend as _BaseBackend
    except Exception:
        class _BaseBackend:
            pass
    _AttentionCGSupport = None


def _resolve_cg_support():
    if _AttentionCGSupport is not None:
        if hasattr(_AttentionCGSupport, "ALWAYS"):
            return _AttentionCGSupport.ALWAYS
        if hasattr(_AttentionCGSupport, "FULL_AND_PIECEWISE"):
            return _AttentionCGSupport.FULL_AND_PIECEWISE
    return "ALWAYS"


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
        cache_dtype_str: str = "auto",
    ) -> Tuple[int, ...]:
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_supported_head_sizes() -> List[int]:
        return list(V100FlashAttentionBackend.supported_head_sizes)

    @classmethod
    def supports_dtype(cls, dtype: torch.dtype) -> bool:
        return dtype == torch.float16

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: str) -> bool:
        return kv_cache_dtype in cls.supported_kv_cache_dtypes

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        try:
            major = capability[0] if isinstance(capability, tuple) else getattr(capability, "major", 7)
            return int(major) == 7
        except Exception:
            return True
