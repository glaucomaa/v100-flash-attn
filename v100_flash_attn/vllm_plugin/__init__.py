"""Out-of-Tree (OOT) vLLM V1 attention backend plugin for Tesla V100 (sm_70)."""

import logging
from .backend import V100FlashAttentionBackend
from .metadata import V100FlashAttentionMetadata, V100FlashAttentionMetadataBuilder
from .impl import V100FlashAttentionImpl

logger = logging.getLogger(__name__)


def register() -> None:
    """Entry point for vLLM `vllm.general_plugins` auto-registration."""
    try:
        from vllm.v1.attention.backends.registry import (
            AttentionBackendEnum,
            register_backend,
        )
        register_backend(
            AttentionBackendEnum.CUSTOM,
            "v100_flash_attn.vllm_plugin.backend.V100FlashAttentionBackend",
        )
        logger.info("Registered V100FlashAttentionBackend via vLLM V1 registry.")
        return
    except Exception:
        pass

    try:
        import vllm.attention.selector as selector
        if hasattr(selector, "register_backend"):
            selector.register_backend("V100_FLASH_ATTN", V100FlashAttentionBackend)
            logger.info("Registered V100FlashAttentionBackend via vLLM selector.")
    except Exception:
        pass


__all__ = [
    "register",
    "V100FlashAttentionBackend",
    "V100FlashAttentionMetadata",
    "V100FlashAttentionMetadataBuilder",
    "V100FlashAttentionImpl",
]
