"""Drop-in flash_attn v2.x compatible API for Volta SM_70 (V100)."""

from typing import Optional, Tuple, Union
import torch

from . import ops


def _check_fp16_cuda(*tensors: Optional[torch.Tensor], allow_quant_kv: bool = False) -> None:
    for idx, t in enumerate(tensors):
        if t is None:
            continue
        if not t.is_cuda:
            raise ValueError("v100_flash_attn requires CUDA tensors on Tesla V100 (sm_70).")
        if t.dtype == torch.bfloat16:
            raise TypeError(
                "v100_flash_attn does not support bfloat16 on Volta SM_70 (Tesla V100 lacks native BF16 Tensor Cores). "
                "Convert inputs to torch.float16 (e.g. dtype=torch.float16 / --dtype half)."
            )
        if allow_quant_kv and idx > 0 and t.dtype in (torch.int8, torch.uint8, getattr(torch, "float8_e4m3fn", None)):
            continue
        if t.dtype != torch.float16:
            raise TypeError(
                f"v100_flash_attn expects torch.float16 inputs, got {t.dtype}. "
                "Convert inputs to torch.float16."
            )


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    _check_fp16_cuda(q, k, v)
    return ops.flash_attn_func(
        q, k, v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        s_aux=s_aux,
        prefix_lens=prefix_lens,
    )


def flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    """Zero-copy view wrapper for qkv of shape [B, N, 3, H, D]."""
    _check_fp16_cuda(qkv)
    if qkv.ndim != 5 or qkv.size(2) != 3:
        raise ValueError(f"Expected qkv shape [B, N, 3, H, D], got {tuple(qkv.shape)}")
    return ops.flash_attn_func(
        qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2],
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        s_aux=s_aux,
        prefix_lens=prefix_lens,
    )


def flash_attn_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    """Zero-copy view wrapper for q [B, N_q, H_q, D] and kv [B, N_k, 2, H_kv, D]."""
    _check_fp16_cuda(q, kv)
    if kv.ndim != 5 or kv.size(2) != 2:
        raise ValueError(f"Expected kv shape [B, N_k, 2, H_kv, D], got {tuple(kv.shape)}")
    return ops.flash_attn_func(
        q, kv[:, :, 0], kv[:, :, 1],
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        s_aux=s_aux,
        prefix_lens=prefix_lens,
    )


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor],
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    _check_fp16_cuda(q, k, v, allow_quant_kv=(block_table is not None))
    return ops.flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        block_table=block_table,
        seqused_k=seqused_k,
        k_scale=k_scale,
        v_scale=v_scale,
        s_aux=s_aux,
        prefix_lens=prefix_lens,
    )


def flash_attn_varlen_qkvpacked_func(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    """Zero-copy view wrapper for varlen qkv of shape [total, 3, H, D]."""
    _check_fp16_cuda(qkv)
    if qkv.ndim != 4 or qkv.size(1) != 3:
        raise ValueError(f"Expected qkv shape [total, 3, H, D], got {tuple(qkv.shape)}")
    return ops.flash_attn_varlen_func(
        qkv[:, 0], qkv[:, 1], qkv[:, 2],
        cu_seqlens, cu_seqlens,
        max_seqlen, max_seqlen,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        s_aux=s_aux,
        prefix_lens=prefix_lens,
    )


def flash_attn_varlen_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    """Zero-copy view wrapper for varlen q [total_q, H_q, D] and kv [total_k, 2, H_kv, D]."""
    _check_fp16_cuda(q, kv)
    if kv.ndim != 4 or kv.size(1) != 2:
        raise ValueError(f"Expected kv shape [total_k, 2, H_kv, D], got {tuple(kv.shape)}")
    return ops.flash_attn_varlen_func(
        q, kv[:, 0], kv[:, 1],
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        s_aux=s_aux,
        prefix_lens=prefix_lens,
    )


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    alibi_slopes: Optional[torch.Tensor] = None,
    num_splits: int = 0,
    return_softmax_lse: bool = False,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    if rotary_cos is not None or rotary_sin is not None:
        raise NotImplementedError("In-kernel rotary embedding is not supported; apply RoPE before calling.")
    if cache_batch_idx is not None or cache_leftpad is not None:
        raise NotImplementedError("cache_batch_idx and cache_leftpad are not supported.")
    _check_fp16_cuda(q, k_cache, v_cache, allow_quant_kv=(block_table is not None))
    return ops.flash_attn_with_kvcache(
        q, k_cache, v_cache,
        k=k, v=v,
        cache_seqlens=cache_seqlens,
        block_table=block_table,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        num_splits=num_splits,
        return_softmax_lse=return_softmax_lse,
        k_scale=k_scale,
        v_scale=v_scale,
        s_aux=s_aux,
        prefix_lens=prefix_lens,
    )


__all__ = [
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_kvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_attn_with_kvcache",
]
