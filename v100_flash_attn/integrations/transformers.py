"""HuggingFace transformers AttentionInterface integration for V100 SM_70."""

from typing import Optional, Tuple
import torch
import torch.nn.functional as F

from .. import ops


def _unpad_2d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Unpad BSHD tensors using a 2D [B, N_k] boolean/0-1 padding mask."""
    B, N_q, H_q, D = q.shape
    _, N_k, H_kv, _ = k.shape
    mask_bool = attention_mask.to(torch.bool)
    seqlens_k = mask_bool.sum(dim=-1, dtype=torch.int32)
    indices_k = torch.nonzero(mask_bool.flatten(), as_tuple=False).flatten()
    max_seqlen_k = int(seqlens_k.max().item())
    cu_seqlens_k = F.pad(torch.cumsum(seqlens_k, dim=0, dtype=torch.int32), (1, 0))
    k_unpad = k.reshape(B * N_k, H_kv, D)[indices_k]
    v_unpad = v.reshape(B * N_k, H_kv, D)[indices_k]

    if N_q == N_k:
        indices_q = indices_k
        cu_seqlens_q = cu_seqlens_k
        max_seqlen_q = max_seqlen_k
        q_unpad = q.reshape(B * N_q, H_q, D)[indices_q]
    elif N_q == 1:
        indices_q = torch.arange(B, device=q.device, dtype=torch.long)
        cu_seqlens_q = torch.arange(B + 1, device=q.device, dtype=torch.int32)
        max_seqlen_q = 1
        q_unpad = q.reshape(B, H_q, D)
    else:
        mask_q = mask_bool[:, -N_q:]
        seqlens_q = mask_q.sum(dim=-1, dtype=torch.int32)
        indices_q = torch.nonzero(mask_q.flatten(), as_tuple=False).flatten()
        max_seqlen_q = int(seqlens_q.max().item())
        cu_seqlens_q = F.pad(torch.cumsum(seqlens_q, dim=0, dtype=torch.int32), (1, 0))
        q_unpad = q.reshape(B * N_q, H_q, D)[indices_q]

    return q_unpad, k_unpad, v_unpad, indices_q, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k


def v100_transformers_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: Optional[float] = None,
    dropout: float = 0.0,
    sliding_window: Optional[int] = None,
    softcap: Optional[float] = None,
    s_aux: Optional[torch.Tensor] = None,
    is_causal: Optional[bool] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """AttentionInterface-compatible forward for HF transformers (inputs BHSD, output BSHD)."""
    B, H_q, N_q, D = query.shape
    H_kv = key.size(1)
    N_k = key.size(2)
    causal = getattr(module, "is_causal", True) if is_causal is None else bool(is_causal)
    if N_q == 1 and causal:
        causal = False
    win = (int(sliding_window), 0) if (sliding_window is not None and sliding_window > 0) else (-1, -1)
    sc = float(softcap) if softcap is not None else 0.0

    can_use_v100 = (
        query.is_cuda
        and query.dtype == key.dtype == value.dtype == torch.float16
        and ops._is_supported_dim(D)
        and H_kv > 0
        and (H_q % H_kv == 0)
    )

    if can_use_v100 and attention_mask is None:
        q_bshd = query.transpose(1, 2)
        k_bshd = key.transpose(1, 2)
        v_bshd = value.transpose(1, 2)
        out = ops.flash_attn_func(
            q_bshd, k_bshd, v_bshd,
            dropout_p=dropout if module.training else 0.0,
            softmax_scale=scaling,
            causal=causal,
            window_size=win,
            softcap=sc,
            s_aux=s_aux,
        )
        return out, None

    if can_use_v100 and attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, N_k):
        q_bshd = query.transpose(1, 2).contiguous()
        k_bshd = key.transpose(1, 2).contiguous()
        v_bshd = value.transpose(1, 2).contiguous()
        q_u, k_u, v_u, idx_q, cu_q, cu_k, max_q, max_k = _unpad_2d(q_bshd, k_bshd, v_bshd, attention_mask)
        out_u = ops.flash_attn_varlen_func(
            q_u, k_u, v_u, cu_q, cu_k, max_q, max_k,
            dropout_p=dropout if module.training else 0.0,
            softmax_scale=scaling,
            causal=causal,
            window_size=win,
            softcap=sc,
            s_aux=s_aux,
        )
        out = torch.zeros((B * N_q, H_q, D), dtype=out_u.dtype, device=out_u.device)
        out[idx_q] = out_u
        return out.view(B, N_q, H_q, D), None

    # Safe fallback for arbitrary 4D float masks or non-FP16 dtypes.
    if H_q != H_kv:
        rep = H_q // H_kv
        key = key.repeat_interleave(rep, dim=1)
        value = value.repeat_interleave(rep, dim=1)
    out_bhsd = F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=attention_mask,
        dropout_p=dropout if module.training else 0.0,
        is_causal=causal and attention_mask is None,
        scale=scaling,
    )
    return out_bhsd.transpose(1, 2).contiguous(), None


def register_transformers(name: str = "v100_attn") -> None:
    """Register v100_flash_attn in HuggingFace transformers AttentionInterface.

    Note: transformers 5.x treats any name containing "flash" as a HuggingFace Hub kernel
    repo, so the default registered name is "v100_attn".
    """
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ALL_ATTENTION_FUNCTIONS.register(name, v100_transformers_attention)
        return
    except ImportError:
        pass
    try:
        from transformers import AttentionInterface
    except ImportError as exc:
        raise ImportError(
            "transformers >= 4.48 with AttentionInterface is required for register_transformers()."
        ) from exc
    AttentionInterface.register(name, v100_transformers_attention)
