"""SM_70 FP16 attention backend: SDPA (BHSD), FA2/3 (BSHD/THD/KV-cache), xFormers (BMHK)."""

from contextlib import contextmanager
import os
import random
from typing import Any, Optional, Tuple, Union
import torch
import torch.nn.functional as F

from . import _C

_ORIG_SDPA = F.scaled_dot_product_attention


class LowerTriangularMask:
    """Lightweight drop-in compatible with xformers.ops.LowerTriangularMask."""
    pass


def _is_supported_dim(D: int) -> bool:
    return (
        D in (32, 64, 128, 256)
        or (64 < D < 128 and (D % 8 == 0))
        or (128 < D < 256 and (D % 8 == 0))
    )


def _is_v100_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout_bshd: bool,
    has_mask: bool = False,
) -> bool:
    if has_mask:
        return False
    if q.is_nested or k.is_nested or v.is_nested:
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return False
    if q.dtype != torch.float16 or k.dtype != torch.float16 or v.dtype != torch.float16:
        return False
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return False
    if q.numel() == 0 or k.numel() == 0 or v.numel() == 0:
        return False
    if q.device != k.device or q.device != v.device or k.shape != v.shape:
        return False
    if q.size(0) != k.size(0) or q.size(0) != v.size(0):
        return False
    if q.size(3) != k.size(3) or q.size(3) != v.size(3):
        return False
    if q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1:
        return False
    D = q.size(3)
    if not _is_supported_dim(D):
        return False
    H_q = q.size(2) if layout_bshd else q.size(1)
    H_kv = k.size(2) if layout_bshd else k.size(1)
    if H_kv <= 0 or (H_q % H_kv) != 0:
        return False
    return True


def _is_compiling() -> bool:
    return hasattr(torch, "compiler") and torch.compiler.is_compiling()


def _dense_training(q, k, v, sequence_axis):
    return (not _is_compiling()
            and q.size(sequence_axis) >= 512 and q.size(sequence_axis) % 64 == 0
            and q.shape == k.shape == v.shape and torch.is_grad_enabled()
            and os.getenv("V100_FA_FUSED_BWD") != "1")


# Autograd wrappers (SM_70 HMMA.884 forward + deterministic backward).
class _V100FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float,
        is_causal: bool,
        layout_bshd: bool,
        window_size_left: int,
        window_size_right: int,
        softcap: float,
        alibi_slopes: Optional[torch.Tensor],
        dropout_p: float,
        return_lse: bool,
        num_splits: int,
        deterministic: bool,
    ):
        # LSE is auxiliary. Avoid allocating a zero gradient the size of LSE.
        ctx.set_materialize_grads(False)
        need_lse = return_lse or q.requires_grad or k.requires_grad or v.requires_grad
        seed = random.getrandbits(63) if dropout_p > 0.0 else 0
        offset = 0
        out, lse = _C.fwd(
            q, k, v,
            softmax_scale, is_causal, layout_bshd,
            window_size_left, window_size_right, softcap,
            alibi_slopes, dropout_p, seed, offset,
            need_lse, num_splits,
        )
        if q.requires_grad or k.requires_grad or v.requires_grad:
            ctx.save_for_backward(q, k, v, out, lse, alibi_slopes if alibi_slopes is not None else torch.empty(0))
            ctx.has_alibi = alibi_slopes is not None
            ctx.softmax_scale = softmax_scale
            ctx.is_causal = is_causal
            ctx.layout_bshd = layout_bshd
            ctx.deterministic = deterministic
            # For tails outside dense_bwd, the optional CUTLASS path
            # requires LSE rows padded to a multiple of 32.
            ctx.use_sdpa_bwd = (
                not layout_bshd and q.size(-1) in (96, 256) and q.shape == k.shape == v.shape
                and q.size(-2) >= 512 and q.size(-2) % 64 == 32
                # The SM70 D96 backward assumes a packed BSHD output.
                and (q.size(-1) == 256 or out.transpose(1, 2).is_contiguous())
                and not dropout_p and not softcap and alibi_slopes is None
                and window_size_left == window_size_right == -1
                and not deterministic and not torch.are_deterministic_algorithms_enabled()
                and torch.backends.cuda.mem_efficient_sdp_enabled()
                and torch.__version__.split("+")[0] == "2.7.1"
                and hasattr(torch.ops.aten, "_scaled_dot_product_efficient_attention_backward")
            )
            ctx.window_size_left = window_size_left
            ctx.window_size_right = window_size_right
            ctx.softcap = softcap
            ctx.dropout_p = dropout_p
            ctx.seed = seed
            ctx.offset = offset
        return out, lse

    @staticmethod
    def backward(ctx, dout, _dlse):
        if dout is None:
            return (None,) * 14
        q, k, v, out, lse, alibi_saved = ctx.saved_tensors
        alibi_slopes = alibi_saved if ctx.has_alibi else None
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        if ctx.use_sdpa_bwd and not torch.are_deterministic_algorithms_enabled():
            # With dropout disabled these CPU scalars are unused by CUTLASS.
            zero = torch.zeros((), device="cpu", dtype=torch.int64)
            grads = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
                dout, q, k, v, None, out, lse, zero, zero, 0.0,
                [*ctx.needs_input_grad[:3], False], ctx.is_causal,
                scale=ctx.softmax_scale if ctx.softmax_scale > 0 else None,
            )
            return tuple(grads[:3]) + (None,) * 11
        use_fused = (not ctx.deterministic and not torch.are_deterministic_algorithms_enabled()
                     and os.getenv("V100_FA_FUSED_BWD") == "1")
        bwd = _C.bwd_fused if use_fused else _C.bwd
        dq, dk, dv = bwd(
            dout, q, k, v, out, lse,
            ctx.softmax_scale, ctx.is_causal, ctx.layout_bshd,
            ctx.window_size_left, ctx.window_size_right, ctx.softcap,
            alibi_slopes, ctx.dropout_p, ctx.seed, ctx.offset,
        )
        return (dq, dk, dv) + (None,) * 11


class _V100FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float,
        is_causal: bool,
        window_size_left: int,
        window_size_right: int,
        softcap: float,
        alibi_slopes: Optional[torch.Tensor],
        dropout_p: float,
        return_lse: bool,
    ):
        # LSE is auxiliary. Avoid allocating a zero gradient the size of LSE.
        ctx.set_materialize_grads(False)
        need_lse = return_lse or q.requires_grad or k.requires_grad or v.requires_grad
        seed = random.getrandbits(63) if dropout_p > 0.0 else 0
        offset = 0
        out, lse = _C.varlen_fwd(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            softmax_scale, is_causal,
            window_size_left, window_size_right, softcap,
            alibi_slopes, dropout_p, seed, offset,
            need_lse,
        )
        if q.requires_grad or k.requires_grad or v.requires_grad:
            ctx.save_for_backward(
                q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k,
                alibi_slopes if alibi_slopes is not None else torch.empty(0),
            )
            ctx.has_alibi = alibi_slopes is not None
            ctx.max_seqlen_q = max_seqlen_q
            ctx.max_seqlen_k = max_seqlen_k
            ctx.softmax_scale = softmax_scale
            ctx.is_causal = is_causal
            ctx.window_size_left = window_size_left
            ctx.window_size_right = window_size_right
            ctx.softcap = softcap
            ctx.dropout_p = dropout_p
            ctx.seed = seed
            ctx.offset = offset
        return out, lse

    @staticmethod
    def backward(ctx, dout, _dlse):
        if dout is None:
            return (None,) * 15
        q, k, v, out, lse, cu_q, cu_k, alibi_saved = ctx.saved_tensors
        alibi_slopes = alibi_saved if ctx.has_alibi else None
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        dq, dk, dv = _C.varlen_bwd(
            dout, q, k, v, out, lse,
            cu_q, cu_k, ctx.max_seqlen_q, ctx.max_seqlen_k,
            ctx.softmax_scale, ctx.is_causal,
            ctx.window_size_left, ctx.window_size_right, ctx.softcap,
            alibi_slopes, ctx.dropout_p, ctx.seed, ctx.offset,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None


# PyTorch SDPA drop-in (BHSD).
def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    # Preserve the selected PyTorch backend's own warnings in warn-only mode.
    if (torch.is_deterministic_algorithms_warn_only_enabled() and torch.is_grad_enabled()
            and (query.requires_grad or key.requires_grad or value.requires_grad)):
        return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                          is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    # Support 3D (H, N, D) and 5D+ (*, H, N, D) identically to PyTorch SDPA via zero-copy view
    orig_ndim = query.dim()
    orig_batch_shape = None
    q_in, k_in, v_in = query, key, value
    if (
        attn_mask is None
        and not (query.is_nested or key.is_nested or value.is_nested)
        and orig_ndim == key.dim() == value.dim()
        and orig_ndim != 4
        and orig_ndim >= 3
    ):
        if orig_ndim == 3:
            q_in, k_in, v_in = query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
            orig_batch_shape = ()
        elif query.shape[:-3] == key.shape[:-3] == value.shape[:-3]:
            orig_batch_shape = query.shape[:-3]
            q_in = query.reshape(-1, *query.shape[-3:])
            k_in = key.reshape(-1, *key.shape[-3:])
            v_in = value.reshape(-1, *value.shape[-3:])

    # Support batch broadcasting (e.g. k/v with B=1 expanded to q's B with stride 0)
    if (
        q_in.dim() == 4 and k_in.dim() == 4 and v_in.dim() == 4
        and not (q_in.is_nested or k_in.is_nested or v_in.is_nested)
    ):
        B_q = q_in.size(0)
        if k_in.size(0) == 1 and B_q > 1:
            k_in = k_in.expand(B_q, -1, -1, -1)
        if v_in.size(0) == 1 and B_q > 1:
            v_in = v_in.expand(B_q, -1, -1, -1)

    if _is_v100_eligible(q_in, k_in, v_in, layout_bshd=False, has_mask=(attn_mask is not None)):
        H_q, H_kv = q_in.size(1), k_in.size(1)
        if H_q == H_kv or enable_gqa:
            sm_scale = float(scale) if scale is not None else -1.0
            if _is_compiling() and hasattr(torch.library, "custom_op"):
                need_lse = bool(q_in.requires_grad or k_in.requires_grad or v_in.requires_grad)
                out, _ = _dense_fwd_op(
                    q_in, k_in, v_in,
                    sm_scale, bool(is_causal), False,
                    -1, -1, 0.0, None, float(dropout_p),
                    0, 0, need_lse, 0, False,
                )
            elif not (q_in.requires_grad or k_in.requires_grad or v_in.requires_grad):
                out, _ = _C.fwd(
                    q_in, k_in, v_in,
                    sm_scale, bool(is_causal), False,
                    -1, -1, 0.0, None, float(dropout_p),
                    random.getrandbits(63) if dropout_p > 0.0 else 0, 0,
                    False, 0,
                )
            elif not dropout_p and _dense_training(q_in, k_in, v_in, 2):
                out = _C.dense_train(q_in, k_in, v_in, sm_scale, bool(is_causal), False)
            else:
                out, _ = _V100FlashAttnFunc.apply(
                    q_in, k_in, v_in,
                    sm_scale, bool(is_causal), False,
                    -1, -1, 0.0, None, float(dropout_p),
                    False, 0, False,
                )
            if orig_batch_shape is not None:
                return out.squeeze(0) if orig_ndim == 3 else out.reshape(*orig_batch_shape, *out.shape[-3:])
            return out

    return _ORIG_SDPA(
        query, key, value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


# FlashAttention-2/3 drop-in (BSHD).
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
    return_softmax_lse: bool = False,
    num_splits: int = 0,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    if _is_v100_eligible(q, k, v, layout_bshd=True, has_mask=False):
        sm_scale = float(softmax_scale) if softmax_scale is not None else -1.0
        wl, wr = int(window_size[0]), int(window_size[1])
        want_lse = bool(return_attn_probs or return_softmax_lse)
        if _is_compiling() and hasattr(torch.library, "custom_op") and s_aux is None and prefix_lens is None:
            need_lse = bool(want_lse or q.requires_grad or k.requires_grad or v.requires_grad)
            out, lse = _dense_fwd_op(
                q, k, v,
                sm_scale, bool(causal), True,
                wl, wr, float(softcap), alibi_slopes, float(dropout_p),
                0, 0, need_lse, int(num_splits), bool(deterministic),
            )
        elif not (q.requires_grad or k.requires_grad or v.requires_grad):
            out, lse = _C.fwd(
                q, k, v,
                sm_scale, bool(causal), True,
                wl, wr, float(softcap), alibi_slopes, float(dropout_p),
                random.getrandbits(63) if dropout_p > 0.0 else 0, 0,
                want_lse, int(num_splits),
                s_aux, prefix_lens,
            )
        elif (not want_lse and not num_splits and not dropout_p and not softcap
              and wl == wr == -1 and alibi_slopes is None
              and s_aux is None and prefix_lens is None and _dense_training(q, k, v, 1)):
            return _C.dense_train(q, k, v, sm_scale, bool(causal), True)
        else:
            if s_aux is not None or prefix_lens is not None:
                raise ValueError("Backward pass is not supported with s_aux or prefix_lens")
            out, lse = _V100FlashAttnFunc.apply(
                q, k, v,
                sm_scale, bool(causal), True,
                wl, wr, float(softcap), alibi_slopes, float(dropout_p),
                want_lse, int(num_splits), bool(deterministic),
            )
        if return_attn_probs:
            return out, lse, None
        if return_softmax_lse:
            return out, lse
        return out

    # Fallback via PyTorch SDPA
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    out = _ORIG_SDPA(
        qt, kt, vt,
        dropout_p=dropout_p,
        is_causal=causal,
        scale=softmax_scale,
        enable_gqa=(qt.size(1) != kt.size(1)),
    )
    return out.transpose(1, 2).contiguous()


def varlen_block_m(head_dim: int) -> int:
    """Return the query tile size BlockM used by persistent varlen for a given head_dim."""
    return 32 if head_dim > 128 else 64


# torch.compile custom_op wrappers for inference varlen & KV-cache paths.
if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op(
        "v100_flash_attn::varlen_graph_prep",
        mutates_args=("cu_m_blocks_out", "total_tiles_out", "tile_counters"),
    )
    def _varlen_graph_prep_op(
        cu_seqlens_q: torch.Tensor,
        num_seqs: Optional[torch.Tensor],
        cu_m_blocks_out: torch.Tensor,
        total_tiles_out: torch.Tensor,
        tile_counters: torch.Tensor,
        num_heads: int,
        block_m: int,
    ) -> None:
        _C.varlen_graph_prep(
            cu_seqlens_q, num_seqs, cu_m_blocks_out, total_tiles_out,
            tile_counters, num_heads, block_m,
        )

    @_varlen_graph_prep_op.register_fake
    def _(cu_seqlens_q, num_seqs, cu_m_blocks_out, total_tiles_out, tile_counters, num_heads, block_m):
        return None

    @torch.library.custom_op("v100_flash_attn::varlen_fwd", mutates_args=())
    def _varlen_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: Optional[torch.Tensor],
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float,
        is_causal: bool,
        window_size_left: int,
        window_size_right: int,
        softcap: float,
        alibi_slopes: Optional[torch.Tensor],
        dropout_p: float,
        philox_seed: int,
        philox_offset: int,
        return_lse: bool,
        block_table: Optional[torch.Tensor],
        seqused_k: Optional[torch.Tensor],
        k_scale: Optional[torch.Tensor],
        v_scale: Optional[torch.Tensor],
        graph_cu_m_blocks: Optional[torch.Tensor],
        graph_total_tiles: Optional[torch.Tensor],
        graph_tile_counter: Optional[torch.Tensor],
        graph_num_seqs: Optional[torch.Tensor],
        s_aux: Optional[torch.Tensor],
        prefix_lens: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _C.varlen_fwd(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            softmax_scale, is_causal,
            window_size_left, window_size_right, softcap,
            alibi_slopes, dropout_p, philox_seed, philox_offset,
            return_lse, block_table, seqused_k, k_scale, v_scale,
            graph_cu_m_blocks, graph_total_tiles, graph_tile_counter, graph_num_seqs,
            s_aux, prefix_lens,
        )

    @_varlen_fwd_op.register_fake
    def _(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        softmax_scale, is_causal, window_size_left, window_size_right,
        softcap, alibi_slopes, dropout_p, philox_seed, philox_offset,
        return_lse, block_table, seqused_k, k_scale, v_scale,
        graph_cu_m_blocks, graph_total_tiles, graph_tile_counter, graph_num_seqs,
        s_aux, prefix_lens,
    ):
        out = torch.empty_like(q)
        lse = (
            torch.empty((q.size(0), q.size(1)), device=q.device, dtype=torch.float32)
            if return_lse else torch.empty((0,), device=q.device, dtype=torch.float32)
        )
        return out, lse

    @torch.library.custom_op("v100_flash_attn::kvcache_fwd", mutates_args=())
    def _kvcache_fwd_op(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: Optional[torch.Tensor],
        block_table: Optional[torch.Tensor],
        softmax_scale: float,
        is_causal: bool,
        window_size_left: int,
        window_size_right: int,
        softcap: float,
        alibi_slopes: Optional[torch.Tensor],
        return_lse: bool,
        num_splits: int,
        k_scale: Optional[torch.Tensor],
        v_scale: Optional[torch.Tensor],
        s_aux: Optional[torch.Tensor],
        prefix_lens: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _C.kvcache_fwd(
            q, k_cache, v_cache,
            cache_seqlens, block_table,
            softmax_scale, is_causal,
            window_size_left, window_size_right, softcap,
            alibi_slopes, return_lse, num_splits, k_scale, v_scale,
            s_aux, prefix_lens,
        )

    @_kvcache_fwd_op.register_fake
    def _(
        q, k_cache, v_cache, cache_seqlens, block_table,
        softmax_scale, is_causal, window_size_left, window_size_right,
        softcap, alibi_slopes, return_lse, num_splits, k_scale, v_scale,
        s_aux, prefix_lens,
    ):
        out = torch.empty_like(q)
        lse = (
            torch.empty((q.size(0), q.size(2), q.size(1)), device=q.device, dtype=torch.float32)
            if return_lse else torch.empty((0,), device=q.device, dtype=torch.float32)
        )
        return out, lse

    @torch.library.custom_op("v100_flash_attn::mla_prefill", mutates_args=())
    def _mla_prefill_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float,
        is_causal: bool,
        return_lse: bool,
        cu_seqlens_q: Optional[torch.Tensor],
        cu_seqlens_k: Optional[torch.Tensor],
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _C.mla_prefill(
            q, k, v, softmax_scale, is_causal, return_lse,
            cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        )

    @_mla_prefill_op.register_fake
    def _(q, k, v, softmax_scale, is_causal, return_lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
        if cu_seqlens_q is not None:
            out = torch.empty((q.size(0), q.size(1), 128), device=q.device, dtype=q.dtype)
            lse = (
                torch.empty((q.size(0), q.size(1)), device=q.device, dtype=torch.float32)
                if return_lse else torch.empty((0,), device=q.device, dtype=torch.float32)
            )
        else:
            out = torch.empty((q.size(0), q.size(1), q.size(2), 128), device=q.device, dtype=q.dtype)
            lse = (
                torch.empty((q.size(0), q.size(2), q.size(1)), device=q.device, dtype=torch.float32)
                if return_lse else torch.empty((0,), device=q.device, dtype=torch.float32)
            )
        return out, lse

    @torch.library.custom_op("v100_flash_attn::mla_decode", mutates_args=())
    def _mla_decode_op(
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_cache: torch.Tensor,
        k_pe_cache: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        softmax_scale: float,
        return_lse: bool,
        num_splits: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _C.mla_decode(
            q_nope, q_pe, kv_c_cache, k_pe_cache, block_table, cache_seqlens,
            softmax_scale, return_lse, num_splits,
        )

    @_mla_decode_op.register_fake
    def _(q_nope, q_pe, kv_c_cache, k_pe_cache, block_table, cache_seqlens, softmax_scale, return_lse, num_splits):
        out = torch.empty((q_nope.size(0), q_nope.size(1), 512), device=q_nope.device, dtype=q_nope.dtype)
        lse = (
            torch.empty((q_nope.size(0), q_nope.size(1)), device=q_nope.device, dtype=torch.float32)
            if return_lse else torch.empty((0,), device=q_nope.device, dtype=torch.float32)
        )
        return out, lse

    # torch.compile(fullgraph=True) autograd ops for dense & varlen training.
    @torch.library.custom_op("v100_flash_attn::dense_fwd", mutates_args=())
    def _dense_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float,
        is_causal: bool,
        layout_bshd: bool,
        window_size_left: int,
        window_size_right: int,
        softcap: float,
        alibi_slopes: Optional[torch.Tensor],
        dropout_p: float,
        philox_seed: int,
        philox_offset: int,
        return_lse: bool,
        num_splits: int,
        deterministic: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _C.fwd(
            q, k, v, softmax_scale, is_causal, layout_bshd,
            window_size_left, window_size_right, softcap, alibi_slopes,
            dropout_p, philox_seed, philox_offset, return_lse, num_splits,
        )

    @_dense_fwd_op.register_fake
    def _(
        q, k, v, softmax_scale, is_causal, layout_bshd,
        window_size_left, window_size_right, softcap, alibi_slopes,
        dropout_p, philox_seed, philox_offset, return_lse, num_splits, deterministic,
    ):
        out = torch.empty_like(q)
        B = q.size(0)
        H_q = q.size(2) if layout_bshd else q.size(1)
        N_q = q.size(1) if layout_bshd else q.size(2)
        lse = (
            torch.empty((B, H_q, N_q), device=q.device, dtype=torch.float32)
            if return_lse else torch.empty((0,), device=q.device, dtype=torch.float32)
        )
        return out, lse

    @torch.library.custom_op("v100_flash_attn::dense_bwd", mutates_args=())
    def _dense_bwd_op(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        softmax_scale: float,
        is_causal: bool,
        layout_bshd: bool,
        window_size_left: int,
        window_size_right: int,
        softcap: float,
        alibi_slopes: Optional[torch.Tensor],
        dropout_p: float,
        philox_seed: int,
        philox_offset: int,
        deterministic: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        use_fused = (
            not deterministic
            and not torch.are_deterministic_algorithms_enabled()
            and os.getenv("V100_FA_FUSED_BWD") == "1"
        )
        bwd = _C.bwd_fused if use_fused else _C.bwd
        return bwd(
            dout, q, k, v, out, lse,
            softmax_scale, is_causal, layout_bshd,
            window_size_left, window_size_right, softcap,
            alibi_slopes, dropout_p, philox_seed, philox_offset,
        )

    @_dense_bwd_op.register_fake
    def _(
        dout, q, k, v, out, lse, softmax_scale, is_causal, layout_bshd,
        window_size_left, window_size_right, softcap, alibi_slopes,
        dropout_p, philox_seed, philox_offset, deterministic,
    ):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def _dense_setup_context(ctx, inputs, output):
        (
            q, k, v, softmax_scale, is_causal, layout_bshd,
            window_size_left, window_size_right, softcap, alibi_slopes,
            dropout_p, philox_seed, philox_offset, _return_lse, _num_splits, deterministic,
        ) = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse, alibi_slopes)
        ctx.softmax_scale = softmax_scale
        ctx.is_causal = is_causal
        ctx.layout_bshd = layout_bshd
        ctx.window_size_left = window_size_left
        ctx.window_size_right = window_size_right
        ctx.softcap = softcap
        ctx.dropout_p = dropout_p
        ctx.philox_seed = philox_seed
        ctx.philox_offset = philox_offset
        ctx.deterministic = deterministic

    def _dense_bwd_bridge(ctx, dout, _dlse):
        q, k, v, out, lse, alibi_slopes = ctx.saved_tensors
        dq, dk, dv = _dense_bwd_op(
            dout, q, k, v, out, lse,
            ctx.softmax_scale, ctx.is_causal, ctx.layout_bshd,
            ctx.window_size_left, ctx.window_size_right, ctx.softcap,
            alibi_slopes, ctx.dropout_p, ctx.philox_seed, ctx.philox_offset,
            ctx.deterministic,
        )
        return (dq, dk, dv) + (None,) * 13

    _dense_fwd_op.register_autograd(_dense_bwd_bridge, setup_context=_dense_setup_context)

    @torch.library.custom_op("v100_flash_attn::varlen_bwd", mutates_args=())
    def _varlen_bwd_op(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float,
        is_causal: bool,
        window_size_left: int,
        window_size_right: int,
        softcap: float,
        alibi_slopes: Optional[torch.Tensor],
        dropout_p: float,
        philox_seed: int,
        philox_offset: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        return _C.varlen_bwd(
            dout, q, k, v, out, lse,
            cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            softmax_scale, is_causal, window_size_left, window_size_right,
            softcap, alibi_slopes, dropout_p, philox_seed, philox_offset,
        )

    @_varlen_bwd_op.register_fake
    def _(
        dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, softmax_scale, is_causal,
        window_size_left, window_size_right, softcap, alibi_slopes,
        dropout_p, philox_seed, philox_offset,
    ):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def _varlen_setup_context(ctx, inputs, output):
        (
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
            softmax_scale, is_causal, window_size_left, window_size_right,
            softcap, alibi_slopes, dropout_p, philox_seed, philox_offset,
            _return_lse, _bt, _seqk, _ks, _vs, _gm, _gt, _gc, _gn, _saux, _pref,
        ) = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, alibi_slopes)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.is_causal = is_causal
        ctx.window_size_left = window_size_left
        ctx.window_size_right = window_size_right
        ctx.softcap = softcap
        ctx.dropout_p = dropout_p
        ctx.philox_seed = philox_seed
        ctx.philox_offset = philox_offset

    def _varlen_bwd_bridge(ctx, dout, _dlse):
        q, k, v, out, lse, cu_q, cu_k, alibi_slopes = ctx.saved_tensors
        dq, dk, dv = _varlen_bwd_op(
            dout, q, k, v, out, lse, cu_q, cu_k,
            ctx.max_seqlen_q, ctx.max_seqlen_k, ctx.softmax_scale, ctx.is_causal,
            ctx.window_size_left, ctx.window_size_right, ctx.softcap,
            alibi_slopes, ctx.dropout_p, ctx.philox_seed, ctx.philox_offset,
        )
        return (dq, dk, dv) + (None,) * 24

    _varlen_fwd_op.register_autograd(_varlen_bwd_bridge, setup_context=_varlen_setup_context)
else:
    _varlen_graph_prep_op = _C.varlen_graph_prep
    _varlen_fwd_op = _C.varlen_fwd
    _kvcache_fwd_op = _C.kvcache_fwd
    _mla_prefill_op = _C.mla_prefill
    _mla_decode_op = _C.mla_decode


def flash_attn_varlen_graph_prep(
    cu_seqlens_q: torch.Tensor,
    num_seqs: Optional[torch.Tensor],
    cu_m_blocks_out: torch.Tensor,
    total_tiles_out: torch.Tensor,
    tile_counters: torch.Tensor,
    num_heads: int,
    block_m: int = 64,
) -> None:
    """Prepare device-side persistent varlen tile metadata once per forward step inside a FULL CUDA Graph."""
    _varlen_graph_prep_op(
        cu_seqlens_q, num_seqs, cu_m_blocks_out, total_tiles_out,
        tile_counters, int(num_heads), int(block_m),
    )


# Varlen ragged-batching drop-in (THD, contiguous or paged KV-cache, optional FULL CUDA Graph metadata).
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
    return_softmax_lse: bool = False,
    block_table: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    graph_metadata: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    sm_scale = float(softmax_scale) if softmax_scale is not None else -1.0
    wl, wr = int(window_size[0]), int(window_size[1])
    want_lse = bool(return_attn_probs or return_softmax_lse)

    g_cu_m = g_tot = g_cnt = g_ns = None
    if graph_metadata is not None:
        g_cu_m, g_tot, g_cnt, g_ns = graph_metadata

    if (
        block_table is not None
        or graph_metadata is not None
        or s_aux is not None
        or prefix_lens is not None
        or _is_compiling()
        or not (q.requires_grad or k.requires_grad or v.requires_grad)
    ):
        if (block_table is not None or graph_metadata is not None or s_aux is not None or prefix_lens is not None) and (
            q.requires_grad or k.requires_grad or v.requires_grad
        ):
            raise ValueError("Backward pass is not supported for paged, graph-safe, s_aux, or prefix_lens varlen attention")
        need_lse = bool(want_lse or q.requires_grad or k.requires_grad or v.requires_grad)
        out, lse = _varlen_fwd_op(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            int(max_seqlen_q), int(max_seqlen_k),
            sm_scale, bool(causal),
            wl, wr, float(softcap), alibi_slopes, float(dropout_p),
            0 if _is_compiling() else (random.getrandbits(63) if dropout_p > 0.0 else 0), 0,
            need_lse, block_table, seqused_k, k_scale, v_scale,
            g_cu_m, g_tot, g_cnt, g_ns,
            s_aux, prefix_lens,
        )
    else:
        out, lse = _V100FlashAttnVarlenFunc.apply(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            int(max_seqlen_q), int(max_seqlen_k),
            sm_scale, bool(causal),
            wl, wr, float(softcap), alibi_slopes, float(dropout_p),
            want_lse,
        )

    if return_attn_probs:
        return out, lse, None
    if return_softmax_lse:
        return out, lse
    return out


# Contiguous / paged KV-cache decode drop-in (BSHD, FP16 or INT8 per-token-head KV).
def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    block_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    num_splits: int = 0,
    return_softmax_lse: bool = False,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    s_aux: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
):
    B = q.size(0)
    if isinstance(cache_seqlens, int):
        cache_seqlens = torch.full((B,), cache_seqlens, dtype=torch.int32, device=q.device)

    # Optional in-place KV-cache append when new k, v tokens are passed
    if k is not None and v is not None:
        if cache_seqlens is None:
            raise ValueError("cache_seqlens required when appending new k, v")
        # Reject incompatible queries before either cache is mutated.
        if (q.ndim != 4 or k.ndim != 4 or k_cache.ndim != 4 or not q.is_cuda
                or q.device != k_cache.device or q.device != v_cache.device
                or q.dtype != torch.float16 or k_cache.dtype != q.dtype or v_cache.dtype != q.dtype
                or k_cache.shape != v_cache.shape or k.shape != v.shape or B != k.size(0)
                or k.shape[2:] != k_cache.shape[2:] or q.size(3) != k_cache.size(3)
                or q.stride(-1) != 1 or k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1
                or q.numel() == 0 or not _is_supported_dim(q.size(3))
                or k.size(2) == 0 or q.size(2) % k.size(2) or cache_seqlens.numel() != B
                or (block_table is None and k_cache.size(0) != B)
                or (block_table is not None and (block_table.ndim != 2 or block_table.size(0) != B
                                                 or block_table.device != q.device))):
            raise ValueError("Incompatible query, cache or append metadata")
        if (k.is_cuda and k.dtype == v.dtype == torch.float16 and
                k.stride(-1) == v.stride(-1) == 1 and cache_seqlens.is_cuda and
                (block_table is None or block_table.is_cuda)):
            if (q.size(1) == k.size(1) == 1 and q.size(3) in (64, 128)
                    and num_splits == 0 and os.getenv("V100_FA_SPLIT_BYTES", "0") == "0"
                    and s_aux is None and prefix_lens is None):
                out, lse = _C.kvcache_append_fwd(
                    q, k_cache, v_cache, cache_seqlens, block_table,
                    float(softmax_scale) if softmax_scale is not None else -1.0, bool(causal),
                    int(window_size[0]), int(window_size[1]), float(softcap), alibi_slopes,
                    bool(return_softmax_lse), 0, k, v,
                )
                torch.autograd.graph.increment_version((k_cache, v_cache))
                return (out, lse) if return_softmax_lse else out
            cache_seqlens = _C.append_kv(k_cache, v_cache, k, v, cache_seqlens, block_table)
            torch.autograd.graph.increment_version((k_cache, v_cache))
        else:
            # Preserve strided inputs and copy_ dtype conversion.
            pos = cache_seqlens.to(q.device).reshape(B, 1) + torch.arange(k.size(1), device=q.device)
            batch = torch.arange(B, device=q.device)[:, None]
            if block_table is None:
                page, offset = batch, pos
            else:
                table = block_table.to(q.device)
                page = table[batch, pos // k_cache.size(1)]
                offset = pos % k_cache.size(1)
            k_cache[page, offset] = k.to(k_cache)
            v_cache[page, offset] = v.to(v_cache)
            cache_seqlens = cache_seqlens.to(q.device) + k.size(1)

    sm_scale = float(softmax_scale) if softmax_scale is not None else -1.0
    wl, wr = int(window_size[0]), int(window_size[1])
    out, lse = _kvcache_fwd_op(
        q, k_cache, v_cache,
        cache_seqlens, block_table,
        sm_scale, bool(causal),
        wl, wr, float(softcap), alibi_slopes,
        bool(return_softmax_lse), int(num_splits),
        k_scale, v_scale,
        s_aux, prefix_lens,
    )
    if return_softmax_lse:
        return out, lse
    return out


# DeepSeek MLA asymmetric prefill (D_QK=192, D_V=128).
def flash_attn_mla_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = True,
    return_softmax_lse: bool = False,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
):
    sm_scale = float(softmax_scale) if softmax_scale is not None else -1.0
    out, lse = _mla_prefill_op(
        q, k, v, sm_scale, bool(causal), bool(return_softmax_lse),
        cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q), int(max_seqlen_k),
    )
    return (out, lse) if return_softmax_lse else out


# DeepSeek absorbed MLA decode (D_QK=576=512+64, D_V=512, H_kv=1 MQA, paged KV-cache).
def flash_attn_mla_decode(
    q_nope: torch.Tensor,
    q_pe: Optional[torch.Tensor],
    kv_c_cache: torch.Tensor,
    k_pe_cache: Optional[torch.Tensor],
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: Optional[float] = None,
    return_softmax_lse: bool = False,
    num_splits: int = 0,
):
    """Accepts either split (q_nope [B,H,512], q_pe [B,H,64]) or concatenated q [B,H,576] (with q_pe=None)."""
    if q_pe is None:
        if q_nope.size(-1) != 576:
            raise ValueError(f"Expected concatenated q last dim 576 when q_pe is None, got {q_nope.size(-1)}")
        q_pe = q_nope[..., 512:]
        q_nope = q_nope[..., :512]
    if k_pe_cache is None:
        if kv_c_cache.size(-1) != 576:
            raise ValueError(f"Expected concatenated kv_cache last dim 576 when k_pe_cache is None, got {kv_c_cache.size(-1)}")
        k_pe_cache = kv_c_cache[..., 512:]
        kv_c_cache = kv_c_cache[..., :512]
    sm_scale = float(softmax_scale) if softmax_scale is not None else -1.0
    out, lse = _mla_decode_op(
        q_nope, q_pe, kv_c_cache, k_pe_cache, block_table, cache_seqlens,
        sm_scale, bool(return_softmax_lse), int(num_splits),
    )
    return (out, lse) if return_softmax_lse else out


# xFormers drop-in (BMHK).
def memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Any = None,
    p: float = 0.0,
    scale: Optional[float] = None,
    *,
    op: Any = None,
) -> torch.Tensor:
    is_causal = False
    has_other_mask = False
    if attn_bias is not None:
        cls_name = type(attn_bias).__name__
        if isinstance(attn_bias, LowerTriangularMask) or cls_name == "LowerTriangularMask":
            is_causal = True
        else:
            has_other_mask = True

    if not has_other_mask and _is_v100_eligible(query, key, value, layout_bshd=True, has_mask=False):
        return flash_attn_func(
            query, key, value,
            dropout_p=p,
            softmax_scale=scale,
            causal=is_causal,
        )

    qt, kt, vt = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    out = _ORIG_SDPA(
        qt, kt, vt,
        attn_mask=attn_bias if has_other_mask else None,
        dropout_p=p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=(qt.size(1) != kt.size(1)),
    )
    return out.transpose(1, 2).contiguous()


# Global F.scaled_dot_product_attention patch / context manager.
def patch_pytorch_sdpa() -> None:
    F.scaled_dot_product_attention = scaled_dot_product_attention


def unpatch_pytorch_sdpa() -> None:
    F.scaled_dot_product_attention = _ORIG_SDPA


@contextmanager
def use_v100_flash_attention():
    prev = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = scaled_dot_product_attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = prev
