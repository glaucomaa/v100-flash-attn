"""vLLM V1 AttentionImpl execution paths for V100 SM_70 (encoder, prefill, decode, mixed)."""

from typing import Optional, Tuple
import torch

from .. import ops
from .metadata import V100FlashAttentionMetadata

try:
    from vllm.v1.attention.backend import AttentionImpl as _BaseImpl
except Exception:
    try:
        from vllm.attention.backends.abstract import AttentionImpl as _BaseImpl
    except Exception:
        class _BaseImpl:
            pass


class V100FlashAttentionImpl(_BaseImpl):
    """Routes encoder, prefill/chunked-prefill, decode, and mixed batches to native SM_70 kernels."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: Optional[int] = None,
        alibi_slopes: Optional[torch.Tensor] = None,
        sliding_window: Optional[Tuple[int, int]] = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: Optional[float] = None,
        s_aux: Optional[torch.Tensor] = None,
        layer_idx: int = 0,
        **kwargs,
    ):
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads or num_heads
        self.alibi_slopes = alibi_slopes
        self.sliding_window = sliding_window if sliding_window is not None else (-1, -1)
        self.kv_cache_dtype = kv_cache_dtype
        self.softcap = float(logits_soft_cap) if logits_soft_cap is not None else 0.0
        self.s_aux = s_aux
        self.layer_idx = layer_idx

    def forward(
        self,
        layer: Optional[torch.nn.Module],
        query: torch.Tensor,
        key: Optional[torch.Tensor],
        value: Optional[torch.Tensor],
        kv_cache: Optional[torch.Tensor],
        attn_metadata: V100FlashAttentionMetadata,
        output: Optional[torch.Tensor] = None,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Dispatch:
          1. Encoder / non-causal embedding (BGE-M3, Reranker, Qwen3-Emb):
             direct flash_attn_varlen_func on contiguous Q/K/V (skips KV-cache write).
          2. Pure decode:
             native flash_attn_with_kvcache (FP16, INT8 per-token-head, or FP8 E4M3FN).
          3. Pure prefill / chunked prefill / prefix caching:
             paged flash_attn_varlen_func directly on paged KV-cache (+ optional FULL CUDA Graph metadata).
          4. Mixed prefill + decode (e.g. Whisper / chunked serving):
             split decode slice and prefill slice without falling back to aten::contiguous.
        """
        n_tok = attn_metadata.num_actual_tokens
        q_act = query[:n_tok]
        if output is None:
            output = torch.empty_like(query)

        # 1. Encoder / non-causal embedding path (zero KV-cache overhead)
        if attn_metadata.is_encoder:
            assert key is not None and value is not None, "Encoder path requires contiguous key/value"
            out_enc = ops.flash_attn_varlen_func(
                q_act, key[:n_tok], value[:n_tok],
                attn_metadata.cu_seqlens_q, attn_metadata.cu_seqlens_q,
                attn_metadata.max_query_len, attn_metadata.max_query_len,
                softmax_scale=self.scale,
                causal=False,
                window_size=self.sliding_window,
                softcap=self.softcap,
                alibi_slopes=self.alibi_slopes,
                graph_metadata=attn_metadata.layer_graph_metadata(self.layer_idx),
                s_aux=self.s_aux,
            )
            output[:n_tok].copy_(out_enc)
            return output

        assert kv_cache is not None and attn_metadata.block_table is not None
        k_cache, v_cache = kv_cache[0], kv_cache[1]

        n_dec_tok = attn_metadata.num_decode_tokens
        n_dec_req = attn_metadata.num_decode_reqs
        n_pref_tok = attn_metadata.num_prefill_tokens

        # 2. Pure decode path (FP16 / INT8 / FP8 E4M3FN)
        if n_pref_tok == 0 and n_dec_req > 0:
            q_dec = q_act.view(n_dec_req, 1, self.num_heads, self.head_size)
            out_dec = ops.flash_attn_with_kvcache(
                q_dec, k_cache, v_cache,
                cache_seqlens=attn_metadata.seqused_k[:n_dec_req],
                block_table=attn_metadata.block_table[:n_dec_req],
                softmax_scale=self.scale,
                causal=True,
                window_size=self.sliding_window,
                softcap=self.softcap,
                alibi_slopes=self.alibi_slopes,
                k_scale=k_scale,
                v_scale=v_scale,
                s_aux=self.s_aux,
                prefix_lens=attn_metadata.prefix_lens,
            )
            output[:n_dec_tok].copy_(out_dec.view(n_dec_tok, self.num_heads, self.head_size))
            return output

        # 3. Pure prefill / chunked prefill / prefix caching
        if n_dec_req == 0:
            out_pref = ops.flash_attn_varlen_func(
                q_act, k_cache, v_cache,
                attn_metadata.cu_seqlens_q, None,
                attn_metadata.max_query_len, attn_metadata.max_seq_len,
                softmax_scale=self.scale,
                causal=True,
                window_size=self.sliding_window,
                softcap=self.softcap,
                alibi_slopes=self.alibi_slopes,
                block_table=attn_metadata.block_table,
                seqused_k=attn_metadata.seqused_k,
                k_scale=k_scale,
                v_scale=v_scale,
                graph_metadata=attn_metadata.layer_graph_metadata(self.layer_idx),
                s_aux=self.s_aux,
                prefix_lens=attn_metadata.prefix_lens,
            )
            output[:n_tok].copy_(out_pref)
            return output

        # 4. Mixed decode + prefill batch (decode requests precede prefill requests in vLLM V1)
        q_dec = q_act[:n_dec_tok].view(n_dec_req, 1, self.num_heads, self.head_size)
        out_dec = ops.flash_attn_with_kvcache(
            q_dec, k_cache, v_cache,
            cache_seqlens=attn_metadata.seqused_k[:n_dec_req],
            block_table=attn_metadata.block_table[:n_dec_req],
            softmax_scale=self.scale,
            causal=True,
            window_size=self.sliding_window,
            softcap=self.softcap,
            alibi_slopes=self.alibi_slopes,
            k_scale=k_scale,
            v_scale=v_scale,
            s_aux=self.s_aux,
        )
        output[:n_dec_tok].copy_(out_dec.view(n_dec_tok, self.num_heads, self.head_size))

        # Prefill tail slice: shift cu_seqlens_q by -n_dec_tok without copying Q
        cu_pref = attn_metadata.cu_seqlens_q[n_dec_req:] - n_dec_tok
        pref_lens = (
            attn_metadata.prefix_lens[n_dec_req:] if attn_metadata.prefix_lens is not None else None
        )
        out_pref = ops.flash_attn_varlen_func(
            q_act[n_dec_tok:n_tok], k_cache, v_cache,
            cu_pref, None,
            attn_metadata.max_query_len, attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            window_size=self.sliding_window,
            softcap=self.softcap,
            alibi_slopes=self.alibi_slopes,
            block_table=attn_metadata.block_table[n_dec_req:],
            seqused_k=attn_metadata.seqused_k[n_dec_req:],
            k_scale=k_scale,
            v_scale=v_scale,
            s_aux=self.s_aux,
            prefix_lens=pref_lens,
        )
        output[n_dec_tok:n_tok].copy_(out_pref)
        return output
