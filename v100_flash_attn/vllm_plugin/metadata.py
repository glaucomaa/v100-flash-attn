"""Zero-host-sync metadata and CUDA Graph prep builder for vLLM V1."""

from dataclasses import dataclass
from typing import Optional, Tuple
import torch

from .. import ops


@dataclass
class V100FlashAttentionMetadata:
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    cu_seqlens_q: torch.Tensor
    seqused_k: torch.Tensor
    block_table: Optional[torch.Tensor] = None
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0
    num_decode_reqs: int = 0
    num_prefill_reqs: int = 0
    is_encoder: bool = False
    prefix_lens: Optional[torch.Tensor] = None
    # FULL CUDA Graph persistent varlen metadata (layer-indexed counters)
    graph_cu_m_blocks: Optional[torch.Tensor] = None
    graph_total_tiles: Optional[torch.Tensor] = None
    graph_tile_counters: Optional[torch.Tensor] = None
    graph_num_seqs: Optional[torch.Tensor] = None

    def layer_graph_metadata(
        self, layer_idx: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        if (
            self.graph_cu_m_blocks is None
            or self.graph_total_tiles is None
            or self.graph_tile_counters is None
        ):
            return None
        return (
            self.graph_cu_m_blocks,
            self.graph_total_tiles,
            self.graph_tile_counters[layer_idx : layer_idx + 1],
            self.graph_num_seqs,
        )


class V100FlashAttentionMetadataBuilder:
    """Pre-allocates static device buffers and prepares FULL CUDA Graph metadata once per step."""

    def __init__(
        self,
        max_num_seqs: int = 256,
        max_num_blocks_per_seq: int = 1024,
        num_layers: int = 64,
        num_heads: int = 32,
        head_dim: int = 128,
        device: Optional[torch.device] = None,
    ):
        self.max_num_seqs = max_num_seqs
        self.max_num_blocks_per_seq = max_num_blocks_per_seq
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.block_m = ops.varlen_block_m(head_dim)
        self.device = device or torch.device("cuda")

        # Static device buffers updated in place (safe for FULL CUDA Graph capture/replay)
        self.cu_seqlens_q = torch.zeros(max_num_seqs + 1, dtype=torch.int32, device=self.device)
        self.seqused_k = torch.zeros(max_num_seqs, dtype=torch.int32, device=self.device)
        self.block_table = torch.zeros(
            (max_num_seqs, max_num_blocks_per_seq), dtype=torch.int32, device=self.device
        )
        self.num_seqs_dev = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.cu_m_blocks = torch.zeros(max_num_seqs + 1, dtype=torch.int32, device=self.device)
        self.total_tiles = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.tile_counters = torch.zeros(num_layers, dtype=torch.int32, device=self.device)

    def prepare_graph_step(
        self,
        cu_seqlens_q: torch.Tensor,
        num_seqs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Run single-CTA device-side prep once before layer 0 (zero host sync)."""
        ops.flash_attn_varlen_graph_prep(
            cu_seqlens_q,
            num_seqs,
            self.cu_m_blocks,
            self.total_tiles,
            self.tile_counters,
            self.num_heads,
            self.block_m,
        )
        return (self.cu_m_blocks, self.total_tiles, self.tile_counters, num_seqs)

    def build(
        self,
        num_actual_tokens: int,
        cu_seqlens_q: torch.Tensor,
        seqused_k: torch.Tensor,
        max_query_len: int,
        max_seq_len: int,
        block_table: Optional[torch.Tensor] = None,
        num_decode_tokens: int = 0,
        num_decode_reqs: int = 0,
        is_encoder: bool = False,
        use_cuda_graph_varlen: bool = False,
        num_seqs_dev: Optional[torch.Tensor] = None,
        prefix_lens: Optional[torch.Tensor] = None,
    ) -> V100FlashAttentionMetadata:
        num_reqs = int(seqused_k.size(0))
        num_prefill_reqs = max(0, num_reqs - num_decode_reqs)
        num_prefill_tokens = max(0, num_actual_tokens - num_decode_tokens)

        g_cu_m = g_tot = g_cnt = g_ns = None
        if use_cuda_graph_varlen:
            g_cu_m, g_tot, g_cnt, g_ns = self.prepare_graph_step(cu_seqlens_q, num_seqs_dev)

        return V100FlashAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            block_table=block_table,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_reqs=num_decode_reqs,
            num_prefill_reqs=num_prefill_reqs,
            is_encoder=is_encoder,
            prefix_lens=prefix_lens,
            graph_cu_m_blocks=g_cu_m,
            graph_total_tiles=g_tot,
            graph_tile_counters=g_cnt,
            graph_num_seqs=g_ns,
        )
