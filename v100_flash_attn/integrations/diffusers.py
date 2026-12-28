"""Diffusers attention processor and patching helpers for V100 SM_70."""

from typing import Optional
import torch
import torch.nn.functional as F

from .. import ops


class V100FlashAttnProcessor:
    """Drop-in diffusers AttnProcessor2_0 replacement backed by v100_flash_attn."""

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if getattr(attn, "group_norm", None) is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif getattr(attn, "norm_cross", False):
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        # Reshape directly to BSHD [B, N, H, D] for zero-copy v100_flash_attn execution.
        q = query.view(batch_size, -1, attn.heads, head_dim)
        k = key.view(batch_size, -1, attn.heads, head_dim)
        v = value.view(batch_size, -1, attn.heads, head_dim)

        if getattr(attn, "norm_q", None) is not None:
            q = attn.norm_q(q)
        if getattr(attn, "norm_k", None) is not None:
            k = attn.norm_k(k)

        if (
            attention_mask is None
            and q.is_cuda
            and q.dtype == k.dtype == v.dtype == torch.float16
            and ops._is_supported_dim(head_dim)
        ):
            hidden_states = ops.flash_attn_func(q, k, v, causal=False)
            hidden_states = hidden_states.reshape(batch_size, -1, attn.heads * head_dim)
        else:
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
            )
            hidden_states = out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)

        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if getattr(attn, "residual_connection", False):
            hidden_states = hidden_states + residual

        rescale = getattr(attn, "rescale_output_factor", 1.0)
        if rescale != 1.0:
            hidden_states = hidden_states / rescale

        return hidden_states


def patch_diffusers(pipe_or_module) -> int:
    """Install V100FlashAttnProcessor on all compatible attention modules in a diffusers pipeline or model."""
    processor = V100FlashAttnProcessor()
    patched = 0
    targets = []
    if hasattr(pipe_or_module, "components") and isinstance(pipe_or_module.components, dict):
        targets.extend(m for m in pipe_or_module.components.values() if isinstance(m, torch.nn.Module))
    elif isinstance(pipe_or_module, torch.nn.Module):
        targets.append(pipe_or_module)
    else:
        for attr in ("unet", "transformer", "vae"):
            m = getattr(pipe_or_module, attr, None)
            if isinstance(m, torch.nn.Module):
                targets.append(m)

    for root in targets:
        if hasattr(root, "set_attn_processor"):
            root.set_attn_processor(processor)
            patched += 1
        else:
            for mod in root.modules():
                if hasattr(mod, "set_processor"):
                    mod.set_processor(processor)
                    patched += 1
    return patched
