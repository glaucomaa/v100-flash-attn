"""Live integration tests against real HuggingFace transformers & vLLM V1 on Tesla V100."""

import importlib.metadata
import math
import torch
import v100_flash_attn as v100


def test_live_transformers_llama_and_qwen2():
    import transformers
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    v100.register_transformers("v100_attn")
    assert "v100_attn" in transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS.valid_keys()

    device = "cuda"
    for name, cfg_cls, model_cls, head_dim in (
        ("Llama", LlamaConfig, LlamaForCausalLM, 64),
        ("Qwen2", Qwen2Config, Qwen2ForCausalLM, 128),
    ):
        torch.manual_seed(42)
        num_heads = 8
        num_kv_heads = 2
        hidden = num_heads * head_dim
        cfg_v100 = cfg_cls(
            vocab_size=256,
            hidden_size=hidden,
            intermediate_size=hidden * 2,
            num_hidden_layers=2,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            max_position_embeddings=256,
        )
        cfg_v100._attn_implementation = "v100_attn"

        cfg_ref = cfg_cls(**cfg_v100.to_dict())
        cfg_ref._attn_implementation = "sdpa"

        m_v100 = model_cls(cfg_v100).to(device=device, dtype=torch.float16).eval()
        m_ref = model_cls(cfg_ref).to(device=device, dtype=torch.float16).eval()
        m_ref.load_state_dict(m_v100.state_dict())

        # 1. Forward logits parity (no mask)
        input_ids = torch.randint(1, 255, (2, 64), device=device)
        with torch.no_grad():
            out_v = m_v100(input_ids=input_ids).logits
            out_r = m_ref(input_ids=input_ids).logits
        err = (out_v - out_r).abs().max().item()
        assert err < 2e-2, f"{name} forward logits mismatch: max_err={err}"

        # 2. Forward logits parity with 2D padding attention_mask
        attn_mask = torch.ones((2, 64), dtype=torch.long, device=device)
        attn_mask[0, 48:] = 0
        with torch.no_grad():
            out_vm = m_v100(input_ids=input_ids, attention_mask=attn_mask).logits
            out_rm = m_ref(input_ids=input_ids, attention_mask=attn_mask).logits
        err_m = (out_vm[0, :48] - out_rm[0, :48]).abs().max().item()
        assert err_m < 2e-2, f"{name} padded forward mismatch: max_err={err_m}"

        # 3. Greedy generate() token-for-token parity
        prompt = torch.randint(1, 255, (1, 16), device=device)
        with torch.no_grad():
            gen_v = m_v100.generate(prompt, max_new_tokens=8, do_sample=False)
            gen_r = m_ref.generate(prompt, max_new_tokens=8, do_sample=False)
        assert torch.equal(gen_v, gen_r), f"{name} generate mismatch: {gen_v} vs {gen_r}"

        # 4. Training forward + backward finite gradients
        m_v100.train()
        m_v100.zero_grad(set_to_none=True)
        loss = m_v100(input_ids=input_ids, labels=input_ids).loss
        assert torch.isfinite(loss)
        loss.backward()
        grad_norms = [p.grad.float().norm().item() for p in m_v100.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(math.isfinite(g) for g in grad_norms)

        print(f"[PASS] Live transformers {name} (D={head_dim}, GQA 8/2): fwd err={err:.4f}, padded err={err_m:.4f}, generate exact, bwd finite")


def test_live_vllm_v1_oot_plugin():
    import vllm.plugins
    from vllm.v1.attention.backend import AttentionBackend, AttentionImpl
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from v100_flash_attn.vllm_plugin import (
        V100FlashAttentionBackend,
        V100FlashAttentionImpl,
        V100FlashAttentionMetadataBuilder,
    )

    # 1. Verify setuptools/pyproject entry point discovery
    eps = importlib.metadata.entry_points(group="vllm.general_plugins")
    names = [ep.name for ep in eps]
    assert "v100_flash_attn" in names, f"v100_flash_attn entry point missing from vllm.general_plugins: {names}"

    # 2. Trigger real vLLM plugin loader
    vllm.plugins.load_general_plugins()

    # 3. Verify AttentionBackendEnum.CUSTOM resolves to our OOT backend class
    resolved = AttentionBackendEnum.CUSTOM.get_class()
    assert resolved is V100FlashAttentionBackend, f"Expected V100FlashAttentionBackend, got {resolved}"
    assert issubclass(V100FlashAttentionBackend, AttentionBackend)
    assert issubclass(V100FlashAttentionImpl, AttentionImpl)
    assert V100FlashAttentionBackend.supports_sink()
    assert V100FlashAttentionBackend.supports_mm_prefix()
    assert V100FlashAttentionBackend.supports_non_causal()
    assert V100FlashAttentionBackend.supports_per_head_quant_scales()
    assert V100FlashAttentionBackend.supports_dtype(torch.float16)
    assert V100FlashAttentionBackend.supports_kv_cache_dtype("fp8_e4m3")

    # 4. Run real forward pass through resolved vLLM V1 backend class
    device = "cuda"
    Hq, Hkv, D, bs = 8, 4, 128, 16
    impl_cls = resolved.get_impl_cls()
    builder_cls = resolved.get_builder_cls()
    impl = impl_cls(num_heads=Hq, head_size=D, scale=1.0 / math.sqrt(D), num_kv_heads=Hkv, layer_idx=0)
    builder = builder_cls(max_num_seqs=8, max_num_blocks_per_seq=16, num_layers=1, num_heads=Hq, head_dim=D)

    kv_cache = torch.randn(2, 16, bs, Hkv, D, dtype=torch.float16, device=device) * 0.5
    bt = torch.arange(16, dtype=torch.int32, device=device).view(2, 8)
    q = torch.randn(2, Hq, D, dtype=torch.float16, device=device) * 0.5
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    csl = torch.tensor([64, 96], dtype=torch.int32, device=device)
    meta = builder.build(2, cu, csl, 1, 96, block_table=bt, num_decode_tokens=2, num_decode_reqs=2)
    out = impl.forward(None, q, None, None, kv_cache, meta)
    assert out.shape == q.shape and not torch.isnan(out).any()

    print("[PASS] Live vLLM V1 OOT plugin: entry_points discovery, load_general_plugins(), CUSTOM backend resolution, forward OK")


if __name__ == "__main__":
    test_live_transformers_llama_and_qwen2()
    test_live_vllm_v1_oot_plugin()
    print("ALL LIVE INTEGRATION TESTS PASSED")
