"""GPU parity checks for the local flash_attn_v100 and SDPA adapters."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F

import v100_flash_attn as fa

sys.path.append(str(Path(__file__).resolve().parents[1] / "integrations/flash-attention-v100"))
import flash_attn_v100 as ab


def rand(*dims):
    return torch.randn(*dims, device="cuda", dtype=torch.float16) * 0.5


def compare(forward, inputs, dy):
    records = []
    for enabled in (False, True):
        with patch.dict(os.environ, V100_FA_USE_CUSTOM=str(int(enabled))):
            y = forward(enabled)
            grad = torch.autograd.grad(y, [x for x in inputs if x.requires_grad], dy)
            records.append((y.detach(), grad))
    torch.testing.assert_close(records[0][0], records[1][0], atol=0.003, rtol=0)
    torch.testing.assert_close(records[0][1], records[1][1], atol=0.008, rtol=0)


def test_training():
    for d in (64, 128, 256):
        for causal in (False, True):
            for n in (512, 513):
                xs = tuple(rand(2, n, 4, d).requires_grad_() for _ in range(3))
                compare(lambda enabled: ab.flash_attn_func(*xs, causal=causal, softmax_scale=0.09),
                        xs, rand(*xs[0].shape))
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for causal in (False, True):
            def sdpa(enabled):
                fn = fa.scaled_dot_product_attention if enabled else F.scaled_dot_product_attention
                return fn(*xs, is_causal=causal, scale=0.09)

            for count, d, packed in ((1, 256, False), (3, 256, False), (1, 96, False),
                                     (3, 96, False), (1, 96, True), (3, 96, True)):
                xs = tuple(rand(2, 4, 512, d).requires_grad_(i < count) for i in range(3))
                if packed:
                    xs = tuple(x.transpose(1, 2).contiguous().transpose(1, 2) for x in xs)
                compare(sdpa, xs, torch.randn_like(xs[0]) * 0.5)
            for d in (96, 256):
                # Partial tiles keep the existing adapter fallback.
                xs = tuple(rand(2, 544, 4, d).transpose(1, 2).requires_grad_() for _ in range(3))
                compare(sdpa, xs, torch.randn_like(xs[0]) * 0.5)


def test_cache():
    for paged in (False, True):
        q, k, v = rand(2, 1, 8, 128), rand(2, 1, 2, 128), rand(2, 1, 2, 128)
        shape = (4, 256, 2, 128) if paged else (2, 512, 2, 128)
        sk, sv = rand(*shape), rand(*shape)
        lengths = torch.tensor([255, 511], dtype=torch.int32, device="cuda")
        table = torch.tensor([[3, 2], [0, 1]], dtype=torch.int32, device="cuda") if paged else None
        results = []
        for enabled in ("0", "1"):
            with patch.dict(os.environ, V100_FA_USE_CUSTOM=enabled):
                kc, vc = sk.clone(), sv.clone()
                y = ab.flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=lengths,
                                               block_table=table, causal=True)
                results.append((y, kc, vc))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0.003)
        torch.testing.assert_close(results[0][1:], results[1][1:], rtol=0, atol=0)


if __name__ == "__main__":
    torch.manual_seed(713)
    test_training()
    test_cache()
    print("Adapter output, gradient and KV-cache parity passed")
