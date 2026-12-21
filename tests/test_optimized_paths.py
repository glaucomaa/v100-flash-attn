"""CUDA regression checks for the SM70 dispatch paths. Run with PYTHONPATH=."""
import os
from unittest.mock import patch

import torch

import v100_flash_attn as fa
from test_full_suite import ref_attn_fp32


def sample(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.float16) * 0.5


def close(x, y, atol=3e-3):
    torch.testing.assert_close(x, y, atol=atol, rtol=0, check_dtype=False)


def test_decode():
    for d, nq, ratio, length in [
        (32, 1, 1, 127), (64, 1, 8, 4097), (80, 2, 2, 257), (96, 1, 4, 257),
        (64, 8, 2, 129), (128, 4, 4, 129), (128, 9, 8, 513), (128, 16, 1, 137),
        (128, 17, 4, 137), (256, 1, 1, 131), (128, 1, 4, 1025), (256, 1, 8, 1025),
    ]:
        q = sample(1, nq, ratio * 2, d)
        k, v = sample(1, length, 2, d), sample(1, length, 2, d)
        for causal in (True, False):
            expected = ref_attn_fp32(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                     is_causal=causal).transpose(1, 2)
            # 1 forces the ordinary forward, 0 uses adaptive dispatch.
            _, expected_lse = fa.flash_attn_func(q, k, v, causal=causal, num_splits=1,
                                                  return_softmax_lse=True)
            for splits in (0, 2, 3, 32, 33, 60, 64):
                out, lse = fa.flash_attn_func(q, k, v, causal=causal,
                                              num_splits=splits, return_softmax_lse=True)
                close(out, expected)
                close(lse, expected_lse)


def test_paged_gqa_decode():
    # Include an empty row, an incomplete tile, and enough valid tiles to
    # exercise both halves of the 64-split fallback.
    lengths = [0, 15, 65, 2061]
    b, hk = len(lengths), 2
    sl = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for d, ratio, page in [(128, 4, 16), (128, 8, 64), (256, 4, 64), (256, 8, 16),
                           (128, 5, 24), (256, 4, 8)]:
        pages = (max(lengths) + page - 1) // page
        bt = torch.randperm(b * pages, device="cuda", dtype=torch.int32).view(b, pages)
        q = sample(b, 1, hk * ratio, d)
        shape = (b * pages, page, hk, d)
        k, v = sample(*shape), sample(*shape)
        expected = torch.zeros_like(q)
        expected_lse = torch.full((b, hk * ratio, 1), -1e30, device="cuda")
        for i, n in enumerate(lengths):
            if not n:
                continue
            keys, values = [x[bt[i].long()].reshape(-1, hk, d)[:n].float() for x in (k, v)]
            scores = torch.einsum("hgd,nhd->hgn", q[i].float().view(hk, ratio, d), keys) * 0.07
            expected_lse[i] = scores.logsumexp(-1).reshape(-1, 1)
            expected[i] = torch.einsum("hgn,nhd->hgd", scores.softmax(-1), values).reshape(1, -1, d)

        def decode(splits):
            return fa.flash_attn_with_kvcache(
                q, k, v, block_table=bt, cache_seqlens=sl, softmax_scale=0.07,
                causal=True, num_splits=splits, return_softmax_lse=True)

        results = []
        for budget in ("0", "2097152"):
            with patch.dict(os.environ, V100_FA_SPLIT_BYTES=budget):
                results.append(decode(0))
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
        for i, splits in enumerate((3, 8, 16, 32, 33, 64)):
            with torch.cuda.stream(streams[i % 2]):
                results.append(decode(splits))
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        for out, lse in results:
            close(out, expected, 1e-3)
            close(lse, expected_lse, 1e-4)


def test_append():
    for paged in (False, True):
        b, h, d, capacity, page = 2, 2, 128, 512, 16
        lengths = torch.tensor([15, 317], device="cuda", dtype=torch.int32)
        shape = (b * capacity // page, page, h, d) if paged else (b, capacity, h, d)
        bt = None
        if paged:
            bt = torch.randperm(shape[0], device="cuda", dtype=torch.int32).view(b, -1)
        for nq in (1, 4, 16):
            kc, vc = sample(*shape), sample(*shape)
            k, v = sample(b, nq, h, d), sample(b, nq, h, d)
            q = sample(b, nq, 4*h, d)
            expected_k, expected_v = kc.clone(), vc.clone()
            for i, start in enumerate((15, 317)):
                pos = torch.arange(start, start + nq, device="cuda")
                idx = (bt[i, pos // page].long(), pos % page) if paged else (i, pos)
                expected_k[idx] = k[i]
                expected_v[idx] = v[i]
            out = fa.flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=lengths,
                                             block_table=bt, causal=True)
            assert lengths.tolist() == [15, 317]
            close(kc, expected_k, 0)
            close(vc, expected_v, 0)
            for i, start in enumerate((15, 317)):
                def gather(x):
                    rows = x[bt[i].long()].reshape(-1, h, d) if paged else x[i]
                    return rows[:start+nq].transpose(0, 1).unsqueeze(0)
                ref = ref_attn_fp32(q[i:i+1].transpose(1, 2), gather(kc), gather(vc), is_causal=True)
                close(out[i:i+1], ref.transpose(1, 2))


def test_one_token_append():
    for d in (64, 128):
        for paged in (False, True):
            q, k, v = sample(2, 1, 8, d), sample(2, 1, 2, d), sample(2, 1, 2, d)
            shape = (8, 16, 2, d) if paged else (2, 64, 2, d)
            kc, vc = sample(*shape), sample(*shape)
            table = torch.randperm(8, device="cuda", dtype=torch.int32).view(2, 4) if paged else None
            lengths = torch.tensor([0, 63], device="cuda", dtype=torch.int32)
            saved = kc.clone(), vc.clone()
            slopes = torch.rand(8, device="cuda")
            for b, pos in enumerate((0, 63)):
                i = (table[b, pos // 16].long(), pos % 16) if paged else (b, pos)
                saved[0][i], saved[1][i] = k[b, 0], v[b, 0]
            kw = dict(window_size=(31, 0), softcap=3.0, alibi_slopes=slopes,
                      block_table=table, return_softmax_lse=True, causal=True)
            expected = fa.flash_attn_with_kvcache(q, *saved, cache_seqlens=lengths+1,
                                                  num_splits=1, **kw)
            versions = kc._version, vc._version
            got = fa.flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=lengths, **kw)
            assert (kc._version, vc._version) == (versions[0]+1, versions[1]+1)
            close(kc, saved[0], 0)
            close(vc, saved[1], 0)
            close(got[0], expected[0])
            close(got[1], expected[1])


def test_rejected_append():
    kc, vc = sample(1, 8, 2, 64), sample(1, 8, 2, 64)
    saved = kc.clone(), vc.clone()
    try:
        fa.flash_attn_with_kvcache(sample(1, 1, 3, 64), kc, vc, k=sample(1, 1, 2, 64),
                                  v=sample(1, 1, 2, 64), cache_seqlens=4)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid GQA ratio accepted")
    close(kc, saved[0], 0)
    close(vc, saved[1], 0)


def test_dense_256_boundaries():
    # 513 requires a partial K/V tile. At 528 only the query tile is partial.
    for n in (513, 528):
        inputs = tuple(sample(1, n, 2, 256) for _ in range(3))
        for causal in (False, True):
            q, k, v = [x.transpose(1, 2).float() for x in inputs]
            logits = (q @ k.transpose(-2, -1)) * 0.07
            if causal:
                logits.masked_fill_(torch.ones(n, n, device="cuda", dtype=torch.bool).triu(1), -torch.inf)
            out, lse = fa.flash_attn_func(*inputs, causal=causal, softmax_scale=0.07,
                                          return_softmax_lse=True)
            close(out, (logits.softmax(-1) @ v).transpose(1, 2))
            close(lse, logits.logsumexp(-1))


def test_dense_backward():
    # Cover both packed layouts, non-power-of-two tiles, custom scale and
    # mixed dO strides (the general fallback must not assume the Q pitch).
    for d in (32, 64, 96, 128, 256):
        for head_major, mixed in ((False, False), (True, False), (True, True)):
            def tensor():
                if head_major:
                    return sample(2, 3, 576, d).transpose(1, 2)
                return sample(2, 576, 3, d)

            inputs = tuple(tensor().requires_grad_() for _ in range(3))
            dy = tensor().contiguous() if mixed else tensor()
            for causal in (True, False):
                ref_inputs = [x.detach().transpose(1, 2).float().requires_grad_() for x in inputs]
                ref = ref_attn_fp32(*ref_inputs, is_causal=causal, scale=0.09)
                expected = torch.autograd.grad(ref, ref_inputs, dy.transpose(1, 2))
                out = fa.flash_attn_func(*inputs, causal=causal, softmax_scale=0.09,
                                         deterministic=True)
                close(out, ref.transpose(1, 2))
                grads = torch.autograd.grad(out, inputs, dy, retain_graph=True)
                repeated = torch.autograd.grad(out, inputs, dy)
                for grad, target, again in zip(grads, expected, repeated):
                    close(grad, target.transpose(1, 2), 8e-3)
                    close(grad, again, 0)


def test_backward():
    for d, nq, nk in ((32, 35, 69), (64, 45, 39), (72, 35, 69), (88, 35, 69), (112, 35, 69), (128, 17, 64), (80, 35, 69), (96, 68, 85),
                      (256, 37, 101), (64, 83, 137), (128, 83, 137)):
        b = 7 if d in (64, 128) else 2
        inputs = (sample(b, nq, 4, d), sample(b, nk, 2, d), sample(b, nk, 2, d))
        q, k, v = [x.requires_grad_() for x in inputs]
        do = sample(*q.shape)
        for causal in (False, True):
            r = [x.detach().transpose(1, 2).float().requires_grad_() for x in inputs]
            ref = ref_attn_fp32(*r, is_causal=causal)
            expected = torch.autograd.grad(ref, r, do.transpose(1, 2))
            strict = None
            for deterministic in (True, False, True):
                out = fa.flash_attn_func(q, k, v, causal=causal, deterministic=deterministic)
                grads = torch.autograd.grad(out, inputs, do)
                for grad, target in zip(grads, expected):
                    close(grad, target.transpose(1, 2), 8e-3)
                if deterministic and strict is not None:
                    for a, z in zip(grads, strict):
                        close(a, z, 0)
                if deterministic:
                    strict = grads


if __name__ == "__main__":
    torch.manual_seed(170)
    test_rejected_append()
    test_paged_gqa_decode()
    test_dense_backward()
    test_dense_256_boundaries()
    for budget in ("0", "1048576"):
        with patch.dict(os.environ, V100_FA_SPLIT_BYTES=budget):
            test_decode()
            test_append()
            test_one_token_append()
    with patch.dict(os.environ, V100_FA_FUSED_BWD="1"):
        test_backward()
    torch.cuda.synchronize()
    print("Optimized SM70 path checks passed")
