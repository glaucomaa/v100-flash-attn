"""Stage 6 tests: gradient parity, torch.compile(fullgraph=True) fwd+bwd, and LoRA/SFT training stability."""

import math
import torch
import torch.nn as nn
import v100_flash_attn as v100


def ref_fwd_bwd(q, k, v, dout, causal=False, window_size=(-1, -1), softcap=0.0):
    B, Nq, Hq, D = q.shape
    _, Nk, Hkv, _ = k.shape
    rep = Hq // Hkv
    qf = q.detach().float().requires_grad_(True)
    kf = k.detach().float().requires_grad_(True)
    vf = v.detach().float().requires_grad_(True)

    qt = qf.transpose(1, 2)
    kt = kf.transpose(1, 2).repeat_interleave(rep, dim=1)
    vt = vf.transpose(1, 2).repeat_interleave(rep, dim=1)
    s = torch.matmul(qt, kt.transpose(-2, -1)) / math.sqrt(D)
    if softcap > 0.0:
        s = softcap * torch.tanh(s / softcap)
    row = torch.arange(Nq, device=q.device).view(Nq, 1)
    col = torch.arange(Nk, device=q.device).view(1, Nk)
    off = Nk - Nq
    mask = torch.zeros((Nq, Nk), dtype=torch.bool, device=q.device)
    if causal:
        mask |= col > (row + off)
    if window_size[0] >= 0:
        mask |= col < (row + off - window_size[0])
    if window_size[1] >= 0:
        mask |= col > (row + off + window_size[1])
    s = s.masked_fill(mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    out = torch.matmul(p, vt).transpose(1, 2)
    out.backward(dout.float())
    return out.to(torch.float16), qf.grad.to(torch.float16), kf.grad.to(torch.float16), vf.grad.to(torch.float16)


def test_gradient_parity_and_determinism():
    torch.manual_seed(10)
    device = "cuda"
    configs = [
        (2, 128, 8, 8, 64, False, (-1, -1), 0.0),
        (2, 128, 8, 2, 64, True, (-1, -1), 0.0),
        (2, 128, 8, 4, 128, True, (-1, -1), 0.0),
        (2, 128, 8, 4, 128, True, (64, 0), 30.0),
        (2, 128, 4, 2, 256, True, (-1, -1), 0.0),
    ]
    for B, N, Hq, Hkv, D, causal, win, sc in configs:
        q = (torch.randn(B, N, Hq, D, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
        k = (torch.randn(B, N, Hkv, D, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
        v = (torch.randn(B, N, Hkv, D, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
        dout = torch.randn_like(q) * 0.5

        out = v100.flash_attn_func(q, k, v, causal=causal, window_size=win, softcap=sc, deterministic=True)
        out.backward(dout)
        dq1, dk1, dv1 = q.grad.clone(), k.grad.clone(), v.grad.clone()

        # Determinism check: second backward must be bitwise identical
        q.grad = k.grad = v.grad = None
        out2 = v100.flash_attn_func(q, k, v, causal=causal, window_size=win, softcap=sc, deterministic=True)
        out2.backward(dout)
        assert torch.equal(dq1, q.grad) and torch.equal(dk1, k.grad) and torch.equal(dv1, v.grad), "Non-deterministic bwd"

        ref_o, ref_dq, ref_dk, ref_dv = ref_fwd_bwd(q, k, v, dout, causal=causal, window_size=win, softcap=sc)
        assert (out - ref_o).abs().max().item() < 5e-3
        assert (dq1 - ref_dq).abs().max().item() < 1e-2
        assert (dk1 - ref_dk).abs().max().item() < 1.5e-2
        assert (dv1 - ref_dv).abs().max().item() < 1.5e-2

    print("[PASS] gradient parity & bitwise determinism across D=64/128/256, GQA, window, softcap")


def test_torch_compile_fullgraph_training():
    torch.manual_seed(20)
    device = "cuda"

    # 1. Compiled dense flash_attn_func fwd + bwd (fullgraph=True, zero graph breaks)
    @torch.compile(fullgraph=True)
    def compiled_dense(q, k, v):
        return v100.flash_attn_func(q, k, v, causal=True)

    q = (torch.randn(2, 128, 8, 128, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
    k = (torch.randn(2, 128, 4, 128, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
    v = (torch.randn(2, 128, 4, 128, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
    dout = torch.randn_like(q) * 0.5

    out_c = compiled_dense(q, k, v)
    out_c.backward(dout)
    dq_c, dk_c, dv_c = q.grad.clone(), k.grad.clone(), v.grad.clone()

    q.grad = k.grad = v.grad = None
    out_e = v100.flash_attn_func(q, k, v, causal=True)
    out_e.backward(dout)
    assert (out_c - out_e).abs().max().item() < 1e-3
    assert (dq_c - q.grad).abs().max().item() < 1e-3
    assert (dk_c - k.grad).abs().max().item() < 1e-3
    assert (dv_c - v.grad).abs().max().item() < 1e-3

    # 2. Compiled varlen flash_attn_varlen_func fwd + bwd (fullgraph=True)
    @torch.compile(fullgraph=True)
    def compiled_varlen(qv, kv, vv, cu):
        return v100.flash_attn_varlen_func(qv, kv, vv, cu, cu, 96, 96, causal=True)

    cu = torch.tensor([0, 64, 160], dtype=torch.int32, device=device)
    qv = (torch.randn(160, 8, 64, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
    kv = (torch.randn(160, 4, 64, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
    vv = (torch.randn(160, 4, 64, dtype=torch.float16, device=device) * 0.5).requires_grad_(True)
    dov = torch.randn_like(qv) * 0.5

    ov_c = compiled_varlen(qv, kv, vv, cu)
    ov_c.backward(dov)
    dqv_c, dkv_c, dvv_c = qv.grad.clone(), kv.grad.clone(), vv.grad.clone()

    qv.grad = kv.grad = vv.grad = None
    ov_e = v100.flash_attn_varlen_func(qv, kv, vv, cu, cu, 96, 96, causal=True)
    ov_e.backward(dov)
    assert (ov_c - ov_e).abs().max().item() < 1e-3
    assert (dqv_c - qv.grad).abs().max().item() < 1e-3
    assert (dkv_c - kv.grad).abs().max().item() < 1e-3
    assert (dvv_c - vv.grad).abs().max().item() < 1e-3

    print("[PASS] torch.compile(fullgraph=True) fwd+bwd (dense & varlen, zero graph breaks)")


def test_lora_sft_training_loop():
    torch.manual_seed(30)
    device = "cuda"

    class LoRAAttnBlock(nn.Module):
        def __init__(self, dim=512, heads=8, r=8):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.wq = nn.Linear(dim, dim, bias=False)
            self.wk = nn.Linear(dim, dim, bias=False)
            self.wv = nn.Linear(dim, dim, bias=False)
            self.wo = nn.Linear(dim, dim, bias=False)
            for p in (self.wq.weight, self.wk.weight, self.wv.weight, self.wo.weight):
                p.requires_grad_(False)
            self.lora_a = nn.Linear(dim, r, bias=False)
            self.lora_b = nn.Linear(r, dim, bias=False)
            nn.init.zeros_(self.lora_b.weight)

        def forward(self, x):
            B, N, C = x.shape
            q = (self.wq(x) + self.lora_b(self.lora_a(x))).view(B, N, self.heads, self.head_dim)
            k = self.wk(x).view(B, N, self.heads, self.head_dim)
            v = self.wv(x).view(B, N, self.heads, self.head_dim)
            out = v100.flash_attn_func(q, k, v, causal=True).reshape(B, N, C)
            return self.wo(out)

    model = LoRAAttnBlock().to(device=device, dtype=torch.float16)
    # Standard V100 mixed-precision LoRA: frozen base in FP16, trainable LoRA adapters in FP32
    model.lora_a.float()
    model.lora_b.float()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randn(2, 256, 512, dtype=torch.float16, device=device) * 0.25
    target = torch.randn_like(x) * 0.25

    losses = []
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y = model(x)
        loss = torch.nn.functional.mse_loss(y.float(), target.float())
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], f"LoRA loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"[PASS] LoRA/SFT 10-step training loop (loss {losses[0]:.4f} -> {losses[-1]:.4f}, 0 NaNs)")


if __name__ == "__main__":
    test_gradient_parity_and_determinism()
    test_torch_compile_fullgraph_training()
    test_lora_sft_training_loop()
    print("ALL STAGE 6 TRAINING & COMPILE TESTS PASSED")
