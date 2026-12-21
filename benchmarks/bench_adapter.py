"""Measure the ai-bond public entry point with and without the local adapter."""
import argparse
import os
from pathlib import Path
import sys

import torch

import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
import v100_flash_attn as fa
from compare_resources import measure

sys.path.append(str(Path(__file__).resolve().parents[1] / "integrations/flash-attention-v100"))
import flash_attn_v100 as ab
from flash_attn_v100 import flash_attn_interface as interface


def main():
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.manual_seed(170)
    with open(args.out, "w") as logs, sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for d in (64, 128, 256):
            for causal in (False, True):
                q, k, v, dy = [torch.randn(2, 1024, 16, d, device="cuda",
                                            dtype=torch.float16) * 0.5 for _ in range(4)]
                inputs = tuple(t.requires_grad_() for t in (q, k, v))

                def step():
                    y = ab.flash_attn_func(*inputs, causal=causal)
                    return (y.detach(), *torch.autograd.grad(y, inputs, dy))

                records = {}
                for mode, backend in (("0", "ai_bond"), ("1", "ours")):
                    os.environ["V100_FA_USE_CUSTOM"] = mode
                    assert interface._use_v100_custom() == (mode == "1")
                    y = step()
                    if mode == "0":
                        ref = y
                    else:
                        torch.testing.assert_close(y[0], ref[0], rtol=0, atol=0.003)
                        torch.testing.assert_close(y[1:], ref[1:], rtol=0, atol=0.008)
                    records[backend] = measure(step, 10, True)
                kernels = [r["name"] for r in records["ours"]["kernels"]]
                assert any("flash_attn_fwd_sm70_kernel" in k for k in kernels)
                assert sum("dense_bwd::grad" in k for k in kernels) == 2
                case = f"adapter-train-D{d}-C{int(causal)}"
                print(case, records["ai_bond"]["ms"]/records["ours"]["ms"], flush=True)
                logs.write(json.dumps(dict(case=case, results=records)) + "\n")
                logs.flush()

        for d in (64, 96, 128, 256):
            for causal in (False, True):
                inputs = tuple((torch.randn(2, 1024, 16, d, device="cuda", dtype=torch.float16)
                                * 0.5).requires_grad_() for _ in range(3))
                dy = torch.randn_like(inputs[0]) * 0.5
                records = {}
                x = tuple(t.detach().transpose(1, 2).requires_grad_() for t in inputs)
                grad = dy.transpose(1, 2)
                for backend, fn in (("cutlass", F.scaled_dot_product_attention),
                                    ("ours", fa.scaled_dot_product_attention)):
                    def sdpa_step():
                        y = fn(*x, is_causal=causal)
                        return (y.detach(), *torch.autograd.grad(y, x, grad))

                    y = sdpa_step()
                    if backend == "cutlass":
                        ref = y
                    else:
                        torch.testing.assert_close(y[0], ref[0], rtol=0, atol=0.003)
                        torch.testing.assert_close(y[1:], ref[1:], rtol=0, atol=0.008)
                    records[backend] = measure(sdpa_step, 10, True)
                kernels = [r["name"] for r in records["ours"]["kernels"]]
                assert any("flash_attn_fwd_sm70_kernel" in k for k in kernels)
                assert sum("dense_bwd::grad" in k for k in kernels) == 2
                case = f"sdpa-train-D{d}-C{int(causal)}"
                print(case, records["cutlass"]["ms"]/records["ours"]["ms"], flush=True)
                logs.write(json.dumps(dict(case=case, results=records)) + "\n")
                logs.flush()


if __name__ == "__main__":
    main()
