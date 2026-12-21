"""Exercise the standalone C ABI with mutable device buffers and graph replay."""
import ctypes as c
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from bench_1catrt_v2 import bind_plan_api, load_ours


def check_status(status):
    if status:
        raise RuntimeError(f"Decode plan returned CUDA status {status}")


def check(lib, d, group, page, budget):
    b, hk, blocks = 3, 32 // group, 4096 // page
    hq = hk * group
    shape = (b * blocks, page, hk, d)
    k, v = [torch.randn(shape, dtype=torch.float16, device="cuda") for _ in range(2)]
    table = torch.randperm(b * blocks, device="cuda", dtype=torch.int32).view(b, -1)
    lengths = torch.zeros(b, device="cuda", dtype=torch.int32)
    q = torch.empty(b, hq, d, device="cuda", dtype=torch.float16)
    outputs = [torch.empty_like(q) for _ in range(2)]
    # Leave poisoned guard bytes on both sides of each workspace.
    scratch = [torch.full((budget + 512,), 255, device="cuda", dtype=torch.uint8) for _ in outputs]
    streams = [torch.cuda.Stream() for _ in outputs]
    plans = [c.c_void_p() for _ in outputs]
    main = torch.cuda.current_stream()
    try:
        for stream, plan, out, buf in zip(streams, plans, outputs, scratch):
            stream.wait_stream(main)
            args = (q.data_ptr(), k.data_ptr(), v.data_ptr(), table.data_ptr(),
                    lengths.data_ptr(), out.data_ptr(), buf[256:].data_ptr() if budget else 0,
                    budget, b, blocks * page, blocks, hq, hk, d, page, d ** -0.5, True,
                    stream.cuda_stream)
            if plan is plans[0] and budget == 0:
                # Bad alignment, a short page table, invalid GQA and unsupported D.
                for idx, bad in [(0, q.data_ptr() + 2), (10, blocks - 1),
                                 (11, hq - 1), (13, 64)]:
                    invalid = list(args)
                    invalid[idx] = bad
                    rejected = c.c_void_p(1)
                    status = lib.v100_fa_decode_plan_create_fp16(c.byref(rejected), *invalid)
                    assert status != 0 and rejected.value is None
            check_status(lib.v100_fa_decode_plan_create_fp16(c.byref(plan), *args))
            check_status(lib.v100_fa_decode_plan_run(plan))
            main.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=streams[1]):
            check_status(lib.v100_fa_decode_plan_run(plans[1]))
        for sizes in ([4096, 255, 0], [1, 65, 4093], [2048, 17, 3073]):
            q.normal_()
            k.neg_()
            v.neg_()
            table.copy_(table.roll(1, 1))
            lengths.copy_(torch.tensor(sizes, device="cuda", dtype=torch.int32))
            for out in outputs:
                out.fill_(float("nan"))
            for stream in streams:
                stream.wait_stream(main)
            for _ in range(4):
                check_status(lib.v100_fa_decode_plan_run(plans[0]))
                with torch.cuda.stream(streams[1]):
                    graph.replay()
            for stream in streams:
                main.wait_stream(stream)
            expected = torch.zeros_like(q)
            for i, n in enumerate(sizes):
                if n:
                    keys, values = [x[table[i].long()].flatten(0, 1)[:n].float() for x in (k, v)]
                    scores = torch.einsum("hgd,nhd->hgn", q[i].float().view(hk, group, d), keys)
                    prob = (scores * d ** -0.5).softmax(-1)
                    expected[i] = torch.einsum("hgn,nhd->hgd", prob, values).reshape(hq, d)
            for out in outputs:
                torch.testing.assert_close(out, expected, rtol=0, atol=1e-3)
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        for buf in scratch:
            assert buf[:256].eq(255).all() and buf[-256:].eq(255).all()
    finally:
        for plan in plans:
            lib.v100_fa_decode_plan_destroy(plan)


if __name__ == "__main__":
    torch.manual_seed(33)
    lib = load_ours(sys.argv[1] if len(sys.argv) > 1 else "build_c/libv100_flash_attn.so")
    bind_plan_api(lib)
    assert lib.v100_fa_decode_plan_run(None) != 0
    for dim, ratio, size in [(128, 4, 16), (128, 8, 64), (256, 4, 16), (256, 8, 64)]:
        for limit in (0, 131072, 2097152):
            check(lib, dim, ratio, size, limit)
    print("12/12 decode plan cases passed, including two streams and graph replay")
