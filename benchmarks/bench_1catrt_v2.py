import argparse
import ctypes
import math
import statistics
import torch


class OnecatPagedAttnDesc(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k_cache", ctypes.c_void_p),
        ("v_cache", ctypes.c_void_p),
        ("k_scales", ctypes.c_void_p),
        ("v_scales", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("seq_lens", ctypes.c_void_p),
        ("query_start_loc", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p),
        ("workspace_bytes", ctypes.c_size_t),
        ("num_seqs", ctypes.c_int32),
        ("num_tokens", ctypes.c_int32),
        ("max_q_len", ctypes.c_int32),
        ("max_kv_len", ctypes.c_int32),
        ("max_blocks_per_seq", ctypes.c_int32),
        ("num_q_heads", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("block_size", ctypes.c_int32),
        ("sliding_window", ctypes.c_int32),
        ("softmax_scale", ctypes.c_float),
        ("kv_codec", ctypes.c_int32),
        ("is_causal", ctypes.c_bool),
    ]


def load_1cat(so_path):
    lib = ctypes.CDLL(so_path)
    lib.onecat_session_create.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p)]
    lib.onecat_session_create.restype = ctypes.c_int32
    lib.onecat_session_destroy.argtypes = [ctypes.c_void_p]
    lib.onecat_session_compute_stream.argtypes = [ctypes.c_void_p]
    lib.onecat_session_compute_stream.restype = ctypes.c_void_p
    lib.onecat_stream_sync.argtypes = [ctypes.c_void_p]
    lib.onecat_stream_sync.restype = ctypes.c_int32
    lib.onecat_event_create.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)]
    lib.onecat_event_create.restype = ctypes.c_int32
    lib.onecat_event_record.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.onecat_event_record.restype = ctypes.c_int32
    lib.onecat_event_sync.argtypes = [ctypes.c_void_p]
    lib.onecat_event_sync.restype = ctypes.c_int32
    lib.onecat_event_elapsed_us.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.onecat_event_elapsed_us.restype = ctypes.c_int32
    lib.onecat_paged_attention.argtypes = [ctypes.c_void_p, ctypes.POINTER(OnecatPagedAttnDesc), ctypes.c_void_p]
    lib.onecat_paged_attention.restype = ctypes.c_int32
    lib.onecat_last_error.argtypes = []
    lib.onecat_last_error.restype = ctypes.c_char_p
    return lib


def load_ours(so_path):
    lib = ctypes.CDLL(so_path)
    lib.v100_fa_fwd_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_bool, ctypes.c_void_p,
    ]
    lib.v100_fa_fwd_fp16.restype = ctypes.c_int32
    lib.v100_fa_decode_paged_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_bool, ctypes.c_void_p,
    ]
    lib.v100_fa_decode_paged_fp16.restype = ctypes.c_int32
    return lib


def bind_plan_api(lib):
    lib.v100_fa_decode_plan_create_fp16.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), *lib.v100_fa_decode_paged_fp16.argtypes]
    lib.v100_fa_decode_plan_create_fp16.restype = ctypes.c_int32
    lib.v100_fa_decode_plan_run.argtypes = [ctypes.c_void_p]
    lib.v100_fa_decode_plan_run.restype = ctypes.c_int32
    lib.v100_fa_decode_plan_destroy.argtypes = [ctypes.c_void_p]
    lib.v100_fa_decode_plan_destroy.restype = None


def bench_cuda_us(fn, warmup=10, iters=40, calls_per_event=1):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    calls = range(calls_per_event)
    for _ in range(iters):
        s.record()
        for _ in calls:
            fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0 / calls_per_event)
    return statistics.median(ts)


def bench_1cat_us(lib, sess, stream, ev_s, ev_e, desc, warmup=10, iters=40, calls_per_event=1):
    for _ in range(warmup):
        st = lib.onecat_paged_attention(sess, ctypes.byref(desc), stream)
        if st != 0:
            raise RuntimeError(f"onecat status={st}: {lib.onecat_last_error().decode()}")
    lib.onecat_stream_sync(stream)
    ts = []
    us = ctypes.c_float(0.0)
    calls = range(calls_per_event)
    for _ in range(iters):
        lib.onecat_event_record(ev_s, stream)
        for _ in calls:
            st = lib.onecat_paged_attention(sess, ctypes.byref(desc), stream)
            if st != 0:
                raise RuntimeError(f"onecat status={st}: {lib.onecat_last_error().decode()}")
        lib.onecat_event_record(ev_e, stream)
        lib.onecat_event_sync(ev_e)
        lib.onecat_event_elapsed_us(ev_s, ev_e, ctypes.byref(us))
        ts.append(us.value / calls_per_event)
    return statistics.median(ts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cat_so", nargs="?", default="build_1cat/lib1cat_sm70.so")
    parser.add_argument("our_so", nargs="?", default="build_c/libv100_flash_attn.so")
    parser.add_argument("--check-decode", action="store_true",
                        help="Fail if any unrounded 2 MiB decode median exceeds 1CatRT or MaxDiff exceeds 1e-3")
    parser.add_argument("--plan", action="store_true",
                        help="Time a reusable fixed-buffer plan in the 2 MiB column, excluding creation")
    parser.add_argument("--decode-calls-per-event", type=int, default=1,
                        help="Queue this many decode calls between events and report time per call")
    args = parser.parse_args()
    if args.decode_calls_per_event < 1:
        parser.error("--decode-calls-per-event must be positive")
    timing = dict(warmup=10, iters=40, calls_per_event=args.decode_calls_per_event)

    cat = load_1cat(args.cat_so)
    ours = load_ours(args.our_so)
    if args.plan:
        bind_plan_api(ours)

    sess = ctypes.c_void_p()
    assert cat.onecat_session_create(0, ctypes.byref(sess)) == 0
    cat_stream = cat.onecat_session_compute_stream(sess)
    ev_s, ev_e = ctypes.c_void_p(), ctypes.c_void_p()
    assert cat.onecat_event_create(sess, True, ctypes.byref(ev_s)) == 0
    assert cat.onecat_event_create(sess, True, ctypes.byref(ev_e)) == 0

    torch.manual_seed(42)
    dev, dt = "cuda", torch.float16
    ws_cat = torch.empty(64 * 1024 * 1024, device=dev, dtype=torch.uint8)  # 64 MiB for 1CatRT
    ws_our = torch.empty(2 * 1024 * 1024, device=dev, dtype=torch.uint8)   #  2 MiB for Ours
    cu_stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    print("=" * 104)
    print("1. PREFILL (C ABI vs C ABI, causal, FP16): 1CatRT v2.0.0 (6a24bfa) vs libv100_flash_attn.so")
    print("=" * 104)
    print(f"{'Config':<36} | {'1CatRT (ms)':>11} | {'Ours (ms)':>10} | {'Speedup':>8} | {'MaxDiff':>8}")
    print("-" * 104)

    prefill_cases = [
        (2, 1024, 32, 32,  64, 16),
        (2, 2048, 32, 32,  64, 16),
        (2, 1024, 32, 32, 128, 16),
        (2, 2048, 32, 32, 128, 16),
        (2, 4096, 32, 32, 128, 16),
        (2, 4096, 32,  8, 128, 16),
        (2, 1024, 16, 16, 256, 16),
        (2, 2048, 16, 16, 256, 16),
        (2, 2048, 32,  8, 256, 16),
        (2, 4096, 16,  4, 256, 16),
    ]
    for B, N, Hq, Hk, D, blk in prefill_cases:
        q = torch.randn(B, N, Hq, D, device=dev, dtype=dt)
        k = torch.randn(B, N, Hk, D, device=dev, dtype=dt)
        v = torch.randn(B, N, Hk, D, device=dev, dtype=dt)
        n_pages = N // blk
        kc = k.view(B * n_pages, blk, Hk, D).contiguous()
        vc = v.view(B * n_pages, blk, Hk, D).contiguous()
        bt = torch.arange(B * n_pages, device=dev, dtype=torch.int32).view(B, n_pages)
        sl = torch.full((B,), N, device=dev, dtype=torch.int32)
        qsl = torch.arange(0, (B + 1) * N, N, device=dev, dtype=torch.int32)
        out_cat = torch.empty(B * N, Hq, D, device=dev, dtype=dt)
        out_our = torch.empty(B, N, Hq, D, device=dev, dtype=dt)
        torch.cuda.synchronize()

        desc = OnecatPagedAttnDesc(
            q=q.data_ptr(), k_cache=kc.data_ptr(), v_cache=vc.data_ptr(),
            k_scales=0, v_scales=0, block_table=bt.data_ptr(), seq_lens=sl.data_ptr(),
            query_start_loc=qsl.data_ptr(), output=out_cat.data_ptr(),
            workspace=ws_cat.data_ptr(), workspace_bytes=ws_cat.numel(),
            num_seqs=B, num_tokens=B * N, max_q_len=N, max_kv_len=N,
            max_blocks_per_seq=n_pages, num_q_heads=Hq, num_kv_heads=Hk,
            head_dim=D, block_size=blk, sliding_window=0,
            softmax_scale=D ** -0.5, kv_codec=0, is_causal=True,
        )
        t_cat = bench_1cat_us(cat, sess, cat_stream, ev_s, ev_e, desc, warmup=5, iters=25) / 1000.0
        def run_our_fwd():
            st = ours.v100_fa_fwd_fp16(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), out_our.data_ptr(),
                B, N, N, Hq, Hk, D, D ** -0.5, True, cu_stream)
            assert st == 0
        t_our = bench_cuda_us(run_our_fwd, warmup=5, iters=25) / 1000.0
        diff = (out_cat.view(B, N, Hq, D).float() - out_our.float()).abs().max().item()
        lbl = f"B={B} N={N:4d} H={Hq:2d}/{Hk:<2d} D={D:3d} p{blk}"
        print(f"{lbl:<36} | {t_cat:>11.3f} | {t_our:>10.3f} | {t_cat/t_our:>7.2f}x | {diff:>8.2e}")

    print("\n" + "=" * 112)
    print("2. PAGED DECODE (C ABI vs C ABI, p16/p64, FP16): 1CatRT v2.0.0 (64 MiB ws) vs libv100_flash_attn.so (2 MiB ws)")
    if args.plan:
        print("Ours 2M uses a fixed-buffer plan. Creation and initialization are outside the timed region.")
    if args.decode_calls_per_event > 1:
        print(f"Per-call times for {args.decode_calls_per_event} queued decode calls per event pair, same inputs.")
    print("=" * 112)
    print(f"{'Config':<32} | {'1CatRT':>9} | {'Ours 0B':>9} | {'Ours 2M':>9} | {'vs 2M':>7} | {'BW 2M':>7} | {'MaxDiff':>8}")
    print("-" * 112)

    dec_cases = [
        (1, 32,  8, 128,  2048, 16),
        (1, 32,  8, 128,  4096, 16),
        (1, 32,  8, 128,  8192, 16),
        (1, 32,  8, 128, 16384, 16),
        (4, 32,  8, 128,  4096, 16),
        (4, 32,  8, 128,  8192, 16),
        (8, 32,  8, 128,  8192, 16),
        (16, 32, 8, 128,  4096, 16),
        (1, 32,  4, 128,  8192, 16),
        (1, 32,  8, 256,  4096, 16),
        (1, 32,  8, 256,  8192, 16),
        (4, 32,  8, 256,  4096, 16),
        (1, 32,  8, 128,  8192, 64),
    ]
    failures = []
    for B, Hq, Hk, D, N_kv, blk in dec_cases:
        n_pages = (N_kv + blk - 1) // blk
        q = torch.randn(B, Hq, D, device=dev, dtype=dt)
        kc = torch.randn(B * n_pages, blk, Hk, D, device=dev, dtype=dt)
        vc = torch.randn(B * n_pages, blk, Hk, D, device=dev, dtype=dt)
        bt = torch.arange(B * n_pages, device=dev, dtype=torch.int32).view(B, n_pages)
        sl = torch.full((B,), N_kv, device=dev, dtype=torch.int32)
        qsl = torch.arange(0, B + 1, 1, device=dev, dtype=torch.int32)
        out_cat = torch.empty(B, Hq, D, device=dev, dtype=dt)
        out_our = torch.empty(B, Hq, D, device=dev, dtype=dt)
        torch.cuda.synchronize()

        desc = OnecatPagedAttnDesc(
            q=q.data_ptr(), k_cache=kc.data_ptr(), v_cache=vc.data_ptr(),
            k_scales=0, v_scales=0, block_table=bt.data_ptr(), seq_lens=sl.data_ptr(),
            query_start_loc=qsl.data_ptr(), output=out_cat.data_ptr(),
            workspace=ws_cat.data_ptr(), workspace_bytes=ws_cat.numel(),
            num_seqs=B, num_tokens=B, max_q_len=1, max_kv_len=N_kv,
            max_blocks_per_seq=n_pages, num_q_heads=Hq, num_kv_heads=Hk,
            head_dim=D, block_size=blk, sliding_window=0,
            softmax_scale=D ** -0.5, kv_codec=0, is_causal=True,
        )
        t_cat = bench_1cat_us(cat, sess, cat_stream, ev_s, ev_e, desc, **timing)

        def run_our_0b():
            st = ours.v100_fa_decode_paged_fp16(
                q.data_ptr(), kc.data_ptr(), vc.data_ptr(), bt.data_ptr(), sl.data_ptr(),
                out_our.data_ptr(), 0, 0,
                B, N_kv, n_pages, Hq, Hk, D, blk, D ** -0.5, True, cu_stream)
            assert st == 0

        def run_our_2m():
            st = ours.v100_fa_decode_paged_fp16(
                q.data_ptr(), kc.data_ptr(), vc.data_ptr(), bt.data_ptr(), sl.data_ptr(),
                out_our.data_ptr(), ws_our.data_ptr(), ws_our.numel(),
                B, N_kv, n_pages, Hq, Hk, D, blk, D ** -0.5, True, cu_stream)
            assert st == 0

        t_o0 = bench_cuda_us(run_our_0b, **timing)
        if args.plan:
            plan = ctypes.c_void_p()
            st = ours.v100_fa_decode_plan_create_fp16(
                ctypes.byref(plan), q.data_ptr(), kc.data_ptr(), vc.data_ptr(),
                bt.data_ptr(), sl.data_ptr(), out_our.data_ptr(), ws_our.data_ptr(), ws_our.numel(),
                B, N_kv, n_pages, Hq, Hk, D, blk, D ** -0.5, True, cu_stream)
            if st:
                raise RuntimeError(f"decode plan creation failed with status {st}")

            def run_bound():
                st = ours.v100_fa_decode_plan_run(plan)
                if st:
                    raise RuntimeError(f"decode plan failed with status {st}")

            try:
                out_our.fill_(float("nan"))
                t_o2 = bench_cuda_us(run_bound, **timing)
            finally:
                ours.v100_fa_decode_plan_destroy(plan)
        else:
            t_o2 = bench_cuda_us(run_our_2m, **timing)
        diff = (out_cat.float() - out_our.float()).abs().max().item()
        bw = (2 * B * Hk * N_kv * D * 2) / (t_o2 * 1e-6) / 1e9
        lbl = f"B={B:<2d} {Hq:2d}/{Hk:<2d} D={D:3d} kv={N_kv:<5d} p{blk}"
        print(f"{lbl:<32} | {t_cat:7.1f}us | {t_o0:7.1f}us | {t_o2:7.1f}us | {t_cat/t_o2:6.2f}x | {bw:5.0f}G | {diff:>8.2e}")
        if not (0 < t_o2 <= t_cat and math.isfinite(t_cat) and diff <= 1e-3):
            failures.append(f"{lbl}  speedup={t_cat/t_o2:.8f}x  MaxDiff={diff:.3e}")

    cat.onecat_session_destroy(sess)
    if args.check_decode:
        print(f"Decode check (2 MiB, unrounded medians)  {len(dec_cases) - len(failures)}/{len(dec_cases)} passed")
        if failures:
            raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
