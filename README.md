# v100_flash_attn

FP16 FlashAttention, FlashDecoding, and deterministic backward for **Tesla V100 (`sm_70`)** built on raw `HMMA.884` (`mma.sync.aligned.m8n8k4`) PTX.

- Interfaces: PyTorch SDPA (`BHSD`), FlashAttention (`BSHD` / `THD` varlen / paged KV-cache), xFormers (`BMHK`), and a standalone **C ABI** (`libv100_flash_attn.so`, links only `libcudart`).
- **0 register spills** across all 256 compiled `sm_70` specializations (`ptxas -v -warn-spills`).
- Verified on V100-SXM3-32GB (CUDA 12.8 / PyTorch 2.10): **2718/2718** official PyTorch CUDA SDPA tests, **0** `compute-sanitizer` errors/hazards.

---

## Benchmarks (Tesla V100-SXM3-32GB, FP16)

| Competitor | Scope | Wins | Speedup |
|---|---|---:|---:|
| **PyTorch 2.10 CUTLASS** | Dense Fwd / Bwd / Decode (`5×`) | **25/25** | **1.23–1.83×** Fwd · **1.33–1.80×** Bwd · **4.68–12.18×** Decode |
| **`ai-bond/flash-attention-v100`** | Dense Fwd / Bwd / Decode (`5×`) | **25/25** | **1.10–2.01×** Fwd · **1.13–1.75×** Bwd · **9.93–23.21×** Decode |
| **`1CatAI/1CatRT v2.0.0`** (C ABI) | Prefill / Direct / Plan / ×32 (`5×`) | **49/49** | **1.09–2.09×** Prefill · **1.04–1.16×** Direct · **1.07–1.60×** Plan |
| **`llama.cpp`** (`FLASH_ATTN_EXT`) | Causal Prefill `D=64/128/256` (`5×`) | **8/8** | **1.23–4.23×** |
| **`xFormers 0.0.31`** (`BMHK`) | Fwd + Bwd `D=32..256` (C0/C1) | **24/24** | **1.12–2.78×** |
| **PyTorch 2.10 MATH** | Causal Fwd / Decode (`5×`) | **11/11** | **9.68–25.77×** Fwd · **13.79–31.00×** Decode |
| **End-to-End Qwen3-8B** (`1× V100`) | Prefill + Decode (`FP16 / INT8 / INT4`) | **All** | **79.5 tok/s** INT4 @ 16K (**6.40×** vs CUTLASS, **6.89×** vs `ai-bond`) |

<details>
<summary><b>1. Dense Forward &amp; Backward vs PyTorch CUTLASS &amp; ai-bond (5×, ms)</b></summary>

5-run median `[min–max]`:

| Pass | Config `(B, N, Hq/Hk, D, causal)` | `v100_flash_attn` | PyTorch CUTLASS | vs CUTLASS | `ai-bond` | vs `ai-bond` |
|---|---|---:|---:|---:|---:|---:|
| **Fwd** | `(4, 1024, 16/16, 64, F)` | **0.377** `[0.352–0.378]` | 0.691 `[0.689–0.692]` | **1.83×** | 0.609 `[0.592–0.615]` | **1.62×** |
| **Fwd** | `(4, 2048, 16/16, 64, F)` | **1.333** `[1.244–1.339]` | 2.101 `[2.067–2.110]` | **1.58×** | 1.914 `[1.905–2.061]` | **1.44×** |
| **Fwd** | `(4, 2048, 16/16, 64, T)` | **0.728** `[0.674–0.729]` | 1.211 `[1.209–1.223]` | **1.66×** | 1.465 `[1.458–1.564]` | **2.01×** |
| **Fwd** | `(4, 1024, 16/16, 128, F)` | **0.759** `[0.758–0.764]` | 0.935 `[0.893–0.937]` | **1.23×** | 1.072 `[1.064–1.107]` | **1.41×** |
| **Fwd** | `(4, 2048, 16/16, 128, F)` | **2.813** `[2.798–2.819]` | 3.566 `[3.536–3.592]` | **1.27×** | 3.742 `[3.726–3.981]` | **1.33×** |
| **Fwd** | `(4, 2048, 16/16, 128, T)` | **1.501** `[1.488–1.505]` | 1.981 `[1.893–1.998]` | **1.32×** | 2.087 `[2.085–2.239]` | **1.39×** |
| **Fwd** | `(2, 4096, 32/8, 128, T)` | **5.563** `[5.555–5.663]` | 7.377 `[7.367–7.501]` | **1.33×** | 7.400 `[7.330–7.644]` | **1.33×** |
| **Fwd** | `(2, 2048, 16/16, 256, F)` | **3.273** `[3.251–3.383]` | 5.192 `[5.182–5.207]` | **1.59×** | 3.604 `[3.591–3.699]` | **1.10×** |
| **Fwd** | `(2, 2048, 16/16, 256, T)` | **1.745** `[1.712–1.806]` | 2.800 `[2.794–2.812]` | **1.60×** | 2.020 `[1.998–2.147]` | **1.16×** |
| **Bwd** | `(4, 1024, 16/16, 64, F)` | **1.668** `[1.650–1.681]` | 2.405 `[2.400–2.409]` | **1.44×** | 2.818 `[2.811–2.857]` | **1.69×** |
| **Bwd** | `(4, 2048, 16/16, 64, F)` | **5.806** `[5.799–5.845]` | 7.735 `[7.727–7.752]` | **1.33×** | 9.891 `[9.885–10.249]` | **1.70×** |
| **Bwd** | `(4, 2048, 16/16, 64, T)` | **3.223** `[3.134–3.232]` | 4.671 `[4.666–4.677]` | **1.45×** | 5.647 `[5.630–5.737]` | **1.75×** |
| **Bwd** | `(4, 1024, 16/16, 128, F)` | **2.797** `[2.731–2.802]` | 3.814 `[3.804–3.822]` | **1.36×** | 4.181 `[4.171–4.309]` | **1.50×** |
| **Bwd** | `(4, 2048, 16/16, 128, F)` | **9.684** `[9.645–9.937]` | 13.933 `[13.911–13.952]` | **1.44×** | 15.471 `[15.460–15.612]` | **1.60×** |
| **Bwd** | `(4, 2048, 16/16, 128, T)` | **5.468** `[5.431–5.497]` | 7.860 `[7.854–7.909]` | **1.44×** | 8.681 `[8.647–9.147]` | **1.59×** |
| **Bwd** | `(2, 2048, 16/16, 256, F)` | **12.884** `[12.873–12.938]` | 23.157 `[23.120–23.196]` | **1.80×** | 15.789 `[15.761–15.812]` | **1.23×** |
| **Bwd** | `(2, 2048, 16/16, 256, T)` | **7.219** `[7.155–7.247]` | 11.608 `[11.597–11.646]` | **1.61×** | 8.179 `[8.166–8.217]` | **1.13×** |

</details>

<details>
<summary><b>2. FlashDecoding N_q = 1 vs PyTorch CUTLASS, ai-bond &amp; PyTorch MATH (5×, µs)</b></summary>

5-run median `[min–max]`, `2 MiB` Split-K workspace:

| Config `(B, Hq/Hk, kv, D)` | `v100_flash_attn` | HBM2 BW | CUTLASS | vs CUTL | `ai-bond` | vs `ai-bond` | MATH | vs MATH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1, 32/8, 2048, 128)` | **29.7** `[29.7–29.7]` | 282 GB/s | 179.2 | **6.03×** | 294.9 | **9.93×** | 395.3 | **13.79×** |
| `(1, 32/8, 4096, 128)` | **38.9** `[38.4–38.9]` | 431 GB/s | 317.4 | **8.16×** | 554.0 | **14.24×** | 699.4 | **18.46×** |
| `(1, 32/8, 8192, 128)` | **56.3** `[56.3–56.3]` | 596 GB/s | 582.1 | **10.34×** | 1080.3 | **19.18×** | 1461.2 | **25.95×** |
| `(1, 32/8, 16384, 128)` | **92.2** `[92.2–92.2]` | 728 GB/s | 1122.3 | **12.18×** | 2138.6 | **23.21×** | 2825.2 | **31.00×** |
| `(4, 32/8, 4096, 128)` | **91.1** `[91.1–92.2]` | 736 GB/s | 426.5 | **4.68×** | 1015.3 | **11.14×** | 2507.8 | **27.52×** |
| `(1, 16/16, 8192, 64)` | **61.4** `[61.4–62.5]` | 546 GB/s | 747.5 | **12.17×** | 857.1 | **13.95×** | — | — |
| `(1, 32/8, 8192, 256)` | **96.3** `[95.7–96.3]` | 697 GB/s | 1027.1 | **10.67×** | 2141.2 | **22.24×** | 2823.2 | **29.33×** |
| `(4, 32/8, 4096, 256)` | **167.9** `[167.9–169.0]` | **799 GB/s** | 785.4 | **4.68×** | 2020.4 | **12.03×** | — | — |

</details>

<details>
<summary><b>3. Paged Decode &amp; Causal Prefill vs 1CatAI/1CatRT v2.0.0 (C ABI, 5×)</b></summary>

`libv100_flash_attn.so` uses **2 MiB** decode workspace vs **64 MiB** for [1CatRT v2.0.0](https://github.com/1CatAI/1CatRT) (`6a24bfa`, **32× less**).

**Paged Decode (`5×`, µs):**

| Shape | 1CatRT (64 MiB) | Direct (2 MiB) | vs Direct | Plan (2 MiB) | vs Plan | Plan ×32 | vs ×32 | MaxDiff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B=1 32/8 D=128 kv=2048 p16` | 26.6 `[26.6–27.6]` | **23.6** `[22.5–23.6]` | **1.13×** | **19.5** `[19.5–19.5]` | **1.39×** | **14.6** `[14.4–15.0]` | **1.60×** | `1.22e-4` |
| `B=1 32/8 D=128 kv=4096 p16` | 36.9 `[36.9–36.9]` | **31.7** `[31.7–32.3]` | **1.16×** | **28.7** `[28.2–28.7]` | **1.29×** | **23.3** `[23.3–23.4]` | **1.36×** | `6.10e-5` |
| `B=1 32/8 D=128 kv=8192 p16` | 55.3 `[55.3–55.3]` | **50.2** `[50.2–50.2]` | **1.10×** | **46.1** `[46.1–46.1]` | **1.20×** | **41.3** `[41.2–41.6]` | **1.20×** | `3.05e-5` |
| `B=1 32/8 D=128 kv=16384 p16` | 93.2 `[92.2–93.7]` | **87.0** `[86.0–87.0]` | **1.07×** | **82.9** `[81.9–82.9]` | **1.12×** | **77.5** `[77.1–77.6]` | **1.12×** | `3.05e-5` |
| `B=4 32/8 D=128 kv=4096 p16` | 92.2 `[92.2–93.2]` | **86.0** `[86.0–86.0]` | **1.07×** | **81.9** `[81.4–82.9]` | **1.13×** | **77.2** `[77.2–77.5]` | **1.12×** | `6.10e-5` |
| `B=4 32/8 D=128 kv=8192 p16` | 169.5 `[163.8–171.0]` | **156.7** `[156.2–157.7]` | **1.08×** | **152.6** `[151.6–153.6]` | **1.11×** | **147.7** `[147.6–147.9]` | **1.10×** | `6.10e-5` |
| `B=8 32/8 D=128 kv=8192 p16` | 313.9 `[313.3–322.6]` | **294.9** `[294.9–297.0]` | **1.06×** | **291.8** `[291.8–293.9]` | **1.09×** | **287.2** `[286.8–287.3]` | **1.08×** | `6.10e-5` |
| `B=16 32/8 D=128 kv=4096 p16` | 313.3 `[312.3–319.5]` | **295.4** `[294.9–295.9]` | **1.06×** | **291.3** `[290.8–293.4]` | **1.08×** | **287.1** `[287.0–289.5]` | **1.07×** | `6.10e-5` |
| `B=1 32/4 D=128 kv=8192 p16` | 36.9 `[36.9–36.9]` | **34.3** `[33.8–34.8]` | **1.08×** | **30.7** `[30.7–30.7]` | **1.20×** | **26.5** `[26.5–26.5]` | **1.25×** | `3.05e-5` |
| `B=1 32/8 D=256 kv=4096 p16` | 53.2 `[53.2–54.3]` | **50.2** `[50.2–51.2]` | **1.06×** | **46.1** `[46.1–47.1]` | **1.15×** | **42.4** `[42.4–42.5]` | **1.17×** | `6.10e-5` |
| `B=1 32/8 D=256 kv=8192 p16` | 90.1 `[89.1–90.1]` | **86.0** `[85.0–86.0]` | **1.05×** | **81.9** `[81.9–81.9]` | **1.10×** | **78.0** `[77.9–78.1]` | **1.11×** | `3.05e-5` |
| `B=4 32/8 D=256 kv=4096 p16` | 163.8 `[163.8–164.9]` | **157.7** `[156.7–158.7]` | **1.04×** | **153.6** `[153.6–153.6]` | **1.07×** | **149.4** `[149.4–149.6]` | **1.08×** | `6.10e-5` |
| `B=1 32/8 D=128 kv=8192 p64` | 53.2 `[53.2–53.2]` | **50.2** `[49.2–50.2]` | **1.06×** | **46.1** `[46.1–46.1]` | **1.15×** | **42.0** `[42.0–42.1]` | **1.17×** | `3.05e-5` |

**Causal Prefill (`5×`, ms):**

| Shape | 1CatRT (ms) | `v100_flash_attn` (ms) | Speedup | MaxDiff |
|---|---:|---:|---:|---:|
| `B=2 N=1024 H=32/32 D=64 p16` | 0.381 `[0.381–0.382]` | **0.203** `[0.203–0.205]` | **1.88×** | `9.77e-4` |
| `B=2 N=2048 H=32/32 D=64 p16` | 1.388 `[1.388–1.389]` | **0.664** `[0.660–0.667]` | **2.09×** | `4.88e-4` |
| `B=2 N=1024 H=32/32 D=128 p16` | 0.702 `[0.691–0.715]` | **0.430** `[0.421–0.441]` | **1.63×** | `9.77e-4` |
| `B=2 N=2048 H=32/32 D=128 p16` | 2.569 `[2.525–2.598]` | **1.439** `[1.424–1.486]` | **1.79×** | `9.77e-4` |
| `B=2 N=4096 H=32/32 D=128 p16` | 9.713 `[9.665–10.152]` | **5.701** `[5.662–5.748]` | **1.70×** | `9.77e-4` |
| `B=2 N=4096 H=32/8 D=128 p16` | 9.397 `[9.377–9.780]` | **5.670** `[5.622–5.728]` | **1.66×** | `9.77e-4` |
| `B=2 N=1024 H=16/16 D=256 p16` | 0.693 `[0.681–0.701]` | **0.512** `[0.501–0.516]` | **1.35×** | `9.77e-4` |
| `B=2 N=2048 H=16/16 D=256 p16` | 2.177 `[2.145–2.266]` | **1.690** `[1.675–1.692]` | **1.29×** | `9.77e-4` |
| `B=2 N=2048 H=32/8 D=256 p16` | 3.753 `[3.751–3.808]` | **3.428** `[3.410–3.437]` | **1.09×** | `9.77e-4` |
| `B=2 N=4096 H=16/4 D=256 p16` | 7.391 `[7.074–7.394]` | **6.678** `[6.645–6.711]` | **1.11×** | `9.77e-4` |

</details>

<details>
<summary><b>4. Causal Prefill vs llama.cpp (FLASH_ATTN_EXT, sm_70, 5×, ms)</b></summary>

Measured against upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) `test-backend-ops perf -o FLASH_ATTN_EXT` (`type_K=f16, type_V=f16, mask=1`, `B=1`):

| Shape `(D, Hq/Hk, N_q, N_kv)` | `llama.cpp` (ms) | `v100_flash_attn` (ms) | Speedup |
|---|---:|---:|---:|
| `D=64  H=8/8   q=4096 kv=4096` | 1.900 `[1.898–1.902]` | **0.450** `[0.447–0.451]` | **4.23×** |
| `D=64  H=32/8  q=4096 kv=4096` | 4.000 `[3.997–4.004]` | **1.438** `[1.376–1.443]` | **2.78×** |
| `D=64  H=64/8  q=4096 kv=4096` | 7.447 `[7.445–7.449]` | **2.632** `[2.627–2.643]` | **2.83×** |
| `D=128 H=8/8   q=4096 kv=4096` | 2.818 `[2.814–2.819]` | **0.915** `[0.862–0.933]` | **3.08×** |
| `D=128 H=32/8  q=4096 kv=4096` | 5.569 `[5.517–5.587]` | **2.858** `[2.848–2.862]` | **1.95×** |
| `D=128 H=64/8  q=4096 kv=4096` | 10.990 `[10.899–11.034]` | **5.567** `[5.526–5.651]` | **1.97×** |
| `D=256 H=24/4  q=512  kv=4096` | 1.718 `[1.716–1.780]` | **1.352** `[1.351–1.422]` | **1.27×** |
| `D=256 H=24/4  q=512  kv=16384` | 6.693 `[6.689–6.698]` | **5.441** `[5.435–5.468]` | **1.23×** |

</details>

<details>
<summary><b>5. Dense Forward &amp; Backward vs xFormers 0.0.31 (BMHK, 24/24 PASS)</b></summary>

`B=2, H=16, N=1024`, speed + memory/register resource gates (`benchmarks/compare_resources.py --xformers`):

| Head Dim | Fwd non-causal | Fwd causal | Bwd non-causal | Bwd causal |
|---|---:|---:|---:|---:|
| **`D=32`** | **2.78×** | **2.48×** | **1.64×** | **1.72×** |
| **`D=64`** | **2.10×** | **1.72×** | **1.43×** | **1.44×** |
| **`D=80`** | **1.54×** | **1.45×** | **1.12×** | **1.21×** |
| **`D=96`** | **1.43×** | **1.45×** | **1.29×** | **1.41×** |
| **`D=128`** | **1.24×** | **1.20×** | **1.23×** | **1.37×** |
| **`D=256`** | **1.68×** | **1.60×** | **1.73×** | **1.54×** |

</details>

<details>
<summary><b>6. Causal Prefill vs PyTorch 2.10 MATH (5×, ms)</b></summary>

| Config `(B, N, Hq/Hk, D, causal)` | PyTorch MATH (ms) | `v100_flash_attn` (ms) | Speedup |
|---|---:|---:|---:|
| `(4, 1024, 16/16, 64, T)` | 4.939 `[4.919–5.017]` | **0.214** `[0.214–0.215]` | **23.08×** |
| `(4, 2048, 16/16, 64, T)` | 18.657 `[18.628–18.672]` | **0.724** `[0.674–0.729]` | **25.77×** |
| `(4, 1024, 16/16, 128, T)` | 6.042 `[6.036–6.190]` | **0.426** `[0.421–0.431]` | **14.18×** |
| `(4, 2048, 16/16, 128, T)` | 23.195 `[23.172–23.236]` | **1.493** `[1.452–1.501]` | **15.54×** |
| `(2, 2048, 16/16, 256, T)` | 16.636 `[16.607–16.959]` | **1.718** `[1.674–1.720]` | **9.68×** |

</details>

<details>
<summary><b>7. Numerical Accuracy vs FP32 Reference &amp; Verification Matrix</b></summary>

**Accuracy vs FP32 (`mean_err` / `max_err` / `RMSE`):**

| Regime | Head dim / Shape | `mean_err` | `max_err` | `RMSE` |
|---|---|---:|---:|---:|
| **Forward `O`** (non-causal) | `D ∈ {32, 64, 96, 128, 256}`, `N=512` | `1.5e-5` | `1.8e-4 – 2.7e-4` | `2.0e-5` |
| **Forward `O`** (causal / GQA 4:1) | `D ∈ {32, 64, 80, 128, 256}`, `N=512` | `2.6e-5` | `9.2e-4 – 1.1e-3` | `4.0e-5` |
| **Backward `dQ / dK / dV`** (non-causal) | `D ∈ {32, 64, 96, 128, 256}`, `N=512` | `1.6e-5 – 1.7e-5` | `2.4e-4 – 7.5e-4` | `2.1e-5 – 2.2e-5` |
| **Backward `dQ / dK / dV`** (causal / GQA) | `D ∈ {32, 64, 80, 128, 256}`, `N=512` | `2.2e-5 – 4.7e-5` | `1.1e-3 – 3.3e-3` | `4.2e-5 – 9.4e-5` |
| **Decode `O`** (contiguous & paged) | `D ∈ {64, 128, 256}`, `kv=2048..4096` | `7.0e-6 – 1.2e-5` | `4.1e-5 – 5.9e-5` | `8.0e-6 – 1.6e-5` |

**Verification:**

| Suite | Result | Notes |
|---|---|---|
| Official PyTorch CUDA SDPA (`test_transformers.py`) | **2718/2718 PASS** | `0` failures, `7186` skipped (`sm_80+`), PyTorch 2.10 + CUDA 12.8 |
| Standalone C ABI Decode Plan (`test_decode_plan.py`) | **12/12 PASS** | Dual streams, CUDA Graph replay, guard bytes, invalid-arg rejection |
| Core drop-in, I/O parity, varlen, paged KV, full suite | **ALL PASS** | `test_optimized_paths`, `test_dropin_apis`, `test_full_suite`, `check_io_parity` |
| Resource + speed gates vs CUTLASS, `ai-bond`, xFormers | **167/167 PASS** | `49/49` binary + `24/24` xFormers + `14/14` training + `80/80` sweeps |
| `ptxas` (`sm_70`) | **256/256 spill-free** | `0` bytes spill stores, `0` bytes spill loads |
| `compute-sanitizer` (`memcheck` & `racecheck`) | **0 errors / 0 hazards** | Forward, backward, paged decode, and Decode Plan |

</details>

<details>
<summary><b>8. End-to-End Qwen3-8B (FP16 / INT8 / INT4, B=1 &amp; B=4) &amp; Qwen3-1.7B Training on 1× V100 (5×)</b></summary>

Full 36-layer **Qwen3-8B** (`H=4096, FFN=12288, GQA 32/8, D=128`, RMSNorm, QK-Norm, RoPE, SwiGLU) and 28-layer **Qwen3-1.7B** (`H=2048, FFN=6144, 16/8, D=128`) on 1× V100-32GB, swapping only the attention provider (`benchmarks/bench_e2e_llm.py`). Decode uses CUDA Graph replay for all PyTorch-stream providers (`v100_c` uses `v100_fa_decode_plan_run`) and fused `sm_70` dequant-GEMV for `W8A16` / `W4A16`.

**36-Layer End-to-End Output Parity vs PyTorch MATH (FP16):**
- Prefill `N=2048`: `v100_pt` / `v100_c` `mean_diff = 0.005207`, `max_diff = 0.037598` (matches CUTLASS `0.005213 / 0.037109`, `ai-bond` `0.005200 / 0.041016`).
- Decode `kv=4096`: `v100_c` `mean_diff = 0.003912`, `max_diff = 0.020996` (CUTLASS `0.004055 / 0.019531`, `1CatRT` `0.004705 / 0.021973`, `ai-bond` `0.004720 / 0.023438`).

**Qwen3-8B End-to-End Decode — Single-Stream `B=1, kv=16384` &amp; Batched `B=4, kv=4096` (36L, CUDA Graph, 5× median):**

| Quant / Batch | `v100_c` (Plan) | `v100_pt` | PyTorch CUTLASS | `ai-bond` | PyTorch MATH | `v100_c` vs CUTL / `ai-bond` / MATH |
|---|---:|---:|---:|---:|---:|---:|
| **FP16** `B=1, 16K` (~14.4 GB) | **39.0 tok/s** (`25.6 ms`) | **38.8 tok/s** | 10.7 tok/s (`93.7 ms`) | 10.0 tok/s (`99.8 ms`) | 7.9 tok/s (`126.5 ms`) | **3.66× / 3.89× / 4.93×** |
| **INT8** `B=1, 16K` (~7.2 GB) | **63.6 tok/s** (`15.7 ms`) | **63.2 tok/s** | 12.0 tok/s (`83.6 ms`) | 11.1 tok/s (`89.9 ms`) | 8.6 tok/s (`116.7 ms`) | **5.32× / 5.72× / 7.42×** |
| **INT4** `B=1, 16K` (~3.6 GB) | **79.0 tok/s** (`12.7 ms`) | **78.3 tok/s** | 12.4 tok/s (`80.5 ms`) | 11.5 tok/s (`86.8 ms`) | 8.8 tok/s (`113.6 ms`) | **6.36× / 6.86× / 8.98×** |
| **FP16** `B=4, 4K` (total tok/s) | **135.0 tok/s** (`29.6 ms`) | **134.7 tok/s** | 59.0 tok/s (`67.8 ms`) | 62.8 tok/s (`63.7 ms`) | 33.1 tok/s (`120.7 ms`) | **2.29× / 2.15× / 4.07×** |
| **INT8** `B=4, 4K` (total tok/s) | **105.1 tok/s** (`38.1 ms`) | **105.0 tok/s** | 52.5 tok/s (`76.3 ms`) | 55.5 tok/s (`72.1 ms`) | 31.0 tok/s (`128.8 ms`) | **2.00× / 1.89× / 3.38×** |
| **INT4** `B=4, 4K` (total tok/s) | **156.1 tok/s** (`25.6 ms`) | **155.9 tok/s** | 62.9 tok/s (`63.6 ms`) | 67.1 tok/s (`59.6 ms`) | 34.3 tok/s (`116.8 ms`) | **2.48× / 2.33× / 4.56×** |

*(Additional `B=1` INT4 points: `kv=4096` **93.2 tok/s** vs 37.8 CUTLASS / 33.6 `ai-bond` / 28.8 MATH; `kv=8192` **87.9 tok/s** vs 23.7 CUTLASS / 20.5 `ai-bond` / 15.7 MATH. Fair Eager-vs-Eager check at `B=1, kv=16384` where `1CatRT` uses its external session stream: `v100_c_eager` `32.78 / 29.56 / 30.15 ms` vs `1CatRT` `32.82 / 29.58 / 30.18 ms` in FP16 / INT8 / INT4, both host-dispatch-bound in Python eager; see Table 3 for isolated C ABI decode.)*

**Qwen3-8B End-to-End Prefill (FP16, `B=1`, 36 layers, TTFT &amp; tok/s, 5×):**

| SeqLen | `v100_pt` / `v100_c` | PyTorch CUTLASS | `ai-bond` | `1CatRT v2.0.0` | PyTorch MATH |
|---|---:|---:|---:|---:|---:|
| `N=2048` | **413.1 ms** (**4958 tok/s**) | 423.2 ms (4840/s) | 424.5 ms (4825/s) | 429.2 ms (4771/s) | 797.8 ms (2567/s) |
| `N=4096` | **856.6 ms** (**4781 tok/s**) | 898.4 ms (4559/s) | 900.4 ms (4549/s) | 927.0 ms (4418/s) | 2411.3 ms (1699/s) |
| `N=8192` | **1903.0 ms** (**4305 tok/s**) | 2067.8 ms (3962/s) | 2061.4 ms (3974/s) | 2195.3 ms (3732/s) | OOM (32 GB) |

**Qwen3-1.7B End-to-End Training Step (FP16, 28 layers, Fwd + Bwd, 5×):**

| Batch × Seq | `v100_pt` | PyTorch CUTLASS | `ai-bond` | vs CUTLASS / `ai-bond` |
|---|---:|---:|---:|---:|
| `2 × 2048` | **681.7 ms** (**6009 tok/s**) | 705.6 ms (5805/s) | 724.5 ms (5654/s) | **1.04× / 1.06×** |
| `1 × 4096` | **783.9 ms** (**5225 tok/s**) | 824.1 ms (4971/s) | 856.4 ms (4783/s) | **1.05× / 1.09×** |

</details>

---

## Kernels

- **Forward** ([csrc/v100_flash_attn_fwd.cuh](csrc/v100_flash_attn_fwd.cuh)): 2×2 quad-pair `HMMA.884`, `S/P` stays in registers (no SMEM round-trip), XOR-swizzled `K`, optional paired `V` loads. Supports `D ∈ {32, 64, 72..120, 128, 256}`, GQA/MQA, varlen, sliding window, softcap, ALiBi, Philox dropout.
- **Backward** ([csrc/v100_dense_bwd.cuh](csrc/v100_dense_bwd.cuh), [csrc/v100_flash_attn_bwd.cuh](csrc/v100_flash_attn_bwd.cuh)): deterministic zero-atomic 2-pass `HMMA.884`; fused `Delta` in `dQ`, warp-paired `dK/dV` for `D ≥ 128`, C++ autograd fast path.
- **Decode** ([csrc/v100_flash_decoding_hmma.cuh](csrc/v100_flash_decoding_hmma.cuh), [csrc/v100_flash_decoding.cuh](csrc/v100_flash_decoding.cuh)): 4-warp `HMMA.884` paged GQA (`G ∈ {4, 8}`, `D ∈ {128, 256}`), single-launch Split-K with last-CTA reduction, dedicated 8-KV-head `D=256` specialization, plus sub-warp 128-bit LDG fallback for contiguous/irregular/windowed/fused-append cases.

---

## Build & Flags

Requires CUDA 12.x (`sm_70`) and optionally PyTorch.

```bash
# 1. Standalone Zero-PyTorch C ABI shared library (links only libcudart)
cmake -B build_c -DCMAKE_BUILD_TYPE=Release && cmake --build build_c -j

# 2. PyTorch drop-in extension (default: 0 B temporary decode memory)
TORCH_CUDA_ARCH_LIST=7.0 python setup.py build_ext --inplace

# 3. PyTorch extension with a 2 MiB Split-K workspace limit
V100_FA_DECODE_SPLIT_BYTES=2097152 TORCH_CUDA_ARCH_LIST=7.0 python setup.py build_ext --inplace
```

| Flag | Scope | Default | Effect |
|---|---|---|---|
| `V100_FA_DECODE_SPLITK=1` | Build | `0` | Enable unbounded Split-K decode by default |
| `V100_FA_DECODE_SPLIT_BYTES=<N>` | Build | `0` | Enable Split-K decode with default byte cap `<N>` |
| `V100_FA_SPLIT_BYTES=<N>` | Runtime | *(build)* | Override decode Split-K cap (`0` disables Split-K) |
| `V100_FA_FUSED_BWD=1` | Runtime | `0` | Experimental single-pass atomic backward (off in deterministic mode) |

---

## Usage

```python
import torch, v100_flash_attn as vfa

# 1. Global PyTorch SDPA drop-in (BHSD)
with vfa.use_v100_flash_attention():
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

# 2. FlashAttention-2/3 API (BSHD, fwd + deterministic bwd)
out = vfa.flash_attn_func(q, k, v, causal=True)

# 3. Contiguous / Paged KV-cache decode (BSHD)
out = vfa.flash_attn_with_kvcache(q, k_cache, v_cache, cache_seqlens=seqlens, block_table=bt, causal=True)
```

### Zero-PyTorch C ABI + CUDA Graph Decode Plan

Header: [csrc/v100_flash_attn_c_api.h](csrc/v100_flash_attn_c_api.h). Use `v100_fa_decode_paged_fp16` when buffer addresses or streams vary, or create a reusable plan (FP16 `D ∈ {128, 256}`, GQA `4/8`, 16-byte aligned pointers, capturable in CUDA Graphs):

```cpp
v100_fa_decode_plan* plan = nullptr;
int st = v100_fa_decode_plan_create_fp16(
    &plan, q, k, v, block_table, lengths, out, workspace, workspace_bytes,
    B, max_kv_len, max_blocks_per_seq, H_q, H_kv, D, block_size, scale, true, stream);
for (int step = 0; st == 0 && step < num_steps; ++step) {
    // Update q / kv / block_table / lengths in place on stream, then run:
    st = v100_fa_decode_plan_run(plan);
}
v100_fa_decode_plan_destroy(plan);
```

---

## Verify & Reproduce

```bash
export PYTHONPATH="$PWD"

# Unit, API, I/O parity, and Decode Plan tests
python tests/test_decode_plan.py build_c/libv100_flash_attn.so
python tests/test_optimized_paths.py
python tests/test_dropin_apis.py
python tests/test_full_suite.py
python tests/check_io_parity.py

# Official PyTorch CUDA SDPA suite (2718 executed, 0 failures)
python tests/run_pytorch_sdpa_tests.py

# 5x repeated benchmarks + FP32 numerical error audit
python benchmarks/bench_5x_suite.py --repeats 5 \
  --cat-so build_1cat/lib1cat_sm70.so --our-so build_c/libv100_flash_attn.so

# End-to-end single-GPU Qwen3-8B (FP16/INT8/INT4) & Qwen3-1.7B training benchmark
python benchmarks/bench_e2e_llm.py --repeats 5 \
  --cat-so build_1cat/lib1cat_sm70.so --our-so build_c/libv100_flash_attn.so

# Memory & shared-memory race checks
compute-sanitizer --tool memcheck --error-exitcode 1 python tests/test_decode_plan.py build_c/libv100_flash_attn.so
compute-sanitizer --tool memcheck --error-exitcode 1 python tests/test_optimized_paths.py
```
