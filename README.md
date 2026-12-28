# v100_flash_attn

FP16 FlashAttention, FlashDecoding, and deterministic backward for **Tesla V100 (`sm_70`)** built on raw `HMMA.884` (`mma.sync.aligned.m8n8k4`) PTX.

- Interfaces: PyTorch SDPA (`BHSD`), FlashAttention (`BSHD` / `THD` varlen / paged KV-cache), xFormers (`BMHK`), and a standalone **C ABI** (`libv100_flash_attn.so`, links only `libcudart`).
- **0 register spills** across all 1384 compiled `sm_70` specializations (`ptxas -v -warn-spills`).
- Verified on V100-SXM3-32GB (CUDA 12.8 / PyTorch 2.10): **2718/2718** official PyTorch CUDA SDPA tests, **0** `compute-sanitizer` errors/hazards.

---

## Benchmarks (Tesla V100-SXM3-32GB, FP16)

| Competitor | Scope | Wins | Speedup |
|---|---|---:|---:|
| **PyTorch 2.10 CUTLASS** | Dense Fwd / Bwd / Decode (`5×`) | **25/25** | **1.23–1.99×** Fwd · **1.34–1.81×** Bwd · **4.68–12.18×** Decode |
| **`ai-bond/flash-attention-v100`** | Dense Fwd / Bwd / Decode (`5×`) | **25/25** | **1.11–1.98×** Fwd · **1.14–1.79×** Bwd · **9.93–23.21×** Decode |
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
| **Fwd** | `(4, 1024, 16/16, 64, F)` | **0.347** `[0.346–0.378]` | 0.691 `[0.688–0.693]` | **1.99×** | 0.603 `[0.578–0.606]` | **1.74×** |
| **Fwd** | `(4, 2048, 16/16, 64, F)` | **1.325** `[1.232–1.325]` | 2.087 `[2.071–2.096]` | **1.57×** | 1.929 `[1.894–2.066]` | **1.46×** |
| **Fwd** | `(4, 2048, 16/16, 64, T)` | **0.735** `[0.671–0.737]` | 1.207 `[1.206–1.210]` | **1.64×** | 1.457 `[1.456–1.571]` | **1.98×** |
| **Fwd** | `(4, 1024, 16/16, 128, F)` | **0.759** `[0.757–0.765]` | 0.937 `[0.888–0.940]` | **1.23×** | 1.062 `[1.059–1.103]` | **1.40×** |
| **Fwd** | `(4, 2048, 16/16, 128, F)` | **2.786** `[2.784–2.798]` | 3.561 `[3.515–3.595]` | **1.28×** | 3.736 `[3.730–3.951]` | **1.34×** |
| **Fwd** | `(4, 2048, 16/16, 128, T)` | **1.492** `[1.489–1.506]` | 1.965 `[1.945–2.003]` | **1.32×** | 2.086 `[2.083–2.205]` | **1.40×** |
| **Fwd** | `(2, 4096, 32/8, 128, T)` | **5.530** `[5.520–5.596]` | 7.354 `[7.294–7.425]` | **1.33×** | 7.334 `[7.320–7.834]` | **1.33×** |
| **Fwd** | `(2, 2048, 16/16, 256, F)` | **3.253** `[3.239–3.321]` | 5.204 `[5.191–5.215]` | **1.60×** | 3.608 `[3.603–3.660]` | **1.11×** |
| **Fwd** | `(2, 2048, 16/16, 256, T)` | **1.717** `[1.689–1.737]` | 2.807 `[2.801–2.814]` | **1.63×** | 2.033 `[2.000–2.109]` | **1.18×** |
| **Bwd** | `(4, 1024, 16/16, 64, F)` | **1.593** `[1.554–1.598]` | 2.374 `[2.372–2.380]` | **1.49×** | 2.792 `[2.774–2.794]` | **1.75×** |
| **Bwd** | `(4, 2048, 16/16, 64, F)` | **5.783** `[5.723–5.788]` | 7.723 `[7.702–7.730]` | **1.34×** | 9.834 `[9.829–10.024]` | **1.70×** |
| **Bwd** | `(4, 2048, 16/16, 64, T)` | **3.138** `[3.026–3.148]` | 4.662 `[4.639–4.668]` | **1.49×** | 5.610 `[5.605–5.865]` | **1.79×** |
| **Bwd** | `(4, 1024, 16/16, 128, F)` | **2.672** `[2.599–2.675]` | 3.789 `[3.786–3.798]` | **1.42×** | 4.171 `[4.141–4.356]` | **1.56×** |
| **Bwd** | `(4, 2048, 16/16, 128, F)` | **9.684** `[9.635–9.741]` | 13.922 `[13.916–13.930]` | **1.44×** | 15.362 `[15.358–15.398]` | **1.59×** |
| **Bwd** | `(4, 2048, 16/16, 128, T)` | **5.429** `[5.423–5.489]` | 7.821 `[7.819–7.900]` | **1.44×** | 8.630 `[8.620–9.092]` | **1.59×** |
| **Bwd** | `(2, 2048, 16/16, 256, F)` | **12.811** `[12.797–12.914]` | 23.149 `[23.123–23.155]` | **1.81×** | 15.751 `[15.710–15.835]` | **1.23×** |
| **Bwd** | `(2, 2048, 16/16, 256, T)` | **7.131** `[7.125–7.208]` | 11.594 `[11.579–11.612]` | **1.63×** | 8.123 `[8.104–8.180]` | **1.14×** |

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
| `ptxas` (`sm_70`) | **1384/1384 spill-free** | `0` bytes spill stores, `0` bytes spill loads |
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
| `2 × 2048` | **681.6 ms** (**6009 tok/s**) | 702.3 ms (5832/s) | 722.9 ms (5666/s) | **1.03× / 1.06×** |
| `1 × 4096` | **784.0 ms** (**5225 tok/s**) | 825.5 ms (4962/s) | 854.7 ms (4793/s) | **1.05× / 1.09×** |

</details>

<details>
<summary><b>9. Persistent FA Megakernels: Varlen/Mixed Forward &amp; 1-Launch Backward (5×)</b></summary>

Both persistent megakernels use zero-memset monotonic generation counters and L2 `atomicAdd` work-stealing with **0 register spills** and **0 `compute-sanitizer` errors/hazards** (`benchmarks/bench_persistent_megakernels.py`), bit-exact with legacy paths (`torch.equal`).

**Persistent Varlen &amp; Mixed Chunked-Prefill/Decode Forward (`V100_FA_PERSISTENT_VARLEN=0` vs `1`, 5×, ms):**

| Workload (`causal=True`) | Legacy Grid | Persistent Megakernel | Speedup |
|---|---:|---:|---:|
| Unbalanced `D=64` `[64, 64, 128, 256, 4096]` `32/8` | 1.407 `[1.275–1.415]` | **1.347** `[1.339–1.353]` | **1.04×** |
| Unbalanced `D=128` `[64, 64, 128, 256, 4096]` `32/8` | 2.872 `[2.850–2.888]` | **2.746** `[2.732–2.766]` | **1.05×** |
| Unbalanced `D=128` `[32..256, 8192]` `B=8` `32/8` | 10.897 `[10.857–10.923]` | **10.707** `[10.638–10.743]` | **1.02×** |
| Unbalanced `D=256` `[64, 64, 128, 256, 4096]` `16/4` | 3.410 `[3.388–3.422]` | **3.325** `[3.305–3.366]` | **1.03×** |
| Mixed `D=128` `1×512` prefill + `15×1` decode @ 4K | 1.257 `[1.256–1.337]` | **1.241** `[1.239–1.242]` | **1.01×** |
| Mixed `D=128` `1×1024` prefill + `31×1` decode @ 4K | 2.851 `[2.840–2.875]` | **2.769** `[2.728–2.822]` | **1.03×** |
| Mixed `D=128` `2×512` prefill + `30×1` decode @ 2–8K | 3.293 `[3.247–3.303]` | **2.881** `[2.881–2.897]` | **1.14×** |
| Mixed `D=64` `1×1024` prefill + `31×1` decode @ 4K | 1.382 `[1.364–1.394]` | **1.356** `[1.345–1.363]` | **1.02×** |

**Persistent Single-Launch Deterministic Backward with Software PDL (`Delta + dQ + dK/dV`, `K/V` staging overlapped with `Delta` tail, 5×, ms):**

| Config `(B, H, N, D, causal)` | CUTLASS | 2-Pass `dense_bwd` | 1-Launch SW-PDL | vs 2-Pass | vs CUTLASS |
|---|---:|---:|---:|---:|---:|
| `(4, 16, 1024, 32, T)` | 1.170 | 0.638 | **0.602** `[0.601–0.605]` | **1.06×** | **1.94×** |
| `(2, 16, 512, 64, T)` | 0.414 | 0.312 | **0.279** `[0.276–0.282]` | **1.12×** | **1.49×** |
| `(4, 16, 1024, 64, F)` | 2.383 | 1.684 | **1.604** `[1.594–1.610]` | **1.05×** | **1.49×** |
| `(4, 16, 1024, 64, T)` | 1.599 | 0.918 | **0.863** `[0.850–0.867]` | **1.06×** | **1.85×** |
| `(4, 16, 2048, 64, F)` | 7.725 | 5.890 | **5.761** `[5.745–5.801]` | **1.02×** | **1.34×** |
| `(4, 16, 2048, 64, T)` | 4.669 | 3.220 | **3.144** `[3.099–3.153]` | **1.02×** | **1.49×** |
| `(2, 16, 512, 128, T)` | 0.593 | 0.425 | **0.357** `[0.354–0.359]` | **1.19×** | **1.66×** |
| `(4, 16, 1024, 128, F)` | 3.782 | 2.751 | **2.658** `[2.633–2.658]` | **1.04×** | **1.42×** |
| `(4, 16, 1024, 128, T)` | 2.593 | 1.656 | **1.628** `[1.625–1.632]` | **1.02×** | **1.59×** |

</details>

<details>
<summary><b>10. Paged Varlen KV &amp; Native INT8 per-token-head KV-Cache (5×, ms)</b></summary>

Compile-time specialized `IS_PAGED` and `IS_INT8_KV` paths with **0 register spills**, **0 `compute-sanitizer` errors/hazards**, CUDA Graph capture/replay, and `torch.compile(fullgraph=True)` via `torch.library.custom_op` (`benchmarks/bench_paged_varlen_int8_kv.py`, `page_size=16`).

**Paged Varlen (`block_table`, `seqused_k`) vs Contiguous Varlen &amp; Manual Gather (`5×`, ms):**

| Workload | Contiguous | Gather + Contig | Paged Varlen | vs Contig | vs Gather |
|---|---:|---:|---:|---:|---:|
| `Emb B=32 N=512 H=16/8 D=128 C=0` | 1.570 | 1.599 | **1.638** | 0.96× | 0.98× |
| `Pref B=8 N=1024 H=32/8 D=128 C=1` | 1.565 | 1.627 | **1.686** | 0.93× | 0.97× |
| `Chunk B=16 q=128 kv=2048 D=128 C=1` | 1.498 | 1.763 | **1.565** | 0.96× | **1.13×** |
| `Chunk B=16 q=128 kv=1500 D=64 C=0` | 0.318 | 0.610 | **0.463** | 0.69× | **1.32×** |

**Native `int8_per_token_head` KV-Cache Decode &amp; Paged Varlen (`5×`, ms):**

| Workload | Dequant + FP16 | FP16 KV | Native INT8 KV | vs FP16 | vs Dequant |
|---|---:|---:|---:|---:|---:|
| Decode `B=32 H=20/20 D=64 kv=1500` | 3.137 | 0.311 | **0.201** | **1.55×** | **15.63×** |
| Decode `B=16 H=20/20 D=64 kv=1500` | 1.599 | 0.182 | **0.121** | **1.51×** | **13.24×** |
| Decode `B=32 H=20/20 D=64 kv=512` | 1.100 | 0.132 | **0.096** | **1.37×** | **11.43×** |
| Decode `B=16 H=32/8 D=128 kv=2048` | 1.732 | 0.179 | **0.312** | 0.57× | **5.54×** |
| Decode `B=4 H=32/8 D=128 kv=4096` | 0.889 | 0.113 | **0.179** | 0.63× | **4.96×** |
| Decode `B=1 H=32/8 D=128 kv=8192` | 0.467 | 0.077 | **0.092** | 0.83× | **5.07×** |
| Varlen `B=16 q=128 kv=1500 D=64 C=0` | 1.834 | 0.422 | **0.610** | 0.69× | **3.01×** |
| Varlen `B=16 q=128 kv=2048 D=128 C=1` | 3.056 | 1.589 | **2.296** | 0.69× | **1.33×** |

</details>

<details>
<summary><b>11. FULL CUDA Graph Persistent Varlen, Tuned FlashDecoding &amp; D=256 INT8 KV (5×, ms)</b></summary>

Graph-safe fixed-grid persistent varlen (`flash_attn_varlen_graph_prep` + `graph_metadata`, 1 `cudaGraphLaunch` across 24 layers and arbitrary dynamic batch shapes), `PackedFwdArgs` reduced from `157 → 97–98` regs (`4` blocks/SM, `25%` occupancy) with wave-aware 80-SM Split-K, and `D=256` INT8 KV (`99` regs, `4.1 KB` decode / `25.3 KB` varlen smem, **0 spills**, `benchmarks/bench_wave2_optimizations.py`).

**FULL CUDA Graph Varlen (24 layers, 1 `cudaGraphLaunch`) vs 24 Eager Launches (`5×`, ms):**

| Workload (24 layers) | Eager 24× | FULL Graph | Speedup |
|---|---:|---:|---:|
| `1×512 H=16/16 D=64 C=0` | 1.142 | **0.753** | **1.52×** |
| `64×32 H=16/16 D=64 C=0` | 1.129 | **0.953** | **1.18×** |
| `1×512 H=16/8 D=128 C=1` | 1.507 | **1.334** | **1.13×** |
| `16×512 H=16/8 D=128 C=1` | 11.069 | **11.083** | 1.00× |

**Tuned `flash_decoding` (`97–99` regs + Wave-Aware 80-SM Splits, `5×`, ms, `page_size=16`):**

| Workload | FP16 S=1 | FP16 Wave | INT8 S=1 | INT8 Wave | Best vs FP16 S=1 |
|---|---:|---:|---:|---:|---:|
| `B=1 H=20/20 D=64 kv=1500` | 0.070 | **0.067** | 0.071 | 0.068 | **1.05×** |
| `B=5 H=20/20 D=64 kv=1500` | 0.088 | 0.090 | 0.087 | **0.077** | **1.15×** |
| `B=10 H=20/20 D=64 kv=1500` | 0.124 | 0.131 | **0.099** | 0.103 | **1.25×** |
| `B=32 H=20/20 D=64 kv=1500` | 0.309 | 0.309 | **0.202** | **0.202** | **1.53×** |
| `B=4 H=16/4 D=256 kv=2048` | 0.123 | **0.081** | 0.223 | **0.102** | **1.52×** |

</details>

---

## Kernels

- **Forward** ([csrc/v100_flash_attn_fwd.cuh](csrc/v100_flash_attn_fwd.cuh), [csrc/v100_persistent_fwd.cuh](csrc/v100_persistent_fwd.cuh)): 2×2 quad-pair `HMMA.884`, `S/P` stays in registers (no SMEM round-trip), XOR-swizzled `K`, optional paired `V` loads, tile-level paged KV lookup (`block_table` + `seqused_k` + native `int8_per_token_head` and software `fp8_e4m3` KV for `D ∈ {64, 128, 256}`), plus a 1-launch persistent varlen/mixed-batch scheduler (16-bucket longest-KV-first queue in L2). Supports `D ∈ {32, 64, 72..120, 128, 136..248, 256}` (zero-copy padding for `D=80/96/160/192`), GQA/MQA, varlen, sliding window, softcap, ALiBi, Philox dropout, attention sinks (`s_aux`), and Prefix-LM bidirectional prefix masks (`prefix_lens`).
- **Backward** ([csrc/v100_dense_bwd.cuh](csrc/v100_dense_bwd.cuh), [csrc/v100_persistent_bwd.cuh](csrc/v100_persistent_bwd.cuh), [csrc/v100_flash_attn_bwd.cuh](csrc/v100_flash_attn_bwd.cuh)): deterministic zero-atomic `HMMA.884` with fused `Delta` in `dQ`, warp-paired `dK/dV` for `D ≥ 128`, C++ autograd fast path, `torch.library.register_autograd` for `torch.compile(fullgraph=True)` training (dense & varlen), modular compilation units (`bwd_d64.cu`, `bwd_d128.cu`, `bwd_d256.cu`), and a 1-launch persistent work-stealing backward megakernel (`Delta + dQ + dK/dV` overlapped via per-head L2 readiness counters).
- **Decode** ([csrc/v100_flash_decoding_hmma.cuh](csrc/v100_flash_decoding_hmma.cuh), [csrc/v100_flash_decoding.cuh](csrc/v100_flash_decoding.cuh)): 4-warp `HMMA.884` paged GQA (`G ∈ {4, 8}`, `D ∈ {128, 256}`), single-launch Split-K with last-CTA reduction, dedicated 8-KV-head `D=256` specialization, plus sub-warp 128-bit LDG fallback (contiguous/irregular/windowed/fused-append/`s_aux`/`prefix_lens`) and native `int8_per_token_head` + software `fp8_e4m3` KV decode (`D ∈ {64, 128, 256}`, compact `PackedFwdArgsInt8` for CUDA Graphs).
- **DeepSeek MLA** ([csrc/v100_mla.cuh](csrc/v100_mla.cuh), [csrc/mla.cu](csrc/mla.cu)): asymmetric prefill (`D_QK=192, D_V=128`, `36.3 KB` smem, `8.65×` vs reference) and paged absorbed MQA decode (`D_QK=576=512+64, D_V=512, H_kv=1`, 16 query heads/CTA via `HMMA.884`, Split-K, `42.0 KB` smem, CUDA Graph safe).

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
| `V100_FA_BUILD_BWD=0/1` | Build | `1` | Toggle backward compilation (`0` for fast inference-only builds) |
| `V100_FA_BUILD_D256=0/1` | Build | `1` | Toggle `D > 128` (`160/192/256`) compilation units |
| `V100_FA_BUILD_MLA=0/1` | Build | `1` | Toggle DeepSeek MLA (`192/128` prefill, `576/512` decode) compilation unit |
| `V100_FA_DECODE_SPLITK=1` | Build | `0` | Enable unbounded Split-K decode by default |
| `V100_FA_DECODE_SPLIT_BYTES=<N>` | Build | `0` | Enable Split-K decode with default byte cap `<N>` |
| `V100_FA_SPLIT_BYTES=<N>` | Runtime | *(build)* | Override decode Split-K cap (`0` disables Split-K) |
| `V100_FA_FUSED_BWD=1` | Runtime | `0` | Experimental single-pass atomic backward (off in deterministic mode) |
| `V100_FA_PERSISTENT_VARLEN=0/1` | Runtime | *(auto)* | Toggle 1-launch persistent varlen / mixed-batch forward scheduler |
| `V100_FA_PERSISTENT_BWD=0/1` | Runtime | *(auto)* | Toggle 1-launch persistent deterministic backward (`Delta + dQ + dK/dV`) |

---

## Usage

```python
import torch, v100_flash_attn as vfa

# 1. Global PyTorch SDPA drop-in (BHSD)
with vfa.use_v100_flash_attention():
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

# 2. FlashAttention-2/3 API (BSHD, fwd + deterministic bwd, optional s_aux / prefix_lens)
out = vfa.flash_attn_func(q, k, v, causal=True, s_aux=s_aux, prefix_lens=prefix_lens)

# 3. Contiguous / Paged KV-cache decode (FP16, INT8 per-token-head, or software FP8 E4M3FN KV)
out = vfa.flash_attn_with_kvcache(
    q, k_cache, v_cache, cache_seqlens=seqlens, block_table=bt, causal=True,
    k_scale=k_scale, v_scale=v_scale,  # INT8: [blocks, block_size, H_kv]; FP8: [1] or [H_kv]
)

# 4. Paged varlen / chunked prefill (THD Q + 4D paged FP16 / INT8 / FP8 E4M3FN KV)
out = vfa.flash_attn_varlen_func(
    q, k_cache, v_cache, cu_seqlens_q, None, max_q, max_k,
    causal=True, block_table=bt, seqused_k=seqlens, k_scale=k_scale, v_scale=v_scale,
)

# 5. DeepSeek MLA asymmetric prefill (192/128) & absorbed paged decode (576/512)
out_pref = vfa.flash_attn_mla_prefill(q_192, k_192, v_128, causal=True)
out_dec  = vfa.flash_attn_mla_decode(q_nope_512, q_pe_64, kv_c_cache, k_pe_cache, bt, seqlens)

# 6. Drop-in flash_attn v2 compat, HuggingFace transformers & diffusers integrations
from v100_flash_attn import compat  # flash_attn_qkvpacked_func, flash_attn_kvpacked_func, ...
vfa.register_transformers()         # enables attn_implementation="v100_attn"
vfa.patch_diffusers(pipe)           # installs V100FlashAttnProcessor on UNet / DiT / Flux
```

### Out-of-Tree vLLM V1 Plugin

Auto-registers via `[project.entry-points."vllm.general_plugins"]` (`v100_flash_attn/vllm_plugin/`): supports FP16 / `int8_per_token_head` / `fp8_e4m3` KV-cache, `head_sizes = [32, 64, 80, 96, 128, 160, 192, 256]`, encoder / prefill / decode / mixed batches, and `FULL_AND_PIECEWISE` CUDA Graphs. On V100 with `torch.compile`, keep Inductor GEMM autotuning aligned with cuBLAS so linear layers stay on `volta_fp16_s884gemm_256x128` (avoiding fallback to `128x128`).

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

# Built-in benchmark CLI (prefill, varlen, paged, decode FP16/INT8/FP8)
python -m v100_flash_attn.bench

# Unit, API, numerical stability, Stage 3-5 (compat/vLLM/MLA), I/O parity, and Decode Plan tests
python tests/test_numerical_stability.py
python tests/test_stage3_4_5.py
python tests/test_training_compile_lora.py
python tests/test_live_integrations.py
python tests/test_decode_plan.py build_c/libv100_flash_attn.so
python tests/test_optimized_paths.py
python tests/test_dropin_apis.py
python tests/test_full_suite.py
python tests/test_paged_varlen_int8_kv.py
python tests/test_wave2_graph_varlen_d256.py
python tests/check_io_parity.py

# Official PyTorch CUDA SDPA suite (2718 executed, 0 failures)
python tests/run_pytorch_sdpa_tests.py

# 5x repeated benchmarks + FP32 numerical error audit
python benchmarks/bench_5x_suite.py --repeats 5 \
  --cat-so build_1cat/lib1cat_sm70.so --our-so build_c/libv100_flash_attn.so

# Persistent FA megakernels & paged varlen / INT8 KV benchmarks
python benchmarks/bench_persistent_megakernels.py --repeats 5
python benchmarks/bench_paged_varlen_int8_kv.py --repeats 5
python benchmarks/bench_wave2_optimizations.py --repeats 5

# End-to-end single-GPU Qwen3-8B (FP16/INT8/INT4) & Qwen3-1.7B training benchmark
python benchmarks/bench_e2e_llm.py --repeats 5 \
  --cat-so build_1cat/lib1cat_sm70.so --our-so build_c/libv100_flash_attn.so

# Memory & shared-memory race checks
compute-sanitizer --tool memcheck --error-exitcode 1 python tests/test_decode_plan.py build_c/libv100_flash_attn.so
compute-sanitizer --tool memcheck --error-exitcode 1 python tests/test_optimized_paths.py
```
