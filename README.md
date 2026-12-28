# GPU-FEMRoute: Heterogeneous CUDA Free-Energy Minimization FPGA Router

[![Verification](https://img.shields.io/badge/Vivado%202023.2-41%2F41%20Zero%20Signal%20Errors%20%7C%200%20Assist-1B8A6B)](#experimental-results)
[![Architectures](https://img.shields.io/badge/FPGAs-VCU108%2020nm%20%7C%20ZCU106%20%26%20U50%2016nm%20%7C%20Versal%20V80%207nm-2B4C7E)](#multi-architecture-gpu-verification-fem2)
[![Speedup](https://img.shields.io/badge/GeoMean%20Speedup-6.20x%20Vivado%20%7C%206.37x%20RWRoute%20%7C%204.09x%20CUFR%208t-B23A48)](#experimental-results)
[![Versal](https://img.shields.io/badge/7nm%20Versal%20V80-25.08x%20vs.%20Vivado%20(5%2F5%200%20Errors)-4A8B8C)](#multi-architecture-gpu-verification-fem2)

**GPU-FEMRoute** formulates detailed FPGA routing as a timing-driven **Free-Energy Minimization (FEM)** continuous relaxation coupled with dynamic column generation. Unlike sequential negotiated-congestion routers (PathFinder, RWRoute, and partition-based parallel routers such as CUFR), pricing candidate paths against the continuous mean field (`sumQ`, `netL`, `mu`) is **100% read-only and lock-free**. This mathematical structure allows thousands of spatially overlapping connections to be expanded concurrently by warp-cooperative CUDA A\* kernels, paired with criticality-ordered Gauss–Seidel probability sweeps and a compact active-set OpenMP CPU tail handler.

All evaluations operate directly on real **Xilinx / AMD physical device databases** via RapidWright (starting from placement- and pin-locked unrouted `start.dcp` checkpoints with zero Vivado routing leakage) and are independently verified by **Vivado 2023.2** with **zero Vivado routing assist** for both physical legality and static timing analysis (STA).

---

## Key Highlights

- **100% Signal Legality Across 41 Non-Trivial Real Hardware Benchmarks & 3 Silicon Nodes**: Verified with **0 signal routing errors** and **0 Vivado assist** across **27 ZCU106** (16 nm UltraScale+ 1-SLR, scaling to `1.04M` connections and 8-core RISC-V), **4 VCU108** (20 nm UltraScale), **5 Alveo U50** (16 nm UltraScale+ 2-SLR HBM with up to `11,346` cross-SLR Laguna SLL crossings), and **5 Alveo V80** (7 nm Versal HBM ACAP).
- **Legality & Speedup Advantage Widens Dramatically at 1M-Connection Scale**: Across all **26** complete 4-router non-trivial (`≥1k`-net) ZCU106 circuits, `GPU-FEMRoute` achieves geometric-mean speedups of **`6.20×`** vs. Vivado 2023.2 Native, **`6.37×`** vs. RWRoute, and **`4.09×`** vs. 8-thread CUFR (HUS)—widening to **`7.07×` / `11.13×` / `6.63×`** on the 12 massive (`≥60k`-net) designs. On the `1.04M`-connection **`gemm_layer`** and 8-core **`rocket8_small`**, both `RWRoute` (`1,198` and `555` failed signal nets) and `CUFR 8t` (`10` and `159` failed signal nets) **fail legality**, whereas `GPU-FEMRoute` routes **100% cleanly (`0` errors)** in `136.1 s` (**`35.8×`** vs. RWRoute, **`+2.600 ns` WNS beating Vivado `+1.413 ns`**) and `87.3 s` (**`31.0×`** vs. RWRoute).
- **Up to `43.8×` Speedup on 7 nm Versal ACAP (`25.08×` GeoMean)**: On **Alveo V80 (`xcv80`)**, all 5 benchmarks converge purely inside `GPU-FEMRoute` (`final_over = 0`, `Nodes popped = 0`, `99.99%–100.00%` FEM-kept) at **`25.08×`** GeoMean over Vivado—including `v80_lstm` (`15.4M` nodes, `10.7 s` vs. `397.1 s`, **`37.3×`** and **`+1.338 ns` better WNS than Vivado**) and `v80_lu32pe` (`23.1 s` vs. `1,009.8 s`, **`43.8×`**).
- **Strong Real-Hardware Timing Quality**: Across all 26 ZCU106 benchmarks on Vivado 2023.2 STA, `GPU-FEMRoute` outperforms `RWRoute` on **21 / 1 / 4** (W/T/L, mean **`+0.996 ns`** WNS; **11 / 0 / 1** with **`+1.803 ns`** mean gain on `≥60k`-net designs), outperforms 8-thread `CUFR` on **17 / 1 / 8** (median **`+0.213 ns`**), and matches or exceeds `Vivado Native` WNS on **12 / 26** circuits.
- **High-Retention FEM Convergence & `v12` Tier-2 Acceleration**: **`99.82%–100.00%`** of routed connections are retained directly from the FEM solver. Replacing linear per-connection occupancy scans in Tier-2 CPU A\* with an $O(1)$ epoch-stamped `cxVal` table plus Longest-Processing-Time (LPT) BB-area scheduling (`v12`, bit-identical mathematics) delivers an additional **`1.25×–1.93×`** speedup on heavy circuits (e.g., `lu64pe` `183.1 s → 94.7 s`, `mcml` `104.2 s → 67.3 s`, `rocket2` `95.7 s → 76.8 s`).

---

## Experimental Results

![GPU-FEMRoute vs. Vivado 2023.2, RWRoute, and CUFR (8t HUS) across 26 real ZCU106 circuits](docs/figures/router_comparison.png)

*Figure 1: End-to-end 4-router comparison across all 26 non-trivial (`≥1k`-net, up to `1.04M`-connection) Xilinx UltraScale+ (`xczu7ev`) benchmarks verified by Vivado 2023.2 (`0` signal errors, `0` assist). Vector PDF available at [`docs/figures/router_comparison.pdf`](docs/figures/router_comparison.pdf) and reproducible via `python3 scripts/plot_comparison.py`.*

### Table 1: Aggregate 4-Router Comparison on UltraScale+ (`xczu7ev`)

Metrics are ordered strictly by priority: **① Legality → ② Vivado 2023.2 Timing (WNS) → ③ End-to-End Speedup → ④ FEM Retention**.

| Benchmark Subset | ① SigErr / Assist | ② WNS vs. RWRoute *(W/T/L, Mean, Med)* | ② WNS vs. CUFR 8t *(W/T/L, Med)* | ② WNS ≥ Vivado | ③ GM Speedup vs. Vivado | ③ GM Speedup vs. RWRoute | ③ GM Speedup vs. CUFR 8t | ④ FEM-Kept |
| --- | :---: | --- | --- | :---: | ---: | ---: | ---: | ---: |
| **Massive (`≥60k` nets, `n = 12`)** | **0 / 0** *(RW/CUFR fail 2†)* | **11 / 0 / 1** (**`+1.803 ns`**, `+0.994 ns`) | **7 / 0 / 5** (**`+0.268 ns`**) | **5 / 12** | **7.07×** | **11.13×** | **6.63×** | **99.82%–100.00%** |
| **All Non-Trivial 4-Router (`≥1k` nets, `n = 26`)** | **0 / 0** *(RW/CUFR fail 2†)* | **21 / 1 / 4** (**`+0.996 ns`**, `+0.356 ns`) | **17 / 1 / 8** (**`+0.213 ns`**) | **12 / 26** | **6.20×** | **6.37×** | **4.09×** | **99.82%–100.00%** |
| **`rocket4_full` *(27th: 4-Core FPU+L2, 833k conns)*** | **0 / 0** (`196,773/196,773`) | — | — | `-0.415` vs `+1.471` | **4.02×** (`184.7 s`, `v12 175.2 s`) | — | — | **99.99%** |

> †On `gemm_layer` (`1.04M` conns) and 8-core `rocket8_small`, both `RWRoute` (`1,198` and `555` failed signal nets) and `CUFR 8t` (`10` and `159` failed signal nets) fail legality; `GPU-FEMRoute` achieves `0` signal errors and `0` Vivado assist on all 27 ZCU106 benchmarks (and `6.10×` GeoMean vs. Vivado across all `n = 27`). All Table 1 times use uniform baseline `v8` defaults on RTX 4090 D (`v12` Tier-2 $O(1)$ optimization further accelerates heavy circuits by `1.25×–1.93×` with bit-identical routes).

<details>
<summary><b>Full Per-Circuit Breakdown (26 Complete 4-Router ZCU106 Benchmarks + <code>rocket4_full</code>)</b></summary>

<br>

> Asterisks (`*`) denote circuits carrying `1–3` unrouted static tie-off pins (`GLOBAL_LOGIC1`) from upstream RapidWright `routeStaticNets()` (identical across `RWRoute`, `CUFR 8t`, and `GPU-FEMRoute`); all signal-net routing errors are `0`. Crosses (`†`) mark circuits where both `RWRoute` and `CUFR 8t` failed legality (`bad_signal_nets > 0`). Full logs and ablations are in [`log/experiments/EXP-001-gpu-femroute-21bench.md`](log/experiments/EXP-001-gpu-femroute-21bench.md).

| Circuit | ① SigErr / Assist | ② FEM WNS (ns) | ② RW WNS (ns) | ② CUFR WNS (ns) | ② Vivado WNS (ns) | ③ FEM (s) | ③ RW (s) | ③ CUFR (s) | ③ Vivado (s) | ③ Speedup *(Viv / RW / CU)* | ④ FEM-Kept | ④ Nets / Conns |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `gemm_layer`† *(Koios 1M)* | **0\* / 0** | **+2.600** | +0.540 *(1198 err)* | +2.357 *(10 err)* | +1.413 | **136.1** | 4874.4 | 1617.5 | 596.3 | **4.4× / 35.8× / 11.9×** | 99.99% | 286,787 / 1,044,038 |
| `rocket4_full` *(4-Core FPU+L2)* | **0 / 0** | **-0.415** | — | — | +1.471 | **184.7** *(v12 175.2)* | — | — | 741.8 | **4.0× / — / —** | 99.99% | 196,773 / 833,241 |
| `clstm_med` *(Koios AI)* | **0\* / 0** | **+5.264** | +4.916 | +4.274 | +3.940 | **29.8** | 450.0 | 285.5 | 369.8 | **12.4× / 15.1× / 9.6×** | 100.00% | 183,483 / 296,997 |
| `tpu_large_ws` *(Koios TPU)* | **0\* / 0** | +1.643 | +1.868 | +1.971 | +2.053 | **46.4** | 482.7 | 305.7 | 280.9 | **6.1× / 10.4× / 6.6×** | 99.99% | 162,409 / 520,898 |
| `lu64pe` *(1024 DSP)* | **0 / 0** | **-26.159** | -36.844 | -17.135 | -16.285 | **183.1** *(v12 94.7)* | 821.9 | 714.4 | 1144.0 | **6.2× / 4.5× / 3.9×** | 99.98% | 134,899 / 532,439 |
| `rocket2` *(2-Core RISC-V)* | **0 / 0** | **+0.109** | -0.311 | +0.185 | +0.748 | **95.7** *(v12 76.8)* | 416.9 | 229.0 | 637.5 | **6.7× / 4.4× / 2.4×** | 99.98% | 106,248 / 443,159 |
| `clstm_small` *(Koios AI)* | **0\* / 0** | **+5.494** | +4.441 | +5.200 | +4.793 | **12.0** | 178.9 | 96.5 | 191.0 | **15.9× / 14.9× / 8.0×** | 99.99% | 96,549 / 155,891 |
| `rocket8_small`† *(8-Core RISC-V)* | **0 / 0** | **-0.040** | -2.647 *(555 err)* | -0.756 *(159 err)* | +1.344 | **87.3** | 2710.6 | 1046.0 | 290.7 | **3.3× / 31.0× / 12.0×** | 99.82% | 88,788 / 344,357 |
| `dla_small` *(Koios DLA)* | **0 / 0** | **+6.811** | +6.747 | +6.391 | +6.065 | **14.0** | 248.3 | 170.7 | 178.5 | **12.8× / 17.8× / 12.2×** | 99.99% | 82,180 / 172,728 |
| `mcml` *(945 DSP)* | **0\* / 0** | **-7.856** | -9.198 | -6.287 | -4.927 | **104.2** *(v12 67.3)* | 1145.2 | 488.0 | 799.9 | **7.7× / 11.0× / 4.7×** | 99.84% | 68,283 / 221,218 |
| `lstm` *(Koios AI)* | **0\* / 0** | **+5.478** | +5.114 | +4.506 | +5.246 | **17.6** | 156.5 | 169.9 | 161.2 | **9.1× / 8.9× / 9.6×** | 99.99% | 66,845 / 162,780 |
| `lu32pe` *(576 DSP)* | **0 / 0** | **-19.268** | -21.255 | -14.632 | -16.404 | **66.4** | 347.1 | 341.8 | 364.3 | **5.5× / 5.2× / 5.1×** | 99.99% | 66,106 / 271,042 |
| `rocket4_med` *(4-Core RISC-V)* | **0 / 0** | **+1.518** | +0.584 | +0.533 | +2.792 | **46.6** | 365.6 | 174.4 | 205.4 | **4.4× / 7.8× / 3.7×** | 99.96% | 63,077 / 241,983 |
| `stereovision2` *(2214 DSP)* | **0 / 0** | **-0.683** | -0.683 | -0.683 | -0.683 | **6.8** | 58.6 | 44.8 | 161.4 | **23.7× / 8.6× / 6.6×** | 100.00% | 29,551 / 45,700 |
| `lu8pe` | **0 / 0** | -19.300 | -19.167 | -14.814 | -15.118 | **44.6** | 188.2 | 154.4 | 362.0 | **8.1× / 4.2× / 3.5×** | 99.95% | 21,687 / 84,832 |
| `bgm` | **0 / 0** | **+0.642** | +0.525 | +0.695 | +1.755 | **12.8** | 65.2 | 47.3 | 50.4 | **3.9× / 5.1× / 3.7×** | 100.00% | 18,288 / 71,861 |
| `attention_layer` *(Transformer)* | **0\* / 0** | **+4.941** | +3.835 | +4.602 | +5.263 | **17.8** | 59.8 | 34.8 | 48.8 | **2.7× / 3.4× / 2.0×** | 99.98% | 17,550 / 39,609 |
| `eltwise_layer` *(Koios)* | **0 / 0** | **+5.530** | +5.404 | +5.036 | +4.922 | **16.0** | 56.2 | 23.1 | 36.7 | **2.3× / 3.5× / 1.4×** | 99.99% | 16,970 / 50,775 |
| `biriscv` *(Dual-Issue RISC-V)* | **0 / 0** | **-0.336** | -0.613 | -0.681 | +0.569 | **29.2** | 144.2 | 212.5 | 236.0 | **8.1× / 4.9× / 7.3×** | 99.98% | 16,560 / 74,701 |
| `conv_layer` *(Koios CNN)* | **0\* / 0** | **+7.450** | +6.532 | +6.579 | +6.227 | **10.2** | 63.5 | 21.3 | 45.0 | **4.4× / 6.2× / 2.1×** | 100.00% | 16,415 / 36,625 |
| `softmax` *(Koios)* | **0 / 0** | **+6.337** | +5.391 | +5.613 | +5.674 | **14.7** | 36.1 | 26.8 | 36.0 | **2.4× / 2.4× / 1.8×** | 99.98% | 12,659 / 48,364 |
| `spmv` *(Koios Sparse)* | **0 / 0** | **+6.225** | +5.931 | +6.124 | +6.118 | **5.5** | 40.2 | 23.8 | 33.0 | **6.1× / 7.4× / 4.4×** | 99.97% | 12,464 / 37,771 |
| `mkDelayWorker32B` | **0 / 0** | **+6.392** | +5.839 | +5.906 | +5.455 | **2.9** | 11.0 | 8.0 | 20.7 | **7.2× / 3.8× / 2.8×** | 100.00% | 3,830 / 13,133 |
| `or1200` *(OpenRISC)* | **0 / 0** | **+3.593** | +3.342 | +3.502 | +3.858 | **2.1** | 8.6 | 7.2 | 17.5 | **8.3× / 4.1× / 3.4×** | 100.00% | 2,910 / 10,377 |
| `raygentop` | **0 / 0** | +7.656 | +7.752 | +7.473 | +7.852 | **2.8** | 3.9 | 4.2 | 16.3 | **5.8× / 1.4× / 1.5×** | 99.93% | 1,845 / 5,648 |
| `mkSMAdapter4B` | **0 / 0** | **+6.753** | +6.694 | +6.702 | +6.548 | **1.6** | 4.8 | 3.8 | 14.5 | **9.1× / 3.0× / 2.4×** | 100.00% | 1,485 / 5,241 |
| `sha` | **0 / 0** | +5.303 | +5.469 | +5.652 | +6.288 | **5.5** | 15.9 | 6.3 | 17.6 | **3.2× / 2.9× / 1.1×** | 99.96% | 1,393 / 4,531 |

</details>

---

### Multi-Architecture GPU Verification (`FEM2`)

![GPU-FEMRoute Multi-Architecture Speedup across VCU108, Alveo U50, ZCU106, and Alveo V80](docs/figures/multi_arch_comparison.png)

*Figure 2: Single-GPU RTX 4090 D speedups of `GPU-FEMRoute (FEM2)` across four real AMD/Xilinx FPGA platforms spanning three silicon nodes (`20 nm` UltraScale, `16 nm` UltraScale+ 1-SLR and 2-SLR Multi-Die HBM with Laguna SLLs, and `7 nm` Versal HBM ACAP). Vector PDF at [`docs/figures/multi_arch_comparison.pdf`](docs/figures/multi_arch_comparison.pdf) and reproducible via `python3 scripts/plot_multi_arch.py`.*

### Table 2: Complete 14-Benchmark Multi-Architecture GPU Suite (`VCU108` / `Alveo U50` / `Alveo V80`)

| Platform / Process | Benchmark | ① SigErr / Assist | ② GPU WNS (ns) | ② Vivado WNS (ns) | ② RW / CUFR WNS (ns) | ③ GPU (s) | ③ Vivado (s) | ③ Speedup vs. Viv *(RW / CU)* | ④ FEM-Kept | ④ Architectural Scope |
| --- | --- | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | --- |
| **Alveo V80** *(7 nm Versal)* | `v80_or1200` | **0 / 0** | **+2.212** *(NTD)* | +3.326 | `+1.716` / `+2.050` | **1.97** | 66.28 | **33.6×** *(5.0× / 3.8×)* | **100.00%** | `SLR0`, `Nodes popped = 0` |
| **Alveo V80** *(7 nm Versal)* | `v80_bgm` | **0 / 0** | **-0.866** *(NTD)* | +1.375 | `-1.252` / `-0.653` | **9.60** | 181.47 | **18.9×** *(5.0× / 2.6×)* | **99.99%** | `SLR0`, `Nodes popped = 0` |
| **Alveo V80** *(7 nm Versal)* | `v80_rocket4_med` | **0 / 0** | **-2.069** *(NTD)* | +1.481 | `-2.472` / `-1.787` | **36.64** | 350.10 | **9.6×** *(8.1× / 4.1×)* | **99.99%** | `SLR0`, 4-Core, `pop = 0` |
| **Alveo V80** *(7 nm Versal)* | `v80_lstm` | **0 / 0** | **+5.170** 🏆 *(NTD)* | +3.832 | `+5.055` / `+5.345` | **10.65** | 397.12 | **37.3×** *(7.0× / 6.1×)* | **99.99%** | `15.4M` nodes, `pop = 0` |
| **Alveo V80** *(7 nm Versal)* | `v80_lu32pe` | **0 / 0** | **-25.174** *(NTD)* | -17.470 | `-25.276` / `-25.830` | **23.06** | 1009.77 | **43.8×** *(4.2× / 2.2×)* | **100.00%** | `8.4M` nodes, `pop = 0` |
| **Alveo V80 GeoMean (`n=5`)** | — | **0 / 0 (5/5)** | **5/0/0 vs RW** | — | — | — | — | **25.08× Viv · 5.67× RW · 3.52× CU** | **99.99%–100%** | **5/5 zero Java warm-repair** |
| **Alveo U50** *(16 nm 2-SLR)* | `u50_or1200` | **0 / 0** | +1.032 *(TD)* | +2.034 | `+1.528` / `+1.658` | **5.16** | 31.74 | **6.2×** *(3.8× / 3.1×)* | **99.98%** | **2,526 SLL**, `pop = 0` |
| **Alveo U50** *(16 nm 2-SLR)* | `u50_bgm` | **0 / 0** | **-0.178** *(TD)* | +0.955 | `-0.535` / `-0.336` | **9.60** | 69.84 | **7.3×** *(4.2× / 2.6×)* | **99.98%** | **928 SLL**, `pop = 0` |
| **Alveo U50** *(16 nm 2-SLR)* | `u50_rocket4_med` | **0 / 0** | **+1.546** *(TD)* | +2.397 | `+0.802` / `+1.153` | **39.15** | 212.85 | **5.4×** *(6.4× / 3.4×)* | **99.99%** | **902 SLL**, `pop = 0` |
| **Alveo U50** *(16 nm 2-SLR)* | `u50_lstm` | **0 / 0** | +4.846 *(TD)* | +5.000 | `+5.202` / `+5.323` | **77.92** | 225.60 | **2.9×** *(9.8× / 9.1×)* | **99.97%–100%** | **11,346 SLL**, `14.1M` nodes‡ |
| **Alveo U50** *(16 nm 2-SLR)* | `u50_lu32pe` | **0 / 0** | **-19.861** *(TD)* | -16.995 | `-22.182` / `-16.005` | **53.59** | 366.08 | **6.8×** *(3.8× / 3.5×)* | **99.99%** | **5,225 SLL**, `pop = 0` |
| **Alveo U50 GeoMean (`n=5`)** | — | **0 / 0 (5/5)** | **3/0/2 vs RW** | — | — | — | — | **5.45× Viv · 5.19× RW · 3.88× CU** | **99.97%–100%** | **Full TD STA + Laguna SLL** |
| **VCU108** *(20 nm US)* | `vcu108_or1200` | **0\* / 0** | **+1.206** *(NTD)* | +2.155 | `+0.500` / `+0.550` | **2.28** | 18.08 | **7.9×** *(10.5× / 14.9×)* | **99.96%** | `20 nm`, `pop = 0` |
| **VCU108** *(20 nm US)* | `vcu108_bgm` | **0\* / 0** | -9.937 *(NTD)* | +0.470 | `-6.274` / `-5.905` | **23.80** | 48.16 | **2.0×** *(9.1× / 3.4×)* | **99.87%** | `20 nm`, `74.5k` conns |
| **VCU108** *(20 nm US)* | `vcu108_rocket4_med` | **0\* / 0** | **-5.314** *(NTD)* | +0.755 | `-6.129` / `-3.989` | **65.23** | 247.50 | **3.8×** *(14.5× / 5.0×)* | **99.93%** | `20 nm`, 4-Core RISC-V |
| **VCU108** *(20 nm US)* | `vcu108_lu32pe` | **0\* / 0** | -42.422 *(NTD)* | -28.897 | — | **57.22** | 528.18 | **9.2×** | **99.96%** | `20 nm`, `576` DSP |
| **VCU108 GeoMean (`n=4`)** | — | **0\* / 0 (4/4)** | **2/0/1 vs RW** | — | — | — | — | **4.87× Viv · 11.17× RW · 6.32× CU** | **99.87%–99.96%** | **`vcu108_lstm` upstream RW crash** |

> `TD` = timing-driven STA; `NTD` = `--nonTimingDriven` (RapidWright bundles timing tables only for `ultrascaleplus`). On 20 nm UltraScale (`*`), upstream RapidWright `GlobalSignalRouting.routeStaticNet()` leaves `GLOBAL_LOGIC0` partial identically across `RWRoute`, `CUFR`, and `FEMBridge`; all signal nets have `0` errors. ‡On `u50_lstm` (`11,346` competing cross-SLR SLL connections), uniform `nSub=1` left `4,497` Laguna overlaps at round 28; activating `nSub=4` Gauss–Seidel sub-batches + adaptive rounds in `v12` slashes overlaps `41×` down to `109`. Detailed architectural & ablation notes are in [`log/experiments/EXP-002-multi-arch-fem2.md`](log/experiments/EXP-002-multi-arch-fem2.md).

---

## Methodology, Ablations & System Architecture

1. **Mean-Field FEM Relaxation with Exact Net-Level Sharing**: Each connection $c$ maintains a compact pool of up to $K=6$ candidate paths with simplex probabilities $p_{c,k}$. Net-level node occupancy $q_{i,v} = 1 - \prod_{c \in \mathcal{N}_i}(1 - x_{c,v})$ is tracked via an epoch-stamped GPU open-addressing hash table, giving exact sharing-aware marginal congestion costs without over-counting intra-net branches.
2. **Lock-Free Warp-Cooperative GPU Pricing + $O(1)$ LPT Active-Set Tier-2 (`v12`)**: Because pricing reads only the frozen mean field $(\sum_i q_{i,v}, \mu_v)$, 1,024 CUDA warps concurrently expand connections (32 lanes cooperatively scanning outgoing `RouteNode` fanout). A `32k`-slot per-warp hash (`maxPop=6000`) is the RTX 4090 L2-cache sweet spot (doubling to `64k` / `maxPop=16000` in our `v11` ablation spilled L2 and slowed `t1` by `~1.8×`). The rare `<1.5%` deep-search tail is offloaded to OpenMP CPU threads via a compact active-set GPU-to-CPU gather (`~8 MB`, `<1 ms`), accelerated by an $O(1)$ epoch-stamped `cxVal` table and LPT bounding-box-area scheduling (`v12`: `lu64pe 183.1 s → 94.7 s`, `mcml 104.2 s → 67.3 s`, `rocket2 95.7 s → 76.8 s`).
3. **Criticality-Ordered Gauss–Seidel Sweeps & Residual Polish**: Active connections are sorted by exact topological STA criticality (incorporating `intraSiteDelay` in `FEMBridge`) and updated in chunked Gauss–Seidel sub-batches (`nSub = 4` automatically enabled under dense cross-SLR SLL contention) to eliminate Jacobi ping-pong, followed by a bounded discrete polish for residual conflicts. Systematic ablations (`IDEA-001` piece-wise `congPower=2.0`, `ASCPOL` ascending polish order) confirmed that uniform `congPower=1.25` with descending-criticality polish delivers the best global balance across all 41 benchmarks (`33 / 41` reach `final_over = 0` / `Nodes popped = 0` purely inside C++/CUDA; the remaining few residual `2–18` overlaps correspond to detours requiring unexported out-of-bounding-box RRG nodes).
4. **Unified `FEM2` Multi-Architecture Format**: Losslessly encodes all 16 RapidWright `RouteNodeType` states, Laguna column lookup tables (`nextLagunaCol`, `prevLagunaCol`), per-node SLR indices, directional `SUPER_LONG_LINE` exit coordinates (`2,100×` cross-SLR Round-0 speedup), bidirectional SLL U-turn guards, and Versal `CLE_BC_CORE` / `INTF` / `[BC]NODE` accessibility constraints.

### Evaluation Protocol & Baseline Selection

Every benchmark begins from an unrouted, placement- and LUT-pin-locked `start.dcp` checkpoint (`route_design -unroute`). No candidate path ever queries Vivado routing solutions. All routed `.dcp` outputs are verified independently by Vivado 2023.2 (`vivado/eval.tcl`, `0` Vivado assist). Baselines cover **Vivado 2023.2 Native** (commercial reference), **RWRoute** (AMD/Xilinx open-source timing-driven router), and **CUFR (8t HUS)** (parallel academic SOTA on real RapidWright databases). Frameworks limited to simplified ISPD text formats (e.g., `OpenPARF/routing/fpga-router`, which operates on `-pl/-net/-node` text benchmarks rather than Xilinx `.dcp` physical databases and Vivado STA) are outside this physical-verification scope.

---

## Quick Start

### 1. Build

```bash
# CUDA hybrid GPU solver (default sm_89 for RTX 4090; use ARCH=sm_80 for A100)
make cuda ARCH=sm_89

# Multi-core OpenMP CPU reference solver (FEM1/FEM2, no GPU required)
make cpu

# RapidWright Java bridge (FEMBridge + matched RWRoute/CUFR baselines)
make java RWJAR=/path/to/rapidwright-2025.1.3-standalone-lin64.jar
```

### 2. End-to-End Flow (`start.dcp` → `routed.dcp` → Vivado 2023.2 Verification)

```bash
# Step 1: Export FEM2 device routing graph and exact STA timing DAG
# (For 20 nm UltraScale VCU108 or 7 nm Versal V80, replace timing flags with --nonTimingDriven)
java -Xmx36g -Dfem.fixMuxTiming=true -cp build/classes:$RWJAR \
  com.xilinx.rapidwright.rwroute.FEMBridge export \
  designs/rocket2/start.dcp gpu_export/rocket2 \
  --maskNodesCrossRCLK --dspTimingDataFolder designs/rocket2/dsp

# Step 2: Solve on GPU (or ./cpu_femroute_v2 on CPU-only machines)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=48 \
  ./gpu_femroute gpu_export/rocket2/graph.bin runs/rocket2/routes.bin

# Step 3: Write physical routing back to DCP and verify with Vivado 2023.2 (0 assist)
java -Xmx36g -Dfem.fixMuxTiming=true -cp build/classes:$RWJAR \
  com.xilinx.rapidwright.rwroute.FEMBridge import \
  designs/rocket2/start.dcp gpu_export/rocket2/node_map.bin \
  runs/rocket2/routes.bin runs/rocket2/routed.dcp \
  --maskNodesCrossRCLK --dspTimingDataFolder designs/rocket2/dsp

bash scripts/eval_remote.sh runs/rocket2 0
```

---

## Repository Structure

```text
.
├── cuda/
│   ├── gpu_femroute.cu               # Unified FEM2 Hybrid CUDA GPU-FEMRoute (v12: O(1) Tier-2 + Multi-Arch)
│   └── gpu_femroute_v10_exp.cu       # Experimental timing-protected variant (v10)
├── cpp/
│   └── cpu_femroute_v2.cpp           # Bit-compatible OpenMP CPU reference & multi-arch verifier (FEM1/FEM2)
├── src/com/xilinx/rapidwright/
│   ├── rwroute/FEMBridge.java        # RapidWright <-> FEM2 graph exporter & physical DCP importer (exact STA)
│   ├── rwroute/FEMRoute.java         # Java CPU FEM prototype
│   ├── rwroute/{RWRoute,CUFR}.java   # Matched baselines (Apache-2.0; see PROVENANCE.txt)
│   └── timing/TimingGraph.java       # fixMuxTiming patch
├── vivado/
│   ├── build_bench_{auto,multi}.tcl  # ZCU106 (xczu7ev) OOC benchmark builders
│   ├── build_bench_arch.tcl          # Multi-architecture builder (VCU108 / Alveo U50 CROSS_SLR / Alveo V80 SLR0)
│   ├── dump_all_dsp_delay.tcl        # DSP timing characterization script
│   └── eval.tcl                      # Architecture-agnostic Vivado 2023.2 legality & STA verification script
├── scripts/
│   ├── eval_remote.sh                # Remote Vivado 2023.2 zero-assist evaluation wrapper
│   ├── plot_comparison.py            # Reproduces Figure 1 (26 ZCU106 circuits, PNG + vector PDF)
│   ├── plot_multi_arch.py            # Reproduces Figure 2 (4 FPGA architectures, PNG + vector PDF)
│   ├── qor.py                        # Parses Vivado route.rpt & timing.rpt into qor.json
│   └── summarize_results.py          # Aggregates multi-router tables
├── docs/figures/                     # Publication figures (PNG + PDF)
├── log/                              # Research logs, ablations, ideas, and collaborator handoff notes
├── Makefile
├── PROVENANCE.txt
└── RAPIDWRIGHT_LICENSE.TXT
```

---

## Research Logs & Collaborator Handoff

Detailed experiment logs, ablation tables (`IDEA-001`, `ASCPOL`, `v11` L2-cache study, `v12` Tier-2 acceleration), and next-step directions for collaborators are maintained under [`log/`](log/):

- **Collaboration Protocol**: [`log/protocol.md`](log/protocol.md)
- **Experiment Index**: [`log/experiments/index.md`](log/experiments/index.md) · [`EXP-001` (27-Benchmark ZCU106 + Ablations)](log/experiments/EXP-001-gpu-femroute-21bench.md) · [`EXP-002` (14-Benchmark Multi-Arch `FEM2` GPU Suite)](log/experiments/EXP-002-multi-arch-fem2.md)
- **Open Research Directions**: [`log/ideas.md`](log/ideas.md)
- **Latest Handoff**: [`log/handoffs/2026-12-28-byao.md`](log/handoffs/2026-12-28-byao.md)

## License & Provenance

Original `GPU-FEMRoute` CUDA/C++/Java bridge components, evaluation scripts, and documentation are released under this repository; RapidWright-derived files under `src/com/xilinx/rapidwright/` retain their upstream Apache-2.0 license (see [`RAPIDWRIGHT_LICENSE.TXT`](RAPIDWRIGHT_LICENSE.TXT) and [`PROVENANCE.txt`](PROVENANCE.txt)).
