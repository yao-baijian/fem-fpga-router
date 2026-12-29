# GPU-FEMRoute: Timing-Driven Detailed FPGA Routing via Variational Free-Energy Minimization

[![Verification](https://img.shields.io/badge/Vivado%202023.2-51%2F51%20Zero%20Signal%20Errors%20%7C%200%20Assist-1B8A6B)](#experimental-results)
[![Architectures](https://img.shields.io/badge/FPGAs-UltraScale%20%7C%201%2F2--SLR%20UltraScale%2B%20%7C%20Versal%20ACAP-2B4C7E)](#multi-architecture-verification-fem2)
[![Speedup](https://img.shields.io/badge/Overall%20GeoMean%20(n%3D41)-8.88x%20Vivado%20%7C%207.14x%20RWRoute%20%7C%203.56x%20CUFR%208t-B23A48)](#experimental-results)
[![VRAM](https://img.shields.io/badge/Peak%20Process%20VRAM-%E2%89%A4%202.78%20GB%20(1.04M%20conns)-4A8B8C)](#architecture--methodology)

**GPU-FEMRoute** formulates timing-driven detailed FPGA routing as a variational **Free-Energy Minimization (FEM)** relaxation over dynamic per-connection path simplices ($K \le 6$) coupled through exact pairwise-conflict net-sharing expectations. Because candidate path pricing reads only the frozen continuous mean field $(S_v, \mu_v, q_{i,v}, S_{i,v})$, it is **100% read-only and lock-free**, enabling **1,024 warp-cooperative CUDA A\*** workers to expand spatially overlapping connections concurrently alongside a zero-hash-gather LPT OpenMP tail handler, criticality-ordered Gauss–Seidel probability sweeps, adaptive historical-urgency scaling (HUS), and zero-added-overlap transactional push-aside timing polish.

All evaluations operate directly on real **AMD/Xilinx commercial FPGA device databases** via RapidWright (starting from identical placement- and pin-locked unrouted `start.dcp` checkpoints with zero Vivado routing leakage) and are independently audited by **Vivado 2023.2** with **zero routing assist** for physical legality and setup/hold static timing analysis (STA).

![GPU-FEMRoute Architecture Overview](docs/figures/architecture_overview.png)

*Figure 1: Overview of the `GPU-FEMRoute` architecture: (a) path-simplex mean-field relaxation on the FPGA RRG, (b) lock-free 1,024-warp GPU / zero-hash-gather CPU engine with Gauss–Seidel waves and 3-layer legalization, and (c) unified multi-architecture `FEM2` bridge with zero-assist Vivado 2023.2 signoff.*

---

## Key Highlights (Single Frozen `v18e` Binary)

- **100% Signal Legality Across All 51 Independent Vivado 2023.2 Signoff Runs (`0` Signal Errors, `0` Assist)**: Verified across **41 main-suite commercial benchmarks** spanning **UltraScale** (`VCU108`, $n=4$), **UltraScale+ 1-SLR** (`ZCU106`, $n=27$, up to `1.04M` connections and 8-core RISC-V), **UltraScale+ 2-SLR HBM** (`Alveo U50`, $n=5$, up to `11,346` cross-SLR Laguna SLL crossings), and **Versal HBM ACAP** (`Alveo V80`, $n=5$, both NTD and `--synthTiming` TD), plus **5 tight-clock $F_{\max}$ stress circuits**—all within **`≤ 2.78 GB` GPU process VRAM** (`2,847 MB` peak on `gemm_layer`, `2.03 GB` on 15.4M-node `v80_lstm`).
- **Cross-Architecture Geometric-Mean Speedups (All 41 Main-Suite Designs)**:
  - **`8.88×`** solver speedup (**`3.29×`** full end-to-end including RapidWright Java export/import) over 4-thread **Vivado 2023.2** across all 41 designs (**`6.99×`** over 8-thread Vivado `general.maxThreads=8`, which scales by only `1.10×` over 4-thread Vivado with `0.000 ns` WNS change).
  - **`7.14×`** over **RWRoute** and **`3.56×`** over idle 8-thread **CUFR** (`taskset -c 0-7`) across all **38 mutually legal** open-source designs.
  - On `gemm_layer` (`1.04M` connections) and 8-core `rocket8_small` (`344k` connections), both `RWRoute` (`1,198` and `555` failed signal nets) and `CUFR 8t` (`10` and `159` failed signal nets) fail legality, while `GPU-FEMRoute` routes both legally (`0` errors) in **`104.2 s`** and **`73.6 s`** (plus **`113.8 s`** on 833k-connection `rocket4_full`).
- **Tight-Clock $F_{\max}$ Stress Sweep (`147–400 MHz`)**: **`11.57×`** vs. Vivado, **`8.16×`** vs. RWRoute, and **`6.23×`** vs. idle 8-thread CUFR, sweeping **`5/5` TNS & failing-endpoint wins** against both open-source baselines (cutting `conv_layer` TNS by **`148×`** and `lstm` TNS by **`15.8×`** vs. RWRoute, **`25.6×`** vs. CUFR) and **`5/5` WNS wins** vs. CUFR (**`4/5`** vs. RWRoute).
- **Versal Alveo V80 Acceleration & Zero-Leakage Synthetic Timing**: **`30.63×`** GeoMean vs. Vivado in NTD mode (`7.32×` end-to-end, `5/5` zero Java repair `Nodes popped = 0`, peaking at **`50.4×`** on `v80_lu32pe`) and **`27.52×`** (`4.61×` end-to-end) in frozen-constant `--synthTiming` TD mode—running **`3.10×`** faster than RapidWright `v2026.2.0-beta`'s native Versal TD RWRoute with `+1,132 ns` better TNS on `v80_lu32pe`.
- **Single-Source Reproducible Data**: All aggregate numbers, tables, and paper figures are generated directly from [`docs/data/p0_master_results.json`](docs/data/p0_master_results.json) and [`docs/data/p0_master_zcu106.csv`](docs/data/p0_master_zcu106.csv).

---

## Experimental Results

### UltraScale+ (`xczu7ev`, 27 Benchmarks up to 1.04M Connections)

![Per-circuit speedup and Vivado STA WNS delta across all 27 UltraScale+ circuits](docs/figures/zcu106_per_circuit.png)

*Figure 2: Per-circuit evaluation across all 27 UltraScale+ (`xczu7ev`) circuits (`0` signal errors, `0` assist; `†` marks `RWRoute`/`CUFR` legality failure or JVM OOM): (a) solver speedup vs. baselines and (b) Vivado 2023.2 STA timing delta $\Delta\mathrm{WNS}$. Reproducible via `python3 scripts/plot_zcu106_split.py`.*

![UltraScale+ log-log runtime scaling and tier geometric-mean speedups](docs/figures/zcu106_scaling_summary.png)

*Figure 3: UltraScale+ scaling and aggregate performance: (a) log–log runtime scaling up to `1.04M` connections ($\propto C^{0.86}$ vs. idle 8-thread `CUFR` $\propto C^{0.91}$) and (b) geometric-mean speedups across benchmark tiers.*

### Table 1: Aggregate Cross-Architecture Summary (Single Frozen `v18e` Binary)

Metrics are ordered strictly by priority: **① Signal Legality → ② Vivado 2023.2 STA Timing → ③ Speedup (Solver / E2E) → ④ FEM Retention**.

| Suite / Platform | Benchmarks | ① SigErr (Ours) | ② Timing Highlights (Mutually Legal Open-Source) | ③ GM vs. Vivado 4t *(Solver / E2E)* | ③ GM vs. RWRoute *(Legal)* | ③ GM vs. CUFR 8t *(Idle, Legal)* | ④ FEM-Kept |
| --- | :---: | :---: | --- | :---: | ---: | ---: | :---: |
| **UltraScale+ ZCU106 (`xczu7ev`)** | 27 *(24 open legal)* | **0/27** | **15W/1T/8L** vs. RW (`+0.986 ns` mean); **13W/1T/10L** vs. CU; `23/27` 0 hold fail | **8.81× / 3.47×** | **7.83×** | **3.36×** | 99.87%–100% |
| — *Massive subset (`≥60k` nets)* | 13 *(10 open legal)* | **0/13** | **7W/0T/3L** vs. RW (`+15.05 ns` on `lu64pe`); **5W/0T/5L** vs. CU | **8.99×** | **8.00×** | **4.15×** | 99.87%–100% |
| **Alveo U50 (US+ 2-SLR HBM)** | 5 | **0/5** | 2/5 beat RW; `5/5` 0 hold fail; up to `11,346` Laguna SLL crossings | **3.99× / 1.56×** | **3.80×** | **2.84×** | 99.97%–100% |
| **VCU108 (UltraScale NTD)** | 4 *(full)* | **0/4** | **3/4** beat RW; **2/4** beat CU; `3/4` 0 hold fail | **5.37× / 2.16×** | **9.33×** | **5.29×** | 99.96%–99.98% |
| **Alveo V80 (Versal NTD)** | 5 | **0/5** | **4/5** beat RW NTD; `5/5` zero Java repair (`pop=0`) | **30.63× / 7.32×** | **6.92×** | **4.30×** | 99.99%–100% |
| **Alveo V80 (Versal `--synthTiming` TD)** | 5 | **0/5** | **`3.10×`** vs. RWRoute `v2026.2` TD (`+1,132 ns` better TNS on `lu32pe`); `4/5 pop=0` | **27.52× / 4.61×** | **3.10×** *(v26.2 TD)* | — | 99.99%–100% |
| **All Main Suite Combined** | **41** *(38 open legal)* | **0/41** | **`100%` legality** (`≤ 2.78 GB` VRAM) vs. `38/40` RW/CUFR | **8.88× / 3.29×** | **7.14×** | **3.56×** | **99.87%–100%** |
| **Tight-Clock $F_{\max}$ Stress** | 5 (`147–400 MHz`) | **0/5** | **5/5 TNS** vs. RW & CU; **5/5 WNS** vs. CU; **4/5 WNS** vs. RW | **11.57×** | **8.16×** | **6.23×** | 99.98%–100% |

<details>
<summary><b>Full Per-Circuit Breakdown (All 27 ZCU106 Benchmarks — Unified <code>v18e</code> + Idle <code>taskset -c 0-7</code> CUFR 8t)</b></summary>

<br>

> Crosses (`†`) mark circuits where both `RWRoute` and `CUFR 8t` failed legality (`bad_signal_nets > 0`); excluded from open-source WNS win counts and speedup GeoMeans. `‡` `rocket4_full` omitted from `RWRoute`/`CUFR` due to multi-hour JVM runtime. Full machine-readable data: [`docs/data/p0_master_zcu106.csv`](docs/data/p0_master_zcu106.csv).

| Circuit | Conns | ① SigErr | ② Ours WNS | ② RW WNS | ② CUFR 8t WNS | ② Vivado WNS | ③ Ours (s) | ③ RW (s) | ③ CUFR 8t (s) | ③ Vivado (s) | ③ Speedup *(Viv/RW/CU)* | Peak VRAM |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `gemm_layer`† | 1,044,038 | **0** | **+2.676** | +0.540† *(1198)* | +2.357† *(10)* | +1.413 | **104.2** | 4874.4† | 1617.5† | 596.3 | **5.7× / — / —** | 2,847 MB |
| `rocket4_full`‡ | 833,241 | **0** | -1.361 | — | — | +1.471 | **113.8** | — | — | 741.8 | **6.5× / — / —** | 2,795 MB |
| `clstm_med` | 296,997 | **0** | **+5.300** | +4.916 | +4.274 | +3.940 | **19.9** | 190.6 | 170.8 | 369.8 | **18.6 / 9.6 / 8.6×** | 1,787 MB |
| `tpu_large_ws` | 520,898 | **0** | +0.904 | +1.868 | +1.971 | +2.053 | **39.8** | 482.7 | 130.7 | 280.9 | **7.1 / 12.1 / 3.3×** | 2,079 MB |
| `lu64pe` | 532,439 | **0** | -21.796 | -36.844 | -17.135 | -16.285 | **72.8** | 869.6 | 331.6 | 1144.0 | **15.7 / 11.9 / 4.6×** | 2,107 MB |
| `rocket2` | 443,159 | **0** | -0.055 | -0.311 | +0.185 | +0.748 | **65.5** | 416.9 | 206.9 | 637.5 | **9.7 / 6.4 / 3.2×** | 2,125 MB |
| `clstm_small` | 155,891 | **0** | **+5.381** | +4.441 | +5.200 | +4.793 | **13.9** | 178.9 | 99.5 | 191.0 | **13.7 / 12.8 / 7.1×** | 1,730 MB |
| `rocket8_small`† | 344,357 | **0** | -3.877 | -2.647† *(555)* | -0.756† *(159)* | +1.344 | **73.6** | 2710.6† | 1046.0† | 290.7 | **3.9× / — / —** | 1,574 MB |
| `dla_small` | 172,728 | **0** | +6.596 | +6.747 | +6.391 | +6.065 | **16.7** | 88.8 | 59.9 | 178.4 | **10.7 / 5.3 / 3.6×** | 1,593 MB |
| `mcml` | 221,218 | **0** | -9.862 | -9.198 | -6.287 | -4.927 | **68.7** | 1177.0 | 222.3 | 799.9 | **11.7 / 17.1 / 3.2×** | 1,705 MB |
| `lstm` | 162,780 | **0** | **+5.517** | +5.114 | +4.506 | +5.246 | **12.5** | 88.2 | 77.9 | 161.2 | **12.9 / 7.1 / 6.3×** | 1,683 MB |
| `lu32pe` | 271,042 | **0** | -18.123 | -21.255 | -14.632 | -16.404 | **58.6** | 198.4 | 176.5 | 364.3 | **6.2 / 3.4 / 3.0×** | 1,670 MB |
| `rocket4_med` | 241,983 | **0** | **+1.356** | +0.584 | +0.533 | +2.792 | **33.4** | 144.9 | 80.4 | 205.4 | **6.2 / 4.3 / 2.4×** | 1,671 MB |
| `stereovision2` | 45,700 | **0** | -0.683 | -0.683 | -0.683 | -0.683 | **11.1** | 71.5 | 36.7 | 161.4 | **14.5 / 6.4 / 3.3×** | 1,187 MB |
| `lu8pe` | 84,832 | **0** | -18.442 | -19.167 | -14.814 | -15.118 | **25.9** | 195.4 | 81.4 | 362.0 | **14.0 / 7.6 / 3.1×** | 1,367 MB |
| `bgm` | 71,861 | **0** | +0.395 | +0.525 | +0.695 | +1.755 | **12.2** | 73.6 | 21.9 | 50.4 | **4.1 / 6.0 / 1.8×** | 1,267 MB |
| `attention_layer` | 39,609 | **0** | **+4.894** | +3.835 | +4.602 | +5.263 | **10.9** | 82.1 | 21.8 | 48.8 | **4.5 / 7.6 / 2.0×** | 1,586 MB |
| `eltwise_layer` | 50,775 | **0** | +5.376 | +5.404 | +5.036 | +4.922 | **5.9** | 64.3 | 19.5 | 36.7 | **6.2 / 10.8 / 3.3×** | 1,169 MB |
| `biriscv` | 74,701 | **0** | **-0.228** | -0.613 | -0.681 | +0.569 | **20.1** | 144.2 | 56.8 | 236.0 | **11.7 / 7.2 / 2.8×** | 1,160 MB |
| `conv_layer` | 36,625 | **0** | **+7.362** | +6.532 | +6.579 | +6.227 | **5.9** | 81.8 | 17.1 | 45.0 | **7.6 / 13.8 / 2.9×** | 1,218 MB |
| `softmax` | 48,364 | **0** | **+6.637** | +5.391 | +5.613 | +5.674 | **5.7** | 46.6 | 15.8 | 36.0 | **6.3 / 8.2 / 2.8×** | 1,129 MB |
| `spmv` | 37,771 | **0** | +5.703 | +5.931 | +6.124 | +6.118 | **6.0** | 40.2 | 15.3 | 33.0 | **5.5 / 6.7 / 2.6×** | 1,084 MB |
| `mkDelayWorker32B` | 13,133 | **0** | **+6.435** | +5.839 | +5.906 | +5.455 | **1.2** | 15.0 | 6.2 | 20.7 | **16.5 / 12.0 / 4.9×** | 1,002 MB |
| `or1200` | 10,377 | **0** | +3.226 | +3.342 | +3.502 | +3.858 | **2.6** | 11.7 | 6.5 | 17.5 | **6.7 / 4.5 / 2.5×** | 969 MB |
| `raygentop` | 5,648 | **0** | +7.683 | +7.752 | +7.473 | +7.852 | **1.7** | 6.5 | 4.1 | 16.3 | **9.4 / 3.7 / 2.3×** | 982 MB |
| `mkSMAdapter4B` | 5,241 | **0** | **+6.793** | +6.694 | +6.702 | +6.548 | **0.5** | 7.7 | 3.7 | 14.5 | **30.8 / 16.3 / 7.9×** | 956 MB |
| `sha` | 4,531 | **0** | +5.608 | +5.469 | +5.652 | +6.288 | **3.1** | 18.8 | 5.5 | 17.6 | **5.7 / 6.1 / 1.8×** | 948 MB |

</details>

---

### Multi-Architecture Verification (`FEM2`)

![GPU-FEMRoute Multi-Architecture Speedup across VCU108, Alveo U50, ZCU106, and Alveo V80](docs/figures/multi_arch_comparison.png)

*Figure 4: Multi-architecture verification across UltraScale (`VCU108`), UltraScale+ (`ZCU106` 1-SLR and `Alveo U50` 2-SLR HBM with Laguna SLLs), and Versal HBM ACAP (`Alveo V80`, both NTD and `--synthTiming` TD). Reproducible via `python3 scripts/plot_multi_arch.py`.*

### Table 2: Multi-Architecture Suite (`VCU108`, `Alveo U50`, `Alveo V80`)

| Platform | Benchmark | SigErr | GPU WNS (ns) | RW / CUFR WNS (ns) | Vivado WNS (ns) | GPU (s) | Vivado (s) | Speedup vs. Viv *(RW / CU)* | Scope |
| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | :---: | --- |
| **Alveo V80** *(Versal NTD / TD)* | `v80_or1200` | **0** | +1.993 / +1.836 | `+1.716` / `+2.050` *(v26 TD: +2.495)* | +3.326 | **1.56 / 1.23** | 66.28 | **42.5× / 53.9×** *(v26: 7.4×)* | `pop=0` |
| **Alveo V80** *(Versal NTD / TD)* | `v80_bgm` | **0** | -0.749 / **-0.696** | `-1.252` / `-0.653` *(v26 TD: +0.355)* | +1.375 | **7.33 / 7.10** | 181.47 | **24.8× / 25.6×** *(v26: 2.9×)* | `pop=0` |
| **Alveo V80** *(Versal NTD / TD)* | `v80_rocket4_med` | **0** | -1.930 / **-1.832** | `-2.472` / `-1.787` *(v26 TD: +0.221)* | +1.481 | **27.84 / 26.22** | 350.10 | **12.6× / 13.4×** *(v26: 3.2×)* | `pop=0` |
| **Alveo V80** *(Versal NTD / TD)* | `v80_lstm` | **0** | +5.196 / +5.113 | `+5.055` / `+5.345` *(v26 TD: +5.307)* | +3.832 | **9.81 / 12.26** | 397.12 | **40.5× / 32.4×** *(v26: 3.0×)* | `15.4M` nodes, `pop=0` |
| **Alveo V80** *(Versal NTD / TD)* | `v80_lu32pe` | **0** | -26.203 / **-25.576** | `-25.276` / `-25.830` *(v26 TD: -20.332)* | -17.470 | **20.05 / 38.10** | 1009.77 | **50.4× / 26.5×** *(v26: 1.4×)* | `8.4M` nodes |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_or1200` | **0** | +0.810 | `+1.528` / `+1.658` | +2.034 | **9.04** | 31.74 | **3.5×** *(2.2× / 1.8×)* | `2,526` SLL, `pop=0` |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_bgm` | **0** | -0.940 | `-0.535` / `-0.336` | +0.955 | **12.78** | 69.84 | **5.5×** *(3.1× / 1.9×)* | `928` SLL |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_rocket4_med` | **0** | **+1.511** | `+0.802` / `+1.153` | +2.397 | **36.45** | 212.85 | **5.8×** *(6.9× / 3.7×)* | `902` SLL |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_lstm` | **0** | +4.971 | `+5.202` / `+5.323` | +5.000 | **150.93** | 225.60 | **1.5×** *(5.1× / 4.7×)* | `11,346` SLL, `14.1M` nodes |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_lu32pe` | **0** | **-18.722** | `-22.182` / `-16.005` | -16.995 | **60.73** | 366.08 | **6.0×** *(3.3× / 3.1×)* | `5,225` SLL |
| **VCU108** *(UltraScale NTD)* | `vcu108_or1200` | **0** | **+0.863** | `+0.500` / `+0.550` | +2.155 | **2.18** | 18.08 | **8.3×** *(11.0× / 15.6×)* | `pop=0` |
| **VCU108** *(UltraScale NTD)* | `vcu108_bgm` | **0** | -8.584 | `-6.274` / `-5.905` | +0.470 | **18.35** | 48.16 | **2.6×** *(11.9× / 4.4×)* | `74.5k` conns |
| **VCU108** *(UltraScale NTD)* | `vcu108_rocket4_med` | **0** | **-5.343** | `-6.129` / `-3.989` | +0.755 | **59.87** | 247.50 | **4.1×** *(15.8× / 5.4×)* | 4-Core RISC-V |
| **VCU108** *(UltraScale NTD)* | `vcu108_lu32pe` | **0** | **-41.751** | `-46.657` / `-43.816` | -28.897 | **57.05** | 528.18 | **9.3×** *(3.7× / 2.1×)* | `576` DSP |

---

## Architecture & Methodology

1. **Pairwise-Conflict Mean-Field Formulation & Sharing-Aware Surrogate**: Each connection $c$ maintains a dynamically populated simplex $\mathbf{p}_c \in \Delta^{K_c-1}$ ($K_c \le 6$). Exact net-level occupancy $q_{i,v} = 1 - \prod_{c \in \mathcal{N}_i}(1 - x_{c,v})$ yields the expected pairwise cross-net conflict count $\Phi_{\mathrm{pair}}(v) = \tfrac{1}{2}(S_v^2 - \sum_i q_{i,v}^2)$ with non-vanishing partial $o_{i,v} = S_v - q_{i,v}$, paired with a smooth sharing-aware pricing surrogate for PathFinder-compatible multiplicative history scaling.
2. **Lock-Free 1,024-Warp GPU Pricing + Zero-Hash-Gather LPT OpenMP Tail (`v18e`)**: 1,024 persistent CUDA warps sorted in LPT bounding-box order expand due connections concurrently (`maxPop=8000`, `32k`-slot per-warp epoch hash, `~670 MB` Tier-1 VRAM). The `<0.5%` tail offloads to OpenMP threads by transferring only pinned $S_v$ over PCIe (`0.53 s` on `gemm_layer`) and reconstructing exact per-net $(q_{i,v}, s_{\text{other}})$ locally from the host path pool via $O(1)$ epoch arrays.
3. **Criticality-Ordered Gauss–Seidel Sweeps, HUS, 3-Layer Legalization & Atomic Push-Aside**: Connections are swept in descending STA criticality order with finite-temperature annealing $T_c = \max(10^{-4}, T(1-\mathrm{crit}_c))$ and Adaptive Historical-Urgency Scaling (HUS) on deeply over-constrained chains, followed by a flat-array discrete A\* polisher (`L2`), zero-added-overlap transactional critical-path push-aside polish, and cycle-free physical PIP-tree extraction (`L3`).
4. **Unified `FEM2` Bridge & Frozen-Constant Synthetic STA (`--synthTiming`)**: One binary handles UltraScale, 1/2-SLR UltraScale+, and Versal ACAP legality rules, augmented with a pre-frozen EDIF timing DAG builder (`VersalTimingBuilder.java`) requiring zero commercial routing queries.

---

## Quick Start

### 1. Build

```bash
# CUDA hybrid GPU solver (default sm_89 for RTX 4090; use ARCH=sm_80 for A100)
make cuda ARCH=sm_89

# Multi-core OpenMP CPU reference solver (FEM1/FEM2, no GPU required)
make cpu

# RapidWright Java bridge (FEMBridge + VersalTimingBuilder + matched baselines)
make java RWJAR=/path/to/rapidwright-2025.1.3-standalone-lin64.jar
```

### 2. End-to-End Flow (`start.dcp` → `routed.dcp` → Vivado 2023.2 Zero-Assist Verification)

```bash
# Step 1: Export FEM2 routing graph and STA timing DAG
# (On Versal V80, use --nonTimingDriven for NTD or --synthTiming for frozen-constant EDIF TD)
java -Xmx36g -Dfem.fixMuxTiming=true -cp build/classes:$RWJAR \
  com.xilinx.rapidwright.rwroute.FEMBridge export \
  designs/rocket2/start.dcp gpu_export/rocket2 \
  --maskNodesCrossRCLK --dspTimingDataFolder designs/rocket2/dsp

# Step 2: Solve on GPU (single frozen default binary v18e)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=48 \
  ./gpu_femroute gpu_export/rocket2/graph.bin runs/rocket2/routes.bin

# Step 3: Write physical PIP trees back to DCP and verify with Vivado 2023.2 (0 assist)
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
│   └── gpu_femroute.cu                   # Frozen unified v18e CUDA/OpenMP GPU-FEMRoute solver
├── cpp/
│   └── cpu_femroute_v2.cpp               # OpenMP CPU reference solver (FEM1/FEM2)
├── src/com/xilinx/rapidwright/
│   ├── rwroute/FEMBridge.java            # RapidWright <-> FEM2 exporter & cycle-free PIP importer
│   ├── rwroute/VersalTimingBuilder.java  # Zero-leakage frozen-constant EDIF timing DAG builder
│   ├── rwroute/FEMRoute.java             # Java CPU FEM prototype
│   ├── rwroute/{RWRoute,CUFR}.java       # Matched baselines (Apache-2.0; see PROVENANCE.txt)
│   └── timing/TimingGraph.java           # fixMuxTiming patch
├── docs/
│   ├── data/                             # Master JSON/CSV datasets (p0_master_results.json, vivado4t_times.json)
│   └── figures/                          # Publication figures (PNG + vector PDF)
├── paper/                                # ICCAD 2027 manuscript source (main.tex, references.bib, main.pdf)
├── scripts/                              # Dataset builder, figure generators, and Vivado verification wrappers
├── vivado/                               # Benchmark builders and zero-assist eval.tcl
├── log/                                  # Experiment logs (EXP-001..003), ablations, and handoff notes
├── Makefile
├── PROVENANCE.txt
└── RAPIDWRIGHT_LICENSE.TXT
```

---

## Research Logs

- **Experiment Index**: [`log/experiments/index.md`](log/experiments/index.md)
  - [`EXP-001`](log/experiments/EXP-001-gpu-femroute-21bench.md): Initial 27-Benchmark UltraScale+ Evaluation
  - [`EXP-002`](log/experiments/EXP-002-multi-arch-fem2.md): Multi-Architecture `FEM2` Bring-Up
  - [`EXP-003`](log/experiments/EXP-003-v18e-iccad-closure.md): Unified `v18e` Solver, Full 51-Run Vivado STA Signoff, and Peer-Review Ablation Closure

## License & Provenance

Original `GPU-FEMRoute` CUDA/C++/Java bridge components, evaluation scripts, datasets, and documentation are released under this repository; RapidWright-derived files under `src/com/xilinx/rapidwright/` retain their upstream Apache-2.0 license (see [`RAPIDWRIGHT_LICENSE.TXT`](RAPIDWRIGHT_LICENSE.TXT) and [`PROVENANCE.txt`](PROVENANCE.txt)).
