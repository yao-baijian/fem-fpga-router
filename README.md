# FEMRoute: Timing-Driven Mean-Field FPGA Routing on GPUs

[![Verification](https://img.shields.io/badge/Vivado%202023.2-51%2F51%20Zero%20Signal%20Errors%20%7C%200%20Assist-1B8A6B)](#experimental-results)
[![Architectures](https://img.shields.io/badge/FPGAs-UltraScale%20%7C%201%2F2--SLR%20UltraScale%2B%20%7C%20Versal%20ACAP-2B4C7E)](#multi-architecture-verification-fem2)
[![Speedup](https://img.shields.io/badge/Matched%20Solver%20GM%20(n%3D41)-8.76x%20Vivado%20%7C%205.93x%20RWRoute%20%7C%202.77x%20CUFR%208t-B23A48)](#experimental-results)
[![VRAM](https://img.shields.io/badge/Peak%20Process%20VRAM-%E2%89%A4%202.78%20GB%20(1.04M%20conns)-4A8B8C)](#architecture--methodology)

**FEMRoute** formulates timing-driven detailed FPGA routing as variational **Free-Energy Minimization (FEM)** over dynamic per-connection path simplices ($K \le 6$) coupled through exact pairwise-conflict net-sharing expectations. Because candidate path pricing reads only the frozen continuous mean field $(S_v, \mu_v, q_{i,v}, S_{i,v})$, it is **100% read-only and lock-free**, enabling **1,024 warp-cooperative CUDA A\*** workers to expand spatially overlapping connections concurrently alongside a zero-hash-gather LPT OpenMP tail handler, criticality-ordered Gauss–Seidel probability sweeps, Adaptive Historical Scaling (AHS), and zero-added-overlap transactional push-aside timing polish.

All evaluations operate directly on real **AMD/Xilinx commercial FPGA device databases** via RapidWright (starting from identical placement- and pin-locked unrouted `start.dcp` checkpoints with zero Vivado routing leakage) and are independently audited by **Vivado 2023.2** with **zero routing assist** for physical legality and setup/hold static timing analysis (STA). All speedups in Tables 1–2 enforce strict **apples-to-apples matched solver-only timing** excluding checkpoint I/O for every router (`Vivado route_design`, `RWRoute`/`CUFR Route design`, and `FEMRoute` GPU+CPU solver time), with full end-to-end wall-clock speedups also reported.

![Motivating Two-Net Contention Example](docs/figures/motivation_example.png)

*Figure 1: Motivating two-net contention example: (a) critical Net 1 ($s_1 \to \{t_1, t_1'\}$) shares trunk wire $u$ across its branches while contending with slack-rich Net 2 ($s_2 \to t_2$) on wire $v$; (b) discrete parallel updates oscillate in lockstep and quadratic hinge loss $(S_v - 1)_+^2$ vanishes at $S_v = 1$, whereas pairwise conflict expectation $\Phi_{\mathrm{pair}}(v)$ yields a non-zero separating gradient and timing-aware cooling ($T_1 < T_2$) locks Net 1 onto $v$. Reproducible via `python3 scripts/plot_motivation.py`.*

![FEMRoute Architecture Overview](docs/figures/architecture_overview.png)

*Figure 2: Overview of the `FEMRoute` solver architecture: (a) outer FEM relaxation over dynamic path pools with Gauss–Seidel waves and dual/STA updates, (b) lock-free GPU/CPU engine, three-layer legalization, and push-aside polish, and (c) multi-architecture `FEM2` bridge to Vivado 2023.2 signoff. Reproducible via `python3 scripts/plot_architecture.py`.*

---

## Solver Releases (`v0.xxx` Pre-Release Series)

- **`v0.19` (Current HEAD in [`cuda/gpu_femroute.cu`](cuda/gpu_femroute.cu))**: Pure lossless systems acceleration preserving exact `1.0` A\* heuristics across Tier-1, Tier-2, and polish:
  - Hybrid Tier-2 CPU A\* scratchpad: L2-resident 16-byte `FlatAStarTable` (`64k` slots = `1 MB`/thread, zero cold page faults) for light tails + compact 12-byte AoS `DirectAStarTable` (`3×` smaller than `v0.18`'s 9-array SoA) for heavy cross-SLR / multi-thousand-connection tails, plus `FlatNetTable` net sharing and adaptive OpenMP thread count.
  - Zero-sync persistent grid-stride GPU mean-field clear/finalize/occupancy kernels (eliminating `100+` per-wave D2H `actSlots` stalls), compact `__shared__`-buffered variable-length Tier-1 D2H path DMA (`25×` less PCIe, `0` spill stores/loads), and dirty-only pool H2D patching (`-35 MB` peak VRAM: `2,812 MB` = `2.75 GB` on `gemm_layer`).
  - Incremental `overList` + dead-end `bbPad` fast-escape in Layer-2 `GPU_POLISH` (`3.3×–12.8×` faster polish) and zero-malloc flat hash + flat binary heap in `GPU_CRIT_POLISH` (`anyCritCand` early exit).
- **`v0.18` (Frozen Full 51-Run Paper Baseline)**: Complete idle-GPU single-frozen-binary dataset in [`docs/data/p0_master_results.json`](docs/data/p0_master_results.json) and `paper/main.pdf` (reported below).

---

## Key Highlights (Single Frozen `v0.18` Full Suite)

- **100% Signal Legality Across All 51 Independent Vivado 2023.2 Signoff Runs (`0` Signal Errors, `0` Assist)**: Verified across **41 main-suite commercial benchmarks** spanning **UltraScale** (`VCU108`, $n=4$), **UltraScale+ 1-SLR** (`ZCU106`, $n=27$, up to `1.04M` connections and 8-core RISC-V), **UltraScale+ 2-SLR HBM** (`Alveo U50`, $n=5$, up to `11,346` cross-SLR Laguna SLL crossings), and **Versal HBM ACAP** (`Alveo V80`, $n=5$, both NTD and `--synthTiming` TD), plus **5 tight-clock $F_{\max}$ stress circuits**—all within **`≤ 2.78 GB` GPU process VRAM** (`2,847 MB` peak on `gemm_layer`, `2.03 GB` on 15.4M-node `v80_lstm`).
- **Matched Solver-Only Cross-Architecture Geometric-Mean Speedups (All 41 Main-Suite Designs)**:
  - **`8.76×`** solver speedup (**`3.11×`** full end-to-end including RapidWright Java export/import; **`8.88×`** solver / **`3.29×`** end-to-end with Versal NTD) over 4-thread **Vivado 2023.2** across all 41 designs, and **`6.99×`** over 8-thread Vivado (`general.maxThreads=8`) on a 5-design representative subset.
  - **`5.93×`** over **RWRoute** (`2.66×` end-to-end) and **`2.77×`** over idle 8-thread **CUFR** (`taskset -c 0-7`, `1.33×` end-to-end) across all **38 mutually legal** open-source designs.
  - On `gemm_layer` (`1.04M` connections) and 8-core `rocket8_small` (`344k` connections), both `RWRoute` (`1,198` and `555` failed signal nets) and `CUFR 8t` (`10` and `159` failed signal nets) fail legality, while `FEMRoute` routes both legally (`0` errors) in **`104.2 s`** and **`73.6 s`** (plus **`113.8 s`** on 833k-connection `rocket4_full`).
- **Tight-Clock $F_{\max}$ Stress Sweep (`147–400 MHz`)**: **`11.57×`** vs. Vivado, **`5.64×`** vs. RWRoute, and **`4.46×`** vs. idle 8-thread CUFR, sweeping **`5/5` TNS & failing-endpoint wins** against both open-source baselines (cutting `conv_layer` TNS by **`148×`** and `lstm` TNS by **`15.8×`** vs. RWRoute, **`25.6×`** vs. CUFR) and **`5/5` WNS wins** vs. CUFR (**`4/5`** vs. RWRoute). Passing explicit `--reqPs` closes 333 MHz timing on `dla_small` (`+0.024 ns`, `0` fail) and compresses `rocket4_med` to `-0.514 ns` / `-11.1 ns` TNS (`295×` TNS cut vs. RWRoute).
- **Versal Alveo V80 Acceleration & Zero-Leakage Synthetic Timing**: **`30.63×`** GeoMean vs. Vivado in NTD mode (`7.32×` end-to-end, `5/5` zero Java repair `Nodes popped = 0`, peaking at **`50.4×`** on `v80_lu32pe`) and **`27.52×`** (`4.61×` end-to-end) in frozen-constant `--synthTiming` TD mode—running **`2.11×`** faster in solver time than RapidWright `v2026.2.0-beta`'s native Versal TD RWRoute with `+1,132 ns` better TNS on `v80_lu32pe`.
- **Single-Source Reproducible Data**: All aggregate numbers, tables, and paper figures are generated directly from [`docs/data/p0_master_results.json`](docs/data/p0_master_results.json) and [`docs/data/p0_master_zcu106.csv`](docs/data/p0_master_zcu106.csv).

---

## Experimental Results

### UltraScale+ (`xczu7ev`, 27 Benchmarks up to 1.04M Connections)

![Per-circuit speedup and Vivado STA WNS delta across all 27 UltraScale+ circuits](docs/figures/zcu106_per_circuit.png)

*Figure 3: Per-circuit evaluation across all 27 UltraScale+ (`xczu7ev`) circuits (`0` signal errors; `†` marks `RWRoute`/`CUFR` legality failure or JVM OOM): (a) core routing speedup vs. baselines and (b) Vivado 2023.2 $\Delta\mathrm{WNS}$. Reproducible via `python3 scripts/plot_zcu106_split.py`.*

![UltraScale+ log-log runtime scaling and tier geometric-mean speedups](docs/figures/zcu106_scaling_summary.png)

*Figure 4: UltraScale+ scaling and aggregate performance in core routing time: (a) log–log runtime scaling up to `1.04M` connections ($\propto C^{0.86}$ vs. `RWRoute` $\propto C^{0.94}$ and `CUFR` $\propto C^{1.00}$) and (b) geometric-mean speedups across benchmark tiers.*

### Table 1: Aggregate Cross-Architecture Summary (Matched Solver-Only Timing, Frozen `v0.18`)

Metrics are ordered strictly by priority: **① Signal Legality → ② Vivado 2023.2 STA Timing → ③ Speedup (Solver / E2E) → ④ FEM Retention**.

| Suite / Platform | Benchmarks | ① SigErr (Ours) | ② Timing Highlights (Mutually Legal Open-Source) | ③ GM vs. Vivado 4t *(Solver / E2E)* | ③ GM vs. RWRoute *(Legal)* | ③ GM vs. CUFR 8t *(Idle, Legal)* | ④ FEM-Kept |
| --- | :---: | :---: | --- | :---: | ---: | ---: | :---: |
| **UltraScale+ ZCU106 (`xczu7ev`)** | 27 *(24 open legal)* | **0/27** | **15W/1T/8L** vs. RW (`+0.986 ns` mean); **13W/1T/10L** vs. CU; `23/27` 0 hold fail | **8.81× / 3.47×** | **6.50×** | **2.64×** | 99.87%–100% |
| — *Massive subset (`≥60k` nets)* | 13 *(10 open legal)* | **0/13** | **7W/0T/3L** vs. RW (`+15.05 ns` on `lu64pe`); **5W/0T/5L** vs. CU | **8.99×** | **7.18×** | **3.57×** | 99.87%–100% |
| **Alveo U50 (US+ 2-SLR HBM)** | 5 | **0/5** | 2/5 beat RW; `5/5` 0 hold fail; up to `11,346` Laguna SLL crossings | **3.99× / 1.56×** | **3.49×** | **2.51×** | 99.97%–100% |
| **VCU108 (UltraScale NTD)** | 4 *(full)* | **0/4** | **3/4** beat RW; **2/4** beat CU; `3/4` 0 hold fail | **5.37× / 2.16×** | **8.64×** | **4.80×** | 99.96%–99.98% |
| **Alveo V80 (Versal NTD)** | 5 | **0/5** | **4/5** beat RW NTD; `5/5` zero Java repair (`pop=0`) | **30.63× / 7.32×** | **4.77×** | **2.48×** | 99.99%–100% |
| **Alveo V80 (Versal `--synthTiming` TD)** | 5 | **0/5** | **`2.11×`** vs. RWRoute `v2026.2` TD (`+1,132 ns` better TNS on `lu32pe`); `4/5 pop=0` | **27.52× / 4.61×** | **2.11×** *(v26.2 TD)* | — | 99.99%–100% |
| **All Main Suite Combined (TD-first)** | **41** *(38 open legal)* | **0/41** | **`100%` legality** (`≤ 2.78 GB` VRAM) vs. `38/40` RW/CUFR | **8.76× / 3.11×** *(8.88× NTD)* | **5.93×** | **2.77×** | **99.87%–100%** |
| **Tight-Clock $F_{\max}$ Stress** | 5 (`147–400 MHz`) | **0/5** | **5/5 TNS** vs. RW & CU; **5/5 WNS** vs. CU; **4/5 WNS** vs. RW | **11.57×** | **5.64×** | **4.46×** | 99.98%–100% |

<details>
<summary><b>Full Per-Circuit Breakdown (All 27 ZCU106 Benchmarks — Frozen <code>v0.18</code> + Matched <code>Route design</code> Baselines)</b></summary>

<br>

> Crosses (`†`) mark circuits where both `RWRoute` and `CUFR 8t` failed legality (`bad_signal_nets > 0`); excluded from open-source WNS win counts and speedup GeoMeans. `‡` `rocket4_full` omitted from `RWRoute`/`CUFR` due to JVM OOM / multi-hour timeout. Full machine-readable data: [`docs/data/p0_master_zcu106.csv`](docs/data/p0_master_zcu106.csv).

| Circuit | Conns | ① SigErr | ② Ours WNS | ② RW WNS | ② CUFR 8t WNS | ② Vivado WNS | ③ Ours (s) | ③ RW (s) | ③ CUFR 8t (s) | ③ Vivado (s) | ③ Speedup *(Viv/RW/CU)* | Peak VRAM |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `gemm_layer`† | 1,044,038 | **0** | **+2.676** | +0.540† *(1198)* | +2.357† *(10)* | +1.413 | **104.2** | 4811.0† | 1567.3† | 596.3 | **5.7× / — / —** | 2,847 MB |
| `rocket4_full`‡ | 833,241 | **0** | -1.361 | — | — | +1.471 | **113.8** | — | — | 741.8 | **6.5× / — / —** | 2,795 MB |
| `clstm_med` | 296,997 | **0** | **+5.300** | +4.916 | +4.274 | +3.940 | **19.9** | 150.4 | 131.7 | 369.8 | **18.6 / 7.5 / 6.6×** | 1,787 MB |
| `tpu_large_ws` | 520,898 | **0** | +0.904 | +1.868 | +1.971 | +2.053 | **39.8** | 462.0 | 116.0 | 280.9 | **7.1 / 11.6 / 2.9×** | 2,079 MB |
| `lu64pe` | 532,439 | **0** | -21.796 | -36.844 | -17.135 | -16.285 | **72.8** | 821.9 | 311.4 | 1144.0 | **15.7 / 11.3 / 4.3×** | 2,107 MB |
| `rocket2` | 443,159 | **0** | -0.055 | -0.311 | +0.185 | +0.748 | **65.5** | 416.9 | 194.2 | 637.5 | **9.7 / 6.4 / 3.0×** | 2,125 MB |
| `clstm_small` | 155,891 | **0** | **+5.381** | +4.441 | +5.200 | +4.793 | **13.9** | 146.6 | 75.2 | 191.0 | **13.7 / 10.5 / 5.4×** | 1,730 MB |
| `rocket8_small`† | 344,357 | **0** | -3.877 | -2.647† *(555)* | -0.756† *(159)* | +1.344 | **73.6** | 2691.2† | 1030.3† | 290.7 | **3.9× / — / —** | 1,574 MB |
| `dla_small` | 172,728 | **0** | +6.596 | +6.747 | +6.391 | +6.065 | **16.7** | 74.8 | 47.0 | 178.4 | **10.7 / 4.5 / 2.8×** | 1,593 MB |
| `mcml` | 221,218 | **0** | -9.862 | -9.198 | -6.287 | -4.927 | **68.7** | 1145.2 | 211.8 | 799.9 | **11.7 / 16.7 / 3.1×** | 1,705 MB |
| `lstm` | 162,780 | **0** | **+5.517** | +5.114 | +4.506 | +5.246 | **12.4** | 68.4 | 58.9 | 161.2 | **12.9 / 5.5 / 4.7×** | 1,683 MB |
| `lu32pe` | 271,042 | **0** | -18.123 | -21.255 | -14.632 | -16.404 | **58.6** | 190.5 | 167.7 | 364.3 | **6.2 / 3.3 / 2.9×** | 1,670 MB |
| `rocket4_med` | 241,983 | **0** | **+1.356** | +0.584 | +0.533 | +2.792 | **33.4** | 137.9 | 72.9 | 205.4 | **6.2 / 4.1 / 2.2×** | 1,671 MB |
| `stereovision2` | 45,700 | **0** | -0.683 | -0.683 | -0.683 | -0.683 | **11.1** | 58.6 | 28.3 | 161.4 | **14.5 / 5.3 / 2.5×** | 1,187 MB |
| `lu8pe` | 84,832 | **0** | -18.442 | -19.167 | -14.814 | -15.118 | **25.9** | 188.2 | 77.3 | 362.0 | **14.0 / 7.3 / 3.0×** | 1,367 MB |
| `bgm` | 71,861 | **0** | +0.395 | +0.525 | +0.695 | +1.755 | **12.2** | 65.2 | 18.3 | 50.4 | **4.1 / 5.3 / 1.5×** | 1,267 MB |
| `attention_layer` | 39,609 | **0** | **+4.894** | +3.835 | +4.602 | +5.263 | **10.8** | 59.8 | 16.3 | 48.8 | **4.5 / 5.5 / 1.5×** | 1,586 MB |
| `eltwise_layer` | 50,775 | **0** | +5.376 | +5.404 | +5.036 | +4.922 | **5.9** | 56.2 | 15.9 | 36.7 | **6.2 / 9.5 / 2.7×** | 1,169 MB |
| `biriscv` | 74,701 | **0** | **-0.228** | -0.613 | -0.681 | +0.569 | **20.1** | 144.2 | 52.6 | 236.0 | **11.7 / 7.2 / 2.6×** | 1,160 MB |
| `conv_layer` | 36,625 | **0** | **+7.362** | +6.532 | +6.579 | +6.227 | **5.9** | 63.5 | 12.0 | 45.0 | **7.6 / 10.7 / 2.0×** | 1,218 MB |
| `softmax` | 48,364 | **0** | **+6.637** | +5.391 | +5.613 | +5.674 | **5.7** | 36.1 | 12.6 | 36.0 | **6.3 / 6.3 / 2.2×** | 1,129 MB |
| `spmv` | 37,771 | **0** | +5.703 | +5.931 | +6.124 | +6.118 | **6.0** | 30.6 | 11.8 | 33.0 | **5.5 / 5.1 / 2.0×** | 1,084 MB |
| `mkDelayWorker32B` | 13,133 | **0** | **+6.435** | +5.839 | +5.906 | +5.455 | **1.2** | 11.0 | 4.0 | 20.7 | **16.5 / 8.8 / 3.2×** | 1,002 MB |
| `or1200` | 10,377 | **0** | +3.226 | +3.342 | +3.502 | +3.858 | **2.6** | 8.6 | 4.6 | 17.5 | **6.7 / 3.3 / 1.8×** | 969 MB |
| `raygentop` | 5,648 | **0** | +7.683 | +7.752 | +7.473 | +7.852 | **1.7** | 3.9 | 2.2 | 16.3 | **9.4 / 2.2 / 1.3×** | 982 MB |
| `mkSMAdapter4B` | 5,241 | **0** | **+6.793** | +6.694 | +6.702 | +6.548 | **0.5** | 4.8 | 1.9 | 14.5 | **30.8 / 10.1 / 4.1×** | 956 MB |
| `sha` | 4,531 | **0** | +5.608 | +5.469 | +5.652 | +6.288 | **3.1** | 15.9 | 3.8 | 17.6 | **5.7 / 5.1 / 1.2×** | 948 MB |

</details>

---

### Multi-Architecture Verification (`FEM2`)

![FEMRoute Multi-Architecture Speedup across VCU108, Alveo U50, ZCU106, and Alveo V80](docs/figures/multi_arch_comparison.png)

*Figure 5: Multi-architecture verification across UltraScale (`VCU108`), UltraScale+ (`ZCU106` 1-SLR and `Alveo U50` 2-SLR HBM with Laguna SLLs), and Versal HBM ACAP (`Alveo V80`, both NTD and `--synthTiming` TD). Reproducible via `python3 scripts/plot_multi_arch.py`.*

### Table 2: Multi-Architecture Suite (`VCU108`, `Alveo U50`, `Alveo V80`, Matched Solver-Only)

| Platform | Benchmark | SigErr | GPU WNS (ns) | RW / CUFR WNS (ns) | Vivado WNS (ns) | GPU (s) | Vivado (s) | Speedup vs. Viv *(RW / CU)* | Scope |
| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | :---: | --- |
| **Alveo V80** *(Versal NTD / TD)* | `v80_or1200` | **0** | +1.993 / +1.836 | `+1.716` / `+2.050` *(v26 TD: +2.495)* | +3.326 | **1.56 / 1.23** | 66.28 | **42.5× / 53.9×** *(v26: 3.1×)* | `pop=0` |
| **Alveo V80** *(Versal NTD / TD)* | `v80_bgm` | **0** | -0.749 / **-0.696** | `-1.252` / `-0.653` *(v26 TD: +0.355)* | +1.375 | **7.33 / 7.10** | 181.47 | **24.8× / 25.6×** *(v26: 2.1×)* | `pop=0` |
| **Alveo V80** *(Versal NTD / TD)* | `v80_rocket4_med` | **0** | -1.930 / **-1.832** | `-2.472` / `-1.787` *(v26 TD: +0.221)* | +1.481 | **27.84 / 26.22** | 350.10 | **12.6× / 13.4×** *(v26: 2.9×)* | `pop=0` |
| **Alveo V80** *(Versal NTD / TD)* | `v80_lstm` | **0** | +5.196 / +5.113 | `+5.055` / `+5.345` *(v26 TD: +5.307)* | +3.832 | **9.81 / 12.26** | 397.12 | **40.5× / 32.4×** *(v26: 1.8×)* | `15.4M` nodes, `pop=0` |
| **Alveo V80** *(Versal NTD / TD)* | `v80_lu32pe` | **0** | -26.203 / **-25.576** | `-25.276` / `-25.830` *(v26 TD: -20.332)* | -17.470 | **20.05 / 38.10** | 1009.77 | **50.4× / 26.5×** *(v26: 1.2×)* | `8.4M` nodes |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_or1200` | **0** | +0.810 | `+1.528` / `+1.658` | +2.034 | **9.04** | 31.74 | **3.5×** *(1.8× / 1.4×)* | `2,526` SLL, `pop=0` |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_bgm` | **0** | -0.940 | `-0.535` / `-0.336` | +0.955 | **12.78** | 69.84 | **5.5×** *(2.9× / 1.6×)* | `928` SLL |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_rocket4_med` | **0** | **+1.511** | `+0.802` / `+1.153` | +2.397 | **36.45** | 212.85 | **5.8×** *(6.6× / 3.3×)* | `902` SLL |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_lstm` | **0** | +4.971 | `+5.202` / `+5.323` | +5.000 | **150.93** | 225.60 | **1.5×** *(4.9× / 4.5×)* | `11,346` SLL, `14.1M` nodes |
| **Alveo U50** *(US+ 2-SLR TD)* | `u50_lu32pe` | **0** | **-18.722** | `-22.182` / `-16.005` | -16.995 | **60.73** | 366.08 | **6.0×** *(3.2× / 3.0×)* | `5,225` SLL |
| **VCU108** *(UltraScale NTD)* | `vcu108_or1200` | **0** | **+0.863** | `+0.500` / `+0.550` | +2.155 | **2.18** | 18.08 | **8.3×** *(9.4× / 13.0×)* | `pop=0` |
| **VCU108** *(UltraScale NTD)* | `vcu108_bgm` | **0** | -8.584 | `-6.274` / `-5.905` | +0.470 | **18.35** | 48.16 | **2.6×** *(10.8× / 4.0×)* | `74.5k` conns |
| **VCU108** *(UltraScale NTD)* | `vcu108_rocket4_med` | **0** | **-5.343** | `-6.129` / `-3.989` | +0.755 | **59.87** | 247.50 | **4.1×** *(15.7× / 5.3×)* | 4-Core RISC-V |
| **VCU108** *(UltraScale NTD)* | `vcu108_lu32pe` | **0** | **-41.751** | `-46.657` / `-43.816` | -28.897 | **57.05** | 528.18 | **9.3×** *(3.5× / 1.9×)* | `576` DSP |

---

## Architecture & Methodology

1. **Pairwise-Conflict Mean-Field Formulation & Sharing-Aware Surrogate**: Each connection $c$ maintains a dynamically populated simplex $\mathbf{p}_c \in \Delta^{K_c-1}$ ($K_c \le 6$). Exact net-level occupancy $q_{i,v} = 1 - \prod_{c \in \mathcal{N}_i}(1 - x_{c,v})$ yields the expected pairwise cross-net conflict count $\Phi_{\mathrm{pair}}(v) = \tfrac{1}{2}(S_v^2 - \sum_i q_{i,v}^2)$ with non-vanishing partial $S_v - q_{i,v}$, paired with a smooth sharing-aware pricing surrogate for PathFinder-compatible multiplicative history scaling.
2. **Lock-Free 1,024-Warp GPU Pricing + Hybrid Zero-Hash-Gather OpenMP Tail (`v0.19`)**: 1,024 persistent CUDA warps sorted in LPT bounding-box order expand due connections concurrently (`maxPop=8000`, `32k`-slot per-warp epoch hash, compact `__shared__`-buffered D2H path DMA, zero-sync persistent GPU mean-field kernels). The `<0.5%` tail offloads to OpenMP threads by transferring only pinned $S_v$ over PCIe (`0.53 s` on `gemm_layer`) and reconstructing exact per-net $(q_{i,v}, S_{i,v} - x_{c,v})$ locally via hybrid L2-resident hash / 12-byte AoS direct tables.
3. **Criticality-Ordered Gauss–Seidel Sweeps, AHS, 3-Layer Legalization & Atomic Push-Aside**: Connections are swept in descending STA criticality order with finite-temperature annealing $T_c = \max(10^{-4}, T(1-\mathrm{crit}_c))$ and Adaptive Historical Scaling (AHS) on deeply over-constrained chains, followed by a bounded discrete A\* polisher (`L2`), zero-added-overlap transactional critical-path push-aside polish, and cycle-free physical PIP-tree extraction (`L3`).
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

# Step 2: Solve on GPU (v0.19 single unified binary)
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
│   └── gpu_femroute.cu                   # Unified v0.19 CUDA/OpenMP FEMRoute solver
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
├── log/                                  # Experiment logs (EXP-001..004), ablations, and handoff notes
├── Makefile
├── PROVENANCE.txt
└── RAPIDWRIGHT_LICENSE.TXT
```

---

## Research Logs

- **Experiment Index**: [`log/experiments/index.md`](log/experiments/index.md)
  - [`EXP-001`](log/experiments/EXP-001-gpu-femroute-21bench.md): Initial 27-Benchmark UltraScale+ Evaluation
  - [`EXP-002`](log/experiments/EXP-002-multi-arch-fem2.md): Multi-Architecture `FEM2` Bring-Up
  - [`EXP-003`](log/experiments/EXP-003-v18e-iccad-closure.md): Unified `v0.18` Solver, Full 51-Run Vivado STA Signoff, and Peer-Review Closure
  - [`EXP-004`](log/experiments/EXP-004-v019-lossless-acceleration.md): `v0.19` Lossless Engine Acceleration (Hybrid Tier-2, Zero-Sync GPU Mean-Field, Fast Polish)

## License & Provenance

Original `FEMRoute` CUDA/C++/Java bridge components, evaluation scripts, datasets, and documentation are released under this repository; RapidWright-derived files under `src/com/xilinx/rapidwright/` retain their upstream Apache-2.0 license (see [`RAPIDWRIGHT_LICENSE.TXT`](RAPIDWRIGHT_LICENSE.TXT) and [`PROVENANCE.txt`](PROVENANCE.txt)).
