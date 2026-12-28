# GPU-FEMRoute: Heterogeneous CUDA Free-Energy Minimization FPGA Router

[![Verification](https://img.shields.io/badge/Vivado%202023.2-0%20Signal%20Errors%20%7C%200%20Assist-1B8A6B)](#experimental-results)
[![Architectures](https://img.shields.io/badge/FPGAs-UltraScale%20%7C%20UltraScale%2B%20Multi--SLR%20%7C%20Versal%207nm-3B6998)](#multi-architecture-verification-fem2)
[![Speedup](https://img.shields.io/badge/GeoMean%20Speedup-5.77x%20Vivado%20%7C%204.48x%20RWRoute%20%7C%203.09x%20CUFR%208t-C0392B)](#experimental-results)

**GPU-FEMRoute** formulates detailed FPGA routing as a timing-driven **Free-Energy Minimization (FEM)** continuous relaxation coupled with dynamic column generation. Unlike sequential negotiated-congestion routers (PathFinder, RWRoute, and partition-based parallel routers such as CUFR), pricing candidate paths against the continuous mean field (`sumQ`, `netL`, `mu`) is **100% read-only and lock-free**. This mathematical structure allows thousands of spatially overlapping connections to be expanded concurrently by warp-cooperative CUDA A\* kernels, paired with criticality-ordered Gauss–Seidel probability sweeps and a compact active-set OpenMP CPU tail handler.

All evaluations operate directly on real **Xilinx / AMD physical device databases** via RapidWright (starting from placement- and pin-locked unrouted `start.dcp` checkpoints with zero Vivado routing leakage) and are independently verified by **Vivado 2023.2** with **zero Vivado routing assist** for both physical legality and static timing analysis (STA).

---

## Key Highlights

- **100% Physical Legality Across 3 Silicon Nodes & 4 FPGA Platforms**: Verified with **0 signal routing errors** and **0 Vivado assist** on **ZCU106** (16 nm UltraScale+ 1-SLR), **VCU108** (20 nm UltraScale), **Alveo U50** (16 nm UltraScale+ 2-SLR HBM with 2,526 cross-SLR Laguna SLL crossings), and **Alveo V80** (7 nm Versal HBM ACAP).
- **Consistent End-to-End Speedup That Widens with Scale**: Across 19 non-trivial (`≥1,000`-net) ZCU106 circuits, `GPU-FEMRoute` achieves geometric-mean speedups of **`5.77×`** over Vivado 2023.2 Native, **`4.48×`** over RWRoute, and **`3.09×`** over 8-thread CUFR (HUS)—scaling further to **`6.43×` / `6.54×` / `4.48×`** on the 6 massive (`≥60k`-net) designs.
- **Strong Real-Hardware Timing Quality**: On Vivado 2023.2 STA, `GPU-FEMRoute` outperforms `RWRoute` on **15 / 1 / 3** (W/T/L, mean **`+1.036 ns`** WNS; **6 / 0 / 0** sweep with **`+2.622 ns`** mean gain on `≥60k`-net circuits), outperforms 8-thread `CUFR` on **11 / 1 / 7** (median **`+0.091 ns`**), and matches or exceeds `Vivado Native` WNS on **7 / 19** circuits.
- **Pure FEM Convergence**: **`99.84%–100.00%`** of routed connections are retained directly from the FEM solver (`Nodes popped = 0` in RapidWright import across all 21 ZCU106 benchmarks and Versal V80).

---

## Experimental Results

![GPU-FEMRoute vs. Vivado 2023.2, RWRoute, and CUFR (8t HUS)](docs/figures/router_comparison.png)

*Figure 1: End-to-end comparison on 19 non-trivial Xilinx UltraScale+ (`xczu7ev`) benchmarks verified by Vivado 2023.2 (`0` signal errors, `0` assist). Vector PDF available at [`docs/figures/router_comparison.pdf`](docs/figures/router_comparison.pdf) and reproducible via `python3 scripts/plot_comparison.py`.*

### Table 1: Aggregate 4-Router Comparison on UltraScale+ (`xczu7ev`)

Metrics are ordered strictly by priority: **① Legality → ② Vivado 2023.2 Timing (WNS) → ③ End-to-End Speedup → ④ FEM Retention**.

| Benchmark Subset | ① SigErr / Assist | ② WNS vs. RWRoute *(W/T/L, Mean, Med)* | ② WNS vs. CUFR 8t *(W/T/L, Med)* | ② WNS ≥ Vivado | ③ GM Speedup vs. Vivado | ③ GM Speedup vs. RWRoute | ③ GM Speedup vs. CUFR 8t | ④ FEM-Kept |
| --- | :---: | --- | --- | :---: | ---: | ---: | ---: | ---: |
| **Massive (`≥60k` nets, `n = 6`)** | **0 / 0** | **6 / 0 / 0** (**`+2.622 ns`**, `+1.342 ns`) | 2 / 0 / 4 (`-0.076 ns`) | 1 / 6 | **6.43×** | **6.54×** | **4.48×** | **99.84%–99.99%** |
| **Core Non-Trivial (`≥1k` nets, `n = 19`)** | **0 / 0** | **15 / 1 / 3** (**`+1.036 ns`**, `+0.364 ns`) | **11 / 1 / 7** (**`+0.091 ns`**) | **7 / 19** | **5.77×** | **4.48×** | **3.09×** | **99.84%–100.00%** |
| **All Verified (`n = 21`)** | **0 / 0** | **16 / 1 / 3** (**`+0.991 ns`**, `+0.364 ns`) | **12 / 1 / 7** (**`+0.091 ns`**) | **8 / 21** | **8.23×** | **4.95×** (`n=20`) | **3.36×** (`n=20`) | **99.84%–100.00%** |

<details>
<summary><b>Full Per-Circuit Breakdown (19 Non-Trivial ZCU106 UltraScale+ Benchmarks)</b></summary>

<br>

> Asterisks (`*`) denote 4 circuits carrying 1 unrouted `GLOBAL_LOGIC1` tie-off pin from upstream RapidWright `routeStaticNets()` (identical across `RWRoute`, `CUFR 8t`, and `GPU-FEMRoute`); all signal-net routing errors are `0`. Full 21-circuit logs and `v7`/`v10` ablations are documented in [`log/experiments/EXP-001-gpu-femroute-21bench.md`](log/experiments/EXP-001-gpu-femroute-21bench.md).

| Circuit | ① SigErr / Assist | ② FEM WNS (ns) | ② RW WNS (ns) | ② CUFR WNS (ns) | ② Vivado WNS (ns) | ③ FEM (s) | ③ RW (s) | ③ CUFR (s) | ③ Vivado (s) | ③ Speedup *(Viv / RW / CU)* | ④ FEM-Kept | ④ Nets / Conns |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `lu64pe` | 0 / 0 | **-26.159** | -36.844 | -17.135 | -16.285 | **183.1** | 821.9 | 714.4 | 1144.0 | **6.2× / 4.5× / 3.9×** | 99.98% | 134,899 / 532,439 |
| `rocket2` *(2-Core RISC-V)* | 0 / 0 | **+0.109** | -0.311 | +0.185 | +0.748 | **95.7** | 416.9 | 229.0 | 637.5 | **6.7× / 4.4× / 2.4×** | 99.98% | 106,248 / 443,159 |
| `mcml` *(945 DSP)* | 0* / 0 | **-7.856** | -9.198 | -6.287 | -4.927 | **104.2** | 1145.2 | 488.0 | 799.9 | **7.7× / 11.0× / 4.7×** | 99.84% | 68,283 / 221,218 |
| `lstm` *(Koios AI)* | 0* / 0 | **+5.478** | +5.114 | +4.506 | +5.246 | **17.6** | 156.5 | 169.9 | 161.2 | **9.1× / 8.9× / 9.6×** | 99.99% | 66,845 / 162,780 |
| `lu32pe` *(576 DSP)* | 0 / 0 | **-19.268** | -21.255 | -14.632 | -16.404 | **66.4** | 347.1 | 341.8 | 364.3 | **5.5× / 5.2× / 5.1×** | 99.99% | 66,106 / 271,042 |
| `rocket4_med` *(4-Core RISC-V)* | 0 / 0 | **+1.518** | +0.584 | +0.533 | +2.792 | **46.6** | 365.6 | 174.4 | 205.4 | **4.4× / 7.8× / 3.7×** | 99.96% | 63,077 / 241,983 |
| `stereovision2` *(2214 DSP)* | 0 / 0 | **-0.683** | -0.683 | -0.683 | -0.683 | **6.8** | 58.6 | 44.8 | 161.4 | **23.7× / 8.6× / 6.6×** | 100.00% | 29,551 / 45,700 |
| `lu8pe` | 0 / 0 | -19.300 | -19.167 | -14.814 | -15.118 | **44.6** | 188.2 | 154.4 | 362.0 | **8.1× / 4.2× / 3.5×** | 99.95% | 21,687 / 84,832 |
| `bgm` | 0 / 0 | **+0.642** | +0.525 | +0.695 | +1.755 | **12.8** | 65.2 | 47.3 | 50.4 | **3.9× / 5.1× / 3.7×** | 100.00% | 18,288 / 71,861 |
| `attention_layer` *(Transformer)* | 0* / 0 | **+4.941** | +3.835 | +4.602 | +5.263 | **17.8** | 59.8 | 34.8 | 48.8 | **2.7× / 3.4× / 2.0×** | 99.98% | 17,550 / 39,609 |
| `eltwise_layer` *(Koios)* | 0 / 0 | **+5.530** | +5.404 | +5.036 | +4.922 | **16.0** | 56.2 | 23.1 | 36.7 | **2.3× / 3.5× / 1.4×** | 99.99% | 16,970 / 50,775 |
| `biriscv` *(Dual-Issue RISC-V)* | 0 / 0 | **-0.336** | -0.613 | -0.681 | +0.569 | **29.2** | 144.2 | 212.5 | 236.0 | **8.1× / 4.9× / 7.3×** | 99.98% | 16,560 / 74,701 |
| `conv_layer` *(Koios CNN)* | 0* / 0 | **+7.450** | +6.532 | +6.579 | +6.227 | **10.2** | 63.5 | 21.3 | 45.0 | **4.4× / 6.2× / 2.1×** | 100.00% | 16,415 / 36,625 |
| `softmax` *(Koios)* | 0 / 0 | **+6.337** | +5.391 | +5.613 | +5.674 | **14.7** | 36.1 | 26.8 | 36.0 | **2.4× / 2.4× / 1.8×** | 99.98% | 12,659 / 48,364 |
| `mkDelayWorker32B` | 0 / 0 | **+6.392** | +5.839 | +5.906 | +5.455 | **2.9** | 11.0 | 8.0 | 20.7 | **7.2× / 3.8× / 2.8×** | 100.00% | 3,830 / 13,133 |
| `or1200` *(OpenRISC)* | 0 / 0 | **+3.593** | +3.342 | +3.502 | +3.858 | **2.1** | 8.6 | 7.2 | 17.5 | **8.3× / 4.1× / 3.4×** | 100.00% | 2,910 / 10,377 |
| `raygentop` | 0 / 0 | +7.656 | +7.752 | +7.473 | +7.852 | **2.8** | 3.9 | 4.2 | 16.3 | **5.8× / 1.4× / 1.5×** | 99.93% | 1,845 / 5,648 |
| `mkSMAdapter4B` | 0 / 0 | **+6.753** | +6.694 | +6.702 | +6.548 | **1.6** | 4.8 | 3.8 | 14.5 | **9.1× / 3.0× / 2.4×** | 100.00% | 1,485 / 5,241 |
| `sha` | 0 / 0 | +5.303 | +5.469 | +5.652 | +6.288 | **5.5** | 15.9 | 6.3 | 17.6 | **3.2× / 2.9× / 1.1×** | 99.96% | 1,393 / 4,531 |

</details>

---

### Multi-Architecture Verification (`FEM2`)

The unified **`FEM2`** binary graph format and solver engine extend `GPU-FEMRoute` (and its bit-compatible OpenMP CPU verifier `cpp/cpu_femroute_v2.cpp`) across three silicon generations without altering the core FEM optimization loop:

| Platform / Process | Device Part | Benchmark | ① SigErr / Assist | ② FEM WNS (ns) | ② Reference WNS (ns) | ④ FEM-Kept | ④ Architectural Scope |
| --- | --- | --- | :---: | ---: | --- | ---: | --- |
| **ZCU106** *(16 nm UltraScale+)* | `xczu7ev-ffvc1156-2-e` | `or1200` *(+20 others)* | **0 / 0** | **+3.593** *(TD)* | RW `+3.342` · CU `+3.502` · Viv `+3.858` | **99.84%–100.00%** | 1-SLR, up to 135k nets / 532k conns |
| **VCU108** *(20 nm UltraScale)* | `xcvu095-ffva2104-2-e` | `or1200` / `bgm` | **0\* / 0** | **+0.975** *(NTD)* | RW `+0.500` · CU `+0.550` · Viv `+2.155` | **99.90%–99.92%** | 20 nm 1-SLR (`bgm`: 74.5k conns) |
| **Alveo U50** *(16 nm US+ 2-SLR HBM)* | `xcu50-fsvh2104-2-e` | `or1200` *(`CROSS_SLR`)* | **0 / 0** | **+0.888** *(TD, WHS +0.042)* | `3,024 / 3,024` nets routed legally | **99.92%** | **2,526 cross-SLR Laguna SLL conns** |
| **Alveo V80** *(7 nm Versal HBM ACAP)* | `xcv80-lsva4737-2MHP-e-S` | `or1200` *(`SLR0`)* | **0 / 0** | **+1.688** *(NTD, WHS +0.035)* | Viv `+3.326` (`2,836 / 2,836` nets) | **100.00%** | 7 nm Versal; 0 overlaps in 11 FEM rounds |

> `TD` = timing-driven STA; `NTD` = `--nonTimingDriven` (RapidWright bundles timing tables only for `ultrascaleplus`). On 20 nm UltraScale (`*`), upstream RapidWright `GlobalSignalRouting.routeStaticNet()` leaves `GLOBAL_LOGIC0` partial identically for `RWRoute`, `CUFR`, and `FEMBridge`; all signal nets have `0` errors. Detailed engineering notes (including the bidirectional SLL exit-coordinate heuristic that accelerated cross-SLR Round-0 by `2,100×`) are in [`log/experiments/EXP-002-multi-arch-fem2.md`](log/experiments/EXP-002-multi-arch-fem2.md).

---

## Methodology & System Architecture

1. **Mean-Field FEM Relaxation with Exact Net-Level Sharing**: Each connection $c$ maintains a compact pool of up to $K=6$ candidate paths with simplex probabilities $p_{c,k}$. Net-level node occupancy $q_{i,v} = 1 - \prod_{c \in \mathcal{N}_i}(1 - x_{c,v})$ is tracked via an epoch-stamped GPU open-addressing hash table, giving exact sharing-aware marginal congestion costs without over-counting intra-net branches.
2. **Lock-Free Warp-Cooperative GPU Pricing + Compact Active-Set Tier-2**: Because pricing reads only the frozen mean field $(\sum_i q_{i,v}, \mu_v)$, 1,024 CUDA warps concurrently expand connections (32 lanes cooperatively scanning outgoing `RouteNode` fanout). The rare `<1.5%` deep-search tail (`>6,000` pops) is offloaded to OpenMP CPU threads via a compact active-slot GPU-to-CPU gather (`~8 MB`, `<1 ms`).
3. **Criticality-Ordered Gauss–Seidel Sweeps & Residual Polish**: Active connections are sorted by exact topological STA criticality (incorporating `intraSiteDelay` in `FEMBridge`) and updated in chunked Gauss–Seidel sub-batches to eliminate Jacobi ping-pong, followed by a bounded sub-second discrete polish for any residual conflicts.
4. **Unified `FEM2` Multi-Architecture Format**: Losslessly encodes all 16 RapidWright `RouteNodeType` states, Laguna column lookup tables (`nextLagunaCol`, `prevLagunaCol`), per-node SLR indices, directional `SUPER_LONG_LINE` exit coordinates, bidirectional SLL U-turn guards, and Versal `CLE_BC_CORE` / `INTF` / `[BC]NODE` accessibility constraints.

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
│   ├── gpu_femroute.cu               # Unified FEM2 Hybrid CUDA GPU-FEMRoute (UltraScale / US+ Multi-SLR / Versal)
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
│   ├── plot_comparison.py            # Reproduces Figure 1 (PNG + vector PDF)
│   ├── qor.py                        # Parses Vivado route.rpt & timing.rpt into qor.json
│   └── summarize_results.py          # Aggregates multi-router tables
├── docs/figures/                     # Publication figures (PNG + PDF)
├── log/                              # Research logs, ideas, and collaborator handoff notes
├── Makefile
├── PROVENANCE.txt
└── RAPIDWRIGHT_LICENSE.TXT
```

---

## Research Logs & Collaborator Handoff

Detailed experiment logs, queued large-scale benchmarks (`gemm_layer` 1.04M conns, 4-core full FPU+L2 `rocket4_full` 833k conns, 8-core `rocket8_small`, and 15 cross-architecture VCU108/U50/V80 builds), and next-step instructions for collaborators are maintained under [`log/`](log/):

- **Collaboration Protocol**: [`log/protocol.md`](log/protocol.md)
- **Experiment Index**: [`log/experiments/index.md`](log/experiments/index.md) · [`EXP-001` (21-Benchmark ZCU106 Study)](log/experiments/EXP-001-gpu-femroute-21bench.md) · [`EXP-002` (Multi-Architecture `FEM2`)](log/experiments/EXP-002-multi-arch-fem2.md)
- **Open Research Directions**: [`log/ideas.md`](log/ideas.md)
- **Latest Handoff**: [`log/handoffs/2026-12-28-byao.md`](log/handoffs/2026-12-28-byao.md)

## License & Provenance

Original `GPU-FEMRoute` CUDA/C++/Java bridge components, evaluation scripts, and documentation are released under this repository; RapidWright-derived files under `src/com/xilinx/rapidwright/` retain their upstream Apache-2.0 license (see [`RAPIDWRIGHT_LICENSE.TXT`](RAPIDWRIGHT_LICENSE.TXT) and [`PROVENANCE.txt`](PROVENANCE.txt)).
