# EXP-003: Unified `v18e` Solver, Full 51-Run Vivado 2023.2 STA Signoff & Peer-Review Closure

- **Date**: 2026-12-30 (+08:00)
- **Solver Binary**: `cuda/gpu_femroute.cu` (single frozen `v18e` default configuration compiled with `nvcc -O3 -arch=sm_89`)
- **Single-Source Dataset**: [`docs/data/p0_master_results.json`](../../docs/data/p0_master_results.json), [`docs/data/p0_master_zcu106.csv`](../../docs/data/p0_master_zcu106.csv), [`docs/data/vivado4t_times.json`](../../docs/data/vivado4t_times.json)

## 1. Lossless Systems Optimizations in `v18e`

Compared to earlier baseline `v16b`, `v18e` retains exact heuristic admissibility (`t1Heur=1.00`, `fbHeur=1.00`, `batchDiv=12`, `minBatch=2048`, `maxBatch=32768`, auto-refined to `minBatch=256/1024, maxBatch=16384, batchDiv=16, cpuMaxPop=200k` under `crossSlrConns > 2000`) while introducing:
1. **Zero-hash-gather host fallback**: Transfers only pinned `sumQ` (`0.53 s` on `gemm_layer`, `18×–20×` faster than hash-table gather) and reconstructs exact per-net $(q_{i,v}, s_{\text{other}})$ locally from `hPool` via $O(1)$ epoch arrays.
2. **Flat binary heap & zero-`unordered_map` `GPU_POLISH`** (`<= 25 s`, `pit <= 55`) with incremental `bestSavedPaths`.
3. **LPT bounding-box sort** before GPU Tier-1 (`maxPop=8000`) and coalesced LPT OpenMP Tier-2.
4. **Process-isolated `selfVramMB` telemetry**: Confirmed peak process VRAM `<= 2,847 MB (2.78 GB)` across all 51 runs (`gemm_layer`: `2.78 GB`; `v80_lstm`: `2.03 GB`).

## 2. Complete 51/51 Zero-Assist Vivado 2023.2 Audit Summary

- **Signal Legality**: **51 / 51 `bad_signal_nets = 0`** (`0` Vivado assist), including `gemm_layer` (`1.04M` conns), `rocket4_full` (`833k` conns), and `rocket8_small` (`344k` conns), where both `RWRoute` and `CUFR 8t` fail legality or OOM.
- **All 41 Main-Suite Geometric-Mean Speedups**:
  - vs. **Vivado 2023.2 (4t)**: **`8.88×`** solver (**`3.29×`** full end-to-end).
  - vs. **Vivado 2023.2 (8t, `general.maxThreads=8`)**: **`6.99×`** across 5 representative ZCU106 designs (`biriscv`, `dla_small`, `rocket4_med`, `lu32pe`, `gemm_layer`), where Vivado 4t→8t scales by only `1.10×` (`0.000 ns` WNS delta).
  - vs. **RWRoute (38 mutually legal)**: **`7.14×`**.
  - vs. **Idle 8-thread CUFR (`taskset -c 0-7`, 38 mutually legal)**: **`3.56×`**.
- **Per-Platform Breakdown**:
  - **ZCU106 (`n=27`)**: `8.81×` vs. Viv4t (`3.47×` E2E), `7.83×` vs. RW (`n=24`, `15W/1T/8L`, `+0.986 ns` mean ΔWNS), `3.36×` vs. idle CUFR 8t (`13W/1T/10L`), `+9.87%` mean wirelength overhead vs. RW (`+9.29%` median), `23/27` zero hold failures.
  - **Tight-Clock $F_{\max}$ (`n=5`, `147–400 MHz`)**: `11.57×` vs. Viv4t, `8.16×` vs. RW, `6.23×` vs. CUFR 8t; **5/5 TNS & failing-endpoint wins** vs. both, **5/5 WNS wins** vs. CUFR, **4/5 WNS wins** vs. RW.
  - **Alveo U50 2-SLR (`n=5`)**: `3.99×` vs. Viv4t (`1.56×` E2E), `3.80×` vs. RW, `2.84×` vs. CUFR, `5/5` zero hold failures.
  - **VCU108 UltraScale (`n=4` full)**: `5.37×` vs. Viv4t (`2.16×` E2E), `9.33×` vs. RW (`3/4` WNS wins), `5.29×` vs. CUFR (`2/4` WNS wins).
  - **Alveo V80 Versal NTD (`n=5`)**: `30.63×` vs. Viv4t (`7.32×` E2E), `6.92×` vs. RW, `4.30×` vs. CUFR, `5/5` zero Java repair (`pop=0`).
  - **Alveo V80 Versal TD (`n=5`, `--synthTiming`)**: `27.52×` vs. Viv4t (`4.61×` E2E), `3.10×` vs. RapidWright `v2026.2.0-beta` native Versal TD RWRoute (`+1,132 ns` better TNS on `v80_lu32pe`), `4/5 pop=0`.

## 3. End-to-End Vivado STA Mechanism Ablations (44 Runs)

Controlled on `biriscv`, `lu32pe`, `mcml`, and `rocket2`:
- Replacing $\Phi_{\mathrm{pair}}$ with hinge-quadratic $(S_v-1)_+^2$ diverges (`75k–478k` overlaps).
- Replacing sharing-aware surrogate with exact chain-rule $h_{c,v}[\lambda(S_v-q_{i,v})+\mu_v]$ increases overlaps `214×–292×` (`3,213 / 9,442`) and degrades Vivado WNS by `-0.86 / -7.51 ns` on `biriscv / lu32pe`.
- Freezing candidate pools (`frozenPool`) leaves `55k–308k` overlaps and collapses WNS by `-1.24 to -10.49 ns`; shrinking pool cap $K=6 \to 2 \to 1$ monotonically degrades `lu32pe` WNS (`-15.18 → -17.27 → -20.98 ns`).
- Disabling net sharing (`noShare`) diverges (`188k–896k` overlaps); `T → 0` (`mix=0`) raises overlaps `7×–45×` and drops `lu32pe` WNS by `-5.91 ns`; synchronous Jacobi raises overlaps `15×–117×`; disabling HUS drops `lu32pe` WNS by `-4.42 ns`; disabling push-aside drops `mcml` WNS by `-0.94 ns`.
