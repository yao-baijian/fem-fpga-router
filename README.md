# GPU-FEMRoute: Hybrid CUDA Free-Energy Minimization FPGA Router

**GPU-FEMRoute** 将真实 FPGA 详细布线建模为时序感知的自由能最小化（Free Energy Minimization, FEM）连续松弛与动态列生成问题。与传统顺序协商布线器（PathFinder / RWRoute / CUFR）不同，FEM 针对连续平均场（`sumQ`, `netL`, `mu`）的定价（pricing）是 **100% 只读无锁** 的，使得数千条存在空间重叠的连接能够在 GPU warp 上真正并行搜索，并通过临界度排序的高斯-赛德尔分批 softmax 扫描与紧凑活跃槽位（compact active-set gather）异构 CPU 尾延迟处理实现极速高质量收敛。

所有评测均面向真实 **Xilinx / AMD FPGA 器件物理数据库**（已验证覆盖 **UltraScale+ 1-SLR ZCU106 `xczu7ev`**、**UltraScale 20 nm VCU108 `xcvu095`**、**UltraScale+ 2-SLR HBM Alveo U50 `xcu50`** 与 **Versal 7 nm HBM Alveo V80 `xcv80`**），从锁定布局与 LUT 引脚的未布线 `start.dcp` 出发，严禁使用 Vivado 路线生成候选，并全部经 **Vivado 2023.2**（0 Vivado 补布）独立校验布线合法性与静态时序分析（STA）。

---

## 协作与研究进度（2026-12-28 17:02 +08:00）

- **当前目标**：在 20+ 套涵盖多核 64 位 RISC-V SoC 与大规模 AI 加速器的真实 FPGA 基准上，系统证明 `GPU-FEMRoute` 跨多代硅工艺（20 nm / 16 nm / 7 nm）与多 die（Multi-SLR Laguna）架构相对 `Vivado 2023.2 Native`、`RWRoute` 及 `CUFR (8t HUS)` 的端到端可布线性、时序（WNS/TNS）与加速比优势。
- **最新进展**（负责人：byao；证据见 [EXP-001](log/experiments/EXP-001-gpu-femroute-21bench.md) · [EXP-002](log/experiments/EXP-002-multi-arch-fem2.md)）：
  - **ZCU106 (`xczu7ev`) 21 套基准（19 套非玩具级 `>=1,000` nets + 2 套小规模）已完成全部 4 款 Router 的 Vivado 2023.2 独立验证**，信号线错线全为 **`0`**、Vivado 补布 **`0`**，FEM 保留率 **`99.84%–100.00%`**。
  - **19 套非玩具级核心集 (`>=1,000` nets)**：
    - 几何平均加速比：**`5.77×`** vs Vivado Native、**`4.48×`** vs RWRoute、**`3.09×`** vs CUFR (8t HUS)（19/19 全部快于三者）。
    - 时序 WNS：对 `RWRoute` **15 胜 1 平 3 负**（均值 **`+1.036 ns`**，中位数 **`+0.364 ns`**）；对 `CUFR (8t)` **11 胜 1 平 7 负**（中位数 **`+0.091 ns`**）；在 7 套真实电路上优于或持平 `Vivado Native` WNS。
  - **超大规模子集 (`>=60,000` nets, `n=6`：`lu64pe` 135k、`rocket2` 106k、`mcml` 68k、`lstm` 67k、`lu32pe` 66k、`rocket4_med` 63k)**：
    - 几何平均加速比进一步扩大至 **`6.43×`** vs Vivado、**`6.54×`** vs RWRoute、**`4.48×`** vs CUFR (8t)。
    - 对 `RWRoute` 实现 **6 胜 0 负全胜**，平均 WNS 领先 **`+2.622 ns`**（中位数 **`+1.342 ns`**）。
  - **多 FPGA 架构统一 `FEM2` 引擎升级并实现四架构端到端 Vivado 2023.2 合法性全通**（[EXP-002](log/experiments/EXP-002-multi-arch-fem2.md)）：
    - **VCU108 (`xcvu095`, 20 nm UltraScale)**：`vcu108_or1200` 0 信号错线、`99.90%` FEM 保留率、WNS **`+0.975 ns`**（优于 `RWRoute +0.500 ns`、`CUFR 8t +0.550 ns`）；`vcu108_bgm`（74.5k conns）0 信号错线。
    - **Alveo U50 (`xcu50`, 16 nm US+ 2-SLR HBM, `CROSS_SLR`)**：`u50_or1200`（含 **`2,526` 条真实跨 SLR Laguna SLL 连接**，完整时序驱动）实现 **`3,024 / 3,024` 全部布通、`0` 错线、`WNS +0.888 ns`、`WHS +0.042 ns`、`99.92%` FEM 保留率**；双向 SLL 出口坐标启发式将跨 SLR Round-0 提速 **`2,100×`**。
    - **Alveo V80 (`xcv80`, 7 nm Versal HBM ACAP, `SLR0`)**：`v80_or1200` 纯 FEM 11 轮 **`over = 0`（`100.00%` FEM 保留率）**，经 Vivado 2023.2 验证 **`2,836 / 2,836` 全部布通、`0` 错线、`WNS +1.688 ns`、`WHS +0.035 ns`、`timing_met = true`**。
- **阻塞与待接手队列**：
  - `4090_server` (`eez271.ee.ust.hk:22`) 自 2026-12-28 16:05 +08:00 起暂时网络超时；新三架构已通过同源纯 CPU 多核求解器 `cpp/cpu_femroute_v2.cpp` 完成真实 Vivado 2023.2 端到端验证。
  - 已额外导出 **8 套 ZCU106 超大规模基准**（含 104 万连接的 `gemm_layer`、83 万连接 4 核满配 `rocket4_full`、8 核 `rocket8_small`、`clstm_med`、`tpu_large_ws`、`clstm_small`、`dla_small`、`spmv`），且 `acf3019` 已启动 15 套 VCU108/U50/V80 跨架构基准构建队列，接手同学在任意 CUDA 机器上编译 `make cuda` 即可一键补跑全量 GPU 测速。
- **优先级最高的下一步**（详细操作命令见 [最新交接](log/handoffs/2026-12-28-byao.md)）：
  1. 在 CUDA GPU 上编译新版 `FEM2` `cuda/gpu_femroute.cu`（`make cuda`），跑完已导出的 8 套 ZCU106 超大规模基准（推至 27 套非玩具级）及 VCU108 / Alveo U50 / Alveo V80 跨架构 15 套基准并补齐 4-Router 对比。
  2. 验证 [IDEA-001](log/ideas.md)（分段 `congPower`）与 [IDEA-003](log/ideas.md)（UltraScale / Versal 轻量级 `IntentCode` 延迟校准）。
- **关键链接**：[协作规范](log/protocol.md) · [实验索引](log/experiments/index.md) · [EXP-001 (ZCU106 21-Bench)](log/experiments/EXP-001-gpu-femroute-21bench.md) · [EXP-002 (Multi-Arch FEM2)](log/experiments/EXP-002-multi-arch-fem2.md) · [待验证想法](log/ideas.md) · [最新交接](log/handoffs/2026-12-28-byao.md)

---

## 路由器对比总览（图片 + 统计表格，指标按重要性排序）

![GPU-FEMRoute vs Vivado 2023.2, RWRoute, and CUFR (8t HUS)](docs/figures/router_comparison.png)

### 汇总统计表

| 基准子集 | ① 合法性 (SigErr / Vivado补布) | ② WNS vs RWRoute (胜/平/负, 均值, 中位数) | ② WNS vs CUFR(8t) (胜/平/负, 中位数) | ② WNS 优于/持平 Vivado | ③ 加速比 vs Vivado | ③ 加速比 vs RWRoute | ③ 加速比 vs CUFR(8t) | ④ FEM 保留率 |
| --- | :---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **超大规模 (`>=60k` nets, `n=6`)** | **0 / 0** | **6 / 0 / 0**（**`+2.622 ns`**, `+1.342 ns`） | 2 / 0 / 4（`-0.076 ns`） | 1 / 6 | **6.43×** | **6.54×** | **4.48×** | **99.84%–99.99%** |
| **非玩具核心集 (`>=1k` nets, `n=19`)** | **0 / 0** | **15 / 1 / 3**（**`+1.036 ns`**, `+0.364 ns`） | **11 / 1 / 7**（**`+0.091 ns`**） | **7 / 19** | **5.77×** | **4.48×** | **3.09×** | **99.84%–100.00%** |
| **全部已验证 (`n=21`)** | **0 / 0** | **16 / 1 / 3**（**`+0.991 ns`**, `+0.364 ns`） | **12 / 1 / 7**（**`+0.091 ns`**） | **8 / 21** | **8.23×** | **4.95×** (`n=20`) | **3.36×** (`n=20`) | **99.84%–100.00%** |

### 19 套非玩具级真实 UltraScale+ (`xczu7ev`) 基准逐项对比明细

> 指标严格按重要性排序：**① 合法性（信号线错线 / 0 Vivado 补布）→ ② Vivado 2023.2 实测时序（WNS）→ ③ 求解速度与加速比 → ④ FEM 保留率与电路规模**。标 `*` 的 4 套电路存在上游 RapidWright `routeStaticNets()` 遗留的 1 个 `GLOBAL_LOGIC1` tie-off pin（对 `RWRoute`、`CUFR 8t`、`GPU-FEMRoute` 完全相同），所有信号线错线均为 `0`。

| 基准 | ① SigErr / 补布 | ② GPU WNS (ns) | ② RWRoute WNS (ns) | ② CUFR(8t) WNS (ns) | ② Vivado WNS (ns) | ③ GPU (s) | ③ RWRoute (s) | ③ CUFR (s) | ③ Vivado (s) | ③ 加速比 (xViv / xRW / xCU) | ④ FEM% | ④ Nets / Conns |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `lu64pe` | 0 / 0 | **-26.159** | -36.844 | -17.135 | -16.285 | **183.1** | 821.9 | 714.4 | 1144.0 | **6.2× / 4.5× / 3.9×** | 99.98% | 134,899 / 532,439 |
| `rocket2` (2-Core RISC-V) | 0 / 0 | **+0.109** (`v7 +0.354`) | -0.311 | +0.185 | +0.748 | **95.7** | 416.9 | 229.0 | 637.5 | **6.7× / 4.4× / 2.4×** | 99.98% | 106,248 / 443,159 |
| `mcml` (945 DSP) | 0* / 0 | **-7.856** (`v10 -7.692`) | -9.198 | -6.287 | -4.927 | **104.2** | 1145.2 | 488.0 | 799.9 | **7.7× / 11.0× / 4.7×** | 99.84% | 68,283 / 221,218 |
| `lstm` (Koios AI) | 0* / 0 | **+5.478** | +5.114 | +4.506 | +5.246 | **17.6** | 156.5 | 169.9 | 161.2 | **9.1× / 8.9× / 9.6×** | 99.99% | 66,845 / 162,780 |
| `lu32pe` (576 DSP) | 0 / 0 | **-19.268** | -21.255 | -14.632 | -16.404 | **66.4** | 347.1 | 341.8 | 364.3 | **5.5× / 5.2× / 5.1×** | 99.99% | 66,106 / 271,042 |
| `rocket4_med` (4-Core RISC-V) | 0 / 0 | **+1.518** | +0.584 | +0.533 | +2.792 | **46.6** | 365.6 | 174.4 | 205.4 | **4.4× / 7.8× / 3.7×** | 99.96% | 63,077 / 241,983 |
| `stereovision2` (2214 DSP) | 0 / 0 | **-0.683** | -0.683 | -0.683 | -0.683 | **6.8** | 58.6 | 44.8 | 161.4 | **23.7× / 8.6× / 6.6×** | 100.00% | 29,551 / 45,700 |
| `lu8pe` | 0 / 0 | -19.300 | -19.167 | -14.814 | -15.118 | **44.6** | 188.2 | 154.4 | 362.0 | **8.1× / 4.2× / 3.5×** | 99.95% | 21,687 / 84,832 |
| `bgm` | 0 / 0 | **+0.642** | +0.525 | +0.695 | +1.755 | **12.8** | 65.2 | 47.3 | 50.4 | **3.9× / 5.1× / 3.7×** | 100.00% | 18,288 / 71,861 |
| `attention_layer` (Transformer) | 0* / 0 | **+4.941** | +3.835 | +4.602 | +5.263 | **17.8** | 59.8 | 34.8 | 48.8 | **2.7× / 3.4× / 2.0×** | 99.98% | 17,550 / 39,609 |
| `eltwise_layer` (Koios) | 0 / 0 | **+5.530** | +5.404 | +5.036 | +4.922 | **16.0** | 56.2 | 23.1 | 36.7 | **2.3× / 3.5× / 1.4×** | 99.99% | 16,970 / 50,775 |
| `biriscv` (Dual-Issue RISC-V) | 0 / 0 | **-0.336** (`v10 -0.335`) | -0.613 | -0.681 | +0.569 | **29.2** (`v10 18.5`) | 144.2 | 212.5 | 236.0 | **8.1× / 4.9× / 7.3×** | 99.98% | 16,560 / 74,701 |
| `conv_layer` (Koios CNN) | 0* / 0 | **+7.450** | +6.532 | +6.579 | +6.227 | **10.2** | 63.5 | 21.3 | 45.0 | **4.4× / 6.2× / 2.1×** | 100.00% | 16,415 / 36,625 |
| `softmax` (Koios) | 0 / 0 | **+6.337** | +5.391 | +5.613 | +5.674 | **14.7** | 36.1 | 26.8 | 36.0 | **2.4× / 2.4× / 1.8×** | 99.98% | 12,659 / 48,364 |
| `mkDelayWorker32B` | 0 / 0 | **+6.392** | +5.839 | +5.906 | +5.455 | **2.9** | 11.0 | 8.0 | 20.7 | **7.2× / 3.8× / 2.8×** | 100.00% | 3,830 / 13,133 |
| `or1200` (OpenRISC) | 0 / 0 | **+3.593** | +3.342 | +3.502 | +3.858 | **2.1** | 8.6 | 7.2 | 17.5 | **8.3× / 4.1× / 3.4×** | 100.00% | 2,910 / 10,377 |
| `raygentop` | 0 / 0 | +7.656 | +7.752 | +7.473 | +7.852 | **2.8** | 3.9 | 4.2 | 16.3 | **5.8× / 1.4× / 1.5×** | 99.93% | 1,845 / 5,648 |
| `mkSMAdapter4B` | 0 / 0 | **+6.753** | +6.694 | +6.702 | +6.548 | **1.6** | 4.8 | 3.8 | 14.5 | **9.1× / 3.0× / 2.4×** | 100.00% | 1,485 / 5,241 |
| `sha` | 0 / 0 | +5.303 | +5.469 | +5.652 | +6.288 | **5.5** | 15.9 | 6.3 | 17.6 | **3.2× / 2.9× / 1.1×** | 99.96% | 1,393 / 4,531 |

> **基线选型说明**：本评测聚焦**真实 Xilinx UltraScale+ `.dcp` 物理数据库与 Vivado 2023.2 零补布 STA 验证**，覆盖工业界标杆 **Vivado 2023.2**、AMD/Xilinx 官方开源时序驱动路由器 **RWRoute** 以及学术界多线程 SOTA **CUFR (8t HUS)**。像 **OpenPARF**（主要面向 GPU 布局，其附带路由器 `openparf/routing/fpga-router` 仅支持 ISPD 文本格式 `-pl/-net/-node` 与简化 XML 架构，不支持真实 UltraScale+ `.dcp` 与 Vivado 物理时序验证）无法在同一真实物理口径下直接对比；后续计划补充同样支持 RapidWright / FPGA Interchange Format 的 **FPGA'24 Runtime-First Routing Contest** 优胜开源路由器。

完整 21 套明细（含小规模对照）及 7 套已导出待跑超大规模基准见 [EXP-001-gpu-femroute-21bench.md](log/experiments/EXP-001-gpu-femroute-21bench.md)。图表可由 `python3 scripts/plot_comparison.py` 一键复现。

### 多架构跨工艺验证汇总（`FEM2` 引擎，Vivado 2023.2 零补布实测）

| 平台 / 硅工艺 | 器件 Part | 基准 | ① 信号错线 / 补布 | ② FEM WNS (ns) | ② 基线对比 WNS (ns) | ④ FEM 保留率 | ④ 跨 SLR / 规模 |
| --- | --- | --- | :---: | ---: | --- | ---: | --- |
| **ZCU106 (16 nm US+ 1-SLR)** | `xczu7ev-ffvc1156-2-e` | `or1200` 等 21 套 | **0 / 0** | **+3.593** (`or1200`) | RW `+3.342` / CU `+3.502` / Viv `+3.858` | **99.84%–100.00%** | 单 SLR，最高 135k nets |
| **VCU108 (20 nm UltraScale)** | `xcvu095-ffva2104-2-e` | `or1200` / `bgm` | **0* / 0** | **+0.975** (`or1200`) | RW `+0.500` / CU `+0.550` / Viv `+2.155` | **99.90%–99.92%** | 1-SLR，最高 74.5k conns |
| **Alveo U50 (16 nm US+ 2-SLR HBM)** | `xcu50-fsvh2104-2-e` | `or1200` (`CROSS_SLR`) | **0 / 0** | **+0.888** (TD, `WHS +0.042`) | `3,024 / 3,024` 全部合法布通 | **99.92%** | **2,526 条跨 SLR Laguna SLL** |
| **Alveo V80 (7 nm Versal HBM ACAP)** | `xcv80-lsva4737-2MHP-e-S` | `or1200` (`SLR0`) | **0 / 0** | **+1.688** (NTD, `WHS +0.035`) | Viv `+3.326`（`2,836 / 2,836` 全通） | **100.00%** | 7 nm Versal 11 轮纯 FEM 归零 |

> 详见 [EXP-002-multi-arch-fem2.md](log/experiments/EXP-002-multi-arch-fem2.md)。标 `*` 为上游 RapidWright 在 20 nm UltraScale 上对未布线 `GLOBAL_LOGIC0`（GND）的共同局限（`RWRoute` / `CUFR` / `FEMBridge` 一致，信号网络错线均为 `0`）。

---

## 仓库结构

```text
.
├── cuda/
│   ├── gpu_femroute.cu            # 统一多架构 FEM2 Hybrid CUDA GPU-FEMRoute (支持 US / US+ Multi-SLR / Versal)
│   └── gpu_femroute_v10_exp.cu    # 实验版：高关键度保护 + 单调扩框 polish (v10)
├── cpp/
│   └── cpu_femroute_v2.cpp        # 同源多核 OpenMP CPU 参照与验证求解器（FEM1/FEM2 无 GPU 可直接跑）
├── src/com/xilinx/rapidwright/
│   ├── rwroute/FEMBridge.java     # RapidWright <-> GPU/CPU FEM2 图导出与路线回写桥接（含 exact intraSiteDelay STA 修复与 Versal/Laguna 支持）
│   ├── rwroute/FEMRoute.java      # CPU Java FEM 原型参考实现
│   ├── rwroute/{RWRoute,CUFR}.java# 同源匹配基线（Apache-2.0，来源见 PROVENANCE.txt）
│   └── timing/TimingGraph.java    # fixMuxTiming 修正
├── vivado/
│   ├── build_bench_{auto,multi}.tcl # ZCU106 (xczu7ev) OOC 基准构建脚本
│   ├── build_bench_arch.tcl         # 多架构构建脚本（支持 VCU108 / Alveo U50 CROSS_SLR / Alveo V80 SLR0）
│   ├── dump_all_dsp_delay.tcl       # DSP 时序模型导出
│   └── eval.tcl                     # Vivado 2023.2 独立合法性与 STA 校验脚本（架构无关）
├── scripts/
│   ├── eval_remote.sh             # 远端 Vivado 2023.2 零补布验证封装
│   ├── plot_comparison.py         # 4-Router 对比图生成脚本
│   ├── qor.py                     # route.rpt / timing.rpt 结构化解析
│   └── summarize_results.py       # 多求解器汇总报表脚本
├── docs/figures/                  # README 对比图
├── log/                           # 研究规范、实验记录、想法与交接
├── Makefile
├── PROVENANCE.txt
└── RAPIDWRIGHT_LICENSE.TXT
```

---

## 快速构建与运行

```bash
# 1. 编译 CUDA GPU-FEMRoute（默认 sm_89 / RTX 4090）、CPU OpenMP 参照版与 Java RapidWright 桥接
make cuda ARCH=sm_89
make cpu
make java RWJAR=/path/to/rapidwright-2025.1.3-standalone-lin64.jar

# 2. 从未布线 start.dcp 导出 FEM2 多架构布线图（UltraScale+ / U50 时序驱动；VCU108 / Versal V80 加 --nonTimingDriven）
java -Xmx36g -Dfem.fixMuxTiming=true -cp build/classes:$RWJAR com.xilinx.rapidwright.rwroute.FEMBridge export \
  designs/rocket2/start.dcp gpu_export/rocket2 \
  --maskNodesCrossRCLK --dspTimingDataFolder designs/rocket2/dsp

# 3. 运行 Hybrid CUDA GPU-FEMRoute 求解（或无 GPU 时用 ./cpu_femroute_v2）
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=48 \
  ./gpu_femroute gpu_export/rocket2/graph.bin runs/rocket2/routes.bin

# 4. 写回物理 DCP 并通过 Vivado 2023.2 独立验证（0 补布）
java -Xmx36g -Dfem.fixMuxTiming=true -cp build/classes:$RWJAR com.xilinx.rapidwright.rwroute.FEMBridge import \
  designs/rocket2/start.dcp gpu_export/rocket2/node_map.bin \
  runs/rocket2/routes.bin runs/rocket2/routed.dcp \
  --maskNodesCrossRCLK --dspTimingDataFolder designs/rocket2/dsp
bash scripts/eval_remote.sh runs/rocket2 0
```
