# GPU-FEMRoute: Hybrid CUDA Free-Energy Minimization FPGA Router

**GPU-FEMRoute** 将真实 FPGA 详细布线建模为时序感知的自由能最小化（Free Energy Minimization, FEM）连续松弛与动态列生成问题。与传统顺序协商布线器（PathFinder / RWRoute / CUFR）不同，FEM 针对连续平均场（`sumQ`, `netL`, `mu`）的定价（pricing）是 **100% 只读无锁** 的，使得数千条存在空间重叠的连接能够在 GPU warp 上真正并行搜索，并通过临界度排序的高斯-赛德尔分批 softmax 扫描与紧凑活跃槽位（compact active-set gather）异构 CPU 尾延迟处理实现极速高质量收敛。

所有评测均面向真实 **Xilinx UltraScale+ (`xczu7ev-ffvc1156-2-e`, ZCU106 单 die)** 器件，从锁定布局与 LUT 引脚的未布线 `start.dcp` 出发，严禁使用 Vivado 路线生成候选，并全部经 **Vivado 2023.2**（0 Vivado 补布）独立校验布线合法性与静态时序分析（STA）。

---

## 协作与研究进度（2026-12-28 16:12 +08:00）

- **当前目标**：在 20+ 套涵盖多核 64 位 RISC-V SoC 与大规模 AI 加速器的真实 UltraScale+ 基准上，系统证明 `GPU-FEMRoute` 相对 `Vivado 2023.2 Native`、`RWRoute` 及 8 线程并行 `CUFR (8t HUS)` 的端到端可布线性、时序（WNS/TNS）与加速比优势。
- **最新进展**（负责人：byao；证据见 [EXP-001](log/experiments/EXP-001-gpu-femroute-21bench.md)）：
  - **21 套基准（19 套非玩具级 `>=1,000` nets + 2 套小规模）已完成全部 4 款 Router 的 Vivado 2023.2 独立验证**，信号线错线全为 **`0`**、Vivado 补布 **`0`**，FEM 保留率 **`99.84%–100.00%`**。
  - **19 套非玩具级核心集 (`>=1,000` nets)**：
    - 几何平均加速比：**`5.77×`** vs Vivado Native、**`4.48×`** vs RWRoute、**`3.09×`** vs CUFR (8t HUS)（19/19 全部快于三者）。
    - 时序 WNS：对 `RWRoute` **15 胜 1 平 3 负**（均值 **`+1.036 ns`**，中位数 **`+0.364 ns`**）；对 `CUFR (8t)` **11 胜 1 平 7 负**（中位数 **`+0.091 ns`**）；在 6 套真实电路上直接超越 `Vivado Native` WNS。
  - **超大规模子集 (`>=60,000` nets, `n=6`：`lu64pe` 135k、`rocket2` 106k、`mcml` 68k、`lstm` 67k、`lu32pe` 66k、`rocket4_med` 63k)**：
    - 几何平均加速比进一步扩大至 **`6.43×`** vs Vivado、**`6.54×`** vs RWRoute、**`4.48×`** vs CUFR (8t)。
    - 对 `RWRoute` 实现 **6 胜 0 负全胜**，平均 WNS 领先 **`+2.622 ns`**（中位数 **`+1.342 ns`**）。
- **正在进行**：
  - 本地 `RWRoute` / `CUFR 8t` 基线队列正在补齐 7 套新构建的超大规模基准（含 28.7 万网 / **104 万连接** 的 `gemm_layer`、18.3 万网 `clstm_med`、16.2 万网 `tpu_large_ws`、9.7 万网 `clstm_small`、**8 核 `rocket8_small`** 8.9 万网、`dla_small` 8.2 万网、`spmv` 1.2 万网）。
  - `acf3019_byao` 正在构建 4 核满配 FPU+L2 **`rocket4_full`** 与 **`bwave_float_large`**。
- **阻塞与风险**：
  - `4090_server` (`eez271.ee.ust.hk:22`) 自 2026-12-28 16:05 +08:00 起暂时网络超时不可达；上述 7 套新大规模基准中已有 5 套 `graph.bin` 提前上传至 `4090_server:~/femroute_gpu/`，待恢复连接后即可一键补跑 GPU 求解并并入总表。
- **优先级最高的下一步**：
  1. 待 `4090_server` 恢复连接后，用 `gpu_femroute` (`v8`) 跑完已导出的 7 套超大规模基准（`spmv` → `dla_small` → `rocket8_small` → `clstm_small` → `tpu_large_ws` → `clstm_med` → `gemm_layer` 1.04M conns），将非玩具级验证规模推至 **26 套**。
  2. 针对 `lu32pe` / `lu64pe` / `lu8pe` 与 `CUFR 8t` 仍存约 4–9 ns WNS 差距的问题，研究在不牺牲 `final_over = 0` 收敛性的前提下优化 `congPower` 与后期 `effCap` 调度（见 [ideas.md](log/ideas.md)）。
  3. 补齐 `rocket4_full` 与 `bwave_float_large` 导出与全量评测。
- **关键链接**：[协作规范](log/protocol.md) · [实验索引](log/experiments/index.md) · [主实验记录 EXP-001](log/experiments/EXP-001-gpu-femroute-21bench.md) · [待验证想法](log/ideas.md) · [最新交接](log/handoffs/2026-12-28-byao.md)

---

## 核心指标速览（按指标重要性排序）

| 基准子集 | 合法性 (SigErr / Vivado补布) | WNS vs RWRoute (胜/平/负, 均值, 中位数) | WNS vs CUFR(8t) (胜/平/负, 中位数) | 加速比 vs Vivado | 加速比 vs RWRoute | 加速比 vs CUFR(8t) | FEM 保留率 |
| --- | :---: | --- | --- | ---: | ---: | ---: | ---: |
| **超大规模 (`>=60k` nets, `n=6`)** | **0 / 0** | **6 / 0 / 0** (`+2.622 ns`, `+1.342 ns`) | 2 / 0 / 4 (`-0.076 ns`) | **6.43×** | **6.54×** | **4.48×** | 99.84%–99.99% |
| **非玩具核心集 (`>=1k` nets, `n=19`)** | **0 / 0** | **15 / 1 / 3** (`+1.036 ns`, `+0.364 ns`) | **11 / 1 / 7** (**`+0.091 ns`**) | **5.77×** | **4.48×** | **3.09×** | 99.84%–100.00% |
| **全部已验证 (`n=21`)** | **0 / 0** | **16 / 1 / 3** (`+0.991 ns`, `+0.364 ns`) | **12 / 1 / 7** (**`+0.091 ns`**) | **8.23×** | **4.95×** | **3.36×** | 99.84%–100.00% |

完整 21 套明细表见 [EXP-001-gpu-femroute-21bench.md](log/experiments/EXP-001-gpu-femroute-21bench.md)。

---

## 仓库结构

```text
.
├── cuda/
│   ├── gpu_femroute.cu            # 统一默认版 Hybrid CUDA GPU-FEMRoute (v8)
│   └── gpu_femroute_v10_exp.cu    # 实验版：高关键度保护 + 单调扩框 polish (v10)
├── src/com/xilinx/rapidwright/
│   ├── rwroute/FEMBridge.java     # RapidWright <-> GPU 二进制图导出/路线回写桥接（含 exact intraSiteDelay STA 修复）
│   ├── rwroute/FEMRoute.java      # CPU Java FEM 原型参考实现
│   ├── rwroute/{RWRoute,CUFR}.java# 同源匹配基线（Apache-2.0，来源见 PROVENANCE.txt）
│   └── timing/TimingGraph.java    # fixMuxTiming 修正
├── vivado/
│   ├── build_bench_{auto,multi}.tcl # 真实 xczu7ev OOC 基准构建脚本
│   ├── dump_all_dsp_delay.tcl       # DSP 时序模型导出
│   └── eval.tcl                     # Vivado 2023.2 独立合法性与 STA 校验脚本
├── scripts/
│   ├── eval_remote.sh             # 远端 Vivado 2023.2 零补布验证封装
│   ├── qor.py                     # route.rpt / timing.rpt 结构化解析
│   └── summarize_results.py       # 多求解器汇总报表脚本
├── log/                           # 研究规范、实验记录、想法与交接
├── Makefile
├── PROVENANCE.txt
└── RAPIDWRIGHT_LICENSE.TXT
```

---

## 快速构建与运行

```bash
# 1. 编译 CUDA GPU-FEMRoute（默认 sm_89 / RTX 4090）与 Java RapidWright 桥接
make cuda ARCH=sm_89
make java RWJAR=/path/to/rapidwright-2025.1.3-standalone-lin64.jar

# 2. 从未布线 start.dcp 导出器件布线图与精确 STA 时序图
java -Xmx36g -cp build/classes:$RWJAR com.xilinx.rapidwright.rwroute.FEMBridge export \
  designs/rocket2/start.dcp gpu_export/rocket2 \
  --maskNodesCrossRCLK --dspTimingDataFolder designs/rocket2/dsp

# 3. 运行 Hybrid CUDA GPU-FEMRoute 求解
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=48 \
  ./gpu_femroute gpu_export/rocket2/graph.bin runs/rocket2/routes.bin

# 4. 写回物理 DCP 并通过 Vivado 2023.2 独立验证（0 补布）
java -Xmx36g -cp build/classes:$RWJAR com.xilinx.rapidwright.rwroute.FEMBridge import \
  designs/rocket2/start.dcp gpu_export/rocket2/node_map.bin \
  runs/rocket2/routes.bin runs/rocket2/routed.dcp \
  --maskNodesCrossRCLK --dspTimingDataFolder designs/rocket2/dsp
bash scripts/eval_remote.sh runs/rocket2 0
```
