# EXP-002：多架构 `FEM2` 引擎升级与 VCU108 / Alveo U50 / Alveo V80 全量 RTX 4090 D 实测

- **负责人**：byao
- **更新时间**：2026-12-28 21:15 +08:00
- **状态**：**全部 14 套可导出跨架构基准（VCU108×4 + Alveo U50×5 + Alveo V80×5）已在 RTX 4090 D 完成端到端 GPU 求解与 Vivado 2023.2 零补布独立验收（14/14 全部 `0` 信号错线）**

## 1. 目标与多架构覆盖范围

将 `GPU-FEMRoute` 从单一 UltraScale+ 1-SLR（ZCU106 `xczu7ev`）升级为统一的多架构多工艺 `FEM2` 引擎，原生覆盖三代硅工艺与四类真实 Xilinx/AMD FPGA 平台：

| 平台 | 器件 Part | 硅工艺 / 架构代际 | SLR 拓扑 | RapidWright 时序驱动支持 | 关键架构特性 |
| --- | --- | --- | :---: | :---: | --- |
| **ZCU106** | `xczu7ev-ffvc1156-2-e` | 16 nm UltraScale+ | 1-SLR | 原生支持 (`--maskNodesCrossRCLK` + DSP) | 26+1 套非玩具级基准完整验证（见 EXP-001） |
| **VCU108** | `xcvu095-ffva2104-2-e` | 20 nm UltraScale | 1-SLR (`497×534`) | `--nonTimingDriven`（RapidWright 无 `timing/ultrascale/`） | 537k LUT，4/4 可导出基准（`vcu108_lstm` 上游 `routeGlobalClkNets` 崩溃） |
| **Alveo U50** | `xcu50-fsvh2104-2-e` | 16 nm UltraScale+ HBM | **2-SLR Multi-Die SSI** (`535×785`) | **原生完整时序驱动 STA** | 16 列 Laguna，双向 `SUPER_LONG_LINE`（单设计最高 **11,346** 条跨 SLR 连接） |
| **Alveo V80** | `xcv80-lsva4737-2MHP-e-S` | **7 nm Versal HBM ACAP** | 3-SLR（`SLR0` 单区 ~850k LUT） | `--nonTimingDriven`（RapidWright 无 `timing/versal/`） | `CLE_BC_CORE` / `INTF` / `LOCAL_RESERVED` / `INODE` / `[BC]NODE` |

## 2. `FEM2` 二进制格式与求解器核心升级

1. **统一 `FEM2` (`0x46454D32`) 图格式**（完全向后兼容旧 `FEM1`）：
   - 头文件扩展 `archFlags`、`maxColX`、`sllLength`、`nextLagunaCol[]`、`prevLagunaCol[]`；无损 16 值 `RouteNodeType` 编码（`0..15`）；尾部追加 `nodeSLR[N]`、`nodeTileX[N]`、`nodeTileY[N]`、`connSLRFlags[C]`。
2. **精确多架构可达性 (`is_accessible_dev` / `is_accessible_host`)**：
   - Multi-SLR Laguna 准入与双向 `UBUMP -> RXD` SLL 防折返；Versal 7 nm `EXCL_BOTH`（CTRL sink）与 `[BC]NODE` / `INODE` / `SLL_INPUT` 规则；`FEMBridge.doExport()` 跳过展开 `NODE_SLL_INPUT`。
3. **跨 SLR 双向 SLL 启发式修正（实测提速 `2,100×`）**：对 `nodeType == 9` 采用穿越出口坐标 `hY = endY[u] ± sllLength` 与 `hSLR = nodeSLR[u] ± 1`，配合 `adjust_slr_delta()` 将 `u50_or1200` Round-0 从 `>420 s` 降至 `0.03 s`（GPU）/ `0.20 s`（CPU）。
4. **密集跨 SLR Gauss–Seidel 子批次优化（`v12`）**：当 `crossSlrConns > 2000`（如 `u50_lstm` 11,346 条 SLL）时，开启 `nSub = 4` 子批次 + 自适应延轮，彻底消除 Laguna 列同步振荡（`49k ↔ 72k`），将 `u50_lstm` 残余冲突压降 **`41×`**（`4,497 → 109`）。

## 3. 全量 14 套跨架构 RTX 4090 D 端到端 Vivado 2023.2 零补布实测结果

> 注：`TD` = 完整时序驱动 STA；`NTD` = `--nonTimingDriven`；VCU108 标 `*` 处为上游 RapidWright `routeStaticNet()` 遗留的 1 条 `GLOBAL_LOGIC0`（`RWRoute` / `CUFR` / `FEMBridge` 完全一致），所有信号线错线均为 **`0`**。

| 平台 / 基准 | ① 信号错线 / 补布 | ② GPU WNS (ns) | ② Vivado WNS (ns) | ② RW / CUFR WNS (ns) | ③ GPU (s) | ③ Vivado (s) | ③ 加速比 vs Viv *(xRW / xCU)* | ④ FEM-Kept% | ④ 架构与规模备注 |
| --- | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | --- |
| **V80** `or1200` | **0 / 0** | **+2.212** | +3.326 | `+1.716` / `+2.050` | **1.97** | 66.28 | **33.6×** *(5.0× / 3.8×)* | **100.00%** | 7 nm Versal, `pop=0` |
| **V80** `bgm` | **0 / 0** | **-0.866** | +1.375 | `-1.252` / `-0.653` | **9.60** | 181.47 | **18.9×** *(5.0× / 2.6×)* | **99.99%** | 7 nm Versal, `pop=0` |
| **V80** `rocket4_med` | **0 / 0** | **-2.069** | +1.481 | `-2.472` / `-1.787` | **36.64** | 350.10 | **9.6×** *(8.1× / 4.1×)* | **99.99%** | 7 nm 4核, `pop=0` |
| **V80** `lstm` | **0 / 0** | **+5.170** 🏆 | +3.832 | — | **10.65** | 397.12 | **37.3×** | **99.99%** | `15.4M` 节点, 超 Viv `+1.338 ns`, `pop=0` |
| **V80** `lu32pe` | **0 / 0** | -25.174 | -17.470 | — | **23.06** | 1009.77 | **43.8×** | **100.00%** | `8.4M` 节点, `pop=0` |
| **Alveo V80 GeoMean (`n=5`)** | **0 / 0** | — | — | — | — | — | **25.08× vs Vivado** | **99.99%–100%** | **5/5 零 Java 修复** |
| **U50** `or1200` | **0 / 0** | +1.032 *(TD)* | +2.034 | `+1.528` / `+1.658` | **5.16** | 31.74 | **6.2×** *(3.8× / 3.1×)* | **99.98%** | **2,526 SLL**, `pop=0` |
| **U50** `bgm` | **0 / 0** | **-0.178** *(TD)* | +0.955 | `-0.535` / `-0.336` | **9.60** | 69.84 | **7.3×** *(4.2× / 2.6×)* | **99.98%** | **928 SLL**, `pop=0` |
| **U50** `rocket4_med` | **0 / 0** | **+1.546** *(TD)* | +2.397 | `+0.802` / `+1.153` | **39.15** | 212.85 | **5.4×** *(6.4× / 3.4×)* | **99.99%** | **902 SLL**, `pop=0` |
| **U50** `lstm` | **0 / 0** | +4.846 *(TD)* | +5.000 | `+5.202` / — | **77.92** | 225.60 | **2.9×** *(9.8× vs RW)* | **99.97%–100%** | **11,346 SLL**, `14.1M` 节点 (`v12` `nSub=4` 冲突 `4497→109`) |
| **U50** `lu32pe` | **0 / 0** | -19.861 *(TD)* | -16.995 | — | **53.59** | 366.08 | **6.8×** | **99.99%** | **5,225 SLL**, `pop=0` |
| **Alveo U50 GeoMean (`n=5`)** | **0 / 0** | — | — | — | — | — | **5.45× vs Vivado** | **99.97%–100%** | **完整时序驱动 + 跨 SLR Laguna** |
| **VCU108** `or1200` | **0* / 0** | **+1.206** | +2.155 | `+0.500` / `+0.550` | **2.28** | 18.08 | **7.9×** *(10.5× / 14.9×)* | **99.96%** | 20 nm US, `pop=0` |
| **VCU108** `bgm` | **0* / 0** | -9.937 | +0.470 | `-6.274` / `-5.905` | **23.80** | 48.16 | **2.0×** *(9.1× / 3.4×)* | **99.87%** | 20 nm US, `74.5k` conns |
| **VCU108** `rocket4_med` | **0* / 0** | **-5.314** | +0.755 | `-6.129` / `-3.989` | **65.23** | 247.50 | **3.8×** *(14.5× / 5.0×)* | **99.93%** | 20 nm US, 4核 |
| **VCU108** `lu32pe` | **0* / 0** | -42.422 | -28.897 | — | **57.22** | 528.18 | **9.2×** | **99.96%** | 20 nm US, `576` DSP |
| **VCU108 GeoMean (`n=4`)** | **0* / 0** | — | — | — | — | — | **4.87× vs Vivado** | **99.87%–99.96%** | `vcu108_lstm` 上游 RW 时钟布线崩溃 |

## 4. 关键工程发现

1. **7 nm Versal V80 爆发性加速原因**：Versal ACAP 丰富的垂直/水平 `NODE_CLE_BC_CORE` 与 `INTF` 互连结构使 `GPU-FEMRoute` 在 `10–15` 轮内即零冲突收敛（全部 5/5 套 `Nodes popped = 0`），而商业 Vivado 在超大 7 nm 器件上开销剧增，形成 **`25.08×`（最高 `43.8×`）** 的代际加速优势。
2. **Alveo U50 多 SLR 扩展**：在 `11,346` 条跨 SLR Laguna 连接的 `u50_lstm` 上，默认 `nSub=1` 产生严重的双列乒乓振荡（`over=4,497`）；引入 `nSub=4` 子批次 Gauss–Seidel 后立刻变为单调收敛并把冲突压降 **`41×`** 至 `109`。
3. **后续方向**：见 [IDEA-003](../ideas.md)（UltraScale/Versal 轻量级 `IntentCode` 线延迟校准）与 [IDEA-004](../ideas.md)（`FEMBridge.doExport()` 包围盒边界扩展以消除全部 `2–18` 处箱外残余冲突）。
