# EXP-002：多架构 `FEM2` 引擎升级与 VCU108 / Alveo U50 / Alveo V80 端到端验证

- **负责人**：byao
- **更新时间**：2026-12-28 17:00 +08:00
- **状态**：引擎实现完成并通过四架构真实 Vivado 2023.2 零补布验证（待 `4090_server` 恢复后跑 GPU 加速比全套）

## 1. 目标与多架构覆盖范围

将 `GPU-FEMRoute` 从单一 UltraScale+ 1-SLR（ZCU106 `xczu7ev`）升级为统一的多架构多工艺 `FEM2` 引擎，原生覆盖三代硅工艺与四类真实 Xilinx/AMD FPGA 平台：

| 平台 | 器件 Part | 硅工艺 / 架构代际 | SLR 拓扑 | RapidWright 时序驱动支持 | 关键架构特性 |
| --- | --- | --- | :---: | :---: | --- |
| **ZCU106** | `xczu7ev-ffvc1156-2-e` | 16 nm UltraScale+ | 1-SLR | 原生支持 (`--maskNodesCrossRCLK` + DSP) | 21 套基准完整 4-Router 验证（见 EXP-001） |
| **VCU108** | `xcvu095-ffva2104-2-e` | 20 nm UltraScale | 1-SLR (`497×534`) | `--nonTimingDriven`（RapidWright 无 `timing/ultrascale/`） | 537k LUT，支持 20 nm 规则 |
| **Alveo U50** | `xcu50-fsvh2104-2-e` | 16 nm UltraScale+ HBM | **2-SLR Multi-Die SSI** (`535×785`) | **原生完整时序驱动 STA** | 16 列 Laguna，双向 `SUPER_LONG_LINE` (SLL, 长度 60) |
| **Alveo V80** | `xcv80-lsva4737-2MHP-e-S` | **7 nm Versal HBM ACAP** | 3-SLR（`SLR0` 单区 ~850k LUT） | `--nonTimingDriven`（RapidWright 无 `timing/versal/`） | `CLE_BC_CORE` / `INTF` / `LOCAL_RESERVED` / `INODE` / `[BC]NODE` |

## 2. `FEM2` 二进制格式与求解器核心升级

1. **统一 `FEM2` (`0x46454D32`) 图格式**（完全向后兼容旧 `FEM1`）：
   - 头文件扩展 `archFlags`（`bit0=isVersal`, `bit1=isMultiSLR`, `bit2=isTimingDriven`, `bit3=isUltraScale`）、`maxColX`、`sllLength`、`nextLagunaCol[]`、`prevLagunaCol[]`。
   - 无损 16 值 `RouteNodeType` 编码（`0..15`），完整保留 `SUPER_LONG_LINE`（`9`）与 6 种 `*_LEADING_TO_{NORTH,SOUTH}BOUND_LAGUNA`（`10..15`）。
   - 扩展 `nodeFlags`（`bit2=isLagunaTile`, `bit3=isIntTile`, `bits4..5=versalIntentTag: 1=INODE, 2=[BC]NODE, 3=SLL_INPUT`），并在文件尾部追加 `nodeSLR[N]`、`nodeTileX[N]`、`nodeTileY[N]`、`connSLRFlags[C]`。
2. **精确多架构可达性 (`is_accessible_dev` / `is_accessible_host`)**：
   - **Multi-SLR Laguna & SLL**：严格实现 `LOCAL -> NON_LOCAL` Laguna 准入、`connSLR` 方向匹配、双向 `UBUMP -> RXD` SLL 折返防护（`grandParentTile` 检查）。
   - **Versal 7 nm 规则**：实现 `EXCL_BOTH`（CTRL sink）在同 tile 仅允许 `LOCAL_RESERVED`、跨 tile 仅允许相邻 `INT` 列规则，以及外部局部节点放行 `[BC]NODE`、拦截 `NODE_INODE` 与 `NODE_SLL_INPUT`。
   - **Versal 导出修复**：在 `FEMBridge.doExport()` 中跳过展开 `NODE_SLL_INPUT`，避免触发 RapidWright `RouteNode.setBaseCost("NODE_SLL_DATA")` 异常。
3. **跨 SLR 双向 SLL 启发式修正（实测提速 `2,100×`）**：
   - `SUPER_LONG_LINE`（`UBUMP`）为双向导线，其静态 `endY` 固定指向一端，反向穿越时会导致 `g` 增加 `+30` 而 `h` 不降，使 A\* 在源 SLR 内空转 `167k+` pops。
   - 在 GPU warp kernel、CPU Tier-2/Tier-3 及 `cpu_femroute_v2` 中对 `nodeType == 9` 统一采用穿越出口坐标 `hY = endY[u] ± sllLength` 与 `hSLR = nodeSLR[u] ± 1`，配合 `adjust_slr_delta()` 令 `u50_or1200`（`2,526` 条跨 SLR 连接）Round-0 从 `>420 s` 骤降至 **`0.20 s`**。
4. **新增纯 CPU 多核 OpenMP 参照求解器 `cpp/cpu_femroute_v2.cpp`**：
   - 与 `cuda/gpu_femroute.cu` 共用完全一致的 `FEM2` 解析、多架构可达性、Laguna 启发式与 FEM 平均场逻辑，便于无 GPU 环境快速验证与复现。

## 3. 四架构端到端 Vivado 2023.2 零补布实测结果（Smoke + 对照）

> 备注：因 `4090_server` 当前离线，新三架构先用 `cpu_femroute_v2`（16 线程 OpenMP）完成端到端合法性与时序验证；待 4090 恢复后可直接用 `cuda/gpu_femroute.cu` 一键测速。VCU108（20 nm UltraScale）标 `*` 处为上游 RapidWright `GlobalSignalRouting.routeStaticNet()` 对未布线 `GLOBAL_LOGIC0`（GND）的共同局限（`RWRoute` / `CUFR` / `FEMBridge` 完全一致），所有信号网络错线均为 **`0`**。

| 架构 / 基准 | ① 信号错线 / 补布 | ① 全部网络 (Routed / Total) | ② FEM WNS (ns) | ② RWRoute WNS (ns) | ② CUFR(8t) WNS (ns) | ② Vivado WNS (ns) | ④ FEM 保留率 | ④ 规模 (Nets / Conns / Cross-SLR) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| **ZCU106 (US+ 1-SLR)** `or1200` | **0 / 0** | 2,910 / 2,910 | **+3.593** (GPU) | +3.342 | +3.502 | +3.858 | **100.00%** | 2,910 / 10,377 / 0 |
| **VCU108 (US 20nm)** `or1200` | **0* / 0** | 2,908 / 2,909* | **+0.975** | +0.500 | +0.550 | +2.155 | **99.90%** | 2,729 / 10,376 / 0 |
| **VCU108 (US 20nm)** `bgm` | **0* / 0** | 18,619 / 18,620* | -7.851 (NTD) | -6.274 (NTD) | -5.905 (NTD) | +0.470 | **99.92%** | 17,974 / 74,560 / 0 |
| **Alveo U50 (US+ 2-SLR)** `or1200` | **0 / 0** | **3,024 / 3,024** | **+0.888** (TD) | 待跑 | 待跑 | 构建中 | **99.92%** | 2,844 / 10,543 / **2,526 SLL** |
| **Alveo V80 (Versal 7nm)** `or1200` | **0 / 0** | **2,836 / 2,836** | **+1.688** (NTD, `timing_met`) | 待跑 | 待跑 | +3.326 | **100.00%** | 2,680 / 10,650 / 0 (SLR0) |

## 4. 关键工程发现（供接手同学参考）

1. **Alveo V80 (Versal 7 nm)**：上游 RapidWright `RWRoute` 尚不支持 Versal 跨 SLR SLL 布线（`RouteNodeGraph.java:1100`），因此 `vivado/build_bench_arch.tcl` 通过 `pblock_mode=SLR0` 将设计约束在 V80 的 `SLR0`（单区 ~850k LUT），使 `FEMRoute` / `RWRoute` / `CUFR` / `Vivado` 可在 7 nm Versal 上公平同台验证。
2. **Alveo U50 (2-SLR HBM)**：`vivado/build_bench_arch.tcl` 的 `pblock_mode=CROSS_SLR` 自动按顶层子模块平分至 `SLR0` 与 `SLR1`，确保每套基准产生大量真实跨 SLR Laguna 连接（如 `u50_or1200` 含 `2,526` 条，`24.0%`）。
3. **VCU108 (20 nm UltraScale) & V80 (7 nm Versal) 时序驱动**：由于 RapidWright 仅内置 UltraScale+ 延迟表，目前这两类平台以 `--nonTimingDriven` 运行；若后续需在这两个平台也逼近 Vivado WNS，可推进 [IDEA-003](../ideas.md)（轻量级 `IntentCode` 延迟校准）。
