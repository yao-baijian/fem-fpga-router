# 待验证想法（Ideas）

## IDEA-001：消除超长关键路径电路（`lu32pe`/`lu64pe`/`lu8pe`）中尾轮高 `lambda` 导致的 CPD 抬升

- **状态**：**已完成 A/B 验证（结论：不替换默认超参）**（见 [EXP-001](experiments/EXP-001-gpu-femroute-21bench.md)）
- **实测结果**：分段 `congPower = 2.0` (`crit > 0.85`) 虽在 `lu8pe` 上提升 WNS (`-17.89 ns` vs `-19.30 ns`) 且稳住 GPU 内部 CPD (`lu32pe 22.9 ns`)，但导致尾轮残留 `40–206` 冲突触发 Java 暖修复，在 5/6 电路上最终 Vivado WNS 逊于均匀 `v8`；升序 `ASCPOL` 在 `mcml`/`lu32pe` 刷新最佳 WNS (`-7.520 ns` / `-18.072 ns`)，但在 `rocket2` 留 `7` 处冲突略降 WNS。
- **后续延伸**：若结合 [IDEA-004](#idea-004fembridge-导出包围盒外扩以彻底消除箱外残余冲突) 消除 Java 回退，可复测 `ASCPOL` 与平滑退火 `effCap`。
- **负责人**：byao

## IDEA-002：百万级连接全芯片基准扩展（`gemm_layer` 1.04M conns、`clstm_med`、`tpu_large_ws`、`rocket8_small`、`rocket4_full`）

- **状态**：**已全部完成并经 Vivado 2023.2 独立验证（8/8 零信号错线）**（见 [EXP-001](experiments/EXP-001-gpu-femroute-21bench.md)）
- **核心成果**：`gemm_layer`（`286,787` nets / **`1,044,038` conns**）`136.1 s`、`0` 信号错线、WNS **`+2.600 ns`**（超 Vivado `+1.187 ns`、`35.8×` vs RWRoute，且 RWRoute/CUFR 均布线失败）；8 核 `rocket8_small` `87.3 s`、`0` 错线（RWRoute/CUFR 均失败）；4 核满配 `rocket4_full`（`833,241` conns）`184.7 s`（`v12 175.2 s`）、`0` 错线、`4.02×` vs Vivado。

## IDEA-003：多 FPGA 架构 GPU 全量评测与 UltraScale / Versal 轻量级线延迟校准

- **状态**：**第一阶段（14/14 跨架构 GPU 全量评测）已完成**（见 [EXP-002](experiments/EXP-002-multi-arch-fem2.md)）；**第二阶段（UltraScale / Versal 线延迟校准）待推进**
- **观察**：RapidWright 仅内置 UltraScale+ 延迟表，因此 `xcvu095`（VCU108）与 `xcv80`（Alveo V80）当前只能以 `--nonTimingDriven` 运行；即便如此，Alveo V80 已取得 **`25.08×`** vs Vivado 加速（`v80_lstm` WNS 超 Vivado `+1.338 ns`）。
- **假设**：从 Vivado 2023.2 对 `xcvu095` 与 `xcv80` 抽样标定按 `IntentCode` / 长度分组的轻量级线延迟表并注入 `FEM2` 图，可使 `GPU-FEMRoute` 在 UltraScale / Versal 上同步实现完整时序驱动，大幅收窄 `v80_rocket4_med` / `vcu108_bgm` 与 Vivado 的 WNS 差距。
- **优先级**：P0（下一阶段最高论文增分点）
- **负责人**：byao / 接手同学

## IDEA-004：`FEMBridge` 导出包围盒边界微扩以实现 41/41 零 Java 暖修复（`Nodes popped = 0`）

- **状态**：新提出（2026-12-28 根因诊断完成）
- **观察**：全量审计 41 套已验收 GPU 运行发现，33/41 套已达 `final_over = 0` 且 `FEMBridge import` `Nodes popped = 0`；其余少数（如 `dla_small` `2` 处、`gemm_layer` `4` 处、`rocket8_small` `7` 处、`vcu108_*` `8–18` 处）之所以无法在 `GPU_POLISH` 内清零，是因为 `FEMBridge.doExport()` 仅导出初始包围盒内的 RRG 节点，绕行所需节点不在 `graph.bin` 中。
- **假设**：在 `FEMBridge.doExport()` 中将小包围盒或高密度区连接导出边界外扩 `+2~+4` tile（或在 `graph.bin` 中导出已覆盖 tile 邻域节点），配合 `v12` 的 `nSub = 4` 密集跨 SLR Gauss–Seidel，即可让 41/41 套基准全部在纯 GPU/C++ 内达到 `final_over = 0`（`import Nodes popped = 0`）。
- **优先级**：P1
- **负责人**：byao / 接手同学

## IDEA-005：总线束 / 同构子模块软模板预打包（Soft Macro / Bus-Bundling Warm-Start Columns）

- **状态**：新提出（2026-12-29，由用户建议在 ICCAD P0/P1 后探索）
- **想法**：针对高度规则的同构多核/阵列设计（如 8 核 `rocket8_small`、64-PE `lu64pe`、`tpu_large_ws`、`gemm_layer`）及宽位宽平行总线（相同源/汇 tile 对或相邻并行位），提前提取同构局部模板或总线束路径作为 FEM 候选池的**软初始列**（非硬锁定 `FIXED_ROUTE`）；无拥塞时直接零搜索命中并减少线长与串扰，遇顶层外部拥塞时由自由能梯度平滑让路替换为动态新列。
- **优先级**：P2（完成 ICCAD 2027 P0 + P1 核心实验后做专题消融验证）
- **负责人**：byao
