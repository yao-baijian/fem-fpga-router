# 实验索引

| 编号 | 标题 | 负责人 | 更新时间 (+08:00) | 状态 | 核心结论 | 记录文件 |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-001 | Hybrid CUDA GPU-FEMRoute 27 套 UltraScale+ 基准（含 1.04M 连接）4-Router 评测与消融 | byao | 2026-12-28 21:15 | **已完成（26 套 4-Router + `rocket4_full` + 4 组消融）** | 26 套非玩具集：`0` 信号错线、`0` 补布；GeoMean **`6.20×`** vs Vivado / **`6.37×`** vs RWRoute / **`4.09×`** vs CUFR(8t)（12 套 `>=60k` nets 达 **`7.07× / 11.13× / 6.63×`**）；WNS 对 RWRoute **`21/1/4`** (`+0.996 ns`)、对 CUFR **`17/1/8`**；`gemm_layer`(1.04M) 与 `rocket8_small` 上 RWRoute/CUFR 均失败而 FEM 零错线；`v12` Tier-2 $O(1)$ 再提速 `1.25×–1.93×` | [EXP-001-gpu-femroute-21bench.md](EXP-001-gpu-femroute-21bench.md) |
| EXP-002 | 多架构 `FEM2` 引擎与 VCU108 / Alveo U50 (Multi-SLR) / Alveo V80 (7 nm Versal) 14 套 GPU 实测 | byao | 2026-12-28 21:15 | **已完成（14/14 RTX 4090 D + Vivado 2023.2 全通）** | 三代硅工艺四平台 14/14 全部 **`0` 信号错线、`0` 补布**：**Alveo V80 (7 nm Versal) GeoMean `25.08×` vs Vivado**（最高 `43.8×`, `5/5` 零 Java 修复, `v80_lstm` WNS 超 Vivado `+1.338 ns`）；**Alveo U50 (2-SLR, 至 11,346 SLL) `5.45×`**；**VCU108 (20 nm) `4.87×`** | [EXP-002-multi-arch-fem2.md](EXP-002-multi-arch-fem2.md) |
