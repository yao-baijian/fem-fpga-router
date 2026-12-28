# 实验索引

| 编号 | 标题 | 负责人 | 更新时间 (+08:00) | 状态 | 核心结论 | 记录文件 |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-001 | Hybrid CUDA GPU-FEMRoute 21 套 UltraScale+ 基准 4-Router 端到端评测 | byao | 2026-12-28 16:12 | 已完 21 套（8 套超大基准已导出待 4090 补跑） | 19 套非玩具集：0 信号错线、0 补布；GeoMean 加速 `5.77×` vs Vivado / `4.48×` vs RWRoute / `3.09×` vs CUFR(8t)；WNS 对 RWRoute 15/1/3 (`+1.036 ns`)，6 套 `>=60k` nets 超大基准全胜 RWRoute (`+2.622 ns`, `6.54×`) | [EXP-001-gpu-femroute-21bench.md](EXP-001-gpu-femroute-21bench.md) |
| EXP-002 | 多架构 `FEM2` 引擎升级与 VCU108 / Alveo U50 (Multi-SLR) / Alveo V80 (7 nm Versal) 端到端验证 | byao | 2026-12-28 17:00 | 引擎完成并实测四架构全通（待 4090 恢复后补跑 GPU 全套） | `FEM2` 统一支持 UltraScale (20 nm)、UltraScale+ 1-SLR/Multi-SLR Laguna (16 nm) 与 Versal ACAP (7 nm)；四架构全部经 Vivado 2023.2 独立验证 **`0` 信号错线、0 补布、`99.90%–100.00%` FEM 保留率** | [EXP-002-multi-arch-fem2.md](EXP-002-multi-arch-fem2.md) |
