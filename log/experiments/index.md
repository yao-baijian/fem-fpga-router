# 实验索引

| 编号 | 标题 | 负责人 | 更新时间 (+08:00) | 状态 | 核心结论 | 记录文件 |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-001 | Hybrid CUDA GPU-FEMRoute 21 套 UltraScale+ 基准 4-Router 端到端评测 | byao | 2026-12-28 16:12 | 进行中（21 套已完，7 套超大基准待 4090 恢复后补跑） | 19 套非玩具集：0 信号错线、0 补布；GeoMean 加速 `5.77×` vs Vivado / `4.48×` vs RWRoute / `3.09×` vs CUFR(8t)；WNS 对 RWRoute 15/1/3 (`+1.036 ns`)，6 套 `>=60k` nets 超大基准全胜 RWRoute (`+2.622 ns`, `6.54×`) | [EXP-001-gpu-femroute-21bench.md](EXP-001-gpu-femroute-21bench.md) |
