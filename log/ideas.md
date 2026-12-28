# 待验证想法（Ideas）

## IDEA-001：消除超长关键路径电路（`lu32pe`/`lu64pe`/`lu8pe`）中尾轮高 `lambda` 导致的 CPD 抬升

- **状态**：部分验证（见 [EXP-001](experiments/EXP-001-gpu-femroute-21bench.md) 中 `v9`/`v10` 对比）
- **观察**：在 `lu32pe`/`lu64pe` 上，`v8`（`congPower=1.25`）前 13–16 轮 CPD 一直优于 `CUFR 8t` 和 `Vivado`（如 `lu32pe 21.6 ns`、`lu64pe 23.2 ns`），但当 `overNodes < 500` 触发 `effCap` 从 `35 -> 250` 阶跃时，单轮出现 `+5.3 ~ +7.4 ns` CPD 跳变。`v10` 将 `congPower` 提高至 `2.0` 成功消除了前 18 轮的 CPD 跳变，但导致尾轮剩余 `104–249` 条冲突无法在 C++ 内彻底归零，从而回退到 Java 暖修复再次破坏 CPD。
- **假设**：采用分段/临界度解耦策略——对 `crit < 0.85` 保持 `congPower = 1.25` 快速清零冲突，仅对 `crit >= 0.85` 引入高阶保护（如 `congPower = 2.0` 或延迟预算上界），配合单调扩框 C++ polish，可同时保持 `final_over = 0` 与 `CPD ~21–23 ns`（有望在 `lu32pe`/`lu64pe` 上也超越 `CUFR 8t` 与 `Vivado`）。
- **最小验证实验**：在 `lu32pe`、`lu64pe`、`rocket2`、`mcml`、`biriscv` 5 套电路上 A/B 对比 `v8` 默认与分段 `congPower`。
- **优先级**：P0（`4090_server` 恢复连接后立即验证）
- **负责人**：byao

## IDEA-002：百万级连接全芯片基准扩展（`gemm_layer` 1.04M conns、`clstm_med`、`tpu_large_ws`、`rocket8_small`、`rocket4_full`）

- **状态**：数据准备基本完成（7 套已导出，5 套已上传至 `4090_server`）
- **目标**：证明 `GPU-FEMRoute` 在单卡 `< 5 GB` VRAM 约束下可扩展至 `1,000,000+` connections 与 8 核 RISC-V SoC，并展示随规模增大加速比进一步提升的趋势。
- **优先级**：P0（`4090_server` 恢复连接后第一时间执行）
- **负责人**：byao
