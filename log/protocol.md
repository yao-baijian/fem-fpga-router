# Research & Collaboration Protocol

本仓库采用 `research-handoff` 规范维护科研实验证据、待验证想法与交接记录。

## 目录约定

- `README.md`：项目入口与一屏当前状态摘要。
- `log/experiments/index.md`：全部实验编号与状态索引。
- `log/experiments/EXP-XXX-*.md`：具体实验的问题、假设、配置、原始证据与结论。
- `log/ideas.md`：待验证算法想法与优先级队列（与 `EXP-XXX` 双向链接）。
- `log/handoffs/YYYY-MM-DD-<name>.md`：按日期记录阶段收工交接与下一条可执行命令。

## Git 与分支约定

- Commit 信息采用 `[dev] <type>: <summary>` 风格，仅提交重要里程碑版本与核心代码/实验记录，严禁提交大型二进制（`.dcp`, `.bin`, `.rpt`, 原始运行日志）。
- 大型实验数据统一存放在非系统实验盘（如 `$W = /home/byao/fexp/routing_solver_1221/femroute_1227`），仓库内仅保留代码、脚本与结构化汇总证据。
- 严禁 `force push` 改写共享历史；推送前先 `git fetch` 并整合远端更新。

## 评测铁律

1. 所有对比必须从相同锁定布局与 LUT 引脚的未布线 `start.dcp` 出发，严禁使用 Vivado 路线生成候选。
2. 所有结果必须经真实 `Vivado 2023.2` 独立验证（`eval_remote.sh <run_dir> 0`，0 补布），以 `report_route_status` 与 `report_timing_summary` 为最终口径。
3. 严禁写死凭据或个人私钥到仓库任何文件。
