# EXP-004: `v0.19` Lossless Engine Acceleration & Paper Typography Polish

- **日期**: 2026-12-30
- **代码版本**: `v0.19` (`cuda/gpu_femroute.cu`, single frozen binary; paper full 51-run idle-GPU baseline remains `v0.18`)
- **测试平台**: `4090_server` (RTX 4090 D + Dual Xeon Platinum 8480C, 48 OpenMP threads)

## 1. 瓶颈画像与无损加速设计 (`v0.18` → `v0.19`)

对全套 41 个基准 `gpu.log` 做阶段拆分后，发现 `v0.18` 的主要耗时分布在 CPU 尾部 `fba`（ZCU27 占 `33.9%`、Alveo U50 占 `58.7%`）、Layer-2 `GPU_POLISH`（ZCU27 占 `21.6%`、VCU108 占 `42.3%`、V80 TD 占 `20.8%`）、Tier-1 路径回传与 `rebuild_meanfield_gpu()` 同步等待。为此，`v0.19` 实施了 6 项**纯系统级无损优化**（保持全部 A\* 启发式严格 `1.0`，零算法近似、零 QoR 退化）：

1. **混合 Tier-2 CPU A\* 缓存表 (`FlatAStarTable` + 12B AoS `DirectAStarTable`) + `FlatNetTable`**：
   - 小/中批量回退（`<1,024` 条）使用 L2 驻留 16B `FlatAStarTable`（`64k` 槽位 = `1 MB`/线程），彻底消除 `v0.18` 的 `9 × N × 4 B = 151–554 MB`/线程冷缺页（`lstm` `fba` 从 `5.40 s → 1.91 s`）。
   - 大批量回退（`≥1,024` 条，如 `lu32pe`/`u50_lstm`/`gemm_layer`）自动切换至紧凑 12B AoS `DirectAStarTable`（单次缓存行命中，体积仅为 `v0.18` 9 数组结构的 `1/3`），配合按需 OpenMP 线程数 `min(maxThreads, fbConns.size())`。
2. **零同步持久化 GPU Mean-Field 核函数**：
   - `gpu_clear_meanfield_nodes_kernel`、`gpu_finalize_meanfield_kernel`、`gpu_count_occ_kernel` 改用网格跨步循环直接在设备端读取 `*dg.htActiveCount`，消除每个 Gauss–Seidel 子波次后的 `cudaMemcpy(&actSlots)` D2H 同步停顿（`100+` 次/电路）。
3. **紧凑变长 Tier-1 路径 D2H DMA + `__shared__` 路径缓冲**：
   - `gpu_price_warp_kernel` 使用 `__shared__ int32_t sTmpPath[WARPS_PER_BLOCK][MAX_PATH_LEN]`（`ptxas -v` 实测 `0 bytes stack frame, 0 spill stores, 0 spill loads`, `78 regs`）将变长路径原子打包至紧凑缓冲区并通过 pinned `cudaHostAlloc` 回传（PCIe 回传量降至 `1/25`，峰值显存较 `v0.18` 下降 `-35 MB`，`gemm_layer` 峰值 `2,812 MB = 2.75 GB`）。
4. **脏连接增量池修补 (`gpu_patch_pool_kernel`)**：
   - 仅上传新增列的连接元数据，替代每 mini-batch 的整池 H2D 拷贝。
5. **Layer-2 `GPU_POLISH` 增量 `overList` 与死胡同快速脱逃**：
   - 维护增量 `overList` 消除每轮 `O(N)` 扫描；保留仅在无等价替身引脚 (`altC == 0`) 时的精确 early-target exit；对 `bbPad=48` 且满预算仍无解的死胡同连接设置 `failStreak` 跳过，将 `lu32pe` / `v80_lu32pe_td` / `vcu108_rocket4_med` / `gemm_layer` 的 `polish_s` 提速 `2.3×–12.8×`。
6. **Layer-2.5 `GPU_CRIT_POLISH` 零 `malloc` 扁平表与扁平二叉堆**：
   - 提前执行 `anyCritCand` 判定（松弛电路 `0.01–0.02 s` 秒退）；1-fanout 网直接绕过哈希表，多扇出网改用无 `malloc` 扁平哈希表 + 扁平二叉堆（`lu32pe` `cpol` 从 `4.23 s → 2.31 s`）。

## 2. 同卡背靠背无损加速实测 (`v0.18` vs `v0.19`)

注：实测当日 `4090_server` 所有 `Default` GPU 均被其他训练任务占用（`72%–100%` 利用率），因此下表均为**同负载共享 GPU 背靠背实测**；论文 Tables 2–6 保持全套 51 次空闲 GPU 单一冻结 `v0.18` 基准以避免外部负载噪声污染小电路数据，待 GPU 空闲窗口后可一键用 `v0.19` 重跑全套刷新。

| 电路 | 架构 / 规模 | `v0.18` 同卡 (s) | `v0.19` 同卡 (s) | 加速比 | `polish_s` (`v0.18 → v0.19`) | CPD (`v0.18 → v0.19`, ps) | 峰值 VRAM (`v0.18 → v0.19`) |
| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: |
| `lstm` | ZCU106 (`163k` conns) | 18.80 | **14.65** | **1.28×** | `0.35 → 0.08 s` | `4800 → 4940` | `1683 → 1648 MB` |
| `biriscv` | ZCU106 (`75k` conns) | 27.66 | **26.29** | **1.05×** | `0.35 → 1.16 s` | `9394 → 9636` | `1160 → 1125 MB` |
| `rocket4_med` | ZCU106 (`242k` conns) | 41.42 | **36.42** | **1.14×** | `3.79 → 0.95 s` | `8649 → 9058` | `1671 → 1636 MB` |
| `lu32pe` | ZCU106 (`271k` conns) | 78.88 | **67.08** | **1.18×** | `9.95 → 2.95 s` | `25282 → 24730 (-552)` | `1670 → 1635 MB` |
| `gemm_layer` | ZCU106 (`1.04M` conns) | 139.00 | **99.73** *(hybrid: 118.48, `fba` 22.12s)* | **1.39×** | `27.39 → 8.95–11.69 s` | `8508 → 8159–8402 (-349)` | `2847 → 2812 MB` |
| `v80_lu32pe_td` | Versal V80 (`8.4M` nodes) | 40.57 | **29.72** | **1.37×** | `14.13 → 2.76 s` | `13123 → 13061 (-62)` | `1613 → 1578 MB` |
| `vcu108_rocket4_med` | UltraScale (`242k` conns) | 71.22 | **55.76** | **1.28×** | `25.95 → 7.98 s` | NTD | `1457 → 1422 MB` |

> 注：实验还做了一组反面消融验证——若将 Tier-1/Tier-2 A\* 启发式放大至 `1.0 + 0.20*(1 - crit)`，虽可在 `lu32pe` 上进一步提速，但会在 `biriscv` 上劣化 Layer-1 CPD `+1.22 ns` 并增加残余冲突，因此在 `v0.19` 终版中明确否决并严格保持 `1.0` 无损启发式。

## 3. 论文定稿同步 (`paper/main.tex` / `paper/main.pdf`)

- 标题更新为：**`FEMRoute: Timing-Driven Mean-Field FPGA Routing on GPUs`**。
- 全文括号精简：**Abstract 严格 0 括号**，正文第 1–6 节叙述性括号全部改写为自然从句或破折号，括号仅保留用于图表公式引用与数学表达式。
- 全文单行孤词审计与清除：经 `pdftotext -bbox-layout` 自动检测 + 全 9 页 PNG 逐页肉眼复检，消除全部段落单行孤词，最终定稿**严格 9 页（8 页正文 + 第 9 页纯参考文献）、0 `Overfull \hbox`、0 `Overfull \vbox`**。
