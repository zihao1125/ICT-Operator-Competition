# 第 5 题 · MultilabelMarginLoss

| 项 | 内容 |
| :-- | :-- |
| 算子 | MultilabelMarginLoss（多标签 margin loss，`reduction ∈ {none, mean, sum}`） |
| 状态 | ✅ Pass |
| 分数 | 24.09（2026-12-23 19:02 快照） |
| 线上提交 | `6b2adcb3cab5116c9fb4fb95`（v8，Pass，2026-12-22T20:25:23Z） |
| 最终源码 | [`MultilabelMarginLoss_submit/`](MultilabelMarginLoss_submit/) |
| 本地同步 | `MultilabelMarginLoss_submit/` = `work_v8/`（已与线上最佳对齐） |
| 提交包 | [`MultilabelMarginLoss_submit.zip`](MultilabelMarginLoss_submit.zip) |

## 实现思路

- **起点**：单核 `O(C log C)` 标量堆排序实现，17.95 分。
- **直算公式**（目标类数 `m ≤ 24` 时启用，否则回退堆排序）：
  `loss = (1/C) * Σ_{j:cnt=0} Σ_{l:cnt>0} cnt[l] * max(0, 1 + x[j] - x[l])`，避免排序。
- **迭代路线**：
  - v2 尝试 AscendC 向量化（Adds/Maxs/Muls/Add）：3 次提交均 Wrong Answer，诊断确认 910B 判题环境该向量方案不可用，放弃。
  - v3 标量直算 + Kahan 补偿：Pass，19.55。
  - v4 预存目标 / 非目标位置索引 + 普通 fp32 累加：Pass，20.57。
  - v5 连续循环去索引：20.36，低于 v4，回滚。
  - v8 在 `reduction = none` 时按行做无同步多核（最多 8 核，`row = blockIdx; row += blockNum`），mean/sum 仍单核：Pass，24.09。
  - v10 / v11 为后续离线优化（v11：单趟 RowLoss、复用 pos、fp32 直接复用 x 行、去末尾屏障），**未提交**。
  - ⚠️ **v11 的批量 DMA 风险**：`work_v11` 建立在 `work_v7`/`work_v9` 的批量 DMA（x/target/is_target/y 一次多行 `DataCopyPad`）路径上，而 `work_v9` 线上提交（`6b2adbbf`）虽然 5/5 可见测试点 Pass，但整体判为 **Wrong Answer（隐藏测试点失败）**，补 `PipeBarrier` 无效（见 2026-12-23 记忆）。在定位该隐藏 WA 之前，不要提交 `work_v11` 或任何批量 DMA 版本；`verify/sim_v11.py` 只覆盖行内数值逻辑，不覆盖 DMA 搬运与隐藏 shape。
- 离线验证：`verify/sim_v2.py` / `sim_v11.py` 逐用例对拍，0 失配（最大误差 ~1e-5 量级）。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `MultilabelMarginLoss_submit/` | 线上提交快照 |
| `MultilabelMarginLoss_submit_v1/` | v1 备份（17.95） |
| `work_v2/` ~ `work_v11/` | 各轮优化实验副本 |
| `code/`、`code_tmp/` | 模板工程 / 中间实验代码 |
| `verify/sim.py`、`sim_v2.py`、`sim_v11.py`、`stub/` | 离线模拟对拍与桩头文件 |
| `template.zip` | 模板压缩包 |

## 备注

本地 `MultilabelMarginLoss_submit/` 已与线上最佳（v8，24.09，id `6b2adcb3`）及 `work_v8/` 一致；`work_v11` 的批量 DMA 版本有隐藏 WA 风险，未提交。
