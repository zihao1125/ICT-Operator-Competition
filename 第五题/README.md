# 第 5 题 · MultilabelMarginLoss

| 项 | 内容 |
| :-- | :-- |
| 算子 | MultilabelMarginLoss（多标签 margin loss，`reduction ∈ {none, mean, sum}`） |
| 状态 | ✅ Pass |
| 分数 | 27.91（2026-12-24 01:53 北京时间，`work_v16` 回滚重交；同版本此前 27.82） |
| 线上提交 | `6b2c0a64cab5116c9f392ac8`（ID 2157253，v16 回滚重交，Pass，2026-12-23T17:52:36Z）；此前 `6b2c0894cab5116c9f34e429`（ID 2157121，27.82） |
| 最终源码 | [`MultilabelMarginLoss_submit/`](MultilabelMarginLoss_submit/) |
| 本地同步 | `MultilabelMarginLoss_submit/` = `work_v16/`（已与线上最佳对齐；v14 备份在 `MultilabelMarginLoss_submit_v14/`，v13 备份在 `MultilabelMarginLoss_submit_v13/`，v12 备份在 `MultilabelMarginLoss_submit_v12/`，v11 备份在 `MultilabelMarginLoss_submit_v11/`，v8 备份在 `MultilabelMarginLoss_submit_v8/`） |
| 提交包 | [`MultilabelMarginLoss_submit.zip`](MultilabelMarginLoss_submit.zip) |

## 实现思路

- **起点**：单核 `O(C log C)` 标量堆排序实现，17.95 分。
- **直算公式**（目标类数 `m ≤ 64` 时启用，否则回退堆排序；v14 起向量化后阈值由 24 放宽到 64）：
  `loss = (1/C) * Σ_{j:cnt=0} Σ_{l:cnt>0} cnt[l] * max(0, 1 + x[j] - x[l])`，避免排序。
- **迭代路线**：
  - v2 尝试 AscendC 向量化（Adds/Maxs/Muls/Add）：3 次提交均 Wrong Answer，诊断确认 910B 判题环境该向量方案不可用，放弃。
  - v3 标量直算 + Kahan 补偿：Pass，19.55。
  - v4 预存目标 / 非目标位置索引 + 普通 fp32 累加：Pass，20.57。
  - v5 连续循环去索引：20.36，低于 v4，回滚。
  - v8 在 `reduction = none` 时按行做无同步多核（最多 8 核，`row = blockIdx; row += blockNum`），mean/sum 仍单核：Pass，24.09。
  - **v9 隐藏 WA 已定位并修复**：v9 在 `RowLoss` 原地堆排序之后才把 `wt_` 写到 is_target 输出，目标类数 >24 走堆排序时 is_target 被排序打乱 → 隐藏用例 WA（可见 5 例均 tCount≤24 故未暴露）。v10/v11 改为排序前先写 `outRow[j] = wt_[j]`。
  - **v11（线上，26.71）**：批量 DMA（x/target 一次多行 `DataCopyPad`）+ 单趟 RowLoss、`pos_` 复用存非目标 x 值、fp32 直接复用 x 行做 key、去末尾屏障；可见用时 8.03/7.71/9.26/8.52/10.97 → **6.38/6.04/7.52/6.80/8.28**，Pass（隐藏 45 例无异常），分数 24.09 → **26.71**。
  - **v12（线上，26.84）**：把 mean/sum 的标量 y 写回并入最后一批 `BatchCopyOut`，与 is_target 输出共用一次 `PIPE_ALL` 屏障，去掉循环结束后单独的屏障 + DMA；可见用时 6.38/6.04/7.52/6.80/8.28 → **6.15/5.85/7.43/6.74/8.30**，Pass，分数 26.71 → **26.84**。
  - **v13（线上，27.42）**：2 字节 dtype（half/bf16）的 x 在 `BatchCopyIn` 里用向量 `Cast(xfLoc, xLoc, RoundMode::CAST_NONE, xCnt)` 一次解成 fp32（与逐元素 `HalfBitsToFloat`/`Bf16BitsToFloat` 逐位等价），`RowLoss` 直接读 fp32 行，消除单趟的逐元素标量解码；`keyBuf_` 不再需要，改为 `xfBuf_`（2 字节 dtype 时 `2*xBufBytes`）；fp32 路径完全不变。可见用时 6.15/5.85/7.43/6.74/8.30 → **6.093/5.780/7.003/6.577/8.230**，Pass，分数 26.84 → **27.42**。
  - **v14（线上，27.60）**：直算路径向量化——单趟拆出目标类 `(base=1-x[l], wf=cnt[l])`（≤24 个，存标量栈数组）与非目标类 x 值（存 `posBuf_` 起始，32B 对齐）；对每个目标类 q 用 `Adds→Maxs→Muls→Add` 向量累加 `acc += max(0, nf+base[q])*wf[q]`（`VEC_CHUNK=1024` 分块，新增 4KB `accBuf_`，`wtBuf_` 复用为临时向量），最后标量求和；替代原 `O(tCount*oCount)` 标量嵌套循环。可见用时 6.093/5.780/7.003/6.577/8.230 → **6.443/5.753/7.140/6.811/8.117**（单点有快有慢），但加权总分 27.42 → **27.60**；Pass（隐藏 45 例无异常），分数 27.42 → **27.60**。
  - **v15（未采纳，已回滚）**：在 v14 基础上做两处改动：① `c >= 128` 时用向量 `Duplicate` 清零 `wt_` 缓冲（替代 C 次标量写）；② `VEC_TARGET_MAX` 24 → 64。线上 Pass **27.47**（ID 2157008；可见用时 6.403/5.854/7.200/6.920/8.310），低于 27.60 → 重交 `work_v14` 回滚，回滚后 Pass **27.78**（ID 2157062；可见用时 6.240/5.803/7.053/6.763/8.043 —— 同一份代码两次运行分数在 27.60~27.78 间波动，说明单点计时噪声约 ±0.2 分）。`work_v15/` 留作反例。
  - **v16（线上，27.82）**：仅保留 v15 的 ②（`VEC_TARGET_MAX` 24 → 64，让目标类数 25~64 的用例从标量堆排序改走向量直算），不做 `Duplicate` 清零点改动。线上 Pass **27.82**（ID 2157121；可见用时 6.333/5.984/7.064/6.770/8.167），高于当前 27.78 → 保留为新的最高分（提升很小、接近噪声，主要收益可能来自隐藏用例中目标类数 25~64 的 case）。
  - 未提交草稿 `work_v15_nocompact/`：尝试「整行向量化 + `Cast` 写 is_target + 全行求和再扣除目标位置」以消除单趟标量压缩，但该方案对行偏移 `i*c` 的 32B 对齐有要求（C 非 8 的倍数时非首行不对齐），未验证故未提交。
  - **v17（未采纳，已回滚）**：在 v16 基础上去掉直算向量循环里所有 `PipeBarrier<PIPE_V>()`（实验同流水线内按序执行是否仍需屏障）：线上 **Pass**（隐藏 45 例无异常，说明这些屏障非必需），分数 **27.72**（ID 2157198；可见用时 6.230/5.787/7.137/6.760/8.184），未超 27.82 → 重交 `work_v16` 回滚，回滚后 Pass **27.91**（ID 2157253；用时 6.254/5.830/7.154/6.790/8.164）。可见 `PipeBarrier<PIPE_V>` 在该路径开销很小，瓶颈在标量压缩 / 单趟循环与 DMA，不在向量屏障。`work_v17/` 留作反例。
- 离线验证：`verify/sim_v2.py` / `sim_v11.py` 逐用例对拍，0 失配（最大误差 ~1e-5 量级）。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `MultilabelMarginLoss_submit/` | 线上提交快照（= `work_v16/`，27.82~27.91） |
| `MultilabelMarginLoss_submit_v14/` | v14 备份（27.60/27.78，回滚点） |
| `MultilabelMarginLoss_submit_v13/` | v13 备份（27.42，回滚点） |
| `MultilabelMarginLoss_submit_v12/` | v12 备份（26.84，回滚点） |
| `MultilabelMarginLoss_submit_v11/` | v11 备份（26.71，回滚点） |
| `MultilabelMarginLoss_submit_v8/` | v8 备份（24.09，回滚点） |
| `MultilabelMarginLoss_submit_v1/` | v1 备份（17.95） |
| `work_v2/` ~ `work_v16/` | 各轮优化实验副本（`work_v10`/`work_v11` 为 v9 隐藏 WA 修复 + 批量 DMA 优化；`work_v12` 合并屏障；`work_v13` 向量 Cast 解码；`work_v14` 直算向量化；`work_v15` 反例；`work_v16` 阈值 64；`work_v15_nocompact` 未提交草稿） |
| `code/`、`code_tmp/` | 模板工程 / 中间实验代码 |
| `verify/sim.py`、`sim_v2.py`、`sim_v11.py`、`stub/` | 离线模拟对拍与桩头文件 |
| `template.zip` | 模板压缩包 |

## 备注

本地 `MultilabelMarginLoss_submit/` 已与线上最佳（v16，27.82~27.91，最新提交 id `6b2c0a64cab5116c9f392ac8`）及 `work_v16/` 一致；v14（27.60/27.78）备份在 `MultilabelMarginLoss_submit_v14/`，v13（27.42）备份在 `MultilabelMarginLoss_submit_v13/`，v12（26.84）备份在 `MultilabelMarginLoss_submit_v12/`，v11（26.71）备份在 `MultilabelMarginLoss_submit_v11/`，v8（24.09）备份在 `MultilabelMarginLoss_submit_v8/` 作为回滚点。

> 计分规则（CANNJudge 文档）：每测试点得分 = 100 / (1 + ln(耗时/TBest)/ln(1.5))，题目得分 = 全部计入排行榜测试点（含隐藏）得分平均。TBest 为全站动态最优，故同一份代码不同时间分数的 ±0.2 波动属正常；隐藏测试点约占 45/50，提分主要看大尺寸/多目标类用例。
