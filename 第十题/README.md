# 第 10 题 · SyncBatchNormGatherStats

| 项 | 内容 |
| :-- | :-- |
| 算子 | SyncBatchNormGatherStats（SyncBatchNorm 的统计量汇聚：all_gather 后求全局 mean / invstd） |
| 状态 | ✅ Pass |
| 分数 | 41.64（2026-12-24 00:55 北京时间，`work_v4`） |
| 线上提交 | `6b2bfc8ecab5116c9f17c0e4`（v4 优化版，Pass，2026-12-23T16:54Z） |
| 最终源码 | [`SyncBatchNormGatherStats_submit/`](SyncBatchNormGatherStats_submit/) |
| 本地同步 | `SyncBatchNormGatherStats_submit/` = `work_v4/`（旧 v4 备份在 `SyncBatchNormGatherStats_submit_bak_3972/`） |
| 提交包 | [`SyncBatchNormGatherStats_submit.zip`](SyncBatchNormGatherStats_submit.zip) |

## 实现思路

- **v4（当前线上最佳，41.64）**：全向量 fp32 计算 + `Axpy` + fp16 网格简化（第二个 `TwoProd`）+ 标量系数。
- **work_v4（新 v4，41.64，已同步 submit）**：只调整调度不改逐元素运算顺序：
  - 4 路输入 DMA 提前到标量读取 sample_count / 系数计算之前发出，与标量阶段重叠；
  - 4 个独立 half 临时缓冲成组 Cast（输入量化 8 次 Cast 只用 2 层屏障；输出量化同理）；
  - `batch_mean` / `batch_invstd` / `new_mean` 在 invstd、newMean 算好后立刻 Cast 并经
    `SetFlag/WaitFlag<HardEvent::V_MTE3>(EVENT_ID0)` 发出 DataCopyPad，与耗时最长的 newVar
    Dekker double-double 链（V 流水）重叠；newVar 链改用独立 scratch（tA/tB/root/meanSq/varEps），
    不与已写出的输出缓冲冲突；每 tile 末尾仍 `PipeBarrier<PIPE_ALL>` 收尾。
  - 可见用时 6.13/5.85/5.78/6.00/5.93 → **5.98/5.71/5.67/5.60/5.69**，分数 39.72 → **41.64**。
- **work_v3 尝试未保留（已回滚）**：
  - 2026-12-24 00:00 配额重置后提交 `work_v3`，submission `6b2bf044cab5116c9ff771c0`，结果 Pass，score 38.79（基准 40.39）。
  - 已自动重交 v4 回滚：submission `6b2bf143cab5116c9ffa36d9`，结果 Pass，score 39.72。
  - 详见 `提分记录_v3.md`。仅做调度重排未带来收益（波动范围内偏慢），已作为反例保留。
- **work_v5 尝试未保留（已回滚）**：
  - 2026-12-24 01:24 提交 `work_v5`（移除 Process 内全部 `PipeBarrier<PIPE_V>()`，仅保留 3 处 `PIPE_ALL` 与 V_MTE3 事件），submission `6b2c03a6cab5116c9f290aac`，结果 Pass 50/50，但可见用时 6.197/5.900/5.963/5.904/5.944（分数 40.14 < 41.64）。
  - 已立即重交 `SyncBatchNormGatherStats_submit/`（v4）回滚：submission `6b2c047bcab5116c9f2b1bcc`，Pass 50/50，可见用时 6.267/5.983/5.897/5.873/5.857，分数 40.73（同代码波动，submit 仍为最高分代码 v4）。结论：同流水线 RAW 由硬件保序，删 `PIPE_V` 屏障无收益且该时段平台整体偏慢。
  - 源码保留在 `work_v5/` 作反例存档。
- **调优记录**：
  - `work_v2`：限制 `tileLen ≤ cNum/8` 导致分数 41.00 → 36.10，已回滚；
  - `work_v3`：离线重排向量调度——按最小依赖深度分层成组发射、4 路 Cast 成组、TwoProd/TwoSum 与
    sqrt/invstd 并行，f32 缓冲 18 个、half 缓冲 1→4 个，`PipeBarrier<PIPE_V>` 层数约 55→24，
    tiling 中 `UB_BUDGET_BYTES_PER_ELEM` 128→150；提交 Pass 但未提分，已回滚；
  - `work_v4`：在 v3 调度基础上增加「输入 DMA 与标量系数计算重叠」「3 个输出提前写回与 newVar 链重叠」，
    f32 缓冲 21 个（+nOne/tA/tB），提交 Pass 41.64。
- 离线验证：`verify/stub/` 最小头文件 + `g++ -fsyntax-only` 语法自检。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `SyncBatchNormGatherStats_submit/` | 最终提交工程（= `work_v4/`，41.64） |
| `SyncBatchNormGatherStats_submit_bak_3972/` | 旧 v4 备份（39.72 回滚点） |
| `SyncBatchNormGatherStats_submit.zip` | 提交包快照 |
| `work_v2/` ~ `work_v5/` | 实验副本（v2/v3/v5 已回滚；v4 为当前线上最佳） |
| `ref/` | 官方参考实现与 `docs_aclnnSyncBatchNormGatherStats.md` 文档 |
| `template/`、`template.zip` | 平台原始模板 |
| `tree.json`、`verify/` | 参考仓库结构索引；`verify/sim_v3_vs_submit.py` 为 v3/v4 逐位对拍，`verify/stub/` 为桩头文件 |

## 备注

2026-12-24 00:55 起线上为 `work_v4`（41.64）。后续继续优化的方向：进一步减少 `PipeBarrier<PIPE_V>` 依赖链与标量阶段开销；注意任何改动必须保持每元素 fp32 运算顺序完全一致（`verify/sim_v3_vs_submit.py` 逐位对拍）。
