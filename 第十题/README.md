# 第 10 题 · SyncBatchNormGatherStats

| 项 | 内容 |
| :-- | :-- |
| 算子 | SyncBatchNormGatherStats（SyncBatchNorm 的统计量汇聚：all_gather 后求全局 mean / invstd） |
| 状态 | ✅ Pass |
| 分数 | 40.41（2026-12-23 19:02 北京时间线上快照；随最佳用时小幅波动） |
| 线上提交 | `6b2adf68cab5116c9fb8f437`（v4，Pass，2026-12-22T20:36:56Z） |
| 最终源码 | [`SyncBatchNormGatherStats_submit/`](SyncBatchNormGatherStats_submit/) |
| 本地同步 | `SyncBatchNormGatherStats_submit/` 与线上 v4 一致 |
| 提交包 | [`SyncBatchNormGatherStats_submit.zip`](SyncBatchNormGatherStats_submit.zip) |

## 实现思路

- **v4 方案（线上最佳）**：全向量 fp32 计算 + `Axpy` + fp16 网格简化（第二个 `TwoProd`）+ 标量系数。
- **待提交优化 v3（`work_v3/`）**：
  - 离线验证（2026-12-23 晚）：新增 `verify/sim_v3_vs_submit.py`，按 fp32 逐位模拟 v3 与 v4 的运算顺序，2000 组随机（C / count / momentum / eps / 数值范围）**0 差异**；`g++ -std=c++17 -Wall -Wextra -fsyntax-only -I verify/stub -I op_kernel op_kernel/sync_batch_norm_gather_stats.cpp` 通过。
  - **尚未提交**：2026-12-23 19:00 左右通过浏览器尝试提交 v3，平台返回 429“当前账号今日提交次数已达上限（50次），请于北京时间 2026-12-24 00:00 后再提交”。配额恢复后执行：先提交 `work_v3`，若 Pass 且分数 > 当前 40.41 则同步 `submit/`+zip；否则立即重交当前 v4 回滚。
- **调优记录**：
  - `work_v2`：限制 `tileLen ≤ cNum/8` 导致分数 41.00 → 36.10，已回滚；
  - `work_v3`：离线重排向量调度——按最小依赖深度分层成组发射、4 路 Cast 成组、TwoProd/TwoSum 与
    sqrt/invstd 并行，f32 缓冲 18 个、half 缓冲 1→4 个，`PipeBarrier<PIPE_V>` 层数约 55→24，
    tiling 中 `UB_BUDGET_BYTES_PER_ELEM` 128→150；仅调度变化、逐元素语义与旧版一致，**尚未提交**。
- 离线验证：`verify/stub/` 最小头文件 + `g++ -fsyntax-only` 语法自检。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `SyncBatchNormGatherStats_submit/` | 最终提交工程（`op_kernel/sync_batch_norm_gather_stats.h` 为主体） |
| `SyncBatchNormGatherStats_submit.zip` | 提交包快照 |
| `work_v2/`、`work_v3/` | 实验副本（v2 已回滚；v3 为未提交的调度重排，已完成离线验证） |
| `ref/` | 官方参考实现与 `docs_aclnnSyncBatchNormGatherStats.md` 文档 |
| `template/`、`template.zip` | 平台原始模板 |
| `tree.json`、`verify/` | 参考仓库结构索引；`verify/sim_v3_vs_submit.py` 为 v3/v4 逐位对拍，`verify/stub/` 为桩头文件 |

## 备注

`work_v3` 是离线准备好的下一版优化（预期耗时 5.9μs → ~4.8μs）。2026-12-23 19:02 时线上仍为 v4（40.41），当日配额已用尽（平台 429，北京时间 2026-12-24 00:00 重置），待配额恢复后按上节流程提交或回滚。
