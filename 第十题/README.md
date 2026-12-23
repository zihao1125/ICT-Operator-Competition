# 第 10 题 · SyncBatchNormGatherStats

| 项 | 内容 |
| :-- | :-- |
| 算子 | SyncBatchNormGatherStats（SyncBatchNorm 的统计量汇聚：all_gather 后求全局 mean / invstd） |
| 状态 | ✅ Pass |
| 分数 | 40.48（线上最佳快照） |
| 最终源码 | [`SyncBatchNormGatherStats_submit/`](SyncBatchNormGatherStats_submit/) |
| 提交包 | [`SyncBatchNormGatherStats_submit.zip`](SyncBatchNormGatherStats_submit.zip) |

## 实现思路

- **v4 方案（线上最佳）**：全向量 fp32 计算 + `Axpy` + fp16 网格简化（第二个 `TwoProd`）+ 标量系数。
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
| `work_v2/`、`work_v3/` | 实验副本（v2 已回滚；v3 为未提交的调度重排） |
| `ref/` | 官方参考实现与 `docs_aclnnSyncBatchNormGatherStats.md` 文档 |
| `template/`、`template.zip` | 平台原始模板 |
| `tree.json`、`verify/` | 参考仓库结构索引、桩头文件 |

## 备注

`work_v3` 是离线准备好的下一版优化（预期耗时 5.9μs → ~4.8μs），因用户决定保留当前最高分而未提交。
