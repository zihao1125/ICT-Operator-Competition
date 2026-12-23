# 第 1 题 · ConcatD（problem_2322）

| 项 | 内容 |
| :-- | :-- |
| 算子 | ConcatD：沿 `concat_dim` 拼接任意个 ND 张量（动态输入个数 N） |
| 线上提交 | `6b2ad6accab5116c9faba093`（Pass，2026-12-22T19:59:40Z） |
| 状态 | ✅ Pass（5/5 可见 + 45 隐藏测试点） |
| 分数 | 49.01（本仓最佳） |
| 最终源码 | [`ConcatD_submit/`](ConcatD_submit/) |
| 本地同步 | `ConcatD_submit/` 的 op_host/op_kernel 与线上最新提交一致 |
| 提交包 | [`ConcatD_submit.zip`](ConcatD_submit.zip) |

## 实现思路

- **纯 DMA 搬运**，不做任何数值变换，保证 bit 级精确（fp32/fp16/int 全过）。
- **行拷贝模型**：把 concat 轴之前的维度合并为 `outer`，之后的维度合并为 `innerTail`，
  `inputRowBytes[i] = shape[i][axis] * innerTail * dtypeSize`，`outputRowBytes = Σ inputRowBytes[i]`，
  第 i 个输入第 o 行在输出中的偏移为 `o * outputRowBytes + prefix[i]`。
  整个算子化为 `outer × N` 个连续内存块搬运任务，全部由 `DataCopy` / `DataCopyPad` 完成。
- **DMA 合并**：同一输入连续多行合并为一条 `DataCopyPad`（`blockCount=rows, dstStride=gap`）；
  单行超 UB 时切段；全 32B 对齐走 `DataCopy` 快路径。
- **流水**：`TQueBind` 两级缓冲重叠 MTE2 / MTE3。
- **多核**：按线性字节游标均分（i-major 分区，每字节只被一个核写）。但判题环境中无条件多核会触发
  ACL 507035 / Runtime Error，最终线上版本采用稳定路径计分。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `ConcatD_submit/` | 最终提交工程（改动集中在 `op_kernel/{concat_d.h, concat_d.cpp, concat_d_tiling_data.h}`、`op_host/{concat_d_tiling.cpp, concat_d_infershape.cpp}`） |
| `在线粘贴清单.md` | 在线提交时实际替换的 5 个文件全文（v4 · 已 Pass 版） |
| `ConcatD_problem_2322_template/` | 平台原始模板工程 |
| `work_mc/`、`work_mc2/` | 多核优化实验（未采用，触发运行期错误或掉分） |
| `verify/simulate_concat_d.py` | 纯 Python 逐行模拟 kernel 寻址，9248 组用例对拍 + 严格分区校验 |
| `verify/stub/` | 最小 Ascend 桩头文件，`g++ -fsyntax-only` 语法自检 |
| `参考资料_cann官方concat_d/` | CANN 官方 ConcatD 实现参考 |
| `要求1.png`、`要求2.png` | 题目要求截图 |

## 踩坑记录

1. `ListTensorDesc::GetDataPtr` 不是 `const` 成员，调用它的 `InputAddr()` 不能声明为 `const`。
2. 多核 `blockDim` 按 `GetCoreNumAiv()` 给（最高 48）在 910B 上跑大 shape 会运行期错误；官方参考实现为
   单核 `BLOCK_DIM = 1`。固定单核后整体 Pass。
3. 判题环境多核需按工作量条件启用，且不要使用 `SyncAll`。
