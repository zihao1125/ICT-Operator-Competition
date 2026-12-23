# 第 9 题 · StridedSliceGrad

| 项 | 内容 |
| :-- | :-- |
| 算子 | StridedSliceGrad（`StridedSlice` 反向：按 begin/end/strides 把上游梯度散射回输入形状） |
| 状态 | ✅ Pass |
| 分数 | 34.21（2026-12-23 19:02 线上快照） |
| 线上提交 | `6b2b1a9bcab5116c9f087164`（v4 回滚版，Pass，2026-12-23T00:49:31Z） |
| 最终源码 | [`StridedSliceGrad_submit/`](StridedSliceGrad_submit/) |
| 本地同步 | `StridedSliceGrad_submit/` 与线上最新提交一致 |
| 提交包 | [`StridedSliceGrad_submit.zip`](StridedSliceGrad_submit.zip) |

## 实现思路

- **单核实现**（多核实验更慢，已回滚）：
  - `ZeroOutput` 批量清零输出；
  - 双缓冲 `CopyRangeBuffered` 分块搬运，重叠 MTE2/MTE3；
  - 相邻连续行合并为一次 DMA，减少零碎拷贝。
- **多核实验 `work_v2`**：按输出 y 的线性区间做无同步多核（8 核上限、边界 32B 对齐），
  虽然 Pass 但可见用时从 7.25/6.30/5.75/6.57/6.05 变为 8.51/7.89/7.37/7.72/8.29，
  分数 33.89 → 29.31，随即回滚。结论：本题可见 shape 输出元素数很小（如 y=240），多核只增加启动/调度开销，
  且每核重复解析 dense spec。
- **离线验证**：`verify/sim.py` 镜像 kernel 逻辑对拍；`verify/stub/` + `verify/ascendc` 等最小头文件做语法自检。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `StridedSliceGrad_submit/` | 最终提交工程（`op_kernel/strided_slice_grad.h` 为 kernel 主体） |
| `StridedSliceGrad_submit.zip` | 提交包快照 |
| `work_v2/` | 多核实验副本（更慢，已回滚） |
| `code/` | 平台初始模板 |
| `ref/` | TensorFlow `StridedSliceGrad` 参考实现（`tf_strided_slice_op*.cc` 等）及算子索引 json |
| `verify/sim.py`、`verify/stub/` 等 | 离线对拍与语法自检 |
| `template.zip` | 模板压缩包 |

## 备注

时间下限约为 kernel 启动固定开销（榜首 ≈3.3μs），后续主要靠减少指令、屏障与标量循环逼近。
