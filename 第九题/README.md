# 第 9 题 · StridedSliceGrad

| 项 | 内容 |
| :-- | :-- |
| 算子 | StridedSliceGrad（`StridedSlice` 反向：按 begin/end/strides 把上游梯度散射回输入形状） |
| 状态 | ✅ Pass |
| 分数 | **36.13**（2026-12-24 01:29 北京时间，`work_v5`） |
| 线上提交 | `6b2c024bcab5116c9f25dc64`（`work_v5`，Pass，2026-12-23T17:18:03Z） |
| 最终源码 | [`StridedSliceGrad_submit/`](StridedSliceGrad_submit/) |
| 本地同步 | `StridedSliceGrad_submit/` = `work_v5/`（旧 34.01 版本备份在 `StridedSliceGrad_submit_bak_3401/`） |
| 提交包 | [`StridedSliceGrad_submit.zip`](StridedSliceGrad_submit.zip) |

## 实现思路

- **`work_v5`（当前线上最佳，36.13）**：在 submit 基础上仅把 4 路规格张量（shape/begin/end/strides）的标量 `GetValue` 循环改为 4 条并行 `DataCopyPad` 预取到 `specBuf_`（1024B），`PipeBarrier<PIPE_ALL>` 后从 UB 标量读取解析。可见用时 7.444/6.257/5.883/6.500/5.923 → **7.097/5.930/5.407/5.947/5.657**，分数 34.01 → **36.13**（+2.12）。
- **`work_v3` 反例（WA，已回滚）**：规格 DMA 预取 + 去 ZeroOutput 末尾屏障 + CopyRange 单缓冲；可见 tc2 precision_ratio 0.90625、其余 Pass，整体 Wrong Answer（说明清零写与散射写必须严格有序）。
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
| `StridedSliceGrad_submit_bak_3401/`、`.zip` | v4 回滚点备份（34.01） |
| `work_v2/` | 多核实验副本（更慢，已回滚） |
| `work_v5/` | 规格张量并行 DMA 预取候选（= 当前 submit，36.13） |
| `work_v6/` | 步长散点 dyBuf_/yBuf_ 双缓冲事件流水候选（未提交） |
| `work_v7/` | work_v5 + 清零 DMA 与 dense spec 标量解析重叠（MTE3_S 令牌延后等待，语法通过，未提交） |
| `code/` | 平台初始模板 |
| `ref/` | TensorFlow `StridedSliceGrad` 参考实现（`tf_strided_slice_op*.cc` 等）及算子索引 json |
| `verify/sim.py`、`verify/stub/` 等 | 离线对拍与语法自检 |
| `template.zip` | 模板压缩包 |

## 备注

时间下限约为 kernel 启动固定开销（榜首 ≈3.3μs），后续主要靠减少指令、屏障与标量循环逼近。
