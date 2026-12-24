# 第 9 题 · StridedSliceGrad

| 项 | 内容 |
| :-- | :-- |
| 算子 | StridedSliceGrad（`StridedSlice` 反向：按 begin/end/strides 把上游梯度散射回输入形状） |
| 状态 | ✅ Pass |
| 分数 | **39.15**（2026-12-24 北京时间，`work_v10`） |
| 线上提交 | `6b2c0983cab5116c9f370404`（ID 2157183，`work_v10`，Pass 50/50，2026-12-23T17:48Z；可见 6.513/5.443/4.987/5.460/5.280） |
| 历史提交 | `6b2c0759cab5116c9f321122`（`work_v9`，38.78，2026-12-23T17:43Z） |
| 最终源码 | [`StridedSliceGrad_submit/`](StridedSliceGrad_submit/) |
| 本地同步 | `StridedSliceGrad_submit/` = `work_v10/`（备份：`_bak_3878/` = v9 38.78、`_bak_3870/` = v8 38.70、`_bak_3613/` = v5 36.13、`_bak_3401/` = v4 34.01） |
| 提交包 | [`StridedSliceGrad_submit.zip`](StridedSliceGrad_submit.zip) |

## 实现思路

- **`work_v11` 反例（Pass 38.82，已回滚）**：`TILE_BYTES` 继续加大到 94208（2×92KB + 1KB = 189440B），可见用时 6.617/5.637/5.197/5.780/5.530 全面变慢，分数 39.15 → 38.82（−0.33）；已重交 `work_v10` 回滚。结论：90112 是本题 UB 分块的最优点，继续加大只会增加清零/搬运粒度与缓存压力。
- **`work_v10`（当前线上最佳，39.15）**：仅把 `TILE_BYTES` 从 65536 提到 90112（2×88KB 数据缓冲 + 1KB `specBuf` < 192KB UB），使同批 dy 预取与 `dyNumel ≤ tileElems_` 的 UB 直写快路径覆盖更大用例、并减少大 shape 的 ZeroOutput/CopyRange 分块轮数；可见用时 6.513/5.443/4.987/5.460/5.280（v9 为 6.750/5.697/5.213/5.737/5.504），38.78 → **39.15**（+0.37，50/50 通过）。
- **`work_v9`（38.78，已并入 submit 后被 v10 覆盖）**：在 v8 基础上把步长散点分支的逐元素两次 `PipeBarrier<PIPE_ALL>` 换成 `dyBuf_/yBuf_` 双缓冲 + `MTE2_MTE3/MTE3_MTE2` 事件流水（与 `CopyRangeBuffered` 同款）；可见用时 6.750/5.697/5.213/5.737/5.504，分数 38.78（较 v8 38.70 微增，时间差异主要受平台负载影响，步长分支对可见点无影响）。
- **`work_v8`（38.70，已并入 submit）**：在 v5 基础上把整块 `dy`（当 `dyNumel ≤ tileElems`）与 4 路规格 DMA 同批 MTE2 预取到 `dyBuf_`（与标量 dense spec 解析重叠）；清零 DMA 改为 `SetFlag<MTE3_S>(EVENT_ID0)` 不阻塞，待 dense spec 解析完、散射写 y 前再 `WaitFlag`（清零写回与标量解析重叠）；`CopyRangeBuffered` 增加 UB 快路径：`srcOff` 32B 对齐时直接从 `dyBuf_` 的 32B 对齐偏移 `DataCopyPad` 写出到 y（省掉临界路径上一次 GM 读）；`K==0` 路径也直接用预取的 dy。可见用时 7.444/6.257/5.883/6.500/5.923 → 7.097/5.930/5.407/5.947/5.657（v5，36.13）→ **6.553/5.560/5.027/5.527/5.147**（v8，38.70，+2.57，50/50 通过）。
- **`work_v5`（36.13，已并入 submit）**：在 submit 基础上仅把 4 路规格张量（shape/begin/end/strides）的标量 `GetValue` 循环改为 4 条并行 `DataCopyPad` 预取到 `specBuf_`（1024B），`PipeBarrier<PIPE_ALL>` 后从 UB 标量读取解析。可见用时 7.444/6.257/5.883/6.500/5.923 → **7.097/5.930/5.407/5.947/5.657**，分数 34.01 → **36.13**（+2.12）。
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
| `StridedSliceGrad_submit_bak_3878/`、`.zip` | v9 备份（38.78 回滚点） |
| `StridedSliceGrad_submit_bak_3870/`、`.zip` | v8 备份（38.70 回滚点） |
| `StridedSliceGrad_submit_bak_3613/`、`.zip` | v5 备份（36.13 回滚点） |
| `StridedSliceGrad_submit_bak_3401/`、`.zip` | v4 备份（34.01 回滚点） |
| `work_v2/` | 多核实验副本（更慢，已回滚） |
| `work_v5/` | 规格张量并行 DMA 预取（36.13） |
| `work_v6/` | 步长散点 dyBuf_/yBuf_ 双缓冲事件流水候选（未提交） |
| `work_v7/` | work_v5 + 清零 DMA 与 dense spec 标量解析重叠（MTE3_S 令牌延后等待） |
| `work_v8/` | v5 + dy 整块预取 + UB 直接写出（38.70） |
| `work_v9/` | v8 + 步长散点事件流水（38.78，备份于 `_bak_3878/`） |
| `work_v10/` | = 当前 submit（v9 + `TILE_BYTES=90112`，39.15） |
| `work_v11/` | `TILE_BYTES=94208` 反例（Pass 38.82，未提分已回滚） |
| `code/` | 平台初始模板 |
| `ref/` | TensorFlow `StridedSliceGrad` 参考实现（`tf_strided_slice_op*.cc` 等）及算子索引 json |
| `verify/sim.py`、`verify/stub/` 等 | 离线对拍与语法自检 |
| `template.zip` | 模板压缩包 |

## 备注

时间下限约为 kernel 启动固定开销（榜首 ≈3.3μs），后续主要靠减少指令、屏障与标量循环逼近。
