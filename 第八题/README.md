# 第 8 题 · QuantUpdateScatter

| 项 | 内容 |
| :-- | :-- |
| 算子 | QuantUpdateScatter（量化参数更新并按索引 scatter 到目标张量） |
| 状态 | ✅ Pass |
| 分数 | **47.69**（2026-12-24 01:07 北京时间，`work_v9`，rank 312） |
| 线上提交 | `6b2bff35cab5116c9f1e4a24`（v9，Pass，2026-12-23T17:04:53Z） |
| 最终源码 | [`QuantUpdateScatter_submit/`](QuantUpdateScatter_submit/) |
| 本地同步 | `QuantUpdateScatter_submit/` = `work_v9/`（已与线上最佳对齐；39.63 旧版备份 `QuantUpdateScatter_submit_bak_3963/` + `.zip`） |
| 提交包 | [`QuantUpdateScatter_submit.zip`](QuantUpdateScatter_submit.zip) |

## 实现思路

- kernel 经多轮迭代到 v7（38.62→线上 39.63）：
  - **多行合批量化**：多个行合并走同一套量化计算，摊薄循环与标量开销；
  - **相邻行合并写出**：目标地址相邻的行合并为连续 DMA 写回；
  - **缓存 tiling**：tiling 参数缓存复用，减少 host/重复计算开销；
  - **向量铺 scale / zero_point**：用向量指令批量填充量化参数。
- **v8（`work_v8`，TLE 反例）**：新增 `ProcessFastPipelined()`（`updNumel_>0 && L_/inner_ 合法 && varNumel<=VAR_TILE` 时启用）：
  - 4 路输入并行预取（var / scale / zp / 首批 updates）+ 首个索引一次突发；
  - `PipeBarrier<PIPE_ALL>` 后 var→var_out 写回与向量量化计算重叠；
  - scale/zp Cast 成 fp32，`(L&7)==0` 时用 `Muls(..., 1.0f, ...)` 周期铺满；
  - 分批 Cast/FMul|Div/Add/Mins/Maxs/Cast → 合并段 `StoreOut`。
  - 线上结果：可见 5/5 Pass 且用时明显下降，但隐藏 45 例 **Time Limit Exceeded**，整体 TLE。
  - 定位：`SetFlag/WaitFlag<HardEvent::V_MTE3>(EVENT_ID0)` 在该路径上不稳定（换成 `PipeBarrier<PIPE_ALL>` 即通过；第 10 题同款事件写法正常，原因未完全定位，记为禁忌写法）。
- **v9（线上，47.69）**：基于 v8，仅把 `ProcessFastPipelined()` 中的 `SetFlag/WaitFlag<HardEvent::V_MTE3>` 换成 `PipeBarrier<PIPE_ALL>()`，其余并行预取全部保留。
  - 可见用时 5.74/6.05/6.21/5.80/6.68（v7 39.63）→ **4.957/5.187/5.370/5.147/5.703**，精度 100% Pass，50/50 用例通过；分数 39.63 → **47.69**（+8.06）。
- 离线验证：`verify/sim.py` 逐用例模拟 kernel 逻辑并与参考实现对拍；`verify/stub/` 提供桩头文件做语法自检。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `QuantUpdateScatter_submit/` | 最终提交工程（对应 `work_v9`，与线上一致，47.69） |
| `QuantUpdateScatter_submit_bak_3963/` | 旧版备份（39.63 回滚点），`_bak_3963.zip` 为对应提交包 |
| `work_v8/` | 流水线预取版（V_MTE3 事件，隐藏 TLE 反例存档） |
| `work_v9/` | 当前最高分版（V_MTE3 改 PIPE_ALL，Pass 47.69） |
| `work_v10/` | `MTE2_V`/`MTE3_V` 事件流水候选（语法与 120 例对拍通过，按用户指令**未提交**，仅存档） |
| `code/` | 平台初始模板工程 |
| `verify/sim.py`、`verify/stub/` | 离线对拍脚本与桩头文件 |
| `template.zip` | 模板压缩包 |

## 备注

本题线上保持 `work_v9` 最高分版本；2026-12-24 11:37 起不再提交新实验，`work_v10` 仅作离线存档。
