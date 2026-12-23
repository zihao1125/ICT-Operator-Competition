# 第 8 题 · QuantUpdateScatter

| 项 | 内容 |
| :-- | :-- |
| 算子 | QuantUpdateScatter（量化参数更新并按索引 scatter 到目标张量） |
| 状态 | ✅ Pass |
| 分数 | 38.62（2026-12-23 19:02 线上快照；由初始 19.43 提升） |
| 线上提交 | `6b28939c85ad43bbe02f27ba`（v7，Pass，2026-12-21T02:49:00Z） |
| 最终源码 | [`QuantUpdateScatter_submit/`](QuantUpdateScatter_submit/) |
| 本地同步 | `QuantUpdateScatter_submit/` 与线上最新提交一致 |
| 提交包 | [`QuantUpdateScatter_submit.zip`](QuantUpdateScatter_submit.zip) |

## 实现思路

- kernel 经多轮迭代到 v7，核心优化：
  - **多行合批量化**：多个行合并走同一套量化计算，摊薄循环与标量开销；
  - **相邻行合并写出**：目标地址相邻的行合并为连续 DMA 写回；
  - **缓存 tiling**：tiling 参数缓存复用，减少 host/重复计算开销；
  - **向量铺 scale / zero_point**：用向量指令批量填充量化参数。
- 离线验证：`verify/sim.py` 逐用例模拟 kernel 逻辑并与参考实现对拍；`verify/stub/` 提供桩头文件做语法自检。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `QuantUpdateScatter_submit/` | 最终提交工程（`op_kernel/quant_update_scatter.h` 为 kernel 主体） |
| `QuantUpdateScatter_submit.zip` | 提交包快照 |
| `code/` | 平台初始模板工程 |
| `verify/sim.py`、`verify/stub/` | 离线对拍脚本与桩头文件 |
| `template.zip` | 模板压缩包 |

## 备注

本题仅保留最终版与模板，没有中间实验目录。
