# 第 4 题 · LayerNormV3

| 项 | 内容 |
| :-- | :-- |
| 算子 | LayerNormV3（支持 fp16 / bf16 / fp32，多 axis 归约，mean/rstd 计算与仿射变换） |
| 归档通过版本 | ✅ Pass · [#2098454](results/2098454.md) · 2026-12-21 |
| 历史成绩 | 12 月 21 日通过版本为 33.46 分。12 月 23 日团队快照为 WA、0 分 |
| 通过工程 | [`LayerNormV3_submit/`](LayerNormV3_submit/) · [源码包](LayerNormV3_submit.zip) |
| 早期调试快照 | [`LayerNormV3_submit_E/`](LayerNormV3_submit_E/)（即 `work_p4E`） |

## 通过版本

归一化按输入精度处理舍入，混合精度模式根据输出描述选择均值和逆标准差的写回类型。公开测试点 5/5 通过，另完成 73 组 CPU 仿真。详见[数据类型、构建与复验说明](LayerNormV3_submit/README.md)。

## 早期 WA 版本的排查记录

线上失败集中在 **bf16 第 3 个可见测试点（192 元素，容差 1e-3）**，`precision_ratio` 最高仅 **0.849（163/192）**。

- 系统排查了 ~25 个诊断版本（`work_p4A` ~ `work_p4W`），覆盖：mean/var 累加精度、归约次序
  （seq / tree / split / rev）、各阶段是否舍入到 bf16、rstd 的 6 种实现、y 的 7 种计算顺序、
  `E[x²]-mean²` 等公式变体。
- 最佳 `work_p4E`：bf16 顺序累加 mean/var、`d = RoundT(x-mean)`、`val = RoundT((d*rstd)*g+b)`、
  `rstd = RoundT(1 / RoundT(t*r))`。
- 实测平台自带的 `samples/reference.py` 与本地 bf16 逐步舍入模型逐位一致（192/192），但线上同样只过
  130/192。当时推测和内置 TBE 核的舍入顺序有关，具体原因尚未确认。
- 已排除：纯 fp32 累加（通过数更低，74/192）、方差内不舍入、y 逐步舍入等。bf16 路径确定无误（fp16 路径改动不影响该测试点）。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `LayerNormV3_submit/` | 通过版本 #2098454 |
| [`work_wa_53d4e14/`](work_wa_53d4e14/) | 原提交目录的完整 WA 快照 |
| `LayerNormV3_submit_E/` | 早期实验中的精度最优版本（= `work_p4E`，163/192） |
| `LayerNormV3_submit_fp32/` | fp32 版本实验 |
| `work_p4A/` ~ `work_p4W/` | 25 个 bf16 舍入语义诊断版本 |
| `code/` | 平台初始模板 |
| `verify/fit*.py`、`variants.py`、`sim.py`、`probe_bf16.py` | 组合搜索 / 指纹拟合 / 精度分析脚本 |
| `verify/refsrc/`、`verify/stub/` | 参考源码与桩头文件 |
| `template.zip` | 模板压缩包 |
