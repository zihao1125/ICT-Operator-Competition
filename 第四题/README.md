# 第 4 题 · LayerNormV3

| 项 | 内容 |
| :-- | :-- |
| 算子 | LayerNormV3（支持 fp16 / bf16 / fp32，多 axis 归约，mean/rstd 计算与仿射变换） |
| 状态 | ❌ Wrong Answer（未通过） |
| 分数 | 0 |
| 线上最新快照 | [`LayerNormV3_submit/`](LayerNormV3_submit/)（WA 草稿） |
| 精度最好快照 | [`LayerNormV3_submit_E/`](LayerNormV3_submit_E/)（即 `work_p4E`） |

## 问题定位

线上失败集中在 **bf16 第 3 个可见测试点（192 元素，容差 1e-3）**，`precision_ratio` 最高仅 **0.849（163/192）**。

- 系统排查了 ~25 个诊断版本（`work_p4A` ~ `work_p4W`），覆盖：mean/var 累加精度、归约次序
  （seq / tree / split / rev）、各阶段是否舍入到 bf16、rstd 的 6 种实现、y 的 7 种计算顺序、
  `E[x²]-mean²` 等公式变体。
- 最佳 `work_p4E`：bf16 顺序累加 mean/var、`d = RoundT(x-mean)`、`val = RoundT((d*rstd)*g+b)`、
  `rstd = RoundT(1 / RoundT(t*r))`。
- 实测平台自带的 `samples/reference.py` 与本地 bf16 逐步舍入模型逐位一致（192/192），但线上同样只过
  130/192 ⇒ **线上 golden 来自内置 TBE 核，而非 `reference.py`**；其归约次序 / 中间舍入无法在本地完全复现。
- 已排除：纯 fp32 累加（通过数更低，74/192）、方差内不舍入、y 逐步舍入等。bf16 路径确定无误（fp16 路径改动不影响该测试点）。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `LayerNormV3_submit/` | 线上最新草稿（WA，非可回滚的 Pass 备份） |
| `LayerNormV3_submit_E/` | 精度最优版本（= `work_p4E`，163/192） |
| `LayerNormV3_submit_fp32/` | fp32 版本实验 |
| `work_p4A/` ~ `work_p4W/` | 25 个 bf16 舍入语义诊断版本 |
| `code/` | 平台初始模板 |
| `verify/fit*.py`、`variants.py`、`sim.py`、`probe_bf16.py` | 组合搜索 / 指纹拟合 / 精度分析脚本 |
| `verify/refsrc/`、`verify/stub/` | 参考源码与桩头文件 |
| `template.zip` | 模板压缩包 |

## 备注

本题是 10 题中唯一没有拿到分数的题目（p4 线上 0 分）。本地结论与实验数据全部保留在上面的诊断版本与
`verify/` 脚本中，供后续参考。
