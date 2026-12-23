# 华为 ICT 算子赛 · Ascend C 算子实现归档

本仓库归档了 **华为 ICT 算子赛（CANN Judge 在线判题）** 全部 10 道赛题的代码、实现说明、离线验证脚本与迭代记录。

- **赛事平台**：CANN Judge（[cannjudge.cn](https://cannjudge.cn/public/ictcompetition)），在线编写 / 提交算子工程并判题
- **软硬件环境**：昇腾 Ascend 910B，CANN 9.0.0 / 9.1.0，Ascend C 算子工程（`op_host` tiling + `op_kernel` kernel）
- **判题方式**：编译构建后在 NPU 上跑测试点，按 dtype 比较数值精度（fp32 `1e-4` / fp16 `1e-3` / 整型精确），结合运行时间计分
- **归档时间**：2026-12-23

## 成绩快照

> 以下为 2026-12-24 01:07（北京时间）记录的线上状态，不是最终榜单。加权总分 **820.81**，排名 427 / 1009（分数会随各题最佳用时更新而小幅波动）。

| 题号 | 算子 | 状态 | 分数 | 本仓源码目录 |
| :--: | :--- | :--: | :---: | :--- |
| 1 | ConcatD | ✅ Pass | 46.90 | [`第一题/`](第一题/README.md) |
| 2 | ConfusionTransposeD | ✅ Pass | 38.41 | [`第二题/`](第二题/README.md)（归档通过版本 #2091098，与线上最新一致） |
| 3 | CTCLossV2 | ✅ Pass | 26.66 | [`第三题/`](第三题/README.md)（归档通过版本 #2091520，与线上最新一致） |
| 4 | LayerNormV3 | ✅ Pass | 33.57 | [`第四题/`](第四题/README.md)（线上最新 33.57 由队友 ltzrq1220 提交；归档通过版本 #2098454 为 33.46） |
| 5 | MultilabelMarginLoss | ✅ Pass | 26.84 | [`第五题/`](第五题/README.md)（`work_v12` 合并屏障；v11 备份在 `MultilabelMarginLoss_submit_v11/`） |
| 6 | PadV3Grad | ✅ Pass | 23.86 | [`第六题/`](第六题/README.md)（`work_v6` 向量 Cast half/bf16 回滚重交；`work_v7` 未提分已回滚，同版本历史最高 23.91） |
| 7 | PReluGradUpdate | ✅ Pass | 54.59 | 队友提交，本工作区无源码 |
| 8 | QuantUpdateScatter | ✅ Pass | 39.63 | [`第八题/`](第八题/README.md) |
| 9 | StridedSliceGrad | ✅ Pass | 34.01 | [`第九题/`](第九题/README.md) |
| 10 | SyncBatchNormGatherStats | ✅ Pass | 41.64 | [`第十题/`](第十题/README.md)（`work_v4` DMA/输出提前写） |

说明：平台按「每题取最新一次提交」计分；第 2/3/4/7 题由队友提交，**不要动**（第 2/3 题源码已归档且与线上最新一致；第 4 题线上最新源码不可见；第 7 题无源码）。第 4 题线上最新为队友 `ltzrq1220` 于 2026-12-23T07:25:37Z 提交的 Pass 33.57（id `6b2b7771cab5116c9fcd06f7`，可见用时 6.373/6.294/9.097/6.274/9.280 μs）；本仓库已归档队友提供的通过版本 [LayerNormV3 #2098454](第四题/results/2098454.md)（2026-12-21，33.46，源码在 `第四题/LayerNormV3_submit/`）、原 WA 工程 [`work_wa_53d4e14/`](第四题/work_wa_53d4e14/) 与 `work_p4*` 诊断版本，本次归档未重新提交评测。第 5、6 题的本地 `submit/` 已分别与线上最佳 `work_v12`（26.84，id `6b2bfebfcab5116c9f1d1ca6`）、`work_v6` 回滚重交（23.86，id `6b2bfe02cab5116c9f1b4eb1`）对齐。

2026-12-24 01:03（北京时间）本轮提交记录：第 5 题 `work_v12`（把 mean/sum 的标量 y 写回并入最后一批 `BatchCopyOut`，合并一次屏障）Pass **26.84**（ID 2156405，可见用时 6.15/5.85/7.43/6.74/8.30 μs），高于 26.71 → 已同步 `MultilabelMarginLoss_submit/`、`.zip` 与文档；第 6 题 `work_v7`（首 tile `Duplicate` 提前到 `LoadPaddings` 并行、省一次 `PIPE_ALL`）Pass **23.88**（ID 2156304，用时 6.647/6.797/6.597/6.477/6.173 μs），未超过 23.91 → 按规则重交 `PadV3Grad_submit`（= `work_v6/`）回滚，回滚后 Pass **23.86**（ID 2156353，用时 6.634/6.720/6.624/6.534/6.044 μs，分数随各题最佳用时基准更新有细微波动）；`work_v7/` 留作反例存档，`submit/` 仍为 `work_v6/`。

## 目录约定

每道题一个顶层目录（`第一题/` … `第十题/`），内部结构基本统一：

```
第X题/
├── README.md                     # 本题说明：状态、方案、目录导航、踩坑
├── <算子>_submit/                # 【最终版本】与线上提交一致的完整 CANN 算子工程
├── <算子>_submit.zip             # 提交包快照
├── <算子>_submit_v1/、_E/ …      # 历史备份 / 精度最优快照（视题目而定）
├── code/                         # 平台下发的初始模板工程
├── work_*/                       # 各轮优化实验副本（非最终版，不保证正确）
├── verify/                       # 离线自查：Python 逐行模拟 kernel 逻辑、驱动、桩头文件
├── ref/                          # 官方参考实现 / 文档资料镜像
├── 实现说明.md / 优化记录_v2.md   # 设计说明与迭代记录
└── 在线粘贴清单.md               # 在线提交时实际替换的源文件全文
```

CANN 算子工程内部结构：

- `op_host/`：算子定义（`_def.cpp`）、shape 推导（`_infershape.cpp`）、tiling 计算（`_tiling.cpp`）
- `op_kernel/`：kernel 实现（`.cpp` 入口 + `.h` 主体 + tiling data 头文件）
- `examples/`：单算子调用示例与 `run.sh`
- `samples/`：首个测试点输入与 `reference.py` 参考实现
- `tests/ut/`：本地单元测试（fixture 需按题目语义自行补充）

## 构建与调测

```bash
source /path/to/cann/set_env.sh     # CANN 9.0.0 或 9.1.0

bash build.sh -j4                   # 仅构建 RUN 包
DEVICE_ID=0 bash build.sh -j4 -e    # 构建并运行首个测试点，与参考实现比对
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include \
GTEST_SOURCE_DIR=/path/to/googletest \
bash build.sh -j4 -u                # 本地 UT（需本地 GoogleTest 1.14.0、nlohmann/json 3.11.3 源码）
```

离线自查（无需 NPU）：

```bash
python verify/sim*.py               # 纯 Python 镜像 kernel 逻辑，随机 + 边界用例对拍
g++ -std=c++17 -Wall -Wextra -fsyntax-only -I verify/stub -I op_kernel op_kernel/*.cpp
```

## 共性问题与经验

- **多核不一定更快**：910B 判题环境下多核 `blockDim` 需谨慎，第 1 题无条件 4 核触发 ACL 507035 / Runtime Error，第 9 题多核后反而更慢；多数题目最终保持单核，仅在 `reduction=none` 等按行独立场景条件启用多核。
- **以官方参考实现为准**：后续题目均先按官方参考实现的单核思路跑通，再做向量化 / 流水 / 多核优化。
- **向量化有边界**：第 5 题、第 8 题的向量化尝试出现过 WA / Runtime Error，最终以标量直算 + 索引复用稳定提分。
- **提交即消耗配额**：每日 50 次提交，迭代采用「先离线验证，再提交，变慢即回滚」策略；本地保留全部实验副本作为存档。
- **Ascend C 语法坑**：kernel 侧 `ListTensorDesc::GetDataPtr` 非 `const`；aicore 禁止 `float` 与 `unsigned int` 直接 `static_cast`。

## 提分与回滚纪律

本仓库的迭代遵循「**只保留最高分版本，不进反退就回滚**」：平台按每题最新一次提交计分，因此

- 任何优化先在 `work_vN/` 离线验证（`verify/` 对拍 + 语法自检）后再提交；
- 结果 **Pass 且分数高于最高分** → 同步进 `<算子>_submit/`、更新 zip 与本 README 成绩表；
- 结果 **Pass 但未提分，或 WA / 编译错误 / 运行错误** → 立即重新提交最高分版本回滚，确保分数恢复；
- 配额或冷却期无法立刻回滚时先记为「待回滚」，配额恢复后第一件事回滚，期间不再提交新版本；
- 所有 `work_*` 实验与失败版本保留为存档，不覆盖 `submit/`，不使用 force push / reset 丢弃历史。

- **2026-12-24 00:25 状态（配额重置后的第一轮）**：
  - 第 10 题 `work_v3` 午夜自动提交 Pass 38.79（低于基准 40.39），已自动重交 submit（v4）回滚为 Pass 39.72。
  - 第 6 题 `work_v5` Pass，22.69（原 21.64，可见用时 6.98/8.83/7.29/9.04/6.42 → 6.61/8.58/6.69/8.55/6.17），已同步 submit/zip。
  - 第 5 题 `work_v11` Pass（隐藏 45 例无异常），26.71（原 24.09，用时 8.03/7.71/9.26/8.52/10.97 → 6.38/6.04/7.52/6.80/8.28）；v9 隐藏 WA 根因是 `RowLoss` 原地堆排序后才写 is_target，v10/v11 已在排序前写出，已同步 submit/zip。
  - 第 9 题 `work_v3`（规格张量并行 DMA 预取 + 清零写与散射写重叠）判题整体 Wrong Answer（可见 tc2 precision_ratio 0.90625），已立即重交 submit 回滚，恢复 Pass 34.01。
  - 第 8 题 `work_v8`（并行预取 + V_MTE3 事件流水）可见用时大降至 4.83–5.31 但整体 Time Limit Exceeded（隐藏用例挂死），已立即重交 submit 回滚，恢复 Pass 39.63；保守版 `work_v9` 待验证。
  - 第 6 题 `work_v6` Pass，23.91（原 22.69，可见用时 6.61/8.58/6.69/8.55/6.17 → 6.68/6.83/6.84/6.70/6.35），已同步 submit/zip。
  - 第 10 题 `work_v4` Pass，41.64（原 39.72，可见用时 6.13/5.85/5.78/6.00/5.93 → 5.98/5.71/5.67/5.60/5.69）：输入 DMA 与标量系数计算重叠、3 个输出提前写回与 newVar Dekker 链重叠、Cast 成组；已同步 submit/zip。
  - 第 1 题 `work_v1`（手动双缓冲 MTE2_MTE3/MTE3_MTE2 事件流水 + 寻址缓存，离线 9248 例对拍通过）已离线备好待提交。
  - 当日配额已用 10/50，加权总分 827.07，排名约 426/1009；目标冲击前 60（前 50 门槛约 1452 分）。

## 版权与参考

各题 `ref/`、`参考资料_*` 下的内容来自 CANN / TensorFlow 等开源项目的官方实现或公开文档，版权归原项目所有，仅作学习参考；其余为本团队参赛代码。
