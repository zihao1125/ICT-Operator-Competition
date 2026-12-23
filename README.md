# 华为 ICT 算子赛 · Ascend C 算子实现归档

本仓库归档了 **华为 ICT 算子赛（CANN Judge 在线判题）** 全部 10 道赛题的代码、实现说明、离线验证脚本与迭代记录。

- **赛事平台**：CANN Judge（[cannjudge.cn](https://cannjudge.cn/public/ictcompetition)），在线编写 / 提交算子工程并判题
- **软硬件环境**：昇腾 Ascend 910B，CANN 9.0.0 / 9.1.0，Ascend C 算子工程（`op_host` tiling + `op_kernel` kernel）
- **判题方式**：编译构建后在 NPU 上跑测试点，按 dtype 比较数值精度（fp32 `1e-4` / fp16 `1e-3` / 整型精确），结合运行时间计分
- **归档时间**：2026-12-23

## 成绩快照

> 以下为 2026-12-24 01:47（北京时间）记录的线上状态，不是最终榜单。加权总分 **852.32**，排名 398 / 1009（分数会随各题最佳用时更新而小幅波动）。

| 题号 | 算子 | 状态 | 分数 | 本仓源码目录 |
| :--: | :--- | :--: | :---: | :--- |
| 1 | ConcatD | ✅ Pass | 46.90（最高 49.01，波动） | [`第一题/`](第一题/README.md)（`work_v1` Pass 47.69 未提分已回滚） |
| 2 | ConfusionTransposeD | ✅ Pass | 38.41 | [`第二题/`](第二题/README.md)（归档通过版本 #2091098，与线上最新一致） |
| 3 | CTCLossV2 | ✅ Pass | 26.65 | [`第三题/`](第三题/README.md)（归档通过版本 #2091520，与线上最新一致） |
| 4 | LayerNormV3 | ✅ Pass | 33.57 | [`第四题/`](第四题/README.md)（线上最新 33.57 由队友 ltzrq1220 提交；归档通过版本 #2098454 为 33.46） |
| 5 | MultilabelMarginLoss | ✅ Pass | 27.60 | [`第五题/`](第五题/README.md)（`work_v14` 直算向量化累加；v13/v12/v11 备份在 `MultilabelMarginLoss_submit_v13/`、`_v12/`、`_v11/`） |
| 6 | PadV3Grad | ✅ Pass | 24.21 | [`第六题/`](第六题/README.md)（`work_v8` 细粒度事件同步替换 PIPE_ALL；v6 备份 `_submit_v6/`） |
| 7 | PReluGradUpdate | ✅ Pass | 54.58 | 队友提交，本工作区无源码 |
| 8 | QuantUpdateScatter | ✅ Pass | 47.69 | [`第八题/`](第八题/README.md)（`work_v9` 并行预取流水，V_MTE3 事件改 PIPE_ALL） |
| 9 | StridedSliceGrad | ✅ Pass | 38.78 | [`第九题/`](第九题/README.md)（`work_v9` 规格+dy 并行预取、清零重叠、UB 直接写出、步长散点事件流水；备份 `_bak_3870/`、`_bak_3613/`、`_bak_3401/`） |
| 10 | SyncBatchNormGatherStats | ✅ Pass | 40.73（历史最高 41.64，波动） | [`第十题/`](第十题/README.md)（`work_v4` DMA/输出提前写；`work_v5` 去 PIPE_V 屏障未提分已回滚） |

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
- **向量化有边界**：第 5 题、第 8 题早期的全向量化尝试出现过 WA / Runtime Error，最终以标量直算 + 索引复用稳定提分；2026-12-24 起第 5 题 v13（向量 Cast 解码）与 v14（直算向量化累加）在保持标量语义前提下局部向量化成功，Pass 27.60。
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
  - 第 1 题 `work_v1` 提交 Pass 47.69（低于最高 49.01，可见用时 4.51/4.60/5.11/4.93/4.58 反而略慢），已立即重交 `ConcatD_submit/` 回滚；同版本波动当前线上 46.9（submit 仍为最高分代码）。
  - 第 8 题 `work_v9` Pass **47.69**（原 39.63，可见用时 5.74/6.05/6.21/5.80/6.68 → 4.957/5.187/5.370/5.147/5.703，50/50 通过），已同步 submit/zip/README；结论：`work_v8` TLE 根因是 `SetFlag/WaitFlag<HardEvent::V_MTE3>(EVENT_ID0)`（该路径改回 `PipeBarrier<PIPE_ALL>` 即通过）。
  - 第 6 题 `work_v8` Pass **24.21**（原 23.86/23.91，可见用时 6.634/6.720/6.624/6.534/6.044 → 6.473/6.520/6.427/6.380/5.933，50/50 通过），已同步 submit/zip/README；实现：MTE2_S / MTE2_V / V_S / S_V / V_MTE3 / S_MTE3 细粒度事件替换全部 PIPE_ALL，Duplicate 与首块 DMA 并行，constant 拷贝用 MTE2_MTE3/MTE3_MTE2 事件；`work_v7` 合并屏障候选已由此版本超越，submit 现为 `work_v8/`（v6 备份 `_submit_v6/`）。
  - 01:03 轮（浏览器提交，本账号张艺箫）：第 5 题 `work_v12`（mean/sum 的标量 y 写回并入最后一批 `BatchCopyOut`，合并一次屏障）Pass **26.84**（原 26.71；可见用时 6.38/6.04/7.52/6.80/8.28 → 6.15/5.85/7.43/6.74/8.30），已同步 submit/zip/README（v11 备份在 `MultilabelMarginLoss_submit_v11/`）；第 6 题 `work_v7`（首 tile `Duplicate` 提前到 `LoadPaddings` 并行、省一次 `PIPE_ALL`）Pass 23.88（用时 6.647/6.797/6.597/6.477/6.173），未超 23.91 已回滚（回滚后 23.86），`work_v7/` 留作反例存档。
  - 01:14 轮（本账号张艺箫）：第 5 题 `work_v13`（2 字节 dtype 的 x 在 `BatchCopyIn` 用向量 `Cast` 一次解成 fp32，替代 `RowLoss` 单趟逐元素标量解码，fp32 路径不变）Pass **27.42**（原 26.84；可见用时 6.15/5.85/7.43/6.74/8.30 → 6.093/5.780/7.003/6.577/8.230），已同步 submit/zip/README（v12 备份在 `MultilabelMarginLoss_submit_v12/`）。
  - 01:31 轮（本账号张艺箫）：第 5 题 `work_v14`（直算路径向量化：单趟拆出目标类 `base/wf` 与非目标类 x 向量，对每个目标类做 `Adds→Maxs→Muls→Add` 向量累加替代 `O(tCount*oCount)` 标量嵌套循环；`VEC_CHUNK=1024`，新增 4KB `accBuf_`）Pass **27.60**（原 27.42；可见用时 6.093/5.780/7.003/6.577/8.230 → **6.443/5.753/7.140/6.811/8.117**，单点有快有慢但加权总分提高），已同步 submit/zip/README（v13 备份在 `MultilabelMarginLoss_submit_v13/`）。
  - 第 9 题 `work_v3` WA 详情：仅可见 tc2 失败（precision_ratio 0.90625，其余 Pass），时间 5.57/6.62 明显快于 submit（6.26/7.44）；改动为规格张量并行 DMA 预取 + 去 ZeroOutput 末尾屏障 + CopyRange 单缓冲，根因待定位，下一步做仅保留规格 DMA 预取的窄改动版 `work_v5`。
  - 第 9 题 `work_v5`（仅规格张量 4 路并行 DMA 预取到 `specBuf_`）Pass **36.13**（原 34.01，可见用时 7.444/6.257/5.883/6.500/5.923 → 7.097/5.930/5.407/5.947/5.657，50/50 通过），已同步 submit/zip/README；旧版备份 `StridedSliceGrad_submit_bak_3401/`。
  - 第 10 题 `work_v5`（移除 Process 内全部 `PipeBarrier<PIPE_V>()`）Pass 50/50 但 40.14（用时 6.197/5.900/5.963/5.904/5.944 变慢），已重交 submit（v4）回滚：submission `6b2c047bcab5116c9f2b1bcc` Pass 40.73（6.267/5.983/5.897/5.873/5.857，同代码受平台负载波动）；`work_v5/` 留作反例。
  - 第 9 题 `work_v8`（work_v5 + 整块 dy 与规格 DMA 同批预取 + 清零 DMA 与 dense spec 解析重叠 + CopyRange UB 直接写出快路径）Pass **38.70**（原 36.13，可见用时 7.097/5.930/5.407/5.947/5.657 → 6.553/5.560/5.027/5.527/5.147，50/50 通过），已同步 submit/zip/README；旧版备份 `StridedSliceGrad_submit_bak_3613/`。
  - 第 9 题 `work_v9`（v8 + 步长散点分支双缓冲事件流水）Pass **38.78**（原 38.70，可见用时 6.750/5.697/5.213/5.737/5.504，50/50 通过），已同步 submit/zip/README；v8 备份 `StridedSliceGrad_submit_bak_3870/`。
  - 01:47 状态：配额已用 20/50，加权总分 **852.32**，排名 **398/1009**；目标冲击前 60（前 50 门槛约 1457.67 分）。

## 版权与参考

各题 `ref/`、`参考资料_*` 下的内容来自 CANN / TensorFlow 等开源项目的官方实现或公开文档，版权归原项目所有，仅作学习参考；其余为本团队参赛代码。
