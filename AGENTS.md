# AGENTS.md · 本工作区约定（所有 AI 助手必读）

> 本文件放在工作区根目录，任何 AI / 编码助手在本目录开始工作前都应先读完本文件。
> 同一份要点也已写入 `.workbuddy/memory/MEMORY.md`（WorkBuddy 工作区长期记忆）。

## 1. 项目简介

- 这是 **华为 ICT 算子赛（CANN Judge，Ascend C / CANN 9.0 / 9.1，Ascend 910B）** 的本地工作区，目录 `D:/ICT算子赛`。
- 每道题一个顶层目录：`第一题/`、`第四题/`、`第五题/`、`第六题/`、`第八题/`、`第九题/`、`第十题/`
  （第 2、3、4 题已有队友归档的通过版本；第 7 题由队友提交，本工作区无源码）。
- 每题目录内：`<算子>_submit/` 为最终提交工程，`work_*` 为实验副本，`verify/` 为离线验证脚本，
  `ref/` 为参考资料，`README.md` 记录该题状态、方案与目录导航。总览见根 `README.md`。

## 2. GitHub 仓库（必须遵守）

- **仓库地址**：https://github.com/zihao1125/ICT-Operator-Competition
- **Owner / 账号**：`zihao1125`（`gh` CLI 已登录，token 具备 `repo` 权限）
- **可见性**：**Public**（2026-12-23 由 private 改为 public，便于主页展示与队友协作）
- **默认分支**：`main`；远端已配置为 `origin`，本地 `main` 跟踪 `origin/main`
- **提交身份**（仅本仓库 local config）：
  `user.name = zihao1125`，`user.email = 266902866+zihao1125@users.noreply.github.com`
- 该仓库专门归档"这个比赛的每一道题代码和信息"：最终提交、实验副本、离线验证、说明文档都要进库。

### 每次改动后的固定动作

在本工作区做完任何实质改动（新增/修改代码、文档、实验目录）后，**必须**同步到 GitHub：

```bash
cd /d/ICT算子赛
git add -A
git commit -m "简要说明改了什么"
git push
```

- 提交信息用中文简述即可（例如 `第5题：新增 work_v12 离线优化实验`、`补充第 6 题 README`）。
- 推之前先 `git status --short` 确认没有把敏感/临时文件带进去。
- 若远程有更新先 `git pull --rebase` 再 `git push`。
- 不要 `git push --force`、不要 `reset --hard` 丢弃已有提交。

### 禁止纳入仓库的内容（`.gitignore` 已配置，勿移除这些规则）

- `.agent-tools/`（浏览器自动化脚本、Playwright node_modules、**浏览器 profile（含登录态 Cookie）**）
- `.workbuddy/`（AI 工作区记忆与内部数据，**禁止删除**，也不提交）
- `*.miora`（画布文件）、`.idea/`、`.vscode/`、`*.iml`
- 编译产物/临时文件：`*.exe`、`*.o`、`*.so`、`*.a`、`__pycache__/`、`build/`、`CMakeFiles/` 等

允许保留：各题 `verify/` 下的脚本、小体积 `.bin` 测试向量、`*.zip` 提交包、`ref/` 参考资料。

## 3. 协作与权限

- 仓库为公开仓库后，队友在 **https://github.com/zihao1125/ICT-Operator-Competition/settings/access**
  → **Add people** 输入 GitHub 用户名/邮箱邀请（建议权限 **Write**）。
- 也可由助手用命令行邀请：`gh api -X PUT repos/zihao1125/ICT-Operator-Competition/collaborators/<用户名> -f permission=push`
- 队友接受邀请后即可 `git clone` 并推送；本工作区已配置 remote，无需重复 `gh repo create`。

## 4. 内容维护约定

- 更新某题最终提交时，同步更新该题 `<算子>_submit/`、对应 `.zip`（如需要）与该题 `README.md` 的状态/分数。
- 根 `README.md` 的"成绩快照"表记录的是 2026-12-23 19:02（北京时间）的数据，有新成绩时同步更新并注明日期。
- 第 4 题 LayerNormV3 线上最新为队友 `ltzrq1220` 提交的 Pass 33.57（2026-12-23T07:25:37Z，id `6b2b7771cab5116c9fcd06f7`，该版本源码 API 403 不可见）；本仓库已归档队友提供的通过版本 #2098454（33.46，`第四题/LayerNormV3_submit/`，提交 id `6b287d8485ad43bbe0f98757`）、原 WA 工程 `work_wa_53d4e14/` 与 `work_p4A~W` 诊断脚本，均保留勿删。不要用本地 WA 草稿或低于 33.57 的版本覆盖线上；33.46 归档版只作为通过版本回退点。
- 第 2、3 题源码已归档在 `第二题/`、`第三题/`，分别与线上最新通过提交（`6b27f11a...`、`6b27f6f8...`）对应；第 7 题仍无源码。
- **第 2 题重交注意**：模板不含 `op_host/confusion_transpose_d_shape.h`（代码 `#include` 了它）；通过 API 重交时 `files` 必须额外包含该自定义头文件，否则 Compile Error。2026-12-24 02:01 已按此重交 Pass 39.53（id `6b2c0c75cab5116c9f3e21c5`，ID 2157405）。
- 所有 `work_*` 实验目录、`.workbuddy/memory/` 历史日志均为存档，**不要删除**。
- 本地 `submit/` 已与线上最佳同步：`第五题/MultilabelMarginLoss_submit/` = `work_v18/`（28.12~28.48，对齐窗口全向量化）；`第六题/PadV3Grad_submit/` = `work_v16/`（29.96，均衡小 tile + 行级跳过 + **20 核** + constant 按行多核）；`第九题/StridedSliceGrad_submit/` = `work_v10/`（39.15，v9 备份 `_bak_3878/`）。改动前仍应先用 API 或 `verify/` 比对。
- 第 5 题 `work_v11` 建立在 `work_v7`/`work_v9` 的批量 DMA 路径上，而 `work_v9` 线上出现过隐藏测试点 WA（可见 5/5 Pass，整体 Wrong Answer；补 `PipeBarrier` 无效）；未定位前**不要提交**批量 DMA 版本。

## 5. 提分与回滚规则（强制，任何 AI 必须遵守）

**核心原则：只保留最高分版本；不进反退一律回滚。** 平台按「每题取最新一次提交」计分，
所以一次失败的提交会让该题分数下降甚至归零，必须及时用最高分版本重新提交覆盖。

### 标准流程（逐题进行）

1. **确认并备份当前最高分版本**：每题 `<算子>_submit/` 目录就是最高分快照（队友提交、本工作区无源码的题除外）。动它之前先完整复制一份备份
   （如 `<算子>_submit_best/` 或 `work_vN/`），确保随时可以重交。
2. **先离线、后在线**：任何优化先在新目录 `work_vN/` 里做；必须通过 `verify/` 对拍（0 失配）与
   `g++ -fsyntax-only` 语法自检，才允许提交。禁止拿未经离线验证的代码直接占配额。
3. **提交后判定**（以平台返回为准）：
   - **Pass 且 score > 当前最高分** → 保留为新最高分：把 `work_vN/` 同步进 `<算子>_submit/` 与 `.zip`，
     更新该题 `README.md`、根 `README.md` 成绩表（注明日期），并记录提交时间与分数。
   - **Pass 但 score ≤ 当前最高分**（含噪声范围内不显著提高）→ 视为"不进"：先记录数据，
     然后**立即重新提交最高分版本**回滚，确认分数恢复到 ≥ 原最高分。
   - **WA / Compile Error / Runtime Error** → 视为"反退"：**立即重新提交最高分版本**回滚，
     确认 Pass 且分数恢复；失败原因写入该题 `README.md` / 优化记录，`work_vN/` 保留为反例存档。
   - 若因每日配额用尽或冷却（约 68s，429 需等待）无法立刻回滚：先标记「**待回滚**」，
     配额恢复后**第一件事**就是重交最高分版本，回滚完成前不得继续提交新的实验版本。
4. **禁止事项**：用未经验证的实验覆盖 `*_submit/`；在回滚未确认前继续下一轮提交；`git push --force` /
   `reset --hard` 丢弃最高分版本；删除任何 `work_*`、`verify/`、`.workbuddy/memory/` 存档。
5. **配额意识**：每日 50 次提交配额（UTC 16:00Z 重置 = 北京时间 00:00）。高成本实验先攒着，
   配额恢复后按"单题单版本、逐个对比"提交，一次只动一题。
6. **同步到仓库**：每轮最优版本与回滚结果都要写进对应 `README.md` 并 `git commit && git push`，
   本地 `submit/` 与线上最高分版本保持一致（同步关系见 §4；第 4 题线上最新源码不可见、第 7 题无源码，不要对这两题提交；第 2/3 题源码已归档）。

### 当前最高分基线（2026-12-24 11:05 北京时间记录，回滚目标）

| 题 | 算子 | 最高分 | 状态 | 最高分版本位置 |
| :-: | :--- | :---: | :--: | :--- |
| 1 | ConcatD | 46.90 | Pass | `第一题/ConcatD_submit/`（线上 id 2156379；历史最高 49.01） |
| 2 | ConfusionTransposeD | 39.53 | Pass | `第二题/ConfusionTransposeD_submit/`（线上最新 id `6b2c0c75cab5116c9f3e21c5`，ID 2157405，2026-12-24 02:01 由本账号重交恢复；重交须带自定义头 `op_host/confusion_transpose_d_shape.h`） |
| 3 | CTCLossV2 | 26.65 | Pass | `第三题/CTCLossV2_submit/`（= 线上 id `6b27f6f885ad43bbe0d79ca9`） |
| 4 | LayerNormV3 | 33.57 | Pass | 线上最新为队友 `ltzrq1220` 提交（id `6b2b7771cab5116c9fcd06f7`，源码不可见）；归档通过版本 33.46 在 `第四题/LayerNormV3_submit/`，**不要动线上** |
| 5 | MultilabelMarginLoss | 28.48 | Pass | `第五题/MultilabelMarginLoss_submit/`（= `work_v18/`，线上最新 id `6b2c8c0ccab5116c9f2ff154`，ID 2161634 回滚重交；v18 首测 28.12/回滚 28.48；v16 备份 `_submit_v16/`，v14 备份 `_submit_v14/`，v13 备份 `_submit_v13/`，v12 备份 `_submit_v12/`，v11 备份 `_submit_v11/`，v8 备份 `_submit_v8/`） |
| 6 | PadV3Grad | 29.96 | Pass | `第六题/PadV3Grad_submit/`（= `work_v16/`，均衡小 tile + 行级跳过 + 20 核 + constant 按行多核，`MAX_BLOCKS=20`，id `6b2cb821cab5116c9f9dffa5`，ID 2165328；v14 备份 `PadV3Grad_submit_v14/`（28.59）；v12 备份 `PadV3Grad_submit_v12/`（28.04）；v11 备份 `PadV3Grad_submit_v11/`（28.01）；v8 备份 `PadV3Grad_submit_v8/`（24.21）；v15 40 核 2 波反例 24.75、v13 快路径反例 27.85 已回滚；v9/v10 TLE 反例） |
| 7 | PReluGradUpdate | 54.58 | Pass | 队友提交，本工作区无源码，**不要动** |
| 8 | QuantUpdateScatter | 47.69 | Pass | `第八题/QuantUpdateScatter_submit/`（= `work_v9/`，id `6b2bff35cab5116c9f1e4a24`；39.63 备份 `_submit_bak_3963/`；`work_v8` 为 V_MTE3 事件导致隐藏 TLE 的反例） |
| 9 | StridedSliceGrad | 39.15 | Pass | `第九题/StridedSliceGrad_submit/`（= `work_v10/`，线上 id 2157183 / `6b2c0983cab5116c9f370404`；备份 `_bak_3878/`、`_bak_3870/`、`_bak_3613/`、`_bak_3401/`） |
| 10 | SyncBatchNormGatherStats | 40.73 | Pass | `第十题/SyncBatchNormGatherStats_submit/`（= `work_v4/`，id `6b2bfc8ecab5116c9f17c0e4`；历史最高 41.64；`work_v5` 去 PIPE_V 屏障未提分已回滚；旧版备份 `_submit_bak_3972/`） |

- 团队加权总分 858.08，排名 391/1010（2026-12-24 11:13 北京时间，非最终榜单；分数随各题最佳用时小幅波动）。
- **配额状态**：2026-12-24 周期已用约 26/50（含本账号张艺箫约 14/50；重置 2026-12-24 16:00Z = 北京时间 12-25 00:00）；按“单题单版本、逐个对比”提交，一次只动一题。
- **第 5 题现状与瓶颈（v18，28.48）**：`work_v18` 对齐窗口全向量化（`work_v19` 越界窗口反例 27.78、`work_v20` 硬 `SyncAll()` 多核 RE 反例、`work_v21` 去逐行同步反例 28.04、`work_v22` 合并 InitBuffer 28.21 均未超）；探针测得固定开销 P0 3.90µs（Init≈0.45、tiling+entry≈0.34），DMA+屏障≈0.40µs，**RowLoss≈2.0µs 是主要差距**（全站 60+ 队可见用时 ~3.5-4.0µs，我们 5.5-8.0µs）。**教训：AIV_ONLY 纯 Vector 算子不能用硬 `SyncAll()`（需 `KERNEL_TYPE_MIX_AIV_1_0`）；`work_v23`/`work_v24` 用 soft `SyncAll<true>(gmWorkspace, ubWorkspace, usedCores)`（workspace 512B：flag 0..255B + 部分和 256..287B；`ubWorkspace` 256B；v24 已在 Process 开头把 256B flag 区整体清零）在 tc1 仍 `Runtime Error`（ACL 507057 = Device 内存越界/对端异常）→ 多核 mean/sum 未打通。**关键探针 `_probes/q5_pws`（v18 + 仅写一次 workspace，无 SyncAll/多核）tc1 同样 RE（ACL 507057）→ 本判题环境 `workspace` 不可用（写入即越界），v20/v23/v24 的 RE 根因都是 workspace 写入，不是 SyncAll！** 若继续多核 mean/sum，只能用不依赖 workspace 的方案：对 y 的 `SetAtomicAdd`（需 y 初值 0）或硬 `SyncAll()` + 用 `is_target` 输出区暂存部分和。**
- 提分方向：六道自有题（p1/p5/p6/p8/p9/p10）的可见用时距榜首约 3.4μs 的启动下限仍有 1~2 倍差距，主要靠减少串行 GM 往返（并行预取/突发读）、减少 `PipeBarrier<PIPE_ALL>`、缩小标量循环来提速；用户目标为冲前 60（约需 1463+ 分）。第 9 题 `TILE_BYTES` 65536 → 90112 有效（38.78 → 39.15），但继续加大到 94208 反而降至 38.82（已回滚），90112 即最优点，勿再增大；第 2 题重交必须带 `op_host/confusion_transpose_d_shape.h`。
- **2026-12-24 11:37 用户指令：停止继续优化实验，每一道题直接回到原来的最高分版本即可**。后续不要再提交新实验版本；若某题被实验版本或失败提交覆盖，立即重交该题 `<算子>_submit/` 归档的最高分版本并确认 Pass。（**例外**：13:41 用户在本账号明确选择「继续攻第 6 题高收益方案」，故仅第 6 题继续实验并已把 24.21 → **28.01**；其余题仍不提交新实验。）

- 第八题经验：`SetFlag/WaitFlag<HardEvent::V_MTE3>(EVENT_ID0)` 在 `ProcessFastPipelined` 路径上会导致隐藏用例 TLE，改用 `PipeBarrier<PIPE_ALL>` 即 50/50 通过；后续该题不轻易用 V_MTE3 事件。第六题 `work_v8` 用细粒度事件（MTE2_S/MTE2_V/V_S/S_V/V_MTE3/S_MTE3）替换 PIPE_ALL，线上 Pass 24.21。
- 第 5 题 v9 隐藏 WA 已定位（`RowLoss` 原地排序后写 is_target），v11 已修复并线上 Pass 26.71，**v12 合并屏障 26.84 → v13（2 字节 dtype 向量 Cast 解码）27.42 → v14（直算向量化累加）27.60/27.78 → v16（阈值 64）27.82/27.91**；`work_v15`、`work_v17`（去 PIPE_V 屏障）反例均已回滚；后续批量 DMA 版本可放心迭代，但改 `RowLoss` 仍必须过 `verify/sim_v11.py`。
- **计分公式**（CANNJudge 文档）：测试点得分 = 100/(1+ln(耗时/TBest)/ln(1.5))，题目得分为含隐藏测试点（45/50）的平均；TBest 动态刷新 → 同代码两次提交分数可差 ±0.2；可见 5 点仅约 10% 权重，提分应针对大尺寸/多目标类隐藏用例。
- **第 6 题 29.96（`work_v16`，14:16）**：`MAX_BLOCKS` 20（恰好 1 波并发；v15 40 核 → 2 波 24.75 已回滚）；可见 7.77/6.80/6.57/6.83/6.91，总分 28.59 → **29.96**。**Q6 并行度上限 = 20**（平台 `GetCoreNumAiv()` >20，但实际并发约 20）。
- **第 6 题 28.59（`work_v14`，14:02）**：`MAX_BLOCKS` 8 → 16（16 核生效），可见 7.52/7.69/7.51/7.83/6.75，总分 28.04 → **28.59**；再往上试 32/40 需注意内核数上限。
- **第 6 题 28.04（`work_v12`，13:48）**：v11 + constant 按行多核；`work_v13` 整行分区间快路径因逐元素判定开销 & 小用例少整行 → 27.85 已回滚（`verify/sim_v13.py` 0 失配，逻辑无误，纯性能反例）。
- **第 6 题新最高 28.01（`work_v11`，13:45）**：非 constant 改「均衡小 tile + 行级跳过 + 8 核」；可见 5 点略慢（7.4/7.6/7.3/7.6/7.3µs）但隐藏 45 点大增，24.21 → **28.01**。**TLE 教训**：多核 kernel 不能有空闲核——block 提前退出会留下 `LoadPaddings` 预取的 `MTE2_S/MTE2_V` 事件与在途 DMA 没人 `WaitFlag`（v9/v10 tc5 `cpu_timeout`）；tile 必须按比例均分保证每核非空，或空闲核显式 drain。constant 多核仍可继续尝试（v12）。
- 第 6 题 `work_v7`（首 tile `Duplicate` 提前到 `LoadPaddings` 并行 + 省一次 `PIPE_ALL`）线上 Pass 23.88，未超 23.91 已回滚；`work_v7/` 留作反例存档，不要再提交该版本。**现最高为 `work_v11`（28.01；`work_v8` 24.21 仅作备份 `PadV3Grad_submit_v8/`）**。**v9/v10**（小 tile + 行级跳过 + 多核：`blockDim=min(coreNum,8,yNumel)`、`tileCap=ceil(yNumel/(bnum*k))`、`ScatterTile` 逐行判断是否与 tile 相交并整行跳过 + `AdvanceOuter`；v9 另含 constant 按行多核）在可见 **tc5 均 Time Limit Exceeded（cpu_timeout）**，两次均已回滚 v8；`verify/sim_v9.py` 与 C++ 独立镜像 `_q6_cmirror.cpp`（2 万组随机形状）证明新循环逻辑正确且会终止 → TLE 原因未定位（疑新多核/tile 组合或事件/缓冲交互），`work_tle_skip_a/`（= 非 constant 改动 + constant 按行多核）、`work_v10/`（= 仅非 constant 改动）留作反例；`work_v9/` 为另一会话的 X_TILE_BYTES=65536 候选（Pass 50/50 未提分，已回滚存档）。
