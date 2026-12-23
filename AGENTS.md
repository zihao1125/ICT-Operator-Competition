# AGENTS.md · 本工作区约定（所有 AI 助手必读）

> 本文件放在工作区根目录，任何 AI / 编码助手在本目录开始工作前都应先读完本文件。
> 同一份要点也已写入 `.workbuddy/memory/MEMORY.md`（WorkBuddy 工作区长期记忆）。

## 1. 项目简介

- 这是 **华为 ICT 算子赛（CANN Judge，Ascend C / CANN 9.0 / 9.1，Ascend 910B）** 的本地工作区，目录 `D:/ICT算子赛`。
- 每道题一个顶层目录：`第一题/`、`第四题/`、`第五题/`、`第六题/`、`第八题/`、`第九题/`、`第十题/`
  （第 2、3、7 题由队友提交，本工作区无源码）。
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
- 根 `README.md` 的"成绩快照"表记录的是 2026-12-23 的数据，有新成绩时同步更新并注明日期。
- 第 4 题 LayerNormV3 为唯一未通过（WA，0 分）的题；其 `work_p4A~W` 与 `verify/` 诊断脚本保留，勿删。
- 所有 `work_*` 实验目录、`.workbuddy/memory/` 历史日志均为存档，**不要删除**。
- 已知不同步：第 5 题按行多核改动在 `第五题/work_v8/`；第 6 题 `ACC_CAP=8192` 在 `第六题/work_v3/`，
  本地 `submit/` 可能不是线上最新版，改动前先比对。

## 5. 提分与回滚规则（强制，任何 AI 必须遵守）

**核心原则：只保留最高分版本；不进反退一律回滚。** 平台按「每题取最新一次提交」计分，
所以一次失败的提交会让该题分数下降甚至归零，必须及时用最高分版本重新提交覆盖。

### 标准流程（逐题进行）

1. **确认并备份当前最高分版本**：每题 `<算子>_submit/` 目录就是最高分快照。动它之前先完整复制一份备份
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
   本地 `submit/` 与线上最高分版本保持一致（当前已知不同步项见 §4 最后一条，先补齐再谈提分）。

### 当前最高分基线（2026-12-23 记录，回滚目标）

| 题 | 算子 | 最高分 | 状态 | 最高分版本位置 |
| :-: | :--- | :---: | :--: | :--- |
| 1 | ConcatD | 49.01 | Pass | `第一题/ConcatD_submit/`（id `6b27f90285ad43bbe0dd2d49`） |
| 2 | ConfusionTransposeD | 38.45 | Pass | 队友提交，本工作区无源码，**不要动** |
| 3 | CTCLossV2 | 26.68 | Pass | 队友提交，本工作区无源码，**不要动** |
| 4 | LayerNormV3 | 0（WA） | 未通过 | 已 0 分无下降空间；最佳精度快照 `第四题/LayerNormV3_submit_E/` |
| 5 | MultilabelMarginLoss | 24.09 | Pass | `第五题/MultilabelMarginLoss_submit/`（含多核改动版见 `work_v8/`） |
| 6 | PadV3Grad | 21.64 | Pass | `第六题/PadV3Grad_submit/`（`ACC_CAP=8192` 版见 `work_v3/`） |
| 7 | PReluGradUpdate | 54.60 | Pass | 队友提交，本工作区无源码，**不要动** |
| 8 | QuantUpdateScatter | 38.63 | Pass | `第八题/QuantUpdateScatter_submit/` |
| 9 | StridedSliceGrad | 34.25 | Pass | `第九题/StridedSliceGrad_submit/` |
| 10 | SyncBatchNormGatherStats | 40.48 | Pass | `第十题/SyncBatchNormGatherStats_submit/` |

- 团队加权总分 744.41，排名 475/1002（2026-12-23，非最终榜单）。
- 提分优先级建议：先把 §4 的本地 `submit/` 与线上最高分同步；随后优先 `p4`（0 分 → 任何 Pass 都是净增），
  再考虑单核小 shape 题（p9/p6/p5）用更少指令/屏障逼近耗时下限，或第 10 题 `work_v3` 这类已离线就绪的优化。
