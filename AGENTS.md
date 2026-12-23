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
