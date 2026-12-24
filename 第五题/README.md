# 第 5 题 · MultilabelMarginLoss

| 项 | 内容 |
| :-- | :-- |
| 算子 | MultilabelMarginLoss（多标签 margin loss，`reduction ∈ {none, mean, sum}`） |
| 状态 | ✅ Pass |
| 分数 | 27.91（2026-12-24 01:53 北京时间，`work_v16` 回滚重交；同版本此前 27.82） |
| 线上提交 | `6b2c0a64cab5116c9f392ac8`（ID 2157253，v16 回滚重交，Pass，2026-12-23T17:52:36Z）；此前 `6b2c0894cab5116c9f34e429`（ID 2157121，27.82） |
| 最终源码 | [`MultilabelMarginLoss_submit/`](MultilabelMarginLoss_submit/) |
| 本地同步 | `MultilabelMarginLoss_submit/` = `work_v16/`（已与线上最佳对齐；v14 备份在 `MultilabelMarginLoss_submit_v14/`，v13 备份在 `MultilabelMarginLoss_submit_v13/`，v12 备份在 `MultilabelMarginLoss_submit_v12/`，v11 备份在 `MultilabelMarginLoss_submit_v11/`，v8 备份在 `MultilabelMarginLoss_submit_v8/`） |
| 提交包 | [`MultilabelMarginLoss_submit.zip`](MultilabelMarginLoss_submit.zip) |

## 实现思路

- **起点**：单核 `O(C log C)` 标量堆排序实现，17.95 分。
- **直算公式**（目标类数 `m ≤ 64` 时启用，否则回退堆排序；v14 起向量化后阈值由 24 放宽到 64）：
  `loss = (1/C) * Σ_{j:cnt=0} Σ_{l:cnt>0} cnt[l] * max(0, 1 + x[j] - x[l])`，避免排序。
- **迭代路线**：
  - v2 尝试 AscendC 向量化（Adds/Maxs/Muls/Add）：3 次提交均 Wrong Answer，诊断确认 910B 判题环境该向量方案不可用，放弃。
  - v3 标量直算 + Kahan 补偿：Pass，19.55。
  - v4 预存目标 / 非目标位置索引 + 普通 fp32 累加：Pass，20.57。
  - v5 连续循环去索引：20.36，低于 v4，回滚。
  - v8 在 `reduction = none` 时按行做无同步多核（最多 8 核，`row = blockIdx; row += blockNum`），mean/sum 仍单核：Pass，24.09。
  - **v9 隐藏 WA 已定位并修复**：v9 在 `RowLoss` 原地堆排序之后才把 `wt_` 写到 is_target 输出，目标类数 >24 走堆排序时 is_target 被排序打乱 → 隐藏用例 WA（可见 5 例均 tCount≤24 故未暴露）。v10/v11 改为排序前先写 `outRow[j] = wt_[j]`。
  - **v11（线上，26.71）**：批量 DMA（x/target 一次多行 `DataCopyPad`）+ 单趟 RowLoss、`pos_` 复用存非目标 x 值、fp32 直接复用 x 行做 key、去末尾屏障；可见用时 8.03/7.71/9.26/8.52/10.97 → **6.38/6.04/7.52/6.80/8.28**，Pass（隐藏 45 例无异常），分数 24.09 → **26.71**。
  - **v12（线上，26.84）**：把 mean/sum 的标量 y 写回并入最后一批 `BatchCopyOut`，与 is_target 输出共用一次 `PIPE_ALL` 屏障，去掉循环结束后单独的屏障 + DMA；可见用时 6.38/6.04/7.52/6.80/8.28 → **6.15/5.85/7.43/6.74/8.30**，Pass，分数 26.71 → **26.84**。
  - **v13（线上，27.42）**：2 字节 dtype（half/bf16）的 x 在 `BatchCopyIn` 里用向量 `Cast(xfLoc, xLoc, RoundMode::CAST_NONE, xCnt)` 一次解成 fp32（与逐元素 `HalfBitsToFloat`/`Bf16BitsToFloat` 逐位等价），`RowLoss` 直接读 fp32 行，消除单趟的逐元素标量解码；`keyBuf_` 不再需要，改为 `xfBuf_`（2 字节 dtype 时 `2*xBufBytes`）；fp32 路径完全不变。可见用时 6.15/5.85/7.43/6.74/8.30 → **6.093/5.780/7.003/6.577/8.230**，Pass，分数 26.84 → **27.42**。
  - **v14（线上，27.60）**：直算路径向量化——单趟拆出目标类 `(base=1-x[l], wf=cnt[l])`（≤24 个，存标量栈数组）与非目标类 x 值（存 `posBuf_` 起始，32B 对齐）；对每个目标类 q 用 `Adds→Maxs→Muls→Add` 向量累加 `acc += max(0, nf+base[q])*wf[q]`（`VEC_CHUNK=1024` 分块，新增 4KB `accBuf_`，`wtBuf_` 复用为临时向量），最后标量求和；替代原 `O(tCount*oCount)` 标量嵌套循环。可见用时 6.093/5.780/7.003/6.577/8.230 → **6.443/5.753/7.140/6.811/8.117**（单点有快有慢），但加权总分 27.42 → **27.60**；Pass（隐藏 45 例无异常），分数 27.42 → **27.60**。
  - **v15（未采纳，已回滚）**：在 v14 基础上做两处改动：① `c >= 128` 时用向量 `Duplicate` 清零 `wt_` 缓冲（替代 C 次标量写）；② `VEC_TARGET_MAX` 24 → 64。线上 Pass **27.47**（ID 2157008；可见用时 6.403/5.854/7.200/6.920/8.310），低于 27.60 → 重交 `work_v14` 回滚，回滚后 Pass **27.78**（ID 2157062；可见用时 6.240/5.803/7.053/6.763/8.043 —— 同一份代码两次运行分数在 27.60~27.78 间波动，说明单点计时噪声约 ±0.2 分）。`work_v15/` 留作反例。
  - **v16（线上，27.82）**：仅保留 v15 的 ②（`VEC_TARGET_MAX` 24 → 64，让目标类数 25~64 的用例从标量堆排序改走向量直算），不做 `Duplicate` 清零点改动。线上 Pass **27.82**（ID 2157121；可见用时 6.333/5.984/7.064/6.770/8.167），高于当前 27.78 → 保留为新的最高分（提升很小、接近噪声，主要收益可能来自隐藏用例中目标类数 25~64 的 case）。
  - 未提交草稿 `work_v15_nocompact/`：尝试「整行向量化 + `Cast` 写 is_target + 全行求和再扣除目标位置」以消除单趟标量压缩，但该方案对行偏移 `i*c` 的 32B 对齐有要求（C 非 8 的倍数时非首行不对齐），未验证故未提交。
  - **v17（未采纳，已回滚）**：在 v16 基础上去掉直算向量循环里所有 `PipeBarrier<PIPE_V>()`（实验同流水线内按序执行是否仍需屏障）：线上 **Pass**（隐藏 45 例无异常，说明这些屏障非必需），分数 **27.72**（ID 2157198；可见用时 6.230/5.787/7.137/6.760/8.184），未超 27.82 → 重交 `work_v16` 回滚，回滚后 Pass **27.91**（ID 2157253；用时 6.254/5.830/7.154/6.790/8.164）。可见 `PipeBarrier<PIPE_V>` 在该路径开销很小，瓶颈在标量压缩 / 单趟循环与 DMA，不在向量屏障。`work_v17/` 留作反例。
  - **v18（线上，28.12~28.48）**：按"对齐窗口"重写 `RowLoss`、彻底去掉单趟标量压缩：
    - is_target 批缓冲 `oBatch_` 批首用 `Duplicate` 整体清零，目标计数按稀疏位置直接累加到 `outRow`；不再需要单独的 `wt_` 清零与 `outRow[j]=wt_[j]` 回写；
    - 直算行只处理 **32B 对齐的整块中段** `[a0,aEnd)`（`a0=(rowOff+7)&~7`、`aEnd=(rowOff+c)&~7`），起点对齐后向量读 `xBaseF[a0+s]`，行首/行尾不足 8 个元素（≤14 个）标量算；目标类位置则在向量和里用 `acc` 标量读回扣除；`ReduceSum` 替代 `oCount` 次标量求和（`redBuf_` 新增 128B，`posBuf_` 改作向量累加 tmp）
    - 目标类 >64 的堆排序回退保留（标量稀有路径）。
    线上 **Pass 28.12**（ID 2161276；可见用时 5.911/5.464/6.664/6.244/7.860，比 v16 各点快约 0.3~0.4µs；ID 2161362 回滚重跑 **28.48**，可见用时 5.997/5.680/6.740/6.270/7.980）。`work_v18/` = 当前 `submit/`（v16 备份 `_submit_v16/`）。
  - **v19（未采纳，已回滚）**：v18 + 把窗口改为 `[a0, rowOff+c)`（起点向下对齐，含上一行 ≤7 个尾元素，用 `acc` 读回逐个扣除），去掉标量首尾段：线上 Pass **27.78**（ID 2161330；可见用时 6.263/5.780/7.217/7.070/7.773），低于 28.12 → 重交 v18 回滚（Pass 28.48）。结论：窗口越界读上一行 + `ReduceSum` 长度为非 8 倍数的额外开销反而不划算。`work_v19/` 留作反例。
  - **v20（未采纳，Runtime Error，已回滚）**：mean/sum 在 `N>=8` 时改为按行多核（tiling `blockDim=min(N,coreNum,8)`、`GetWorkspaceSize` 改为 256B、workspace 存各核部分和、末尾 `SyncAll()` 硬同步 + 0 号核归约）。可见 5 例全部 Pass（说明可见 mean/sum 用例 N<8，仍走单核），但隐藏用例 **Runtime Error** → 重交 v18 回滚。原因：CANN 文档明确「硬同步接口约束：纯 Vector 算子需用 `__mix__(0, 1)`/`KERNEL_TYPE_MIX_AIV_1_0` 修饰核函数，不能用 AIV_ONLY」，否则全核同步指令会卡死/RE。**结论：AIV_ONLY kernel 不能用硬 `SyncAll()`；后续若要 mean/sum 多核，需改用软同步 `SyncAll(gmWorkspace, ubWorkspace, usedCores)`（要求 workspace 初始化为 0、`GetBlockNum()*32B`）或换 kernel 类型。** `work_v20/` 留作反例。
  - **v21（未采纳，已回滚）**：v18 + mean/sum 专用 `RowLossSum`：去掉逐行 `V_S/S_V` 同步与 `acc` 标量读回，向量和用 `Add(totalVec,totalVec,tmpRed)` 累加，目标/边界修正用标量重算 `g(x)`（`O(tCount^2 + 14*tCount)`），批末一次 `V_S` 取回。线上 Pass **28.04**（ID 2161495；可见 6.124/5.678/6.830/6.407/8.954），未超 28.28 → 回滚 v18。**说明逐行标量同步并非瓶颈**（去掉后反而略慢，多出来的 `O(tCount²)` 标量修正吃掉了收益）。`work_v21/` 留作反例。
  - **探针（诊断固定开销，均为 WA 快照、已回滚）**：
    - P0（`Process` 开头直接 return，只跑 entry+tiling 拷贝+Init）：tc1 = **3.90µs**；
    - P0b（entry 里 `GET_TILING_DATA_WITH_STRUCT` 之后、`Init` 之前 return）：tc1 = **3.45µs** → **`Init`（9 次 `InitBuffer`+4 次 `SetGlobalBuffer`）约 0.45µs**，tiling 拷贝+entry ≈ 0.34µs（TBest tc1 = 3.11µs）；
    - P1（跳过 `RowLoss`）：tc1 = **4.30µs** → 全部 DMA+屏障+批循环 ≈ 0.40µs；**`RowLoss` ≈ 2.0µs（tc1）**。
  - **v23（未采纳，Runtime Error，已回滚）**：v18 + mean/sum 在 `N>=2` 按行多核（`blockDim=min(N,coreNum,8)`，workspace 512B：0..255B 软同步 flag、256..287B 各核部分和），循环结束后各核先清零自己 32B flag 块并写部分和，再调 **软件 `SyncAll<true>(gmWorkspace, ubWorkspace, usedCores)`**（`KERNEL_TYPE_AIV_ONLY` 下硬同步会卡死，软同步是文档给出的纯 Vector 方案），0 号核读回归约。可见 tc1 直接 **Runtime Error**（`ACL error 507057` = `ACL_ERROR_RT_SUSPECT_REMOTE_ERROR`，含义为对端/当前 Device 内存访问越界；也可能是同步等不齐超时）。`work_v23/` 留作反例。
  - **v24（未采纳，Runtime Error，已回滚）**：v23 + 按文档在 `Process` 最开始把 workspace 256B flag 区整体清零（每个核 `DataCopyPad` 256B，避免与 flag 写入竞争）。tc1 仍 `Runtime Error`（同样 ACL 507057）。`work_v24/` 留作反例。
  - **Pws 探针（关键，已回滚）**：v18 + `GetWorkspaceSize=512` + 仅在 `Process` 开头对 workspace 做一次写入（256B `DataCopyPad` + 4B float，**无 SyncAll、无多核**）→ tc1 直接 **Runtime Error（ACL 507057）**。**结论：本比赛判题环境里 `workspace` 不可用（写入即 Device 内存越界），因此 v20/v23/v24 的 RE 根因都是 workspace 写入，而不是 SyncAll 本身**；跨核归约不能用 workspace（Q3 的 workspace 写入是条件分支，线上用例可能未触发，不能作为反例）。→ 多核 mean/sum 若继续，只能走 **对 y 的 `SetAtomicAdd`（要求 y 初值为 0）** 或 **硬 SyncAll + 用 `is_target` 输出区暂存部分和** 等不依赖 workspace 的方案。`_probes/q5_pws` 留档。
  - **v22（未采纳，已回滚）**：v18 + 合并缓冲把 `InitBuffer` 从 9 次降到 3 次（float 组 `fBuf_`: xf|acc|red|tmp；int32 组 `iBuf_`: wt|tBatch|oBatch；T 组 `xBuf_`: xBatch|yBatch），变量改为成员 `LocalTensor`，各段 32B 对齐取整。线上 Pass **28.21**（ID 2161625；6.143/5.457/6.777/6.237/7.960），与 v18 持平 → 回滚 v18。**说明 `InitBuffer` 次数不是 Init 0.45µs 的主因**（可能是 `TPipe` 构造 / `SetGlobalBuffer` / kernel prologue）。`work_v22/` 留作反例。
- 离线验证：`verify/sim_v2.py` / `sim_v11.py` 逐用例对拍，0 失配（最大误差 ~1e-5 量级）。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `MultilabelMarginLoss_submit/` | 线上提交快照（= `work_v18/`，28.12~28.48） |
| `MultilabelMarginLoss_submit_v16/` | v16 备份（27.82~27.91，回滚点） |
| `MultilabelMarginLoss_submit_v14/` | v14 备份（27.60/27.78，回滚点） |
| `MultilabelMarginLoss_submit_v13/` | v13 备份（27.42，回滚点） |
| `MultilabelMarginLoss_submit_v12/` | v12 备份（26.84，回滚点） |
| `MultilabelMarginLoss_submit_v11/` | v11 备份（26.71，回滚点） |
| `MultilabelMarginLoss_submit_v8/` | v8 备份（24.09，回滚点） |
| `MultilabelMarginLoss_submit_v1/` | v1 备份（17.95） |
| `work_v2/` ~ `work_v24/` | 各轮优化实验副本（`work_v10`/`work_v11` 为 v9 隐藏 WA 修复 + 批量 DMA 优化；`work_v12` 合并屏障；`work_v13` 向量 Cast 解码；`work_v14` 直算向量化；`work_v15` 反例；`work_v16` 阈值 64；`work_v17` 去屏障反例；`work_v18` 对齐窗口全向量化（当前 submit）；`work_v19` 越界窗口反例；`work_v20` 硬 SyncAll 多核反例（RE）；`work_v21` 去逐行同步反例；`work_v22` 合并 InitBuffer；`work_v23`/`work_v24` 软 SyncAll 多核 mean/sum 反例（RE；根因是 workspace 不可写，见 Pws 探针）；`work_v15_nocompact` 未提交草稿） |
| `code/`、`code_tmp/` | 模板工程 / 中间实验代码 |
| `verify/sim.py`、`sim_v2.py`、`sim_v11.py`、`stub/` | 离线模拟对拍与桩头文件 |
| `template.zip` | 模板压缩包 |

## 备注

本地 `MultilabelMarginLoss_submit/` 已与线上最佳（v18，28.12~28.48）及 `work_v18/` 一致；v16（27.82~27.91）备份在 `MultilabelMarginLoss_submit_v16/`，v14（27.60/27.78）备份在 `MultilabelMarginLoss_submit_v14/`，v13（27.42）备份在 `MultilabelMarginLoss_submit_v13/`，v12（26.84）备份在 `MultilabelMarginLoss_submit_v12/`，v11（26.71）备份在 `MultilabelMarginLoss_submit_v11/`，v8（24.09）备份在 `MultilabelMarginLoss_submit_v8/` 作为回滚点。

> 计分规则（CANNJudge 文档）：每测试点得分 = 100 / (1 + ln(耗时/TBest)/ln(1.5))，题目得分 = 全部计入排行榜测试点（含隐藏）得分平均。TBest 为全站动态最优，故同一份代码不同时间分数的 ±0.2 波动属正常；隐藏测试点约占 45/50，提分主要看大尺寸/多目标类用例。
