# 第 6 题 · PadV3Grad

| 项 | 内容 |
| :-- | :-- |
| 算子 | PadV3Grad（PadV3 反向：constant / reflect / symmetric / edge / circular 模式） |
| 状态 | ✅ Pass |
| 分数 | **29.96**（2026-12-24 14:16 北京时间，`work_v16`，ID 2165328）；v14 28.59；v12 28.04；v11 28.01；历史峰值 24.21（`work_v8`） |
| 线上提交 | `6b2cb821cab5116c9f9dffa5`（v16，Pass，2026-12-24T06:16Z，29.96）；v14 id `6b2cb478cab5116c9f9426d5`（28.59）；v12 id `6b2cb3c3cab5116c9f9223b9`（28.04）；历史 v8 id `6b2c0058cab5116c9f2112d9`（24.21） |
| 最终源码 | [`PadV3Grad_submit/`](PadV3Grad_submit/) |
| 本地同步 | `PadV3Grad_submit/` = `work_v16/`（已与线上最佳对齐；v14 备份 `PadV3Grad_submit_v14/`，v12 备份 `PadV3Grad_submit_v12/`，v11 备份 `PadV3Grad_submit_v11/`，v8 备份 `PadV3Grad_submit_v8/`，v6/v5/v3 备份 `PadV3Grad_submit_v6/`、`_v5/`、`_v3/`） |
| 提交包 | [`PadV3Grad_submit.zip`](PadV3Grad_submit.zip) |
| 优化记录 | [`优化记录_v2.md`](优化记录_v2.md) |

## 实现思路

- **`constant` 模式**：不再逐元素标量扫描，按 y 的行做 GM→UB→GM 的 DMA 拷贝，相邻连续行合并为一次 DMA。
- **非 constant 模式**：
  - 坐标映射改为增量状态机（`edge` clamp、`circular` +1 回绕、`reflect` 到边界折返并前进、`symmetric` 原地折返），热循环无 64 位取模；
  - 里程表拆为「内维逐元素增量 + 外维每行推进一次」；
  - 越界判断合并为一次无符号比较 `(uint64_t)off < tileLen`；
  - dtype 用 `if constexpr` 编译期展开（float / half / bf16）；
  - fp16→fp32 用无循环快速转换（次正规 / 0 / inf 走稀有分支，全 65536 位模式 bit-exact）；
  - 多核（v11）：非 constant 模式 `blockDim=min(coreNum,8,yNumel)`，tile 边界按比例均分且数量 `= bnum*ceil(yNumel/(bnum*ACC_CAP))`；各核处理不相交 tile，`ScatterTile` 按行判断 y 行区间是否与当前 tile 相交，不相交整行跳过 → 每核只算本 tile 覆盖的 x 行；v12 起 constant 模式也按 y 行切分多核（`blockDim=min(coreNum,8,rows)`，行段 `[rows*blk/bnum, rows*(blk+1)/bnum)` 互不相交、无空核）。
- **效果**：v2 可见用时 8.41/10.27/8.47/10.39/7.27 → 7.19/8.84/7.25/8.86/6.64，分数 19.23 → 21.57；
  后续 `work_v3` 将 `ACC_CAP` 24576 → 8192 增加 tile 并行度，Pass 21.64；
  **v5（22.69）**：ScatterTile 清零改向量 `Duplicate`、float 直接整块 `DataCopyPad` 写出（去掉拷贝/转换循环）、`x` 首块在 LoadPaddings 中与 paddings 并行预取、合并屏障，可见用时 6.98/8.83/7.29/9.04/6.42 → **6.61/8.58/6.69/8.55/6.17**，分数 21.64 → **22.69**；
  **v6（线上，23.91）**：新增 `TBuf xfBuf_`（32KB），half/bf16 输入分块读入后用 `Cast(xfLoc, xb, RoundMode::CAST_NONE, cnt)` 向量无损转 fp32 再参与计算（`xChunk` 上限 8192），half/bf16 输出用 `Cast` 转回后 `DataCopyPad` 写出，消除标量 half/bf16 解码/编码热循环；可见用时 6.61/8.58/6.69/8.55/6.17 → **6.68/6.83/6.84/6.70/6.35**，分数 22.69 → **23.91**；
  **v8（线上，24.21）**：把 `PIPE_ALL` 全部换成细粒度事件同步——`LoadPaddings` 用 `MTE2_S` 等 paddings（x 首块另发 `MTE2_V` / `MTE2_S`），`ScatterTile` 用 `MTE2_V→Cast→V_S`、chunk 间用 `S_MTE2`，`WriteTile` 用 `S_V→Cast→V_MTE3`（float 用 `S_MTE3`）；`Duplicate(acc,0)` 与 x 首块 DMA 并行；constant 模式 flush 用 `MTE2_MTE3`/`MTE3_MTE2` 事件替代 `PIPE_ALL`；仅多 tile 复用缓冲时保留 1 个 `PIPE_ALL`。可见用时 6.634/6.720/6.624/6.534/6.044 → **6.473/6.520/6.427/6.380/5.933**，分数 23.86/23.91 → **24.21**。
  **v7（未采纳，已回滚）**：在 v6 基础上把首 tile 的 `Duplicate` 提前到 `LoadPaddings` 与 x/paddings 预取并行、首 tile 省掉一次 `PIPE_ALL`；线上 Pass **23.88**（ID 2156304，用时 6.647/6.797/6.597/6.477/6.173），低于 23.91 → 重交 `PadV3Grad_submit`（= `work_v6/`）回滚，回滚后 Pass **23.86**（ID 2156353，用时 6.634/6.720/6.624/6.534/6.044；分数受各题最佳用时基准更新影响有小幅波动）。源码保留在 `work_v7/` 作反例存档。
  **v9/v10（未采纳，Time Limit Exceeded，已回滚）**：尝试给非 constant 路径做「小 tile + 行级跳过」提速：`blockDim` 一律取 `min(coreNum,8,yNumel)`（非 constant）/ 按行多核（constant，v9 有、v10 还原为单核）；`Process` 里 `numTiles=bnum*ceil(yNumel/(bnum*ACC_CAP))`、`tileCap=ceil(yNumel/numTiles)`（比原来 8192 的 tile 小得多 → 更多并行 + 每 tile 覆盖的 y 少）；`ScatterTile` 逐行判断 `[destBase,destBase+yLast)` 是否与当前 tile 相交，不相交则整行跳过（`while(j<cnt)` + `remRow` 记账 + 抽出的 `AdvanceOuter()`）。**结果**：v9/v10 均在可见 tc5 报 **Time Limit Exceeded**（`returncode=-9, termination=cpu_timeout`，tc1-4 被 Skipped），两次都已重交 v8 回滚。**排障**：`verify/sim_v9.py` 按新逻辑镜像（含多 block/tile/行跳过）对拍 1392 组 0 失配；另写 C++ 独立镜像 `_q6_cmirror.cpp`（同 int64/分块/while 结构，2 万组随机形状，跳过 >20000 元素的大形状）确认循环会终止且结果正确 → **逻辑本身无死循环**，TLE 疑似来自真实 kernel 里新加的多核/tile 组合与事件/缓冲区交互（或某类大形状下行扫描/分块加载量过大），原因未定位。`work_v9/`、`work_v10/` 留作反例。
  **根因已定位（v11 修复）**：`tileCap=ceil(y/numTiles)` 在 y 较小时会留下**空 tile**（如 y=9 → tileCap=2，tile 5..7 起点 ≥ 9）→ 对应核在 `Process` 里 `break` 提前退出，**未消费 `LoadPaddings` 里预取的 `MTE2_S/MTE2_V` 事件与在途 DMA** → tc5 TLE。v11 改为按比例均分边界 `[y*t/numTiles, y*(t+1)/numTiles)`（`numTiles ≤ yNumel` 保证无空 tile）+ 空 tile 用 `continue`，TLE 消失（可见 5/5 Pass）✓。
  **v11（线上，28.01，新最高）**：非 constant 用「均衡小 tile + 行级跳过 + 8 核」，其余同 v8（constant 仍单核）。可见用时 6.47/6.52/6.43/6.38/5.93 → **7.40/7.60/7.29/7.59/7.34**（可见 5 点慢约 1µs，小用例多核固定开销），但隐藏 45 点大幅提速 → 分数 24.21 → **28.01（+3.80）**。
  **v12（线上，28.04，新最高）**：在 v11 基础上给 constant 模式加按行多核（行段均分、无空核）；可见用时 7.40/7.60/7.29/7.59/7.34 → 7.53/7.68/7.49/7.64/7.40（略慢 ~0.1µs），总分 28.01 → **28.04**（+0.03，噪声级，但 Pass 且略高，保留）。
  **v13（未采纳，已回滚）**：在 v12 上给非 constant 加「整行在 tile 内 + 整行在当前 chunk 内」的**分区间无分支快路径**（edge 两端 pad 直加、reflect/symmetric 三段仿射、circular 递增回绕；`rowFullyIn/padOk` 判定；与通用路径**逐元素同一累加顺序**，数值等价）。可见用时 **7.79/8.27/7.49/8.23/7.72**（比 v12 慢 ~0.3-0.6µs），总分 **27.85**（< 28.04）→ 已重交 v12 回滚。原因：快路径条件在 while 内**逐元素判定**带来额外分支开销，而可见/小用例里「整行落在 tile 内」的行很少（tile 只覆盖 yNumel/8，多数行是边界行走通用路径）。`work_v13/`、`verify/sim_v13.py` 留作参考。
  **v14（线上，28.59，新最高）**：在 v12 基础上把多核上限 `MAX_BLOCKS` 8 → **16**（`blocks=min(coreNum,16,yNumel/rows)`，由平台 `GetCoreNumAiv()` 截断）——16 核生效，可见用时 7.53/7.68/7.49/7.64/7.40 → **7.52/7.69/7.51/7.83/6.75**，总分 28.04 → **28.59（+0.55）**。`verify/sim_v14.py` 把随机 block 扩到 16 后 1392 组 0 失配。
  **v15（未采纳，已回滚）**：`MAX_BLOCKS` 16 → **40**；Pass 但可见 tc2/3/4 用时翻倍（**12.79/11.73/15.44** vs 7.69/7.51/7.83，tc1/tc5 不变）→ 总分 **24.75**。原因：平台实际并发 block 数约 **20**（`GetCoreNumAiv()` 返回 >20），40 个 block 分 2 波执行 → 回滚 v14（28.67）。
  **v16（线上，29.96，新最高）**：`MAX_BLOCKS` 16 → **20**（正好 1 波：20 核并发）；可见 6.80/6.57/6.83（tc2-4 比 v14 快约 1µs，tc1 7.77、tc5 6.91）→ 总分 28.67 → **29.96（+1.29）**。结论：**Q6 的并行上限取 20**（≥24/40 会掉到 2 波反而变慢）。
- **离线验证**：`verify/sim_v2.py` 镜像 v2 逻辑，1548 组随机 + 定例对拍 0 失配且与 v1 逐位一致；
  `verify/sim_v9.py` 镜像 v9/v10 的「小 tile + 行跳过 + 多核 constant」逻辑（1392 组含多 block 对拍 0 失配）；`verify/sim_v11.py` 镜像 v11 的均衡 tile 边界 + v12 constant 多核（1392 组 0 失配）；`verify/sim_v13.py` 镜像 v13 的整行分区间快路径（1392 组 0 失配）；`verify/sim_v14.py` 镜像 v14（随机 blocks 含 11/16，1392 组 0 失配）；`verify/sim_v15.py` 镜像 v15/v16（随机 blocks 含 20/32/40，1392 组 0 失配）；
  `verify/tmp/test_half.cpp` 验证 fp16 快速转换与标准解码在全部 65536 个输入上一致。

## 目录导航

| 路径 | 说明 |
| :-- | :-- |
| `PadV3Grad_submit/` | 提交快照（对应 `work_v16`，与线上一致，29.96） |
| `PadV3Grad_submit_v14/` | v14 备份（28.59 回滚点） |
| `PadV3Grad_submit_v12/` | v12 备份（28.04 回滚点） |
| `PadV3Grad_submit_v11/` | v11 备份（28.01 回滚点） |
| `PadV3Grad_submit_v8/` | v8 备份（24.21 回滚点） |
| `PadV3Grad_submit_v6/` | v6 备份（23.86/23.91 回滚点） |
| `PadV3Grad_submit_v5/` | v5 备份（22.69） |
| `PadV3Grad_submit_v3/` | v3 备份（21.64） |
| `PadV3Grad_submit_v1/` | v1 备份（19.23） |
| `work_v2/` ~ `work_v16/` | 优化实验副本（v5 预取+屏障合并，v6 向量 Cast half/bf16 输入输出，v7 首 tile 屏障合并未提分已回滚，v8 细粒度事件同步；`work_v11` 均衡小 tile + 行级跳过；`work_v12` + constant 按行多核；`work_v13` 整行快路径反例 27.85；`work_v14` 16 核 28.59；`work_v15` 40 核 2 波反例 24.75；`work_v16` 20 核 = 当前 submit 29.96） |
| `work_v9/` | `X_TILE_BYTES` 32768 → 65536 大块 DMA 候选：提交 `6b2c9352...` Pass 50/50，但按 2026-12-24 11:37 用户指令不采纳新实验，已重交 `PadV3Grad_submit/`（v8）回滚 `6b2c941c...`；仅存档 |
| `work_tle_skip_a/`、`work_v10/` | 「小 tile + 行级跳过 + 多核」TLE 反例（`work_tle_skip_a` = 非 constant 改动 + constant 按行多核；`work_v10` = 仅非 constant 改动），空 tile 导致空闲核留未消费预取事件 → tc5 TLE，见 v9/v10 与踩坑说明 |
| `work_v6_merged_barrier/` | 另一会话提交的合并屏障候选归档（基于 v5，未含 v6 向量 Cast） |
| `优化记录_v2.md` | v2 改动、验证、踩坑与计时对比 |
| `ref/` | 官方 PadV3Grad 参考实现（aclnn / op_api / op_host） |
| `verify/` | `sim_v2.py`、`tmp/test_half.cpp`、桩头文件 |
| `code/`、`template.zip` | 平台模板 |

## 踩坑

- Ascend C kernel 禁止 `float` 与 `unsigned int` 直接互转：`static_cast<float>(uint32_t)` 编译报错，
  需先转 `int32_t` 再转 `float`。

- **教训（v9/v10 TLE）**：多核 kernel 里**不能有空闲核**——只要某个 block 在 tile 循环里提前退出，`LoadPaddings` 中预取的 `SetFlag<MTE2_S/MTE2_V>` 与在途 DMA 就永远没人 `WaitFlag`，可见 tc5 直接 `cpu_timeout`（Time Limit Exceeded）。切 tile 必须保证每个核至少 1 个非空 tile（按比例均分边界），或空闲核显式 drain 事件。

- **教训（v13）**：把「行级快路径」的判定放进逐元素 `while` 里会拖慢通用路径（每元素多 2-4 次比较/分支），而小用例里满足「整行在 tile 内」的行很少 → 反而变慢（28.04 → 27.85）。行级分支要在行首一次性判定，或干脆按行组织循环。

- **教训（v15）**：多核不是越多越好——block 数超过平台并发度（约 20）会分波执行，耗时翻倍（40 核 24.75）。Q6 最优 `MAX_BLOCKS=20`。

> 2026-12-24 14:20 起：线上与 `submit/` 保持最高分版本 `work_v16`（29.96）。
