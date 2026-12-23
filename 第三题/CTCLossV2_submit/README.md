# CTCLossV2 · Ascend 910B

本工程实现 CANNJudge 第三题。数值基准为随题提供的 `samples/reference.py`。本地测试文件与平台只读模板分开维护。

## 输入输出

- `log_probs[T,N,C]` 为连续 ND float32。标签和长度张量分别支持 int32 和 int64。
- `neg_log_likelihood[N]` 是每个样本的损失。按本题参考实现，`reduction` 不再聚合它。
- `log_alpha[N,T,U]` 记录前向状态，U 由最大有效标签长度乘二加一得到。形状推导只使用目标长度确定输出尺寸。状态递推、重复标签判定、窗口变化和损失计算在设备端执行。
- 对批量输入，按题目参考程序的样本起点和紧凑行步长计算地址。写回时限制在实际分配范围内，空隙清零。该布局有别于常规 CTC 的连续批量布局。

## 计算过程

空白状态可以停留或前进一步。遇到不同的相邻标签，允许跳过中间的空白状态。左右两个游标分别记录本行能达到的状态区间。每行通过减去最大值、计算指数和及取对数来合并三条路径。片上缓存放不下一行时，分块处理并保留前一块末尾的两个状态，每核独立使用工作区。

## 编译和验证

在已加载 CANN 9.0.0 的 Linux x86_64 环境中，从本目录运行。CPU 模拟需要 NumPy、tikicpulib、GoogleTest 1.14.0 和 nlohmann/json 3.11.3。请把下面两个目录替换为实际依赖路径。

```bash
export GTEST_SOURCE_DIR=/path/to/googletest-1.14.0
export NLOHMANN_JSON_INCLUDE_DIR=/path/to/include
bash build.sh -j4
bash tests/ut/run.sh
python3 samples/check_extra.py
```

第二条测试命令会单独启动 differential 测试并提供数据目录。直接运行常规 UT 时，未提供该目录会显示此项跳过。扩展测试固定随机种子，覆盖不同时间长度、重复标签、可变有效长度、混合整数类型、多样本、空目标、无穷值和分块边界。通过缩小分块容量触发跨块逻辑，逐元素与参考实现比较两个输出，并检查缓冲区末尾的保护字节。

安装包位于 `build/custom_opp_ubuntu_x86_64.run`。如需在有设备的环境运行官方样例，可执行 `DEVICE_ID=0 bash build.sh -j4 -e`。
