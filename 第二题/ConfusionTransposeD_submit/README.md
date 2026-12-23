# ConfusionTransposeD

Ascend 910B 上的 Ascend C 自定义算子。输入和输出均为连续 ND 张量，数据类型相同。
`transpose_first=true` 时先按 `perm` 置换输入的轴，再 reshape 为 `shape`。
`transpose_first=false` 时先 reshape 为 `shape`，再按 `perm` 置换轴。

## 构建与验证

加载 CANN 9.0.0 或 9.1.0 环境。运行样例需要 Python 的 numpy、ml_dtypes 和 torch。
运行本地 UT 还需要 CANN 的 tikicpulib、GoogleTest 源码（建议 1.14.0）和
nlohmann/json 头文件（建议 3.11.3）。

```bash
source /path/to/cann/set_env.sh
bash build.sh -j4
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include GTEST_SOURCE_DIR=/path/to/googletest bash build.sh -j4 -u
DEVICE_ID=0 bash build.sh -j4 -e
```

构建产物位于 `build/custom_opp_*.run`。`-u` 在 CPU 上运行 Host 形状推导、tiling 测试和
Kernel 模拟测试，并用 `samples/reference.py` 的输出校验首个样例。`-e` 在有昇腾设备的环境
中通过 ACLNN 运行同一样例。样例的输入、属性和预期输出规格见 `samples/case.json`。
