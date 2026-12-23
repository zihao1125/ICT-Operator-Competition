# LayerNormV3 · Ascend 910B

[第四题](https://cannjudge.cn/public/ictcompetition/layernormv3) 的 Ascend C 实现。本目录为独立工程。在线编辑器仅提交 `op_host`、`op_kernel` 中的 7 个源码文件，扩展测试留在本地。

## 数据布局

对连续 ND 输入，从 `begin_norm_axis` 起把后面的维度合并为一行。比如输入形状为 `[4,6,8]`、起始轴为 1 时，共 4 行，每行 48 个值。输出 `y` 与输入同形，`mean` 和 `rstd` 保留维数，形状为 `[4,1,1]`。均值和方差按每行计算，方差使用总体方差。输出的第三项是加上 epsilon 后的逆标准差。

`begin_params_axis` 控制仿射参数的作用范围。权重和偏置在连续后缀上按扁平索引循环。短前缀参数在符合随题参考程序扩维条件时按元素展开。Host 校验轴、计算行宽、根据片上容量选择分块。每核处理相互独立的行，长行分块归约，再读入执行仿射变换，尾块只写回有效字节。

| x、y | gamma、beta | mean、rstd | 模板键 |
|---|---|---|---:|
| FP32 | FP32 | FP32 | 0 |
| FP16 | FP16 | FP16 | 1 |
| BF16 | BF16 | BF16 | 2 |
| FP16 | FP32 | FP32 | 3 |
| BF16 | FP32 | FP32 | 4 |
| FP16 | FP32 | FP16 | 5 |
| BF16 | FP32 | BF16 | 6 |

前五组对应 [CANN 的五种类型组合](https://gitcode.com/cann/ops-nn/issues/8445)。后两组补充支持随题 Python 程序返回低精度统计量的情形。Host 读取统计量的输出描述，选择相应的模板。传入空的可选输出指针时，内核跳过该项写回。

## 本地复验

使用 CANN 9.0.0，Python 环境需要 NumPy 和 ml_dtypes。加载 CANN 环境后执行下面命令，依赖路径按实际位置设置。

```bash
export GTEST_SOURCE_DIR=/path/to/googletest-1.14.0
export NLOHMANN_JSON_INCLUDE_DIR=/path/to/include
bash build.sh -j4
bash tests/ut/run.sh
python3 samples/check_extra.py
```

第一次运行常规 UT 时，differential 因未传入数据目录显示跳过。最后一条命令单独生成数据并调用它，覆盖七种类型组合、单元素、常量行、非对齐尾部、广播和跨分块输入。比较三个输出并检查写回边界。测试在 tikicpulib 上运行。安装包不含 CPU 测试程序。

随题参考代码在低精度输入上存在中间舍入。实现按输入类型计算归一化，统计量按输出声明类型写回。BF16 顺序归约偏重数值一致性，长行性能有优化空间。不同 NumPy 和 ml_dtypes 版本的类型提升规则可能影响对照结果。

## 本地测试记录

WSL Ubuntu、CANN 9.0.0、NumPy 1.26.4、ml_dtypes 0.5.4。官方 FP32 样例按随题校验器检查，y、mean、rstd 超出容差的元素分别为 0/192、0/4、0/4。扩展测试通过 73/73，包含 42 组与样例同形的随机输入。参考结果来自未修改的 `samples/reference.py`。混合精度时，先按该程序产生统计量，再转成调用方要求的输出类型用于比较。

下表记录严格按位比较的差异元素数。脚本另外以 FP32 的 1e-4、FP16 和 BF16 的 1e-3 作为相对与绝对容差，判定每个元素是否合格。所有差异均在本地容差内。

| 模板键 | y | mean | rstd |
|---|---:|---:|---:|
| 0 | 3369/9995 | 28/47 | 16/47 |
| 1 | 0/1478 | 0/32 | 0/32 |
| 2 | 0/1502 | 0/33 | 0/33 |
| 3 | 0/1529 | 0/33 | 0/33 |
| 4 | 0/1556 | 0/32 | 0/32 |
| 5 | 2/1430 | 1/30 | 0/30 |
| 6 | 0/1430 | 0/30 | 0/30 |

这些数值只覆盖本地生成的样本。平台评测结果单独保存在 [results](../results/)。
