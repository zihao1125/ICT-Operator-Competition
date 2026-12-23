# 第 2 题 · ConfusionTransposeD

[提交 #2091098](results/2091098.md) 在 CANNJudge 评测通过，5 个公开测试点的输出错误占比均为 0.00%。[成绩快照](../README.md#成绩快照)记录了团队分数。

根据 `transpose_first` 决定转置与变形的顺序。完整工程包含在线提交需要的自定义头文件。

- [工程与构建说明](ConfusionTransposeD_submit/README.md)
- [Host](ConfusionTransposeD_submit/op_host/) 和 [Kernel](ConfusionTransposeD_submit/op_kernel/)
- [单元测试](ConfusionTransposeD_submit/tests/ut/) 和 [随题参考程序](ConfusionTransposeD_submit/samples/reference.py)
- [完整源码包](ConfusionTransposeD_submit.zip)

## 重交 / 回滚注意事项（2026-12-24 02:01 补记）

- 本题模板只有 7 个可编辑文件，**不含 `op_host/confusion_transpose_d_shape.h`**；而 `confusion_transpose_d_infershape.cpp` 与 `confusion_transpose_d_tiling.cpp` 都 `#include "confusion_transpose_d_shape.h"`。因此通过 API 重交时，`files` 数组必须额外带上这个自定义头文件（路径 `op_host/confusion_transpose_d_shape.h`，内容取自 `ConfusionTransposeD_submit/op_host/`），否则平台判 **Compile Error**（2026-12-24 01:57 首次重交即因此失败）。
- 2026-12-24 01:55（北京时间）队友账号对第 2 题的一次提交 Compile Error，导致团队第 2 题分数归 0、总分从 852.40 掉到 738.46；02:01 由本账号（张艺箫）用上述方式重交归档通过版本，**Pass 39.53**（ID 2157405，线上 id `6b2c0c75cab5116c9f3e21c5`，可见用时 6.62/5.55/4.62/5.39/4.55），团队总分恢复并升到 857.05。
- 归档版本 `ConfusionTransposeD_submit/` 目前仍是最新通过版本（与线上最新一致）；`_mk_payload.py`（工作区临时脚本，不入库）里 q2 的 files 列表已包含该自定义头文件。
