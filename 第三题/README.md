# 第 3 题 · CTCLossV2

[提交 #2091520](results/2091520.md) 在 CANNJudge 评测通过，5 个公开测试点的输出错误占比均为 0.00%。[成绩快照](../README.md#成绩快照)记录了团队分数。

前向递推在设备端完成，标签类型与长度类型分别分派，支持 int32 和 int64。

- [工程与构建说明](CTCLossV2_submit/README.md)
- [Host](CTCLossV2_submit/op_host/) 和 [Kernel](CTCLossV2_submit/op_kernel/)
- [单元测试](CTCLossV2_submit/tests/ut/) 和 [随题参考程序](CTCLossV2_submit/samples/reference.py)
- [完整源码包](CTCLossV2_submit.zip)
