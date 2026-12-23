#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
import torch_npu
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@register("function_batchnormgatherstats")
class batchnormgatherstats(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_tensor = input_data.kwargs["input"]
        total_sum = input_data.kwargs["totalSum"]
        totalSquareSum = input_data.kwargs["totalSquareSum"]
        count = input_data.kwargs["sampleCount"]
        mean = input_data.kwargs["mean"]
        var = input_data.kwargs["variance"]
        momentum = input_data.kwargs["momentum"]
        eps = input_data.kwargs["eps"]

        if self.device == "npu":
            if self.device_id == 0:
                torch.npu.set_compile_mode(jit_compile=False)
            elif self.device_id == 1:
                torch.npu.set_compile_mode(jit_compile=True)

        if self.device == "npu":
            output = torch_npu.batch_norm_gather_stats_update(
                input_tensor, total_sum, totalSquareSum, mean, var, momentum, eps, count
            )

        def expect_cpu_out(
            cpu_sum,
            cpu_square_sum,
            cpu_running_mean,
            cpu_running_var,
            momentum,
            eps,
            cpu_counts,
        ):
            count_sum = torch.sum(cpu_counts)
            if not bool(count_sum > 0):
                raise ValueError(
                    "SyncBatchNormGatherStats CPU golden requires "
                    f"sum(sampleCount) > 0, got {count_sum.item()}"
                )

            cpu_sum = torch.sum(cpu_sum, dim=[0])
            cpu_square_sum = torch.sum(cpu_square_sum, dim=[0])
            cpu_mean = cpu_sum / count_sum
            cpu_square_mean = cpu_square_sum / count_sum
            cpu_var = cpu_square_mean - cpu_mean * cpu_mean

            variance_for_invstd = (
                cpu_var.float() if cpu_var.dtype != torch.float32 else cpu_var
            )
            variance_with_eps = variance_for_invstd + eps
            if not bool(torch.all(variance_with_eps > 0)):
                invalid_channels = torch.nonzero(
                    ~(variance_with_eps > 0).reshape(-1), as_tuple=False
                ).reshape(-1)
                raise ValueError(
                    "SyncBatchNormGatherStats CPU golden requires "
                    "cpu_var + eps > 0 for every channel, "
                    f"invalid flattened channel indices {invalid_channels.tolist()}"
                )

            cpu_invstd = 1 / torch.sqrt(variance_with_eps)
            if cpu_var.dtype != torch.float32:
                cpu_invstd = cpu_invstd.half()

            cpu_running_mean = momentum * cpu_mean + (1 - momentum) * cpu_running_mean
            cpu_running_var = momentum * cpu_var + (1 - momentum) * cpu_running_var

            # pylint:disable=too-many-return-values
            return cpu_mean, cpu_invstd, cpu_running_mean, cpu_running_var

        if self.device == "cpu":
            output = expect_cpu_out(
                total_sum, totalSquareSum, mean, var, momentum, eps, count
            )

        return output[0], output[1]


@register("function_batchnormgatherstats_pgacl")
class batchnormgatherstats_pgacl(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        input_tensor = input_data.kwargs.pop("input")
        try:
            input_args, output_packages = super().init_by_input_data(input_data)
        finally:
            input_data.kwargs["input"] = input_tensor

        from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr

        mean = input_data.kwargs["mean"]
        if mean.shape == torch.Size([]):
            input_args[3] = TensorPtr()
        variance = input_data.kwargs["variance"]
        if variance.shape == torch.Size([]):
            input_args[4] = TensorPtr()

        return input_args, output_packages
