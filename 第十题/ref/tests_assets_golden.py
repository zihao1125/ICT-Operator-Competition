#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""sync_batch_norm_gather_stats 算子 golden（TTK TestSpec）。

公式（float32 域；count = Σ sample_count；momentum / eps 为属性）：
    batch_mean   = total_sum / count
    stat_var     = total_square_sum / count − batch_mean²
    batch_invstd = 1 / sqrt(stat_var + eps)
    mean_out     = (1 − momentum) · mean + momentum · batch_mean
    var_out      = (1 − momentum) · variance + momentum · stat_var · count/(count−1)

通路：kernel、aclnnSyncBatchNormGatherStats。
dtype：FLOAT16 / BF16 / FLOAT，sample_count 为 INT32。
"""

import numpy
import torch

__spec__ = {
    "sync_batch_norm_gather_stats": "GatherStatsKernelSpec",
    "SyncBatchNormGatherStats": "GatherStatsKernelSpec",
    "aclnnSyncBatchNormGatherStats": "AclnnGatherStatsTestSpec",
}

__golden__ = {"kernel": {"sync_batch_norm_gather_stats": "gather_stats_golden"}}

_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_DEFAULT_MOMENTUM = 0.001
_DEFAULT_EPS = 0.01


def _first_dtype_name(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    return str(value).lower().strip().strip("'\"() ")


def _resolve_out_dtype(kwargs, fallback=None):
    for key in ("output_dtypes", "output_dtype", "out_dtypes", "out_dtype"):
        name = _first_dtype_name(kwargs.get(key))
        if name in _TORCH_DTYPE:
            return _TORCH_DTYPE[name]
    declared = kwargs.get("tensor_dtypes")
    if declared:
        name = (
            _first_dtype_name(declared[-1])
            if isinstance(declared, (list, tuple))
            else _first_dtype_name(declared)
        )
        if name in _TORCH_DTYPE:
            return _TORCH_DTYPE[name]
    return fallback


def _as_torch(value):
    if value is None or isinstance(value, torch.Tensor):
        return value
    array = numpy.asarray(value)
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(numpy.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _attr_float(kwargs, name, default):
    value = kwargs.get(name, default)
    if isinstance(value, (list, tuple)):
        value = value[0] if value else default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _count_all(sample_count):
    """样本总数：sample_count 为 int32 张量，元素和为参与统计的样本数。"""
    sc = _as_torch(sample_count)
    return int(sc.to(torch.int64).sum().item())


def _gather_stats(
    total_sum, total_square_sum, sample_count, mean, variance, momentum, eps
):
    ts = _as_torch(total_sum).to(torch.float32)
    tss = _as_torch(total_square_sum).to(torch.float32)
    rm = _as_torch(mean).to(torch.float32)
    rv = _as_torch(variance).to(torch.float32)

    # total_sum / total_square_sum 为各设备的通道部分和（形状 (WS, C) 或 (C,)），先按设备维求和
    if ts.dim() > 1:
        ts = ts.reshape(ts.shape[0], -1).sum(dim=0)
        tss = tss.reshape(tss.shape[0], -1).sum(dim=0)
    cnt = float(_count_all(sample_count))
    cnt_t = torch.tensor(cnt)
    reci = 1.0 / cnt_t
    stat_mean = ts * reci
    stat_var = tss * reci - stat_mean * stat_mean
    batch_invstd = 1.0 / torch.sqrt(stat_var + eps)
    new_mean = rm * (1.0 - momentum) + stat_mean * momentum
    new_var = rv * (1.0 - momentum) + stat_var * (cnt_t / (cnt_t - 1.0) * momentum)
    return [stat_mean, batch_invstd, new_mean, new_var]


def _cast_result(result, out_dtype):
    if out_dtype is None or result.dtype == out_dtype:
        return result
    return result.to(out_dtype)


class ThirdPartyImpl:
    """float32 域等价公式实现。"""

    def __init__(self, **kwargs):
        pass

    def __call__(
        self, total_sum, total_square_sum, sample_count, mean, variance, **kwargs
    ):
        out_dtype = _resolve_out_dtype(kwargs, None)
        outs = _gather_stats(
            total_sum,
            total_square_sum,
            sample_count,
            mean,
            variance,
            _attr_float(kwargs, "momentum", _DEFAULT_MOMENTUM),
            _attr_float(kwargs, "eps", _DEFAULT_EPS),
        )
        return [_cast_result(o, out_dtype) for o in outs]


class GatherStatsKernelSpec:
    """kernel/GEIR 流程（op_name = sync_batch_norm_gather_stats）。"""

    @staticmethod
    def golden(total_sum, total_square_sum, sample_count, mean, variance, **kwargs):
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        a = numpy_to_torch_tensor(total_sum)
        out_dtype = _resolve_out_dtype(kwargs, a.dtype)
        outs = _gather_stats(
            a,
            numpy_to_torch_tensor(total_square_sum),
            sample_count,
            numpy_to_torch_tensor(mean),
            numpy_to_torch_tensor(variance),
            _attr_float(kwargs, "momentum", _DEFAULT_MOMENTUM),
            _attr_float(kwargs, "eps", _DEFAULT_EPS),
        )
        return [torch_to_numpy_tensor(_cast_result(o, out_dtype)) for o in outs]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


class AclnnGatherStatsTestSpec:
    """aclnnSyncBatchNormGatherStats 流程。

    接口签名（op_api/aclnn_sync_batch_norm_gather_stats.cpp）：
        (totalSum, totalSquareSum, sampleCount, mean, variance, momentum, eps,
         batchMean, batchInvstd)
    其中 mean / variance 为 in-out（动量更新后回写），batchMean / batchInvstd 为纯输出；
    因此本 golden 返回 4 个量，顺序与 kernel 一致（batchMean, batchInvstd, mean, variance）。
    """

    @staticmethod
    def golden(*args, **kwargs):
        """TTK 按 aclnn 接口顺序把全部参数作为位置参数传入，这里逐位解析。"""
        a = list(args)
        totalSum, totalSquareSum, sampleCount, mean, variance = (
            a[0],
            a[1],
            a[2],
            a[3],
            a[4],
        )
        momentum = (
            a[5]
            if len(a) > 5 and not torch.is_tensor(a[5])
            else kwargs.get("momentum", 0.001)
        )
        eps = (
            a[6]
            if len(a) > 6 and not torch.is_tensor(a[6])
            else kwargs.get("eps", 0.01)
        )
        out_dtype = _resolve_out_dtype(kwargs, None)
        outs = _gather_stats(
            totalSum,
            totalSquareSum,
            sampleCount,
            mean,
            variance,
            float(momentum),
            float(eps),
        )
        return [_cast_result(o, out_dtype) for o in outs]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = GatherStatsKernelSpec.tolerance


def gather_stats_golden(
    total_sum, total_square_sum, sample_count, mean, variance, **kwargs
):
    """__golden__ 入口（旧加载器只做模块级属性查找）。"""
    return GatherStatsKernelSpec.golden(
        total_sum, total_square_sum, sample_count, mean, variance, **kwargs
    )
