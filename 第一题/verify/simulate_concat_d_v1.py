#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ConcatD v1（work_v1）寻址逻辑验证：复用 simulate_concat_d.py 的测试用例与参考实现，
只把 kernel_run 替换为与 work_v1/op_kernel/concat_d.h 完全对应的逻辑
（LocateStart byteBegin==0 无除法快路径、NextDesc 缓存行字节数/跳过除法、单行快速路径）。
运行：python simulate_concat_d_v1.py
"""

import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('base', os.path.join(_HERE, 'simulate_concat_d.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

BLOCK = base.BLOCK
MAX_ROW_PER_DMA = base.MAX_ROW_PER_DMA


def kernel_run_v1(shapes, axis, itemsize, tile_bytes, block_dim, bufs):
    """逐行复刻 work_v1 concat_d.h 中 Process / LocateStart / NextDesc 的逻辑"""
    ax, outer, out_row_bytes, row_bytes, tile_bytes = base.tiling(shapes, axis, itemsize, tile_bytes)
    total = outer * out_row_bytes
    out = bytearray(total)
    written = bytearray(total)
    n_in = len(shapes)

    for blk in range(block_dim):
        begin = total * blk // block_dim
        end = total * (blk + 1) // block_dim
        if begin >= end:
            continue

        # ---- LocateStart ----
        cur_t, cur_o, row_off, prefix = 0, 0, 0, 0
        found = False
        if begin == 0:
            for i in range(n_in):
                if row_bytes[i] != 0:
                    cur_t, cur_o, row_off, prefix = i, 0, 0, 0
                    found = True
                    break
        else:
            remain = begin
            for i in range(n_in):
                rb = row_bytes[i]
                if rb == 0:
                    continue
                tensor_bytes = outer * rb
                if remain < tensor_bytes:
                    cur_t, cur_o, row_off = i, remain // rb, remain % rb
                    found = True
                    break
                remain -= tensor_bytes
                prefix += rb
        if not found:
            continue
        cursor = begin

        # ---- NextDesc ----
        while cursor < end:
            rb = row_bytes[cur_t]
            if cur_o >= outer or rb == 0:
                if rb != 0:
                    prefix += rb
                cur_t += 1
                cur_o, row_off = 0, 0
                if cur_t >= n_in:
                    break
                continue

            remain_in_row = rb - row_off
            budget = end - cursor

            if row_off == 0 and remain_in_row <= tile_bytes:
                rows = 0
                if budget >= rb:
                    rows_left = outer - cur_o
                    if rows_left == 1:
                        rows = 1
                    else:
                        rows = budget // rb
                        if rows > rows_left:
                            rows = rows_left
                        if rows > 1:
                            ub_row = (rb + BLOCK - 1) // BLOCK * BLOCK
                            per_batch = 1 if ub_row == 0 else tile_bytes // ub_row
                            if per_batch == 0:
                                per_batch = 1
                            if per_batch > MAX_ROW_PER_DMA:
                                per_batch = MAX_ROW_PER_DMA
                            if rows > per_batch:
                                rows = per_batch
                if rows >= 1:
                    src_base = cur_o * rb
                    dst_base = cur_o * out_row_bytes + prefix
                    for r in range(rows):
                        s = src_base + r * rb
                        d = dst_base + r * out_row_bytes
                        assert b'\x01' not in written[d:d + rb], 'overlap(dma)'
                        out[d:d + rb] = bufs[cur_t][s:s + rb]
                        written[d:d + rb] = b'\x01' * rb
                    cursor += rows * rb
                    cur_o += rows
                    continue

            # 行内切段
            chunk = min(remain_in_row, tile_bytes, budget)
            assert chunk > 0
            s = cur_o * rb + row_off
            d = cur_o * out_row_bytes + prefix + row_off
            assert b'\x01' not in written[d:d + chunk], 'overlap(chunk)'
            out[d:d + chunk] = bufs[cur_t][s:s + chunk]
            written[d:d + chunk] = b'\x01' * chunk
            cursor += chunk
            row_off += chunk
            if row_off >= rb:
                row_off, cur_o = 0, cur_o + 1

    assert written.count(0) == 0, 'missing bytes: %d' % written.count(0)
    return bytes(out)


if __name__ == '__main__':
    base.kernel_run = kernel_run_v1
    base.main()
