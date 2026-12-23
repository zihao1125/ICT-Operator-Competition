#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ConcatD 寻址逻辑验证脚本（与 op_kernel/concat_d.h 的 C++ 实现逐行对应，纯 Python、无第三方依赖）

验证两件事：
  1. 正确性：把 kernel 产生的每个 (src 区间 -> dst 区间) 搬运描述真正执行一遍，
     结果必须与"按 axis 顺序拼接"的参考结果完全一致（逐字节）。
  2. 分区性：所有核写入的字节集合必须是 [0, totalBytes) 的**严格划分**
     （不重叠、不遗漏）—— 这是多核并行安全的前提。

运行：python simulate_concat_d.py
"""

import random

BLOCK = 32
MAX_ROW_PER_DMA = 65535


def make_buf(n, seed):
    """确定性的伪随机字节串，用于发现错位/覆盖问题"""
    rnd = random.Random(seed)
    return bytes(rnd.getrandbits(8) for _ in range(n)) if n else b''


def tiling(shapes, axis, itemsize, tile_bytes):
    rank = len(shapes[0])
    ax = axis + rank if axis < 0 else axis
    outer, inner_tail = 1, 1
    for d in range(rank):
        if d == ax:
            continue
        if d < ax:
            outer *= shapes[0][d]
        else:
            inner_tail *= shapes[0][d]
    row_bytes = [s[ax] * inner_tail * itemsize for s in shapes]
    out_row_bytes = sum(row_bytes)
    return ax, outer, out_row_bytes, row_bytes, tile_bytes


def kernel_run(shapes, axis, itemsize, tile_bytes, block_dim, bufs):
    """逐行复刻 concat_d.h 中 Process / LocateStart / NextDesc 的逻辑"""
    ax, outer, out_row_bytes, row_bytes, tile_bytes = tiling(shapes, axis, itemsize, tile_bytes)
    total = outer * out_row_bytes
    out = bytearray(total)
    written = bytearray(total)  # 0/1 标记，用于检查严格划分
    n_in = len(shapes)

    for blk in range(block_dim):
        begin = total * blk // block_dim
        end = total * (blk + 1) // block_dim
        if begin >= end:
            continue

        # ---- LocateStart：把线性字节下标映射成 (输入, 行号, 行内偏移) ----
        cur_t, cur_o, row_off, prefix = 0, 0, 0, 0
        remain, found = begin, False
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
            if cur_o >= outer or rb <= 0:
                if rb > 0:
                    prefix += rb
                cur_t += 1
                cur_o, row_off = 0, 0
                if cur_t >= n_in:
                    break
                continue

            remain_in_row = rb - row_off
            budget = end - cursor

            if row_off == 0 and remain_in_row <= tile_bytes and budget >= rb:
                # 常规路径：多行合批（src 连续，dst 按 out_row_bytes 跨步）
                ub_row = (rb + BLOCK - 1) // BLOCK * BLOCK
                per_batch = max(1, tile_bytes // ub_row)
                per_batch = min(per_batch, MAX_ROW_PER_DMA)
                rows = min(budget // rb, outer - cur_o, per_batch)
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
            else:
                # 行内切段：单行超 UB，或起点落在行中间 / 预算不足一整行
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


def reference_concat(shapes, axis, bufs, outer, row_bytes, out_row_bytes):
    """按 (输入, 行) 直接拼出期望结果：out[o][prefix_i : prefix_i+rb] = buf_i[o][:]"""
    total = outer * out_row_bytes
    out = bytearray(total)
    prefix = 0
    for rb, buf in zip(row_bytes, bufs):
        for o in range(outer):
            out[o * out_row_bytes + prefix: o * out_row_bytes + prefix + rb] = buf[o * rb:(o + 1) * rb]
        prefix += rb
    return bytes(out)


def reference_multi(shapes, axis, bufs, itemsize):
    """完全独立的参考实现：用多维下标逐个元素求源地址（不走"行"模型），
       仅用于小形状，用来交叉验证"行模型"本身没有写错。"""
    import itertools

    rank = len(shapes[0])
    ax = axis + rank if axis < 0 else axis
    out_shape = list(shapes[0])
    out_shape[ax] = sum(s[ax] for s in shapes)
    out_st = [1] * rank
    for d in range(rank - 2, -1, -1):
        out_st[d] = out_st[d + 1] * out_shape[d + 1]
    src_st = []
    for s in shapes:
        st = [1] * rank
        for d in range(rank - 2, -1, -1):
            st[d] = st[d + 1] * s[d + 1]
        src_st.append(st)

    out = bytearray(_prod(out_shape) * itemsize)
    for idx in itertools.product(*[range(n) for n in out_shape]):
        k = idx[ax]
        pick = len(shapes) - 1
        for i, s in enumerate(shapes):
            if k < s[ax]:
                pick = i
                break
            k -= s[ax]
        src = list(idx)
        src[ax] = k
        off = sum(src[d] * src_st[pick][d] for d in range(rank))
        o_off = sum(idx[d] * out_st[d] for d in range(rank))
        out[o_off * itemsize:(o_off + 1) * itemsize] = bufs[pick][off * itemsize:(off + 1) * itemsize]
    return bytes(out)


def check_case_independent(shapes, axis, itemsize, tile_bytes, block_dim, seed=0):
    """小形状下再用多维下标参考实现交叉验证一次"""
    bufs = [make_buf(int(_prod(s)) * itemsize, seed + i) for i, s in enumerate(shapes)]
    if _prod(shapes[0]) * len(shapes) > 4096:
        return
    got = kernel_run(shapes, axis, itemsize, tile_bytes, block_dim, bufs)
    ref = reference_multi(shapes, axis, bufs, itemsize)
    if got != ref:
        raise AssertionError(f'indep mismatch: shapes={shapes} axis={axis} itemsize={itemsize}')


def check_case(shapes, axis, itemsize, tile_bytes, block_dim, seed=0):
    bufs = [make_buf(int(_prod(s)) * itemsize, seed + i) for i, s in enumerate(shapes)]
    ax, outer, out_row_bytes, row_bytes, _ = tiling(shapes, axis, itemsize, tile_bytes)
    got = kernel_run(shapes, axis, itemsize, tile_bytes, block_dim, bufs)
    ref = reference_concat(shapes, axis, bufs, outer, row_bytes, out_row_bytes)
    if got != ref:
        diff = sum(1 for a, b in zip(got, ref) if a != b)
        raise AssertionError(f'mismatch {diff} bytes: shapes={shapes} axis={axis} '
                             f'itemsize={itemsize} tile={tile_bytes} blocks={block_dim}')
    if sum(row_bytes) != out_row_bytes:
        raise AssertionError('row bytes sum')
    del ax
    # 小形状再与"多维下标"参考实现交叉验证，避免行模型与验证脚本同源同错
    if _prod(shapes[0]) * len(shapes) <= 512:
        check_case_independent(shapes, axis, itemsize, tile_bytes, block_dim, seed + 100000)


def _prod(shape):
    p = 1
    for d in shape:
        p *= d
    return p


def main():
    random.seed(20261209)
    cases = 0

    # 1) 小规模穷举：rank 1~4 × N 1~4 × 所有 axis × 所有 itemsize × 多种 UB/核数
    for rank in range(1, 5):
        for n_in in range(1, 5):
            for axis in range(rank):
                for itemsize in (1, 2, 4, 8):
                    for _ in range(3):
                        base = [random.randint(1, 4) for _ in range(rank)]
                        shapes = []
                        for _i in range(n_in):
                            s = list(base)
                            s[axis] = random.randint(0, 4)
                            shapes.append(tuple(s))
                        if sum(s[axis] for s in shapes) == 0:
                            continue
                        for tile in (32, 64, 128, 65536):
                            for blocks in (1, 2, 3, 8, 64):
                                check_case(shapes, axis, itemsize, tile, blocks, cases)
                                cases += 1

    # 2) 定向大用例：跨核切分、行合批、单行超 UB 切段、8 维
    big = [
        ([(97, 13), (5, 13)], 0, 4, 65536),
        ([(3, 100003), (3, 7)], 1, 4, 2048),
        ([(7, 3, 129), (7, 5, 129)], 1, 2, 1024),
        ([(2, 3, 4, 5), (2, 3, 4, 7)], 3, 4, 512),
        ([(1, 1, 1, 1, 1, 1, 1, 33), (1, 1, 1, 1, 1, 1, 1, 1)], 7, 8, 128),
        ([(64, 2048), (64, 2048), (64, 1)], 1, 4, 65536),
        ([(1, 65537), (1, 1)], 1, 1, 4096),
        ([(5, 3), (5, 3), (5, 3), (5, 3), (5, 3)], 1, 2, 64),
    ]
    for shapes, axis, itemsize, tile in big:
        for blocks in (1, 5, 20, 64):
            check_case(shapes, axis, itemsize, tile, blocks, cases + 1)
            cases += 1

    # 3) 随机：rank 1~8、随机 axis/N/shape/UB/核数
    for _ in range(300):
        rank = random.randint(1, 8)
        axis = random.randint(0, rank - 1)
        n_in = random.randint(1, 6)
        base = [random.randint(1, 8) for _ in range(rank)]
        shapes = []
        for _i in range(n_in):
            s = list(base)
            s[axis] = random.randint(0, 20)
            shapes.append(tuple(s))
        if sum(s[axis] for s in shapes) == 0:
            continue
        itemsize = random.choice([1, 2, 4, 8])
        tile = random.choice([32, 64, 256, 1024, 4096, 65536])
        blocks = random.choice([1, 2, 3, 7, 16, 32, 64])
        check_case(shapes, axis, itemsize, tile, blocks, cases + 7)
        cases += 1

    print('ALL PASS: %d cases (correctness + strict partition)' % cases)


if __name__ == '__main__':
    main()
