#!/usr/bin/python3
"""Mirror of MultilabelMarginLoss kernel (count + heapsort sweep) vs reference.py."""
import numpy as np
import sys
sys.path.insert(0, 'D:/ICT算子赛/第五题/code/samples')
import reference


def kahan_add(s, c, v):
    y = np.float32(v - c)
    t = np.float32(s + y)
    c = np.float32(np.float32(t - s) - y)
    return t, c


def ker_row_loss(xrow_f32, cnt):
    C = xrow_f32.shape[0]
    T = int((cnt > 0).sum())
    if T == 0 or T == C:
        return np.float32(0.0)
    order = np.argsort(xrow_f32, kind='stable')
    key = xrow_f32[order]
    wt = cnt[order]
    p = 0
    prefCnt = np.float32(0.0)
    prefWX = np.float32(0.0)
    prefC = np.float32(0.0)
    s = np.float32(0.0)
    sc = np.float32(0.0)
    for i in range(C):
        if wt[i] == 0:
            a = np.float32(key[i] + np.float32(1.0))
            while p < C and key[p] < a:
                w = wt[p]
                if w != 0:
                    prefCnt = np.float32(prefCnt + np.float32(w))
                    prefWX, prefC = kahan_add(prefWX, prefC, np.float32(np.float32(w) * key[p]))
                p += 1
            f = np.float32(np.float32(a * prefCnt) - prefWX)
            s, sc = kahan_add(s, sc, f)
    return np.float32(s / np.float32(C))


def ker_impl(x, target, reduction=1, xdtype='float32'):
    N, C = x.shape
    K = target.shape[1]
    cnt = np.zeros((N, C), dtype=np.int32)
    for i in range(N):
        for j in range(K):
            v = int(target[i, j])
            if v < 0:
                break
            if v < C:
                cnt[i, v] += 1
    is_target = cnt.copy()
    if xdtype == 'float16':
        xr = x.astype(np.float16).astype(np.float32)
    elif xdtype == 'bf16':
        xr = x.astype(np.float32)
        u = xr.view(np.uint32).copy()
        lsb = (u >> np.uint32(16)) & np.uint32(1)
        u = u + np.uint32(0x7FFF) + lsb
        xr = (u & np.uint32(0xFFFF0000)).view(np.float32)
    else:
        xr = x.astype(np.float32)
    losses = np.zeros(N, dtype=np.float32)
    for i in range(N):
        losses[i] = ker_row_loss(xr[i], cnt[i])
    tot = np.float32(0.0)
    comp = np.float32(0.0)
    for i in range(N):
        tot, comp = kahan_add(tot, comp, losses[i])
    if reduction == 0:
        y = losses
    elif reduction == 1:
        y = np.array([np.float32(tot / np.float32(N))], dtype=np.float32)
    else:
        y = np.array([tot], dtype=np.float32)
    if xdtype == 'float16':
        y = y.astype(np.float16)
    elif xdtype == 'bf16':
        u = y.astype(np.float32).view(np.uint32).copy()
        lsb = (u >> np.uint32(16)) & np.uint32(1)
        u = u + np.uint32(0x7FFF) + lsb
        y = (u & np.uint32(0xFFFF0000)).view(np.float32)
    else:
        y = y.astype(np.float32)
    return y, is_target


def main():
    rng = np.random.default_rng(7)
    fails = 0
    tot = 0
    # visible sample config
    x = rng.uniform(-5, 5, [4, 6]).astype(np.float32)
    t = rng.integers(-1, 5, size=[4, 6], dtype=np.int32)
    ry, ri = reference.impl(x, t, reduction='mean')
    ky, ki = ker_impl(x, t, 1)
    print('sample diff y:', float(np.max(np.abs(ry - ky))), 'is_target equal:', np.array_equal(ri, ki))
    # random configs
    for case in range(120):
        N = int(rng.integers(1, 8))
        C = int(rng.integers(1, 30))
        K = int(rng.integers(1, 30))
        red = int(rng.integers(0, 3))
        xdtype = ['float32', 'float16', 'bf16'][int(rng.integers(0, 3))]
        x = rng.uniform(-5, 5, [N, C]).astype(np.float32)
        if xdtype == 'float16':
            x = x.astype(np.float16).astype(np.float32)
        elif xdtype == 'bf16':
            u = x.view(np.uint32).copy()
            lsb = (u >> np.uint32(16)) & np.uint32(1)
            u = u + np.uint32(0x7FFF) + lsb
            x = (u & np.uint32(0xFFFF0000)).view(np.float32)
        t = rng.integers(-2, C + 2, size=[N, K], dtype=np.int32)
        # make some rows have trailing padding after negatives
        redmap = {0: 'none', 1: 'mean', 2: 'sum'}
        ry, ri = reference.impl(x, t, reduction=redmap[red])
        ky, ki = ker_impl(x, t, red, xdtype)
        tot += 1
        if not np.array_equal(ri, ki):
            fails += 1
            print('FAIL cnt', case, N, C, K, red, xdtype)
            continue
        a = ry.astype(np.float64).reshape(-1)
        b = ky.astype(np.float64).reshape(-1)
        if a.shape != b.shape:
            print('FAIL shape', a.shape, b.shape)
            fails += 1
            continue
        close = np.isclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True)
        if not close.all():
            fails += 1
            print('FAIL y', case, N, C, K, red, xdtype, 'a=', a[:4], 'b=', b[:4],
                  'maxdiff=', np.max(np.abs(a - b)))
    print('checked', tot, 'fails', fails)
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
