#!/usr/bin/python3
"""Mirror of MultilabelMarginLoss v2 vector fast path vs v1 heap-sort kernel and reference."""
import sys
import numpy as np
sys.path.insert(0, 'D:/ICT算子赛/第五题/code/samples')
import reference

VEC_TARGET_MAX = 24


def kahan_add(s, c, v):
    y = np.float32(v - c)
    t = np.float32(s + y)
    c = np.float32(np.float32(t - s) - y)
    return t, c


def ker_row_loss_v1(xrow, cnt):
    C = xrow.shape[0]
    T = int((cnt > 0).sum())
    if T == 0 or T == C:
        return np.float32(0.0)
    order = np.argsort(xrow, kind='stable')
    key = xrow[order]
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


def ker_row_loss_v2(xrow, cnt):
    C = xrow.shape[0]
    tCount = int((cnt > 0).sum())
    if tCount == 0 or tCount == C:
        return np.float32(0.0)
    if tCount <= VEC_TARGET_MAX:
        acc = np.zeros(C, dtype=np.float32)
        for l in range(C):
            w = int(cnt[l])
            if w == 0:
                continue
            base = np.float32(np.float32(1.0) - xrow[l])
            tmp = np.maximum(xrow + base, np.float32(0.0)).astype(np.float32)
            tmp = (tmp * np.float32(w)).astype(np.float32)
            acc = (acc + tmp).astype(np.float32)
        for l in range(C):
            if cnt[l] != 0:
                acc[l] = np.float32(0.0)
        s = np.float32(0.0)
        sc = np.float32(0.0)
        for j in range(C):
            s, sc = kahan_add(s, sc, acc[j])
        return np.float32(s / np.float32(C))
    return ker_row_loss_v1(xrow, cnt)


def build_cnt(target, N, C, K):
    cnt = np.zeros((N, C), dtype=np.int32)
    for i in range(N):
        for j in range(K):
            v = int(target[i, j])
            if v < 0:
                break
            if v < C:
                cnt[i, v] += 1
    return cnt


def ker_impl(x, target, reduction=1, v2=True):
    N, C = x.shape
    K = target.shape[1]
    cnt = build_cnt(target, N, C, K)
    fn = ker_row_loss_v2 if v2 else ker_row_loss_v1
    losses = np.array([fn(x[i].astype(np.float32), cnt[i]) for i in range(N)], dtype=np.float32)
    if reduction == 0:
        y = losses
    elif reduction == 1:
        s = np.float32(0.0)
        sc = np.float32(0.0)
        for v in losses:
            s, sc = kahan_add(s, sc, v)
        y = np.atleast_1d(np.float32(s / np.float32(N)))
    else:
        s = np.float32(0.0)
        sc = np.float32(0.0)
        for v in losses:
            s, sc = kahan_add(s, sc, v)
        y = np.atleast_1d(s)
    return y, cnt


def main():
    rng = np.random.default_rng(20261223)
    tot = 0
    fails = 0
    maxdiff = 0.0
    cases = []
    # edge cases
    cases.append((np.array([[1., 2., 3., 4., 5.]], dtype=np.float32),
                  np.array([[0, 1, 2, -1, -1]], dtype=np.int32), 'mean'))
    cases.append((np.array([[1., 2., 3., 4., 5., 6.]], dtype=np.float32),
                  np.array([[0, 0, 0, 1, 2, 3]], dtype=np.int32), 'sum'))
    cases.append((np.array([[1., 2., 3., 4., 5., 6.]], dtype=np.float32),
                  np.array([[-1, -1, -1, -1, -1, -1]], dtype=np.int32), 'none'))
    for _ in range(300):
        N = int(rng.integers(1, 8))
        C = int(rng.integers(1, 60))
        K = int(rng.integers(1, 40))
        red = ['none', 'mean', 'sum'][int(rng.integers(0, 3))]
        x = rng.uniform(-5, 5, [N, C]).astype(np.float32)
        t = rng.integers(-2, C + 2, size=[N, K], dtype=np.int32)
        cases.append((x, t, red))
    for x, t, red in cases:
        N, C = x.shape
        K = t.shape[1]
        ry, ri = reference.impl(x, t, reduction=red)
        ky, ki = ker_impl(x, t, 1 if red == 'mean' else (2 if red == 'sum' else 0), v2=True)
        oldy, _ = ker_impl(x, t, 1 if red == 'mean' else (2 if red == 'sum' else 0), v2=False)
        tot += 1
        if not np.array_equal(ri, ki):
            fails += 1
            print('FAIL cnt', tot, N, C, K, red)
            continue
        a = ry.astype(np.float64).reshape(-1)
        b = ky.astype(np.float64).reshape(-1)
        d = float(np.max(np.abs(a - b))) if a.size else 0.0
        maxdiff = max(maxdiff, d)
        close = np.isclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True)
        if not close.all():
            fails += 1
            print('FAIL y', tot, N, C, K, red, 'a=', a[:4], 'b=', b[:4], 'maxdiff=', d)
        # compare v1 vs v2 (v1 is known passing)
        o = oldy.astype(np.float64).reshape(-1)
        if not np.isclose(o, b, rtol=1e-4, atol=1e-4, equal_nan=True).all():
            print('WARN v1/v2 diff', tot, N, C, K, red, 'd=', float(np.max(np.abs(o - b))))
    print('checked', tot, 'fails', fails, 'maxdiff vs reference', maxdiff)
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
