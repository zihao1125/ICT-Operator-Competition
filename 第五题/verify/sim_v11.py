#!/usr/bin/python3
"""Mirror of MultilabelMarginLoss work_v11 RowLoss (merged loops + packed pos_) vs v10/reference."""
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


def heap_sort(key, wt):
    key = list(key)
    wt = list(wt)
    n = len(key)

    def sift(i, nn):
        while True:
            l = 2 * i + 1
            if l >= nn:
                break
            r = l + 1
            largest = i
            if key[l] > key[largest]:
                largest = l
            if r < nn and key[r] > key[largest]:
                largest = r
            if largest == i:
                break
            key[i], key[largest] = key[largest], key[i]
            wt[i], wt[largest] = wt[largest], wt[i]
            i = largest

    for i in range(n // 2 - 1, -1, -1):
        sift(i, n)
    for end in range(n - 1, 0, -1):
        key[0], key[end] = key[end], key[0]
        wt[0], wt[end] = wt[end], wt[0]
        sift(0, end)
    return key, wt


def v11_row_loss(xrow, trow, c):
    """Exact structural mirror of work_v11 RowLoss (scalar UB buffers)."""
    wt = [0] * c
    tCount = 0
    for j in range(len(trow)):
        v = int(trow[j])
        if v < 0:
            break
        if v < c:
            if wt[v] == 0:
                tCount += 1
            wt[v] += 1
    oCount = c - tCount
    doCalc = tCount > 0 and oCount > 0
    direct = doCalc and tCount <= VEC_TARGET_MAX

    keyp = [np.float32(x) for x in xrow]
    outRow = [0] * c
    pos_idx = [0] * c
    pos_val = [np.float32(0.0)] * c
    tIdx = 0
    oIdx = tCount
    for j in range(c):
        wj = wt[j]
        outRow[j] = wj
        if not doCalc:
            continue
        kv = keyp[j]
        if direct:
            if wj > 0:
                pos_idx[tIdx] = j
                tIdx += 1
            else:
                pos_val[oIdx] = kv
                oIdx += 1
    loss = np.float32(0.0)
    if doCalc:
        if direct:
            s = np.float32(0.0)
            for q in range(tCount):
                l = pos_idx[q]
                base = np.float32(np.float32(1.0) - keyp[l])
                wf = np.float32(float(wt[l]))
                for p in range(oCount):
                    d = np.float32(pos_val[tCount + p] + base)
                    if d > np.float32(0.0):
                        s = np.float32(s + np.float32(d * wf))
            loss = np.float32(s / np.float32(float(c)))
        else:
            key, w2 = heap_sort(keyp, wt)
            s = np.float32(0.0)
            sc = np.float32(0.0)
            prefCnt = np.float32(0.0)
            prefWX = np.float32(0.0)
            prefComp = np.float32(0.0)
            p = 0
            for i in range(c):
                if w2[i] == 0:
                    a = np.float32(key[i] + np.float32(1.0))
                    while p < c and key[p] < a:
                        w = w2[p]
                        if w != 0:
                            prefCnt = np.float32(prefCnt + np.float32(float(w)))
                            prefWX, prefComp = kahan_add(prefWX, prefComp, np.float32(np.float32(float(w)) * key[p]))
                        p += 1
                    f = np.float32(np.float32(a * prefCnt) - prefWX)
                    s, sc = kahan_add(s, sc, f)
            loss = np.float32(s / np.float32(float(c)))
    return loss, outRow


def v11_impl(x, target, reduction=1):
    N, C = x.shape
    losses = np.zeros(N, dtype=np.float32)
    cnt = np.zeros((N, C), dtype=np.int32)
    for i in range(N):
        l, outRow = v11_row_loss(x[i], target[i], C)
        losses[i] = l
        cnt[i] = np.array(outRow, dtype=np.int32)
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
    cases.append((np.array([[1., 2., 3., 4., 5.]], dtype=np.float32),
                  np.array([[0, 1, 2, -1, -1]], dtype=np.int32), 'mean'))
    cases.append((np.array([[1., 2., 3., 4., 5., 6.]], dtype=np.float32),
                  np.array([[0, 0, 0, 1, 2, 3]], dtype=np.int32), 'sum'))
    cases.append((np.array([[1., 2., 3., 4., 5., 6.]], dtype=np.float32),
                  np.array([[-1, -1, -1, -1, -1, -1]], dtype=np.int32), 'none'))
    # force heap path: many distinct targets
    for C in (50, 60, 80):
        K = C
        x = rng.uniform(-5, 5, [2, C]).astype(np.float32)
        r1 = np.full(K, -1, dtype=np.int32)
        r1[:C - 5] = rng.permutation(C)[:C - 5]
        r2 = np.full(K, -1, dtype=np.int32)
        nt = min(C - 2, 40)
        r2[:nt] = rng.permutation(C)[:nt]
        t = np.stack([r1, r2])
        cases.append((x, t, ['none', 'mean', 'sum'][C % 3]))
    for _ in range(400):
        N = int(rng.integers(1, 8))
        C = int(rng.integers(1, 70))
        K = int(rng.integers(1, 70))
        red = ['none', 'mean', 'sum'][int(rng.integers(0, 3))]
        x = rng.uniform(-5, 5, [N, C]).astype(np.float32)
        t = rng.integers(-2, C + 2, size=[N, K], dtype=np.int32)
        cases.append((x, t, red))
    for x, t, red in cases:
        N, C = x.shape
        K = t.shape[1]
        ry, ri = reference.impl(x, t, reduction=red)
        ky, ki = v11_impl(x, t, 1 if red == 'mean' else (2 if red == 'sum' else 0))
        tot += 1
        if not np.array_equal(ri, ki):
            fails += 1
            print('FAIL cnt', tot, N, C, K, red)
            continue
        a = ry.astype(np.float64).reshape(-1)
        b = ky.astype(np.float64).reshape(-1)
        d = float(np.max(np.abs(a - b))) if a.size else 0.0
        maxdiff = max(maxdiff, d)
        if not np.isclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True).all():
            fails += 1
            print('FAIL y', tot, N, C, K, red, 'a=', a[:4], 'b=', b[:4], 'maxdiff=', d)
    print('checked', tot, 'fails', fails, 'maxdiff vs reference', maxdiff)
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
