#!/usr/bin/env python3
"""Bit-level simulation: SyncBatchNormGatherStats submit (v4) vs work_v3 vector scheduling.

Focus: verify that v3's reordered/grouped vector ops produce the same fp32 bit patterns
as the known-passing submit version for random inputs.  All arithmetic is done with
numpy float32 scalars/arrays so each operation rounds exactly like a single fp32 op.
"""
import numpy as np

F = np.float32


def f32(x):
    return np.float32(x)


def splitf(a):
    c = f32(f32(4097.0) * f32(a))
    t = f32(c - f32(a))
    hi = f32(c - t)
    lo = f32(f32(a) - hi)
    return hi, lo


def twoprod(a, b):
    ah, al = splitf(a)
    bh, bl = splitf(b)
    p = f32(f32(a) * f32(b))
    t = f32(f32(ah) * f32(bh))
    t = f32(t - p)
    t = f32(t + f32(f32(ah) * f32(bl)))
    t = f32(t + f32(f32(al) * f32(bh)))
    e = f32(t + f32(f32(al) * f32(bl)))
    return p, e


def twosum(a, b):
    s = f32(f32(a) + f32(b))
    bb = f32(s - f32(a))
    t1 = f32(s - bb)
    d1 = f32(f32(a) - t1)
    d2 = f32(f32(b) - bb)
    e = f32(d1 + d2)
    return s, e


def coeffs(cnt, momentum):
    m = f32(momentum)
    c1 = f32(f32(1.0) - m)
    c2 = m
    n32 = f32(float(cnt))
    alphaHi, alphaLo, betaHi, betaLo = f32(0), f32(0), f32(1), f32(0)
    if cnt == 1:
        alphaOne = f32(np.float32(np.inf))
        betaHi, betaLo = twosum(f32(1.0), f32(-m))
    elif cnt > 1:
        d = cnt - 1
        qfix = (1 << 42) // d
        hi_i = qfix >> 20
        lo_i = qfix - (hi_i << 20)
        invHi = f32(f32(float(hi_i)) * f32(2.384185791015625e-07))
        invLo = f32(f32(float(lo_i)) * f32(2.2737367544323206e-13))
        sHi, sLo = twosum(f32(1.0), invHi)
        rLo = f32(sLo + invLo)
        p, e = twoprod(m, sHi)
        t = f32(m * rLo)
        alphaHi, alphaLo = p, f32(e + t)
        betaHi, betaLo = twosum(f32(1.0), f32(-m))
    else:
        betaHi, betaLo = twosum(f32(1.0), f32(-m))
    return dict(n32=n32, m=m, c1=c1, c2=c2, alphaHi=alphaHi, alphaLo=alphaLo,
                betaHi=betaHi, betaLo=betaLo)


def q16(arr):
    return np.asarray(arr, dtype=np.float32).astype(np.float16).astype(np.float32)


def simulate(sum_, sq_, mean_, var_, cnt, momentum=0.1, eps=1e-5, v3=True, rows=1):
    """All inputs 1-D fp32 arrays (total_sum rows already flattened out)."""
    S = q16(sum_).reshape(-1).astype(np.float32)
    Q = q16(sq_).reshape(-1).astype(np.float32)
    M = q16(mean_).reshape(-1).astype(np.float32)
    V = q16(var_).reshape(-1).astype(np.float32)
    n = S.shape[0]
    co = coeffs(cnt, momentum)
    nv = np.full(n, co['n32'], dtype=np.float32)
    one = np.full(n, F(1.0), dtype=np.float32)

    meanAll = (S / nv).astype(np.float32)
    if v3:
        sqAll = (Q / nv).astype(np.float32)
        newMean = (M * co['c1']).astype(np.float32)
        newMean = (newMean + (meanAll * co['c2']).astype(np.float32)).astype(np.float32)
        meanSq = (meanAll * meanAll).astype(np.float32)
        varRes = (sqAll - meanSq).astype(np.float32)
        varEps = (varRes + F(eps)).astype(np.float32)
        root = np.sqrt(varEps).astype(np.float32)
        invstd = (one / root).astype(np.float32)
        newVar = np.zeros(n, dtype=np.float32)
        if cnt == 1:
            s4 = (varRes * co.get('alphaOne', F(0))).astype(np.float32) if 'alphaOne' in co else None
        if cnt > 1:
            aH, aL = splitf(co['alphaHi'])
            bH, bL = splitf(co['betaHi'])
            s3 = (varRes + F(eps)).astype(np.float32)
            s4 = (varRes * F(4097.0)).astype(np.float32)
            p1 = (varRes * co['alphaHi']).astype(np.float32)
            p2 = (V * co['betaHi']).astype(np.float32)
            s0 = (V * bH).astype(np.float32)
            s5 = (varRes * co['alphaLo']).astype(np.float32)
            s6 = (V * co['betaLo']).astype(np.float32)
            s1 = (V * bL).astype(np.float32)
            s2 = (s4 - varRes).astype(np.float32)
            s0 = (s0 - p2).astype(np.float32)
            root = np.sqrt(s3).astype(np.float32)
            s4 = (s4 - s2).astype(np.float32)
            s0 = (s0 + s1).astype(np.float32)
            s2 = (varRes - s4).astype(np.float32)
            invstd = (one / root).astype(np.float32)
            s3 = (s4 * aH).astype(np.float32)
            s3 = (s3 - p1).astype(np.float32)
            s1 = (s2 * aH).astype(np.float32)
            s7 = (s4 * aL).astype(np.float32)
            qInv = (s2 * aL).astype(np.float32)
            if co['betaLo'] != 0:
                s0 = (s0 + s6).astype(np.float32)
            s3 = (s3 + s1).astype(np.float32)
            s3 = (s3 + s7).astype(np.float32)
            s3 = (s3 + qInv).astype(np.float32)
            if co['alphaLo'] != 0:
                s3 = (s3 + s5).astype(np.float32)
            s4 = (p1 + p2).astype(np.float32)
            s2 = (s4 - p1).astype(np.float32)
            s1 = (s4 - s2).astype(np.float32)
            s7 = (p1 - s1).astype(np.float32)
            s5 = (p2 - s2).astype(np.float32)
            s1 = (s7 + s5).astype(np.float32)
            s1 = (s1 + s3).astype(np.float32)
            s1 = (s1 + s0).astype(np.float32)
            newVar = (s4 + s1).astype(np.float32)
        elif cnt == 1:
            aOne = f32(np.inf) if co['m'] > 0 else (f32(-np.inf) if co['m'] < 0 else f32(np.nan))
            s3 = (varRes + F(eps)).astype(np.float32)
            s4 = (varRes * aOne).astype(np.float32)
            s0 = (V * co['betaHi']).astype(np.float32)
            s1 = (V * co['betaLo']).astype(np.float32)
            root = np.sqrt(s3).astype(np.float32)
            s0 = (s0 + s1).astype(np.float32)
            invstd = (one / root).astype(np.float32)
            newVar = (s4 + s0).astype(np.float32)
        else:
            s3 = (varRes + F(eps)).astype(np.float32)
            newVar = (V * co['betaHi']).astype(np.float32)
            root = np.sqrt(s3).astype(np.float32)
            invstd = (one / root).astype(np.float32)
    else:
        # submit version
        sqAll = (Q / nv).astype(np.float32)
        meanSq = (meanAll * meanAll).astype(np.float32)
        varRes = (sqAll - meanSq).astype(np.float32)
        varEps = (varRes + F(eps)).astype(np.float32)
        root = np.sqrt(varEps).astype(np.float32)
        invstd = (one / root).astype(np.float32)
        newMean = (M * co['c1']).astype(np.float32)
        newMean = (newMean + (meanAll * co['c2']).astype(np.float32)).astype(np.float32)
        if cnt == 1:
            aOne = f32(np.inf) if co['m'] > 0 else (f32(-np.inf) if co['m'] < 0 else f32(np.nan))
            S2 = (V * co['betaHi']).astype(np.float32)
            Q2 = (V * co['betaLo']).astype(np.float32)
            S2 = (S2 + Q2).astype(np.float32)
            newVar = (varRes * aOne).astype(np.float32)
            newVar = (newVar + S2).astype(np.float32)
        elif cnt > 1:
            aH, aL = splitf(co['alphaHi'])
            bH, bL = splitf(co['betaHi'])
            # CalcTwoProdVec(p=S, e=Q, x=varRes, aFull=alphaHi, aHi=aH, aLo=aL)
            p = (varRes * co['alphaHi']).astype(np.float32)
            # grid alpha: split x into hi,lo
            tA = (varRes * F(4097.0)).astype(np.float32)
            tB = (tA - varRes).astype(np.float32)
            hi = (tA - tB).astype(np.float32)
            lo = (varRes - hi).astype(np.float32)
            tA = (hi * aH).astype(np.float32)
            tA = (tA - p).astype(np.float32)
            tB = (lo * aH).astype(np.float32)
            tA = (tA + tB).astype(np.float32)
            tB = (hi * aL).astype(np.float32)
            tA = (tA + tB).astype(np.float32)
            tB = (lo * aL).astype(np.float32)
            e1 = (tA + tB).astype(np.float32)
            if co['alphaLo'] != 0:
                tmp = (varRes * co['alphaLo']).astype(np.float32)
                e1 = (e1 + tmp).astype(np.float32)
            # grid beta: p2=betaHi*V, tA=betaHi_grid*V, tB=betaLo_grid*V
            p2 = (V * co['betaHi']).astype(np.float32)
            tA2 = (V * bH).astype(np.float32)
            tA2 = (tA2 - p2).astype(np.float32)
            tB2 = (V * bL).astype(np.float32)
            e2 = (tA2 + tB2).astype(np.float32)
            if co['betaLo'] != 0:
                tmp = (V * co['betaLo']).astype(np.float32)
                e2 = (e2 + tmp).astype(np.float32)
            # TwoSum(p1,p2)
            s = (p + p2).astype(np.float32)
            bb = (s - p).astype(np.float32)
            t1 = (s - bb).astype(np.float32)
            d1 = (p - t1).astype(np.float32)
            d2 = (p2 - bb).astype(np.float32)
            acc = (d1 + d2).astype(np.float32)
            acc = (acc + e1).astype(np.float32)
            acc = (acc + e2).astype(np.float32)
            newVar = (s + acc).astype(np.float32)
        else:
            newVar = (V * co['betaHi']).astype(np.float32)

    if cnt == 1:
        # alphaOne (inf/nan) used in v3 branch: recompute consistently
        pass
    # outputs rounded to fp16 grid (as both versions do)
    return (q16(meanAll), q16(invstd), q16(newMean), q16(newVar),
            meanAll, invstd, newMean, newVar)


def compare_random(seed=1234, trials=2000):
    rng = np.random.default_rng(seed)
    bad = 0
    checked = 0
    for _ in range(trials):
        C = int(rng.integers(1, 40))
        cnt = int(rng.choice([0, 1, 2, 3, 7, 100, int(rng.integers(2, 500))]))
        momentum = float(rng.choice([0.1, 0.0, 0.5, 0.9, 1.0, 2.0, -0.5, 0.01]))
        eps = float(rng.choice([1e-5, 1e-3, 0.0, 1e-8]))
        scale_s = 10 ** rng.uniform(-3, 3)
        sum_ = rng.uniform(-10, 10, C).astype(np.float32) * scale_s
        sq_ = rng.uniform(0, 100, C).astype(np.float32) * scale_s
        mean_ = rng.uniform(-10, 10, C).astype(np.float32)
        var_ = rng.uniform(0, 10, C).astype(np.float32)
        a = simulate(sum_, sq_, mean_, var_, cnt, momentum, eps, v3=True)
        b = simulate(sum_, sq_, mean_, var_, cnt, momentum, eps, v3=False)
        checked += 1
        for i in range(8):
            x = np.asarray(a[i], dtype=np.float32)
            y = np.asarray(b[i], dtype=np.float32)
            if not np.array_equal(x.view(np.uint32), y.view(np.uint32)):
                # treat nan-identical patterns only if both nan bit same
                bad += 1
                print('DIFF', i, 'C', C, 'cnt', cnt, 'm', momentum, 'eps', eps,
                      'x', x[:4], 'y', y[:4])
                break
    print('checked', checked, 'diff-cases', bad)


if __name__ == '__main__':
    compare_random()
