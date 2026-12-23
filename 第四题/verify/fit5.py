import numpy as np, itertools

EPS = np.float32(1e-5)

def R(a):
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32).copy()
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    return (u & np.uint32(0xFFFF0000)).view(np.float32)

def invsqrt_exact(x):
    x = np.asarray(x, dtype=np.float64)
    return (1.0 / np.sqrt(x)).astype(np.float32)

def gen(seed, shape=(4,6,8)):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-5, 5, shape).astype(np.float32)
    g = rng.uniform(0.5, 2.0, shape[1:]).astype(np.float32)
    b = rng.uniform(-1, 1, shape[1:]).astype(np.float32)
    x = R(x).reshape(4, 48)
    return x, R(g).reshape(48), R(b).reshape(48)

def reduce_last(a, order, acc):
    rows, n = a.shape
    op = (lambda u, v: R(u + v)) if acc == 'bf' else (lambda u, v: (u + v).astype(np.float32))
    if order == 'seq':
        s = np.zeros(rows, np.float32)
        for j in range(n):
            s = op(s, a[:, j])
        return s
    if order == 'rev':
        s = np.zeros(rows, np.float32)
        for j in range(n - 1, -1, -1):
            s = op(s, a[:, j])
        return s
    if order == 'tree':
        cur = [a[:, j] for j in range(n)]
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur) - 1, 2):
                nxt.append(op(cur[i], cur[i + 1]))
            if len(cur) % 2:
                nxt.append(cur[-1])
            cur = nxt
        return cur[0]
    if order == 'split':
        def rec(v, lo, hi):
            if hi - lo == 1:
                return v[:, lo]
            mid = (lo + hi) // 2
            return op(rec(v, lo, mid), rec(v, mid, hi))
        return rec(a, 0, n)
    if order.startswith('blk'):
        k = int(order[3:])
        parts = []
        for i in range(0, n, k):
            cur = a[:, i]
            for j in range(i + 1, min(i + k, n)):
                cur = op(cur, a[:, j])
            parts.append(cur)
        s = parts[0]
        for p in parts[1:]:
            s = op(s, p)
        return s
    raise ValueError(order)

def model(x, g, b, cfg):
    """cfg dict with keys: mean_order, mean_acc, mean_round, d_round, sq_round,
    var_order, var_acc, var_round, eps_round, rstd, y, (optional var_mode='two'/'ex2')"""
    rows, N = x.shape
    Nf = np.float32(N)
    s = reduce_last(x, cfg['mean_order'], cfg['mean_acc'])
    ma = s / Nf
    mean = R(ma) if cfg['mean_round'] else ma.astype(np.float32)
    y_mode = cfg['y']
    if cfg.get('var_mode', 'two') == 'ex2':
        sq = R(x * x) if cfg['sq_round'] else (x * x).astype(np.float32)
        vs = reduce_last(sq, cfg['var_order'], cfg['var_acc'])
        v1 = R(vs / Nf) if cfg['var_round'] else (vs / Nf).astype(np.float32)
        mm = R(mean * mean) if cfg['sq_round'] else (mean * mean).astype(np.float32)
        var = R(v1 - mm)
        d = None
    else:
        d = x - mean[:, None]
        if cfg['d_round']:
            d = R(d)
        sq = d * d
        if cfg['sq_round']:
            sq = R(sq)
        vs = reduce_last(sq, cfg['var_order'], cfg['var_acc'])
        var = R(vs / Nf) if cfg['var_round'] else (vs / Nf).astype(np.float32)
    t = var + EPS
    if cfg['eps_round']:
        t = R(t)
    rm = cfg['rstd']
    if rm == 'E':
        r = invsqrt_exact(t)
        sqt = R(t * r)
        inv = (np.float32(1.0) / sqt).astype(np.float32)
        rstd = R(inv)
    elif rm == 'W':
        r = invsqrt_exact(t)
        rstd = R(r)
    elif rm == 'N':
        r = invsqrt_exact(t)
        sqt = R(t * r)
        rstd = (np.float32(1.0) / sqt).astype(np.float32)
    elif rm == 'Ref':
        s2 = R(np.sqrt(t).astype(np.float32))
        rstd = R((np.float32(1.0) / s2).astype(np.float32))
    elif rm == 'f32':
        rstd = invsqrt_exact(t)
    elif rm == 'sqrtf32':
        s2 = np.sqrt(t).astype(np.float32)
        rstd = R((np.float32(1.0) / s2).astype(np.float32))
    else:
        raise ValueError(rm)
    X = x
    G = g[None, :]
    B = b[None, :]
    RS = rstd[:, None]
    if y_mode == 'E':
        dd = d if d is not None else R(X - mean[:, None])
        y = R((dd * RS) * G + B)
    elif y_mode == 'D':
        dd = (X - mean[:, None]).astype(np.float32)
        y = R((dd * RS) * G + B)
    elif y_mode == 'F':
        dd = d if d is not None else R(X - mean[:, None])
        y = R(R(dd * RS) * G + B)
    elif y_mode == 'G':
        dd = d if d is not None else R(X - mean[:, None])
        y = R(R((dd * RS) * G) + B)
    elif y_mode == 'S':
        dd = d if d is not None else R(X - mean[:, None])
        y = R(R(R(dd * RS) * G) + B)
    elif y_mode == 'M':
        dd = d if d is not None else R(X - mean[:, None])
        y = R(dd * R(RS * G) + B)
    elif y_mode == 'A':
        dd = d if d is not None else R(X - mean[:, None])
        y = R((dd * G) * RS + B)
    elif y_mode == 'A2':
        dd = d if d is not None else R(X - mean[:, None])
        y = R(R(dd * G) * RS + B)
    else:
        raise ValueError(y_mode)
    return y

def mk(base, **kw):
    c = dict(base)
    c.update(kw)
    return tuple(sorted(c.items()))

BASE = dict(mean_order='seq', mean_acc='bf', mean_round=True, d_round=True, sq_round=True,
            var_order='seq', var_acc='bf', var_round=True, eps_round=True, rstd='E', y='E', var_mode='two')

VARS = {
    'E': mk(BASE),
    'N': mk(BASE, rstd='N'),
    'H': mk(BASE, mean_acc='f32', mean_round=True),
    'F': mk(BASE, y='F'),
    'G': mk(BASE, y='G'),
    'S': mk(BASE, y='S'),
    'T': mk(BASE, var_mode='ex2'),
    'U': mk(BASE, mean_acc='f32', mean_round=True, var_acc='f32', var_round=True),
    'B': mk(BASE, mean_acc='f32', mean_round=True, var_acc='f32', var_round=True, y='S'),
    'I': mk(BASE, var_acc='f32', var_round=True),
    'fp32': mk(BASE, mean_acc='f32', mean_round=False, d_round=False, sq_round=False,
               var_acc='f32', var_round=False, eps_round=False, rstd='f32', y='E'),
}
OBS = {'E': 163, 'N': 159, 'H': 151, 'F': 142, 'G': 139, 'S': 130, 'T': 109, 'U': 75, 'B': 85, 'I': 76, 'fp32': 74}
TRUST = ['E', 'N', 'H', 'F', 'G', 'S', 'T', 'B', 'fp32']

def main():
    data = [gen(s) for s in range(10)]
    vouts = {}
    for n, cfg in VARS.items():
        cf = dict(cfg)
        vouts[n] = [model(x, g, b, cf) for (x, g, b) in data]
    # evaluate candidate space
    cands = []
    orders = ['seq', 'tree', 'split', 'blk4', 'blk8', 'blk16']
    # stage-flag exploration around E, seq order
    for mround in [True, False]:
        for dround in [True, False]:
            for sqround in [True, False]:
                for vacc in ['bf', 'f32']:
                    for vround in [True, False]:
                        for epsr in [True, False]:
                            for rm in ['E', 'W', 'N', 'Ref', 'f32', 'sqrtf32']:
                                for ym in ['E', 'D', 'F', 'G', 'S', 'M', 'A']:
                                    c = mk(BASE, mean_round=mround, d_round=dround, sq_round=sqround,
                                           var_acc=vacc, var_round=vround, eps_round=epsr, rstd=rm, y=ym)
                                    cands.append(c)
    # dedupe
    cands = list(dict.fromkeys(cands))
    print('n cands', len(cands))
    res = []
    for cfg in cands:
        cf = dict(cfg)
        errs = {}
        for n in TRUST:
            ps = []
            for di, (x, g, b) in enumerate(data):
                gy = model(x, g, b, cf)
                ps.append(int(np.sum(np.abs(vouts[n][di] - gy) <= 1e-3)))
            errs[n] = float(np.mean(ps)) - OBS[n]
        # check all 11 too but score on trust
        sc = sum(abs(errs[n]) for n in TRUST)
        res.append((sc, cfg, errs))
    res.sort(key=lambda t: t[0])
    print('OBS', OBS)
    for sc, cfg, errs in res[:12]:
        cd = dict(cfg)
        print(f'score={sc:.1f}', {k: v for k, v in cd.items() if v != BASE[k]})
        print('   ', {k: round(OBS[k] + errs[k], 1) for k in TRUST})

if __name__ == '__main__':
    main()
