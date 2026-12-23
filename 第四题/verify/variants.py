import numpy as np, ml_dtypes, sys, struct
sys.path.insert(0, 'D:/ICT算子赛/第四题/code/samples')
import reference
bf = ml_dtypes.bfloat16

def Rb(a):
    return np.asarray(a, dtype=bf).astype(np.float32)

def invsqrt(x):
    x = np.float32(x)
    if x <= 0: return np.float32(1e30)
    u = struct.unpack('<I', struct.pack('<f', float(x)))[0]
    u = (0x5f3759df - (u >> 1)) & 0xFFFFFFFF
    y = np.float32(struct.unpack('<f', struct.pack('<I', u))[0])
    half = np.float32(np.float32(0.5) * x)
    for _ in range(4):
        t = np.float32(np.float32(half * y) * y)
        t = np.float32(np.float32(1.5) - t)
        y = np.float32(y * t)
    return y

def rstd_calc(var, eps, mode):
    if mode == 'full':
        t = Rb(np.float32(var + np.float32(eps)))
        r = invsqrt(t)
        sq = Rb(np.float32(t * r))
        return Rb(np.float32(1.0) / sq)
    if mode == 'nofinal':
        t = Rb(np.float32(var + np.float32(eps)))
        r = invsqrt(t)
        sq = Rb(np.float32(t * r))
        return np.float32(1.0) / sq
    if mode == 'jt':
        t = np.float32(var + np.float32(eps))
        r = invsqrt(t)
        inv = np.float32(1.0) / np.float32(t * r)
        return Rb(inv)
    if mode == 'fp32':
        return invsqrt(np.float32(var + np.float32(eps)))
    raise ValueError(mode)

def row_variant(xr, gr, br, cfg, eps=np.float32(1e-5)):
    N = len(xr)
    Nf = np.float32(N)
    mean_mode, var_mode, rstd_mode, y_mode = cfg
    # mean
    if mean_mode in ('seq', 'seq_vsfp', 'seq_ex2'):
        s = np.float32(0.0)
        for j in range(N):
            s = Rb(np.float32(s + xr[j]))
        mean = Rb(np.float32(s / Nf))
    elif mean_mode in ('fp32s', 'fp32s_vsfp'):
        s = np.float32(0.0)
        for j in range(N):
            s = np.float32(s + xr[j])
        mean = Rb(np.float32(s / Nf))
    elif mean_mode == 'fp32all':
        s = np.float32(0.0)
        for j in range(N):
            s = np.float32(s + xr[j])
        mean = np.float32(s / Nf)
    else:
        raise ValueError(mean_mode)
    # variance
    if mean_mode == 'seq_ex2':
        vs = np.float32(0.0)
        for j in range(N):
            sq = Rb(np.float32(xr[j] * xr[j]))
            vs = Rb(np.float32(vs + sq))
        v1 = Rb(np.float32(vs / Nf))
        mm = Rb(np.float32(mean * mean))
        var = Rb(np.float32(v1 - mm))
    elif mean_mode == 'fp32all':
        vs = np.float32(0.0)
        for j in range(N):
            d = np.float32(xr[j] - mean)
            vs = np.float32(vs + np.float32(d * d))
        var = np.float32(vs / Nf)
    else:
        vs = np.float32(0.0)
        vs_fp = (mean_mode in ('fp32s_vsfp',))
        for j in range(N):
            d = Rb(np.float32(xr[j] - mean))
            sq = Rb(np.float32(d * d))
            if vs_fp:
                vs = np.float32(vs + sq)
            else:
                vs = Rb(np.float32(vs + sq))
        var = Rb(np.float32(vs / Nf))
    rstd = rstd_calc(var, eps, rstd_mode)
    y = np.empty(N, dtype=np.float32)
    for j in range(N):
        g = gr[j]; b = br[j]
        if mean_mode == 'fp32all':
            d = np.float32(xr[j] - mean)
            val = np.float32(np.float32(np.float32(d * rstd) * g) + b)
            y[j] = Rb(val)
            continue
        d = Rb(np.float32(xr[j] - mean))
        if y_mode == 'E':
            val = np.float32(np.float32(np.float32(d * rstd) * g) + b)
            y[j] = Rb(val)
        elif y_mode == 'F':
            n = Rb(np.float32(d * rstd))
            val = np.float32(np.float32(n * g) + b)
            y[j] = Rb(val)
        elif y_mode == 'G':
            p = Rb(np.float32(np.float32(d * rstd) * g))
            val = np.float32(p + b)
            y[j] = Rb(val)
        elif y_mode == 'S':
            n = Rb(np.float32(d * rstd))
            p = Rb(np.float32(n * g))
            y[j] = Rb(np.float32(p + b))
        else:
            raise ValueError(y_mode)
    return y, mean, rstd

def run_variant(x, g, b, cfg):
    sh = x.shape; outer = int(np.prod(sh[:1])); N = int(np.prod(sh[1:]))
    xf = x.reshape(outer, N); gf = g.reshape(-1); bf_ = b.reshape(-1)
    y = np.empty((outer, N), np.float32)
    for o in range(outer):
        y[o], _, _ = row_variant(xf[o], gf, bf_, cfg)
    return y.reshape(sh)

VARS = {
 'E':  ('seq', 'two', 'full', 'E'),
 'S':  ('seq', 'two', 'full', 'S'),
 'F':  ('seq', 'two', 'full', 'F'),
 'G':  ('seq', 'two', 'full', 'G'),
 'I':  ('seq_vsfp', 'two', 'full', 'E'),
 'U':  ('fp32s_vsfp', 'two', 'full', 'E'),
 'B':  ('fp32s_vsfp', 'two', 'full', 'S'),
 'T':  ('seq_ex2', 'two', 'full', 'E'),
 'H':  ('fp32s', 'two', 'full', 'E'),
 'N':  ('seq', 'two', 'nofinal', 'E'),
 'J':  ('seq', 'two', 'jt', 'E'),
 'fp32': ('fp32all', 'two', 'fp32', 'E'),
}
OBS = {'E':163,'N':159,'H':151,'F':142,'G':139,'S':130,'I':76,'U':75,'B':85,'T':109,'fp32':74}

def bits(a):
    return np.asarray(a, dtype=bf).view(np.uint16)

def gen(seed, shape=(4,6,8)):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-5,5,shape).astype(bf)
    g = rng.uniform(0.5,2.0,shape[1:]).astype(bf)
    b = rng.uniform(-1,1,shape[1:]).astype(bf)
    return x, g, b

if __name__ == '__main__':
    # pairwise Hamming distances between variants
    names = list(VARS)
    D = {a: {b: [] for b in names} for a in names}
    for seed in range(6):
        x, g, b = gen(seed)
        outs = {n: bits(run_variant(x.astype(np.float32), g.astype(np.float32), b.astype(np.float32), VARS[n])) for n in names}
        for i,a in enumerate(names):
            for bb in names:
                D[a][bb].append(int(np.count_nonzero(outs[a] != outs[bb])))
    obsdist = {n: 192 - OBS[n] for n in OBS}
    print('obs dist (192-match):', obsdist)
    print('avg pairwise bit-dist (out of 192):')
    print('     ' + ' '.join(f'{n:>5s}' for n in names))
    for a in names:
        row = ' '.join(f'{np.mean(D[a][bb]):5.1f}' for bb in names)
        print(f'{a:>5s} {row}')
