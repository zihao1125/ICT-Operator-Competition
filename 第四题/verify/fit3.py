import sys
import numpy as np
import fit_golden as F
import fit2 as G2

def run(outer, N, T=20, seed=7777):
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(T):
        x = F.R(rng.uniform(-5, 5, (outer, N)).astype(np.float32))
        g = F.R(rng.uniform(0.5, 2.0, (N,)).astype(np.float32))
        b = F.R(rng.uniform(-1, 1, (N,)).astype(np.float32))
        data.append((x, g, b))
    outs = {}
    for name, sm, rm, ym in F.VERSIONS:
        outs[name] = np.stack([F.vec_compute(x, g, b, sm, rm, ym) for x, g, b in data]).reshape(T, -1)
    names = [v[0] for v in F.VERSIONS]
    OBS = F.OBS
    grid_divm = ['div', 'mul_b', 'mul_f', 'div_f']
    grid_divv = ['div', 'mul_b', 'mul_f', 'div_f']
    grid_r = ['E', 'J', 'W', 'N', 'Ref']
    grid_y = ['E', 'D', 'C', 'F', 'G']
    res = []
    for dm in grid_divm:
        for dv in grid_divv:
            for rm in grid_r:
                for ym in grid_y:
                    gy = np.stack([G2.golden(x, g, b, (dm, dv, rm, ym)) for x, g, b in data]).reshape(T, -1)
                    preds = {}
                    score = 0.0
                    for name in names:
                        agree = float((gy == outs[name]).sum()) / gy.size
                        preds[name] = agree
                        score += abs(agree * 192 - OBS[name])
                    res.append((score, dm, dv, rm, ym, preds))
    res.sort(key=lambda z: z[0])
    print(f'=== shape outer={outer} N={N} ===')
    for sc, dm, dv, rm, ym, preds in res[:8]:
        print(f'score={sc:7.1f} golden divm={dm} divv={dv} r={rm} y={ym}')
        print('   ', ' '.join(f'{k}:{preds[k]*192:5.1f}/{OBS[k]}' for k in names))

if __name__ == '__main__':
    outer = int(sys.argv[1]); N = int(sys.argv[2])
    T = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    run(outer, N, T)
