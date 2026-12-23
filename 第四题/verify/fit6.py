import numpy as np, itertools, sys
sys.path.insert(0, 'D:/ICT算子赛/第四题/verify')
import fit5 as F

def main():
    data = [F.gen(s) for s in range(8)]
    vouts = {}
    for n, cfg in F.VARS.items():
        cf = dict(cfg)
        vouts[n] = [F.model(x, g, b, cf) for (x, g, b) in data]
    orders = ['seq', 'tree', 'split', 'rev']
    res = []
    base = F.BASE
    names = ['E', 'N', 'H', 'F', 'G', 'S']
    for mo in orders:
        for ma in ['bf', 'f32']:
            for mr in [True, False]:
                for vo in orders:
                    for va in ['bf', 'f32']:
                        for sqr in [True, False]:
                            for rm in ['E', 'W', 'N', 'Ref']:
                                for ym in ['E', 'F', 'G', 'S', 'D']:
                                    cfg = dict(base, mean_order=mo, mean_acc=ma, mean_round=mr,
                                               var_order=vo, var_acc=va, sq_round=sqr, rstd=rm, y=ym)
                                    accum = {n: 0.0 for n in names}
                                    for di, (x, g, b) in enumerate(data):
                                        gy = F.model(x, g, b, cfg)
                                        for n in names:
                                            accum[n] += np.sum(np.abs(vouts[n][di] - gy) <= 1e-3)
                                    preds = {n: accum[n] / len(data) for n in names}
                                    err = sum(abs(preds[n] - F.OBS[n]) for n in names)
                                    res.append((err, cfg, preds))
    res.sort(key=lambda t: t[0])
    print('n', len(res))
    for err, cfg, preds in res[:15]:
        diff = {k: v for k, v in cfg.items() if v != base[k]}
        print(f'err={err:.1f}', diff)
        print('   ', {k: round(v, 1) for k, v in preds.items()}, 'obs', {k: F.OBS[k] for k in preds})

if __name__ == '__main__':
    main()
