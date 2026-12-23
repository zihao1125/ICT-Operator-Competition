import numpy as np, sys, os
sys.path.insert(0, r'D:/ICT算子赛/第八题/code/samples')
import reference

def mirror(var, indices, updates, scales, zps, axis=-2, quant_axis=-1, reciprocal=False):
    """Emulate the AscendC kernel's tiling + row-chunk loop in fp32."""
    var_np = np.asarray(var); upd = np.asarray(updates); idx = np.asarray(indices).reshape(-1)
    rank = upd.ndim
    dims = list(upd.shape); var_dims = list(var_np.shape)
    ax = axis % rank
    L = dims[-1]; K = dims[ax]
    O = 1
    for d in dims[1:ax]: O *= d
    inner = 1
    for d in dims[ax+1:]: inner *= d
    varAx = var_dims[ax]
    pEff = min(idx.size, dims[0])
    sc = np.asarray(scales).reshape(-1).astype(np.float32)
    if zps is None:
        zp = np.zeros_like(sc)
    else:
        zp = np.asarray(zps).reshape(-1).astype(np.float32)
    pattern_s = np.resize(sc, L)
    pattern_z = np.resize(zp, L)
    # reconstruct per-row scale slice like kernel chunks (offset m0 = off % L)
    TE = 4096
    y = var_np.astype(np.int8).copy()
    yf = y.reshape(-1)
    rows = upd.size // inner
    rowsPerP = O * K
    qcache = {}
    for r in range(rows):
        p = r // rowsPerP
        if p >= pEff: continue
        rem = r % rowsPerP
        j = rem // K; k = rem % K
        dax = int(idx[p]) + k
        if dax < 0 or dax >= varAx: continue
        srcRow = r * inner
        dstRow = ((p * O + j) * varAx + dax) * inner
        off = 0
        while off < inner:
            m0 = off % L
            cnt = min(TE, inner - off, L - m0)
            u = upd.reshape(-1)[srcRow+off:srcRow+off+cnt].astype(np.float32)
            s = pattern_s[m0:m0+cnt]; z = pattern_z[m0:m0+cnt]
            if reciprocal:
                xx = u * s
            else:
                xx = u / s
            xx = xx + z
            q = np.rint(xx)
            q = np.clip(q, -128.0, 127.0).astype(np.int8)
            yf[dstRow+off:dstRow+off+cnt] = q
            off += cnt
    return y

rng = np.random.default_rng(1234)
fails = 0; total = 0
for trial in range(120):
    rank = int(rng.integers(3, 6))
    ax = -2
    dims = [int(rng.integers(1, 5))] + [int(rng.integers(1, 5)) for _ in range(rank-3)] + [int(rng.integers(1, 6)), int(rng.integers(32, 97))*1]
    # last dim must be 32B aligned for var int8 => multiple of 32
    dims[-1] = int(rng.integers(1, 4)) * 32
    axis_rank = rank + ax
    var_dims = list(dims)
    K = dims[axis_rank]
    var_dims[axis_rank] = K + int(rng.integers(0, 4))
    # updates dim0 must equal indices len (1-D); keep pEff
    p = dims[0]
    var_dims[0] = p + int(rng.integers(0, 3))
    var = rng.integers(-128, 128, size=var_dims, dtype=np.int8)
    idx_len = p
    idx_dtype = rng.choice([np.int32, np.int64])
    max_start = var_dims[axis_rank] - K
    idx = rng.integers(0, max_start + 1, size=[idx_len], dtype=idx_dtype)
    upd_dtype = rng.choice([np.float16, np.float32])
    upd = rng.uniform(-10, 10, size=dims).astype(upd_dtype)
    sc_len = dims[-1]
    if trial % 3 == 0:
        scales_vals = np.array([0.5, 1.0, 2.0, 4.0], np.float32)[rng.integers(0, 4, size=sc_len)]
    else:
        scales_vals = rng.uniform(0.25, 4.0, size=sc_len).astype(np.float32)
    scales = scales_vals.reshape([1]*(rank-1) + [sc_len])
    use_zp = (trial % 4 != 0)
    if use_zp:
        zps = rng.integers(-5, 6, size=sc_len).astype(np.int32).reshape([1]*(rank-1)+[sc_len])
    else:
        zps = None
    reciprocal = bool(trial % 17 == 0)
    ref = reference.impl(var, idx, upd, scales, zps, axis=-2, quant_axis=-1, reciprocal_scale=reciprocal)
    got = mirror(var, idx, upd, scales, zps, axis=-2, quant_axis=-1, reciprocal=reciprocal)
    total += 1
    if not np.array_equal(ref.astype(np.int8), got):
        diff = np.count_nonzero(ref.astype(np.int8) != got)
        print('MISMATCH trial', trial, 'rank', rank, 'dims', dims, 'varAx', var_dims[axis_rank], 'K', K, 'diff', diff, '/', ref.size, 'recip', reciprocal)
        fails += 1
        if fails > 5: break
print('done trials', total, 'fails', fails)
