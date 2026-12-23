import sys, numpy as np
sys.path.insert(0, 'D:/ICT算子赛/第四题/code/samples')
import reference

def f32(a): return np.float32(a)

def half_round(a):
    return a.astype(np.float16).astype(np.float32)

def bf16_bits(a):
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32).copy()
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    # NaN handling not needed for finite
    u = u + np.uint32(0x7FFF) + lsb
    return (u & np.uint32(0xFFFF0000))

def bf16_round(a):
    return bf16_bits(a).view(np.float32)

def rsqrt_newton(x):
    x = np.float32(x)
    if x <= 0: return np.float32(1e30)
    import struct
    u = struct.unpack('<I', struct.pack('<f', float(x)))[0]
    u = (0x5f3759df - (u >> 1)) & 0xFFFFFFFF
    y = np.float32(struct.unpack('<f', struct.pack('<I', u))[0])
    half = np.float32(0.5) * x
    for _ in range(4):
        y = y * (np.float32(1.5) - half * y * y)
    return y

def ker_impl(x, gamma, beta, begin_norm_axis=1, begin_params_axis=1, epsilon=1e-5, dtype='float32'):
    x = np.asarray(x, dtype=np.float32)
    gamma = np.asarray(gamma, dtype=np.float32)
    beta = np.asarray(beta, dtype=np.float32)
    rank = x.ndim
    if begin_norm_axis < 0: begin_norm_axis += rank
    if begin_params_axis < 0: begin_params_axis += rank
    dims = x.shape
    outer = int(np.prod(dims[:begin_norm_axis])) if begin_norm_axis > 0 else 1
    norm = int(np.prod(dims[begin_norm_axis:])) if begin_norm_axis < rank else 1
    pnum = gamma.size
    mode1 = begin_params_axis < begin_norm_axis
    pref = int(np.prod(dims[begin_params_axis:begin_norm_axis])) if mode1 else 1
    xf = x.reshape(outer, norm)
    y = np.empty_like(xf, dtype=np.float32)
    mean_o = np.empty(outer, dtype=np.float32)
    rstd_o = np.empty(outer, dtype=np.float32)
    eps = np.float32(epsilon)
    for o in range(outer):
        row = xf[o]
        s = np.float32(0)
        for j in range(norm):
            s = np.float32(s + row[j])
        mean = np.float32(s / np.float32(norm))
        vs = np.float32(0)
        for j in range(norm):
            d = np.float32(row[j] - mean)
            vs = np.float32(vs + np.float32(d * d))
        var = np.float32(vs / np.float32(norm))
        rstd = rsqrt_newton(np.float32(var + eps))
        mean_o[o] = mean; rstd_o[o] = rstd
        for j in range(norm):
            if mode1:
                pidx = (o % pref) * norm + j
            else:
                pidx = j % pnum
            g = gamma.reshape(-1)[pidx]; b = beta.reshape(-1)[pidx]
            val = np.float32(np.float32(np.float32(row[j] - mean) * rstd) * g + b)
            y[o, j] = val
    if dtype == 'float32':
        cast = lambda a: np.asarray(a, dtype=np.float32)
    elif dtype == 'float16':
        cast = lambda a: np.asarray(a, dtype=np.float16)
    else:
        cast = lambda a: bf16_round(a)
    mean_shape = [dims[i] if i < begin_norm_axis else 1 for i in range(rank)]
    y_out = cast(y.reshape(dims))
    m_out = cast(mean_o).reshape(mean_shape)
    r_out = cast(rstd_o).reshape(mean_shape)
    return y_out, m_out, r_out

if __name__ == '__main__':
    rng = np.random.default_rng(123)
    fails = 0; tot = 0
    cases = [
        ((4,6,8),(6,8),(6,8),1,1,'float32'),
        ((4,6,8),(6,8),(6,8),1,1,'float16'),
        ((4,6,8),(6,8),(6,8),1,1,'bfloat16'),
        ((2,3,4,5),(4,5),(4,5),2,2,'float32'),
        ((2,3,4,5),(4,5),(4,5),-2,-2,'float16'),
        ((7,13),(13,),(13,),1,1,'bfloat16'),
        ((5,20),(20,),(20,),1,1,'float32'),
        ((3,4,5),(4,5),(4,5),1,1,'float32'),
        ((1,1,1),(1,),(1,),1,1,'float32'),
        ((2,3,4,5,6),(4,5,6),(4,5,6),2,2,'float16'),
    ]
    for shape, gshape, bshape, bna, bpa, dt in cases:
        x = rng.uniform(-5,5,shape).astype(np.float32)
        g = rng.uniform(0.5,2.0,gshape).astype(np.float32)
        b = rng.uniform(-1,1,bshape).astype(np.float32)
        if dt == 'float16':
            x = half_round(x); g = half_round(g); b = half_round(b)
            xr, gr, br = x.astype(np.float16), g.astype(np.float16), b.astype(np.float16)
        elif dt == 'bfloat16':
            x = bf16_round(x); g = bf16_round(g); b = bf16_round(b)
            # high-precision reference then cast to bf16
            xr, gr, br = x, g, b
        else:
            xr, gr, br = x, g, b
        ky, km, kr = ker_impl(x, g, b, bna, bpa, 1e-5, dt)
        ry, rm, rr = reference.impl(xr, gr, br, begin_norm_axis=bna, begin_params_axis=bpa, epsilon=1e-5)
        ry = ry.astype(np.float32); rm = rm.astype(np.float32); rr = rr.astype(np.float32)
        if dt == 'bfloat16':
            ry = bf16_round(ry); rm = bf16_round(rm); rr = bf16_round(rr)
        ky32 = ky.astype(np.float32); km32 = km.astype(np.float32); kr32 = kr.astype(np.float32)
        tol = {'float32':1e-4,'float16':1e-3,'bfloat16':1e-2}[dt]
        def rel(a,b):
            d = np.max(np.abs(a-b)); r = np.max(np.abs(a-b)/np.maximum(np.abs(b),1e-12))
            return d,r
        dy = rel(ky32, ry); dm = rel(km32, rm); dr = rel(kr32, rr)
        ok = dy[0] <= tol + 1e-4 and dm[0] <= tol + 1e-4 and dr[0] <= tol + 1e-4
        # also np.allclose style
        ok2 = np.allclose(ky32, ry, rtol=tol, atol=tol) and np.allclose(km32, rm, rtol=tol, atol=tol) and np.allclose(kr32, rr, rtol=tol, atol=tol)
        tot += 1
        if not ok2:
            fails += 1
            print('FAIL', shape, dt, bna, bpa, 'dy', dy, 'dm', dm, 'dr', dr)
        else:
            print('OK  ', shape, dt, bna, bpa, 'maxabs y/mean/rstd', dy[0], dm[0], dr[0])
    print('tot', tot, 'fails', fails)
