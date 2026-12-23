import numpy as np

def rnd_bf16(a):
    a=np.asarray(a,dtype=np.float32); u=a.view(np.uint32).copy()
    lsb=(u>>np.uint32(16))&np.uint32(1); u=u+np.uint32(0x7FFF)+lsb
    return (u&np.uint32(0xFFFF0000)).view(np.float32)

def rnd_f16(a): return np.asarray(np.float32(a),dtype=np.float16).astype(np.float32)

def invsqrt(x):
    x=np.float32(x)
    if x<=0: return np.float32(1e30)
    u=x.view(np.uint32)[()] if isinstance(x,np.ndarray) else np.frombuffer(np.float32(x).tobytes(),dtype=np.uint32)[0]
    u=(0x5f3759df-(np.uint32(u)>>np.uint32(1)))
    y=np.frombuffer(np.uint32(u).tobytes(),dtype=np.float32)[0]
    half=np.float32(0.5)*x
    for _ in range(4): y=np.float32(y*(np.float32(1.5)-half*y*y))
    return np.float32(y)

def gen(seed=7, shape=(4,6,8)):
    rng=np.random.default_rng(seed)
    x=rnd_bf16(rng.uniform(-5,5,shape))
    g=rnd_bf16(rng.uniform(0.5,2.0,shape[1:]))
    b=rnd_bf16(rng.uniform(-1,1,shape[1:]))
    return x,g,b

def ln(x,g,b, mode='p4E', eps=1e-5):
    shape=x.shape; outer=int(np.prod(shape[:-1])); N=shape[-1]; Nf=np.float32(N)
    xf=x.reshape(outer,N); g=g.reshape(-1); b=b.reshape(-1)
    y=np.empty((outer,N),dtype=np.float32)
    for o in range(outer):
        row=xf[o]
        s=np.float32(0)
        for j in range(N): s=rnd_bf16(s+row[j]) if mode.startswith('bfseq') else np.float32(s+row[j])
        if 'mulN' in mode:
            mean=rnd_bf16(s*np.float32(1.0/N))
        else:
            mean=rnd_bf16(s/Nf)
        meanF=np.float32(s/Nf)
        if 'E2' in mode:  # E[x^2] - mean^2
            ss=np.float32(0)
            for j in range(N): ss=rnd_bf16(ss+rnd_bf16(row[j]*row[j]))
            var=rnd_bf16(rnd_bf16(ss/Nf)-rnd_bf16(mean*mean))
        elif 'E2f' in mode:
            ss=np.float32(0)
            for j in range(N): ss=np.float32(ss+np.float32(row[j]*row[j]))
            var=rnd_bf16(np.float32(ss/Nf)-np.float32(meanF*meanF))
        else:
            vs=np.float32(0)
            for j in range(N):
                d=rnd_bf16(row[j]-mean)
                sq=rnd_bf16(d*d)
                vs=rnd_bf16(vs+sq)
            var=rnd_bf16(vs/Nf)
        t=rnd_bf16(np.float32(var+eps))
        r=invsqrt(t)
        if 'rstd_direct' in mode:
            rstd=rnd_bf16(r)
        elif 'rstd_fp32' in mode:
            rstd=np.float32(1.0/(t*r))
        else:
            sq=rnd_bf16(np.float32(t*r))
            rstd=rnd_bf16(np.float32(1.0/sq))
        for j in range(N):
            xv=row[j]; gv=g[j]; bv=b[j]
            mF = meanF if 'meanF' in mode else mean
            d=rnd_bf16(xv-mF)
            if 'p4D' in mode: d=np.float32(xv-mF)
            if 'fullround' in mode:
                n=rnd_bf16(d*rstd); p=rnd_bf16(n*gv); val=rnd_bf16(p+bv)
            else:
                val=rnd_bf16(np.float32(np.float32(d*rstd)*gv+bv))
            y[o,j]=val
    return y.reshape(shape)

if __name__=='__main__':
    x,g,b=gen()
    base=ln(x,g,b,'bfseq_p4E')
    modes=['bfseq_p4E','bfseq_p4E_mulN','bfseq_p4E_meanF','bfseq_p4E_rstd_direct','bfseq_p4E_rstd_fp32',
           'bfseq_p4E_E2','bfseq_p4E_E2f','bfseq_p4D','bfseq_p4E_fullround','fp32_p4E','bfseq_p4E_mulN_meanF_rstd_direct',
           'bfseq_p4E_mulN_E2','bfseq_p4E_mulN_meanF']
    for m in modes:
        try: cand=ln(x,g,b,m)
        except Exception as e: print(m,'ERR',e); continue
        for tol in [1e-3,1e-2]:
            ok=np.abs(base-cand)<=tol+tol*np.abs(cand)
            print(f'{m:42s} tol={tol:6.4f} fail={192-int(ok.sum()):3d}/192 pr={ok.mean():.6f}')
