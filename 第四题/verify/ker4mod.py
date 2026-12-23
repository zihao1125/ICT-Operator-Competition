
import numpy as np, struct
def rnd_f16(a): return np.asarray(np.float32(a),dtype=np.float16).astype(np.float32)
def rnd_bf16(a):
    a=np.asarray(a,dtype=np.float32); u=a.view(np.uint32).copy()
    lsb=(u>>np.uint32(16))&np.uint32(1); u=u+np.uint32(0x7FFF)+lsb
    return (u&np.uint32(0xFFFF0000)).view(np.float32)
def rnd(a,dt):
    if dt=='float32': return np.float32(a)
    if dt=='float16': return rnd_f16(a)
    return rnd_bf16(a)
def invsqrt(x):
    x=np.float32(x)
    if x<=0: return np.float32(1e30)
    u=struct.unpack('<I',struct.pack('<f',float(x)))[0]
    u=(0x5f3759df-(u>>1))&0xFFFFFFFF
    y=np.float32(struct.unpack('<f',struct.pack('<I',u))[0])
    half=np.float32(0.5)*x
    for _ in range(4): y=y*(np.float32(1.5)-half*y*y)
    return y
def ker4(x,g,b,bna,bpa,eps,dt):
    x=np.asarray(x,dtype=np.float32); g=np.asarray(g,dtype=np.float32); b=np.asarray(b,dtype=np.float32)
    rank=x.ndim
    if bna<0: bna+=rank
    if bpa<0: bpa+=rank
    dims=x.shape
    outer=int(np.prod(dims[:bna])) if bna>0 else 1
    norm=int(np.prod(dims[bna:])) if bna<rank else 1
    pnum=g.size; mode1=bpa<bna; pref=int(np.prod(dims[bpa:bna])) if mode1 else 1
    xf=x.reshape(outer,norm); y=np.empty(outer*norm,dtype=np.float32)
    mo=np.empty(outer,dtype=np.float32); ro=np.empty(outer,dtype=np.float32)
    eps=np.float32(eps); Nf=np.float32(norm)
    for o in range(outer):
        row=xf[o]
        if dt=='bfloat16':
            s=np.float32(0)
            for j in range(norm): s=rnd(s+row[j],dt)
            mean=rnd(s/Nf,dt)
            vs=np.float32(0)
            for j in range(norm):
                d=rnd(row[j]-mean,dt); sq=rnd(d*d,dt); vs=rnd(vs+sq,dt)
            var=rnd(vs/Nf,dt)
        elif dt=='float16':
            s=np.float32(0)
            for j in range(norm): s=np.float32(s+row[j])
            mean=rnd(s/Nf,dt)
            m_in=rnd(rnd(s,dt)/Nf,dt)
            ss=np.float32(0)
            for j in range(norm):
                d=rnd(row[j]-m_in,dt); sq=rnd(d*d,dt); ss=np.float32(ss+sq)
            var=rnd(rnd(ss,dt)/Nf,dt)
        else:
            s=np.float32(0)
            for j in range(norm): s=np.float32(s+row[j])
            mean=s/Nf
            vs=np.float32(0)
            for j in range(norm):
                d=np.float32(row[j]-mean); vs=np.float32(vs+np.float32(d*d))
            var=vs/Nf
        if dt=='float32':
            rstd=invsqrt(var+eps)
        else:
            t=rnd(var+eps,dt)
            rr=invsqrt(t)
            sq=rnd(t*rr,dt)
            inv=np.float32(1.0/sq) if sq>0 else np.float32(1e30)
            rstd=rnd(inv,dt)
        mo[o]=mean; ro[o]=rstd
        for j in range(norm):
            pidx=((o%pref)*norm+j) if mode1 else (j%pnum)
            xv=row[j]; gv=g.reshape(-1)[pidx]; bv=b.reshape(-1)[pidx]
            if dt=='float32':
                y[o*norm+j]=((xv-mean)*rstd)*gv+bv
            else:
                d=rnd(xv-mean,dt); n=rnd(d*rstd,dt); p=rnd(n*gv,dt); y[o*norm+j]=rnd(p+bv,dt)
    shape_m=[dims[i] if i<bna else 1 for i in range(rank)]
    cast=lambda a: a.astype(np.float32) if dt=='float32' else (a.astype(np.float16).astype(np.float32) if dt=='float16' else rnd_bf16(a))
    return cast(y.reshape(dims)), cast(mo).reshape(shape_m), cast(ro).reshape(shape_m)
