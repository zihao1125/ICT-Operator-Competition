import random, itertools
import numpy as np

def canon(x, is_end, masked, stride, dim):
    lo = 0 if stride > 0 else -1
    hi = dim if stride > 0 else dim - 1
    if masked:
        if stride > 0: return hi if is_end else lo
        return lo if is_end else hi
    xf = dim + x if x < 0 else x
    return max(lo, min(xf, hi))

def tf_dense(shape, begin, end, strides, bm, em, ellm, newm, shrm):
    r = len(shape); m = len(begin)
    if ellm and (ellm & (ellm-1)): return None
    ellSeen = False; numAdd = 0
    for i in range(m):
        if ellSeen and ((newm >> i) & 1): numAdd += 1
        if (ellm >> i) & 1: ellSeen = True
    ellEff = ellm; ellDims = m
    if not ellSeen:
        ellEff |= (1 << m); ellDims = m + 1
    db = [0]*r; de = [0]*r; ds = [1]*r
    dBM = 0; dEM = 0; dShr = 0
    gather = []
    full = 0
    valid = True
    for i in range(ellDims):
        if (ellEff >> i) & 1:
            nxt = min(r - (ellDims - i) + 1 + numAdd, r)
            if nxt < full: nxt = full
            while full < nxt:
                db[full]=de[full]=0; ds[full]=1
                dBM |= (1<<full); dEM |= (1<<full)
                gather.append(full); full += 1
        elif (newm >> i) & 1:
            gather.append(-2)
        else:
            if full >= r or i >= m:
                return None
            db[full]=begin[i]; de[full]=end[i]; ds[full]=strides[i]
            if (bm >> i) & 1: dBM |= (1<<full)
            if (em >> i) & 1: dEM |= (1<<full)
            if (shrm >> i) & 1:
                dShr |= (1<<full); gather.append(-1)
            else:
                gather.append(full)
            full += 1
    if full < r: return None
    cnt = [0]*r
    for i in range(r):
        dim = shape[i]; s = ds[i]
        if s == 0: return None
        if (dShr >> i) & 1:
            if s <= 0: return None
            xf = shape[i] + db[i] if db[i] < 0 else db[i]
            db[i] = xf; de[i] = xf + 1
            if xf < 0 or xf >= dim: return None
            cnt[i] = 1
        else:
            db[i] = canon(db[i], False, bool((dBM>>i)&1), s, dim)
            de[i] = canon(de[i], True, bool((dEM>>i)&1), s, dim)
            iv = de[i] - db[i]
            if iv == 0 or ((iv < 0) != (s < 0)): cnt[i] = 0
            else: cnt[i] = iv // s + (1 if iv % s != 0 else 0)
    final_dims = []
    for g in gather:
        if g == -1: continue
        final_dims.append(1 if g == -2 else cnt[g])
    return db, ds, cnt, final_dims, gather

def np_dense(shape, begin, end, strides, bm, em, shr):
    r = len(shape)
    db=[0]*r; ds=[1]*r; cnt=[0]*r
    for i in range(r):
        dim = shape[i]
        if (shr >> i) & 1:
            bb = begin[i]
            if bb < 0: bb += dim
            assert 0 <= bb < dim
            db[i]=bb; ds[i]=1; cnt[i]=1
        else:
            bb = 0 if ((bm>>i)&1) else begin[i]
            ee = dim if ((em>>i)&1) else end[i]
            ss = strides[i]
            if bb < 0: bb += dim
            if ee < 0: ee += dim
            if ss > 0:
                bb = max(0, min(bb, dim)); ee = max(0, min(ee, dim))
                cnt[i] = (ee - bb + ss - 1)//ss if ee > bb else 0
            else:
                bb = max(-1, min(bb, dim-1)); ee = max(-1, min(ee, dim-1))
                h = -ss
                cnt[i] = (bb - ee + h - 1)//h if bb > ee else 0
            db[i]=bb; ds[i]=ss
    return db, ds, cnt

def direct_scatter(dense, yshape, dy):
    db, ds, cnt = dense
    y = np.zeros(yshape, dtype=dy.dtype)
    r = len(yshape)
    k = 0
    # iterate dense tuple in processing order (row-major with counts)
    for tup in itertools.product(*[range(c) for c in cnt]):
        idx = tuple(db[i] + tup[i]*ds[i] for i in range(r))
        y[idx] = dy.reshape(-1)[k]  # dy linear order == processing order
        k += 1
    return y, k

def span_scatter(dense, yshape, dy):
    # mirror of kernel Scatter (elementwise semantics, same offset math)
    db, ds, cnt = dense
    dims = list(yshape); r = len(dims)
    ystride=[1]*r
    for i in range(r-2, -1, -1): ystride[i]=ystride[i+1]*dims[i+1]
    yNumel = ystride[0]*dims[0] if r else 1
    y = np.zeros(yNumel, dtype=dy.dtype)
    dyflat = dy.reshape(-1)
    fixed=0; ab=[]; as_=[]; ac=[]; ay=[]
    for i in range(r):
        c=cnt[i]
        if c==0: return y.reshape(yshape)
        if c==1: fixed += db[i]*ystride[i]
        else:
            ab.append(db[i]); as_.append(ds[i]); ac.append(c); ay.append(ystride[i])
    K=len(ac)
    if K==0:
        y[fixed] = dyflat[0]; return y.reshape(yshape)
    rows=1
    for i in range(K-1): rows*=ac[i]
    cI=ac[-1]; stepY=as_[-1]*ay[-1]
    tOuter=[0]*(K-1)
    rowBase=fixed+ab[-1]*ay[-1]
    for i in range(K-1): rowBase += ab[i]*ay[i]
    totalDy=len(dyflat)
    for row in range(rows):
        rdo=row*cI
        if rdo>=totalDy: break
        cEff=min(cI, totalDy-rdo)
        if stepY==1:
            for q in range(cEff):
                y[rowBase+q]=dyflat[rdo+q]
        else:
            positions=[rowBase+t*stepY for t in range(cEff)]
            lo=min(positions); hi=max(positions)+1
            for cs in range(lo,hi):
                pos=cs-rowBase
                if stepY==0: pass
                # find t such that rowBase+t*stepY==cs
            for t in range(cEff):
                y[positions[t]]=dyflat[rdo+t]
        for i in range(K-2,-1,-1):
            tOuter[i]+=1; rowBase += as_[i]*ay[i]
            if tOuter[i] < ac[i]: break
            tOuter[i]=0; rowBase -= ac[i]*as_[i]*ay[i]
    return y.reshape(yshape)

random.seed(1)
tested=0
for trial in range(400):
    r = random.randint(1,4)
    shape = [random.randint(1,5) for _ in range(r)]
    bm = random.choice([0,0,0, random.getrandbits(r)])
    em = random.choice([0,0,0, random.getrandbits(r)])
    shr = 0
    # sometimes pick a shrink dim
    if random.random()<0.25:
        d = random.randrange(r)
        shr = 1<<d
    newm = 0; ellm = 0
    # choose spec length and optional ellipsis/new axis
    if random.random() < 0.2 and r >= 2:
        # ellipsis at random pos, spec has r-1 entries (or r-1-k)
        ell_pos = random.randrange(r-1)
        ellm = 1<<ell_pos
        m = r - 1
    elif random.random() < 0.15 and r >= 2:
        m = r - 1
        newm = 1 << random.randrange(m+1)
    else:
        m = r
    if m > r: m = r
    begin=[random.randint(-7,7) for _ in range(m)]
    end=[random.randint(-7,7) for _ in range(m)]
    strides=[]
    for i in range(m):
        if (shr >> i) & 1:
            strides.append(random.choice([1,1,1]))
        else:
            strides.append(random.choice([1,1,2,-1,-2]))
    # fix shrink axes: begin must in range and bit index aligned (no ellipsis/new axis cases)
    if shr and (ellm or newm):
        # complex: skip shrink with ellipsis/new
        shr = 0
        strides=[random.choice([1,1,2,-1,-2]) for _ in range(m)]
    if shr:
        for i in range(m):
            if (shr>>i)&1:
                begin[i]=random.randint(0, shape[i]-1)
    res = tf_dense(shape, begin, end, strides, bm, em, ellm, newm, shr)
    if res is None: continue
    db, ds, cnt, fdims, gather = res
    # dy shape = fdims; skip if trivially huge
    dy = np.arange(int(np.prod(fdims)) if fdims else 1).astype(np.float32).reshape(fdims)
    if dy.size > 20000: continue
    y_direct, k = direct_scatter((db, ds, cnt), shape, dy)
    if k != dy.size: continue
    y_span = span_scatter((db, ds, cnt), shape, dy)
    assert np.array_equal(y_direct, y_span), (trial, shape, begin, end, strides, bm, em, ellm, newm, shr, db, ds, cnt)
    tested += 1

print('tf dense/span tests passed:', tested)
# test numpy fallback parity vs reference _numpy_impl for random simple cases
import sys
sys.path.insert(0, r'D:/ICT算子赛/第九题/StridedSliceGrad_submit/samples')
# reference.py imports tensorflow; extract _numpy_impl manually
src = open(r'D:/ICT算子赛/第九题/StridedSliceGrad_submit/samples/reference.py', encoding='utf-8').read()
ns = {}
# crude: only load _numpy_impl via ast
import ast
tree = ast.parse(src)
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_numpy_impl'][0]
mod = ast.Module(body=[fn], type_ignores=[])
exec(compile(mod, 'ref', 'exec'), {'np': np}, ns)
_numpy_impl = ns['_numpy_impl']
cnt2=0
for trial in range(200):
    r = random.randint(1,4)
    shape=[random.randint(1,5) for _ in range(r)]
    bm=random.choice([0,0,random.getrandbits(r)])
    em=random.choice([0,0,random.getrandbits(r)])
    shr = (1<<random.randrange(r)) if random.random()<0.25 else 0
    begin=[random.randint(-6,6) for _ in range(r)]
    end=[random.randint(-7,7) for _ in range(r)]
    strides=[]
    for i in range(r):
        if (shr>>i)&1: strides.append(1)
        else: strides.append(random.choice([1,1,2,-1,-2]))
    if shr:
        for i in range(r):
            if (shr>>i)&1: begin[i]=random.randint(0, shape[i]-1)
    try:
        db, ds, cnt = np_dense(shape, begin, end, strides, bm, em, shr)
        ds_ = [1 if ((shr>>i)&1) else ds[i] for i in range(r)]
        fdims=[1 if ((shr>>i)&1) else cnt[i] for i in range(r)]
        prod=1
        for c in fdims: prod*=c
        if prod==0: continue
        # for _numpy_impl, dy shape excludes shrink dims (result[tuple] assignment requires exact shape)
        dyshape = tuple(cnt[i] for i in range(r) if not ((shr>>i)&1))
        dy = np.arange(int(np.prod(dyshape))).astype(np.float32).reshape(dyshape)
        if dy.size > 10000: continue
        ref = _numpy_impl(shape, begin, end, strides, dy, bm, em, 0, 0, shr)
        dense=(db, ds_, cnt)
        got,_ = direct_scatter(dense, shape, dy)
        assert np.array_equal(ref, got), (trial, shape, begin, end, strides, bm, em, shr, db, ds, cnt)
        got2 = span_scatter(dense, shape, dy)
        assert np.array_equal(ref, got2), ('span', trial)
        cnt2+=1
    except AssertionError:
        raise
    except Exception:
        continue
print('numpy fallback tests passed:', cnt2)
