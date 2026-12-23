"""Differential tests for the actual Ascend C kernel via tikicpulib."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import numpy as np
from ml_dtypes import bfloat16
from reference import impl

F, H, B = np.float32, np.float16, bfloat16
TYPES = [(F,F), (H,H), (B,B), (H,F), (B,F), (H,F), (B,F)]

def main(root):
    rng = np.random.default_rng(20261220)
    # Mode, rows, width, parameter count, repeat, tile, epsilon
    cases = [(mode,r,c,c,1,64,1e-5) for mode in range(len(TYPES)) for r,c in ((3,7),(2,64),(1,129))]
    cases += [(0,3,1,1,1,64,1e-5),(0,2,4099,4099,1,4096,1e-6),
              (0,4,36,6,1,64,1e-4),(0,4,12,24,1,64,1e-5),
              (0,2,15,3,5,64,1e-5),(1,2,24,8,1,64,1e-5),
              (2,3,24,8,1,64,1e-5),(3,3,33,11,1,64,1e-3),
              (4,2,63,21,1,64,1e-6),(0,2,71,71,1,128,1e-4)]
    cases += [(m,4,48,48,1,64,1e-5) for m in range(len(TYPES)) for _ in range(6)]
    gold = []
    with (root / 'cases.txt').open('w') as stream:
        for i,(mode,r,c,p,repeat,tile,eps) in enumerate(cases):
            folder = root / str(i)
            folder.mkdir()
            dx, dp = TYPES[mode]
            x = rng.uniform(-5,5,(r,c)).astype(dx)
            if (r,c)==(2,71): x.fill(3.25)
            w = rng.uniform(0.5,2,p).astype(dp)
            b = rng.uniform(-1,1,p).astype(dp)
            for j,v in enumerate((x,w,b)): v.tofile(folder/str(j))
            print(i,mode,min(2,r),r,c,p,tile,eps,repeat,file=stream)
            if (r,c)==(4,48):
                y,mean,rstd = impl(x.reshape(4,6,8),w.reshape(6,8),b.reshape(6,8),1,1,eps)
            else:
                gw, gb = [np.resize(np.repeat(q,repeat),x.shape) for q in (w,b)]
                y,mean,rstd = impl(x,gw,gb,-1,-1,eps)
            ds = dx if mode>=5 else dp
            gold.append((y,mean.astype(ds),rstd.astype(ds)))
    exe = Path(__file__).resolve().parents[1]/'tests/ut/build/op_kernel/layer_norm_v3_op_kernel_ut'
    subprocess.run([str(exe),'--gtest_filter=*.differential'],check=True,
                   env={**os.environ,'LN_CASES':str(root)})
    errors = []
    bit_diff = np.zeros((len(TYPES),3),dtype=int)
    count = np.zeros_like(bit_diff)
    for i,outputs in enumerate(gold):
        for j,expected in enumerate(outputs):
            raw = np.fromfile(root/str(i)/str(j+3),dtype=expected.dtype).reshape(expected.shape)
            bits = np.uint16 if raw.itemsize==2 else np.uint32
            mode = cases[i][0]
            bit_diff[mode,j] += np.count_nonzero(raw.view(bits)!=expected.view(bits))
            count[mode,j] += raw.size
            actual = raw.astype(F)
            tol = 1e-4 if expected.dtype == F else 1e-3
            ok = np.isclose(actual,expected.astype(F),rtol=tol,atol=tol,equal_nan=True)
            if not ok.all():
                errors.append((i,j,(~ok).sum(),actual[~ok][:3],expected[~ok][:3]))
    for mode in range(len(TYPES)):
        print(f'mode {mode} bit mismatches (y,mean,rstd):', *(f'{a}/{b}' for a,b in zip(bit_diff[mode],count[mode])))
    if errors: raise AssertionError(errors)
    print(len(gold),'cases passed, three outputs each')

if __name__ == '__main__':
    with TemporaryDirectory() as path:
        main(Path(path))
