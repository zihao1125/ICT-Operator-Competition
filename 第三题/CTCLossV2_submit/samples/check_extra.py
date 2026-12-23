"""Run extra CTCLossV2 differential tests after building tests/ut."""
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from reference import impl

def main(root):
    rng = np.random.default_rng(427)
    cases = [
        (1, 1, 1, 2), (2, 1, 1, 4), (3, 1, 2, 4),
        (5, 1, 3, 6), (10, 1, 7, 7), (9, 1, 4, 9),
        (4, 1, 5, 5), (3, 1, 7, 4), (9, 1, 8, 6),
        (12, 2, 6, 9), (32, 3, 15, 6), (33, 1, 32, 11),
        (64, 1, 21, 17), (40, 1, 12, 4), (8, 1, 0, 7),
        (28, 1, 17, 12), (26, 1, 9, 19), (79, 1, 33, 30),
        (30, 1, 6, 11), (8, 2, 4, 5), (50, 1, 27, 45),
        (17, 1, 8, 6), (18, 1, 8, 6), (9, 1, 4, 6)]
    gold = []
    with (root / 'cases.txt').open('w') as f:
        for i, (T, N, S, C) in enumerate(cases):
            path = root / str(i)
            path.mkdir()
            typ = np.int64 if i%2 else np.int32
            x = rng.uniform(-7, 0, (T, N, C)).astype('float32')
            y = rng.integers(0, C, (N, max(1, S+i%3)), dtype=typ)
            if i in (2, 3, 13, 21): y.fill(1)
            if i in (4, 11, 15): y[0] = np.arange(y.shape[1]) % C
            if i == 16: y[0, 2] = -1
            if i == 22: x[0, 0, :] = -np.inf
            it = np.full(N, T, dtype=np.int64 if i&2 else np.int32)
            st = np.full(N, S, dtype=np.int64 if i&4 else np.int32)
            if N > 1:
                st[0] -= 1
                it[-1] -= 2
            if i == 18: it[0] = 10
            blank, zero = i%C, i%2 == 1
            u = 2*S+1
            # Force small tiles to exercise the same spill path as very long labels.
            cap = 8 if i in (4, 10, 11, 15, 17, 20) else (u+7)//8*8
            print(i, y.itemsize, min(N, 2), T, N, C, y.shape[1], u, blank, int(zero), cap, int(it.itemsize==8), int(st.itemsize==8), file=f)
            for j, arr in enumerate((x, y, it, st)): arr.tofile(path / str(j))
            gold.append(impl(x, y, it, st, blank=blank, zero_infinity=zero))
    exe = Path(__file__).resolve().parents[1]/'tests/ut/build/op_kernel/ctc_loss_v2_op_kernel_ut'
    subprocess.run([str(exe), '--gtest_filter=*.differential'], check=True,
                   env={**os.environ,'CTC_CASES':str(root)})
    errors = []
    for i, pair in enumerate(gold):
        for j, ref in enumerate(pair):
            actual = np.fromfile(root/str(i)/str(j+4), dtype=np.float32).reshape(ref.shape)
            ok = np.isclose(actual, ref, rtol=1e-4, atol=1e-4, equal_nan=True)
            if not ok.all(): errors.append((i, j, (~ok).sum(), actual[~ok][:4], ref[~ok][:4]))
    if errors: raise AssertionError(errors)
    print(len(cases), 'cases passed, two outputs each')

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        main(Path(temp))
