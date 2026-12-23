#!/usr/bin/python3
"""Python mirror of PadV3Grad kernel (scalar odometer + scatter accumulate)
compared against reference.py semantics (numpy reimplementation, no torch)."""
import numpy as np

MODES = {0: "constant", 1: "edge", 2: "reflect", 3: "symmetric", 4: "circular"}


def pad_index(n, front, back, mode):
    if mode in ("edge", "replicate"):
        return np.clip(np.arange(-front, n + back), 0, n - 1)
    if n == 1:
        return np.zeros(front + 1 + back, dtype=np.int64)
    j = np.arange(-front, n + back, dtype=np.int64)
    if mode == "reflect":
        k = np.mod(j, 2 * (n - 1))
        return np.where(k < n, k, 2 * (n - 1) - k)
    if mode == "symmetric":
        k = np.mod(j, 2 * n)
        return np.where(k < n, k, 2 * n - 1 - k)
    if mode == "circular":
        return np.mod(j, n)
    raise ValueError(mode)


def ref_impl(x, paddings, mode, contig, out_dtype):
    """numpy reimplementation of reference.impl (fp64 accumulation, cast to out_dtype)."""
    shape = list(x.shape)
    r = len(shape)
    flat = np.asarray(paddings).reshape(-1)
    if contig:
        rows = flat.reshape(-1, 2)
    else:
        rows = np.stack([flat[:r], flat[r:]], axis=1)
    pads = [[int(a), int(b)] for a, b in rows]
    oshape = [shape[d] - pads[d][0] - pads[d][1] for d in range(r)]
    g = x.astype(np.float64)
    if mode == "constant":
        y = g[tuple(slice(f, f + s) for (f, _), s in zip(pads, oshape))]
    else:
        idxs = [pad_index(oshape[d], pads[d][0], pads[d][1], mode) for d in range(r)]
        # scatter: y[m] = sum over p with idx_d(p_d)=m_d of g[p]
        y = np.zeros(oshape, dtype=np.float64)
        for p in np.ndindex(*shape):
            m = tuple(int(idxs[d][p[d]]) for d in range(r))
            y[m] += g[p]
    return y.astype(out_dtype)


def ker_impl(x, paddings, mode, contig, out_dtype, acc_cap=24576):
    """mirror of kernel: odometer, MapCoord, fp32 accumulation per tile, cast."""
    shape = list(x.shape)
    r = len(shape)
    flat = np.asarray(paddings).reshape(-1)
    if contig:
        rows = flat.reshape(-1, 2)
    else:
        rows = np.stack([flat[:r], flat[r:]], axis=1)
    front = [int(rows[d][0]) for d in range(r)]
    back = [int(rows[d][1]) for d in range(r)]
    yshape = [shape[d] - front[d] - back[d] for d in range(r)]
    yn = int(np.prod(yshape)) if all(s > 0 for s in yshape) else 0
    xn = int(np.prod(shape))
    if yn <= 0 or xn <= 0:
        return np.zeros(yshape, dtype=out_dtype)

    ystride = [1] * r
    for d in range(r - 2, -1, -1):
        ystride[d] = ystride[d + 1] * yshape[d + 1]

    def MapCoord(p, d):
        yd = yshape[d]
        j = p - front[d]
        mode_k = "edge" if mode == "replicate" else mode
        if mode_k == "constant":
            return j if (0 <= j < yd) else -1
        if mode_k == "edge":
            return 0 if j < 0 else (yd - 1 if j >= yd else j)
        if yd <= 1:
            return 0
        if mode_k == "reflect":
            P = 2 * (yd - 1)
            k = j % P
            return k if k < yd else P - k
        if mode_k == "symmetric":
            P = 2 * yd
            k = j % P
            return k if k < yd else P - 1 - k
        k = j % yd
        return k

    gx = x.astype(np.float32)
    out = np.zeros(yn, dtype=np.float32)
    for tileStart in range(0, yn, acc_cap):
        tileLen = min(acc_cap, yn - tileStart)
        tileEnd = tileStart + tileLen
        acc = np.zeros(tileLen, dtype=np.float32)
        coord = [0] * r
        curMap = [MapCoord(0, d) for d in range(r)]
        invalid = sum(1 for m in curMap if m < 0)
        dest = sum(curMap[d] * ystride[d] for d in range(r))
        for cs in range(xn):
            # x already flat row-major; p increments with odometer below
            v = gx.reshape(-1)[cs]
            if invalid == 0 and tileStart <= dest < tileEnd:
                acc[dest - tileStart] = np.float32(acc[dest - tileStart] + v)
            d = r - 1
            while d >= 0:
                nc = coord[d] + 1
                if nc < shape[d]:
                    coord[d] = nc
                    nm = MapCoord(nc, d)
                    wrapped = False
                else:
                    coord[d] = 0
                    nm = MapCoord(0, d)
                    wrapped = True
                if nm != curMap[d]:
                    if curMap[d] < 0:
                        invalid -= 1
                    if nm < 0:
                        invalid += 1
                    dest += (nm - curMap[d]) * ystride[d]
                    curMap[d] = nm
                if not wrapped:
                    break
                d -= 1
        out[tileStart:tileEnd] = acc
    return out.reshape(yshape).astype(out_dtype)


def cast_dtype(a, dt):
    if dt == "float16":
        return a.astype(np.float16)
    if dt == "float32":
        return a.astype(np.float32)
    if dt == "bf16":
        # emulate bf16 RNE, return float32 values that are exactly representable in bf16
        u = a.astype(np.float32).view(np.uint32).copy()
        lsb = (u >> 16) & np.uint32(1)
        u = u + np.uint32(0x7FFF) + lsb
        u = (u & np.uint32(0xFFFF0000))
        return u.view(np.float32)
    raise ValueError(dt)


def compare(a, b, dt):
    if dt == "bf16":
        # both are uint32 <<16 patterns; compare as float32
        fa = a.view(np.float32) if a.dtype == np.uint32 else a.astype(np.float32)
        fb = b.view(np.float32) if b.dtype == np.uint32 else b.astype(np.float32)
        return int(np.count_nonzero(~np.isclose(fa, fb, rtol=1e-3, atol=1e-3, equal_nan=True)))
    return int(np.count_nonzero(~np.isclose(a.astype(np.float64), b.astype(np.float64),
                                            rtol=1e-3, atol=1e-3, equal_nan=True)))


def main():
    rng = np.random.default_rng(1234)
    fails = 0
    total = 0
    # deterministic samples from reference.py
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    for mode in ["reflect", "replicate", "edge", "symmetric", "circular", "constant"]:
        for pads in [[[1, 1], [1, 1]], [[2, 1], [1, 2]], [[0, 0], [0, 0]]]:
            total += 1
            r = ref_impl(x, pads, mode, True, np.float32)
            k = ker_impl(x, pads, mode, True, np.float32)
            bad = compare(k, r, "float32")
            if bad:
                fails += 1
                print("FAIL", mode, pads, "bad=", bad, "\nref=\n", r, "\nker=\n", k)
    # random cases
    dtmap = ["float16", "float32", "bf16"]
    for t in range(300):
        r = int(rng.integers(1, 5))
        shape = [int(rng.integers(1, 9)) for _ in range(r)]
        mode = ["constant", "edge", "replicate", "reflect", "symmetric", "circular"][int(rng.integers(0, 6))]
        contig = bool(rng.integers(0, 2))
        pads = []
        for d in range(r):
            maxp = 4 if shape[d] > 1 else 4
            pads.append([int(rng.integers(0, maxp)), int(rng.integers(0, maxp))])
        # ensure y dim >= 1
        if any(shape[d] - pads[d][0] - pads[d][1] < 1 for d in range(r)):
            continue
        dt = dtmap[int(rng.integers(0, 3))]
        xr = rng.uniform(-1, 1, shape).astype(np.float32)
        pflat = [pads[d][0] for d in range(r)] + [pads[d][1] for d in range(r)]
        pinn = np.asarray(pads if contig else pflat, dtype=np.int64).reshape(-1)
        total += 1
        # reference in fp64 cast to dtype; kernel in fp32 cast
        if dt == "bf16":
            x_bf = cast_dtype(xr, "bf16")
            # feed bf16 values back as float32 to mirror kernel reading bf16 bits
            xr_in = x_bf.view(np.float32).reshape(shape)
            r64 = ref_impl(xr_in, pinn, mode, contig, "float32")
            r_dt = cast_dtype(r64.astype(np.float32), "bf16")
            k_dt = cast_dtype(ker_impl(xr_in, pinn, mode, contig, "float32").astype(np.float32), "bf16")
            bad = compare(k_dt, r_dt, "bf16")
        elif dt == "float16":
            xh = xr.astype(np.float16).astype(np.float32)
            r = ref_impl(xh.astype(np.float16), pinn, mode, contig, np.float16)
            k = ker_impl(xh, pinn, mode, contig, "float16")
            bad = compare(k, r, "float16")
        else:
            r = ref_impl(xr, pinn, mode, contig, np.float32)
            k = ker_impl(xr, pinn, mode, contig, "float32")
            bad = compare(k, r, "float32")
        if bad:
            fails += 1
            print("FAIL rand", t, mode, contig, shape, pads, dt, "bad=", bad)
            if fails > 5:
                break
    print(f"checked {total}, fails {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
