#!/usr/bin/python3
"""Python mirror of PadV3Grad kernel v13 (v11 + constant multi-core + fast per-row zone path) (multi-core + small tiles + per-row skip in ScatterTile +
multi-core constant path), verified against reference semantics (sim.py ref_impl)."""
import numpy as np
import importlib.util
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sim_v1", HERE / "sim.py")
sim_v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim_v1)

def f32(v):
    return np.float32(v)

MODE_CODES = {"constant": 0, "edge": 1, "replicate": 1, "reflect": 2, "symmetric": 3, "circular": 4}
MODE_NAMES = ["constant", "edge", "replicate", "reflect", "symmetric", "circular"]

def ker9_impl(x, paddings, mode, contig, out_dtype, acc_cap=8192, blocks=1):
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

    gx = x.astype(np.float32).reshape(-1)
    out = np.zeros(yn, dtype=np.float32)

    if mode == "constant":
        yLast = yshape[r - 1]
        rows_n = yn // yLast
        xstr = [1] * r
        for d in range(r - 2, -1, -1):
            xstr[d] = xstr[d + 1] * shape[d + 1]
        for blk in range(blocks):
            r0 = (rows_n * blk) // blocks
            r1 = (rows_n * (blk + 1)) // blocks
            if r0 >= r1:
                continue
            coords = [0] * max(r - 1, 0)
            rr = r0
            for d in range(r - 2, -1, -1):
                coords[d] = rr % yshape[d]
                rr //= yshape[d]
            xRow = front[r - 1] + sum((front[d] + coords[d]) * xstr[d] for d in range(r - 1))
            runs = []
            runX, runY, runLen = xRow, r0 * yLast, yLast
            for k in range(r0 + 1, r1):
                nxt = xRow
                for d in range(r - 2, -1, -1):
                    coords[d] += 1
                    if coords[d] < yshape[d]:
                        nxt += xstr[d]
                        break
                    coords[d] = 0
                    nxt -= (yshape[d] - 1) * xstr[d]
                if nxt == runX + runLen:
                    runLen += yLast
                    xRow = nxt
                    continue
                runs.append((runX, runY, runLen))
                xRow = nxt
                runX, runY, runLen = xRow, k * yLast, yLast
            runs.append((runX, runY, runLen))
            for rx, ry, rl in runs:
                assert 0 <= rx and rx + rl <= xn and 0 <= ry and ry + rl <= yn, (rx, ry, rl)
                out[ry:ry + rl] = gx[rx:rx + rl]
        return out.reshape(yshape).astype(out_dtype)

    mcode = MODE_CODES[mode]
    ystride = [1] * r
    for d in range(r - 2, -1, -1):
        ystride[d] = ystride[d + 1] * yshape[d + 1]

    def InitMapM(d):
        yd = yshape[d]
        j = -front[d]
        if mcode == 1:
            m = 0 if j < 0 else (yd - 1 if j >= yd else j)
            return m, 0
        if yd <= 1:
            return 0, 0
        if mcode == 2:
            P = 2 * (yd - 1)
            k = j % P
            return (k if k < yd else P - k), (1 if k < yd - 1 else -1)
        if mcode == 3:
            P = 2 * yd
            k = j % P
            return (k if k < yd else P - 1 - k), (1 if k < yd else -1)
        return j % yd, 1

    def StepMapD(d, coord, oldm, dirv):
        yd = yshape[d]
        if mcode == 1:
            j = coord - front[d]
            return (0 if j < 0 else (yd - 1 if j >= yd else j)), dirv
        if mcode == 4:
            nm = oldm + 1
            return (0 if nm >= yd else nm), dirv
        nm = oldm + dirv
        if nm < 0 or nm >= yd:
            dirv = -dirv
            nm = (oldm + dirv) if mcode == 2 else oldm
        return nm, dirv

    kPerCore = (yn + blocks * acc_cap - 1) // (blocks * acc_cap)
    num_tiles = blocks * kPerCore
    di = r - 1
    xLast = shape[di]
    yLast = yshape[di]
    frontI = front[di]

    backI0 = xLast - frontI - yLast
    padOk = True
    if mcode == 2:
        padOk = (frontI <= yLast - 1) and (backI0 <= yLast - 1)
    elif mcode == 3:
        padOk = (frontI <= yLast) and (backI0 <= yLast)
    for blk in range(blocks):
        for t in range(blk, num_tiles, blocks):
            tileStart = (yn * t) // num_tiles
            tileEnd = (yn * (t + 1)) // num_tiles
            tileLen = tileEnd - tileStart
            if tileLen <= 0:
                continue
            acc = np.zeros(tileLen, dtype=np.float32)
            coord = [0] * r
            mapv = [0] * r
            dirs = [0] * r
            destBase = 0
            for d in range(r - 1):
                mapv[d], dirs[d] = InitMapM(d)
                destBase += mapv[d] * ystride[d]
            mStartI, dirStartI = InitMapM(di)
            mI, dirI, rawI = mStartI, dirStartI, -frontI
            baseMinusTile = destBase - tileStart
            remRow = xLast
            rowActive = (baseMinusTile < tileLen) and (baseMinusTile + yLast > 0)
            rowFullyIn = (baseMinusTile >= 0) and (baseMinusTile + yLast <= tileLen)

            def advance():
                nonlocal destBase
                for d in range(r - 2, -1, -1):
                    coord[d] += 1
                    if coord[d] < shape[d]:
                        nm, dirs[d] = StepMapD(d, coord[d], mapv[d], dirs[d])
                    else:
                        coord[d] = 0
                        nm, dirs[d] = InitMapM(d)
                    if nm != mapv[d]:
                        destBase += (nm - mapv[d]) * ystride[d]
                        mapv[d] = nm
                    if coord[d] != 0:
                        break

            j = 0
            while j < xn:
                if not rowActive:
                    skip = int(remRow)
                    j += skip
                    remRow -= skip
                    if remRow <= 0:
                        remRow = xLast
                        mI, dirI, rawI = mStartI, dirStartI, -frontI
                        advance()
                        baseMinusTile = destBase - tileStart
                        rowActive = (baseMinusTile < tileLen) and (baseMinusTile + yLast > 0)
                        rowFullyIn = (baseMinusTile >= 0) and (baseMinusTile + yLast <= tileLen)
                    continue
                if rowFullyIn and padOk and remRow == xLast and j + xLast <= xn:
                    jb = j
                    b = baseMinusTile
                    if mcode == 1:
                        for c in range(frontI):
                            acc[b] = f32(acc[b] + gx[jb + c])
                        for c in range(yLast):
                            acc[b + c] = f32(acc[b + c] + gx[jb + frontI + c])
                        for c in range(frontI + yLast, xLast):
                            acc[b + yLast - 1] = f32(acc[b + yLast - 1] + gx[jb + c])
                    elif mcode == 2:
                        for c in range(frontI):
                            acc[b + (frontI - c)] = f32(acc[b + (frontI - c)] + gx[jb + c])
                        for c in range(yLast):
                            acc[b + c] = f32(acc[b + c] + gx[jb + frontI + c])
                        for c in range(frontI + yLast, xLast):
                            acc[b + (2 * (yLast - 1) - (c - frontI))] = f32(
                                acc[b + (2 * (yLast - 1) - (c - frontI))] + gx[jb + c])
                    elif mcode == 3:
                        for c in range(frontI):
                            acc[b + (frontI - 1 - c)] = f32(acc[b + (frontI - 1 - c)] + gx[jb + c])
                        for c in range(yLast):
                            acc[b + c] = f32(acc[b + c] + gx[jb + frontI + c])
                        for c in range(frontI + yLast, xLast):
                            acc[b + (yLast - 1 - (c - frontI - yLast))] = f32(
                                acc[b + (yLast - 1 - (c - frontI - yLast))] + gx[jb + c])
                    else:
                        m = mStartI
                        for c in range(xLast):
                            acc[b + m] = f32(acc[b + m] + gx[jb + c])
                            m += 1
                            if m >= yLast:
                                m = 0
                    j += xLast
                    remRow = xLast
                    mI, dirI, rawI = mStartI, dirStartI, -frontI
                    advance()
                    baseMinusTile = destBase - tileStart
                    rowActive = (baseMinusTile < tileLen) and (baseMinusTile + yLast > 0)
                    rowFullyIn = (baseMinusTile >= 0) and (baseMinusTile + yLast <= tileLen)
                    continue
                v = gx[j]
                off = baseMinusTile + mI
                if 0 <= off < tileLen:
                    acc[off] = f32(acc[off] + v)
                j += 1
                remRow -= 1
                if remRow > 0:
                    if mcode == 1:
                        rawI += 1
                        mI = 0 if rawI < 0 else (yLast - 1 if rawI >= yLast else rawI)
                    elif mcode == 4:
                        nm = mI + 1
                        mI = 0 if nm >= yLast else nm
                    else:
                        nm = mI + dirI
                        if nm < 0 or nm >= yLast:
                            dirI = -dirI
                            nm = (mI + dirI) if mcode == 2 else mI
                        mI = nm
                else:
                    remRow = xLast
                    mI, dirI, rawI = mStartI, dirStartI, -frontI
                    advance()
                    baseMinusTile = destBase - tileStart
                    rowActive = (baseMinusTile < tileLen) and (baseMinusTile + yLast > 0)
                    rowFullyIn = (baseMinusTile >= 0) and (baseMinusTile + yLast <= tileLen)
            out[tileStart:tileStart + tileLen] = acc
    return out.reshape(yshape).astype(out_dtype)


def main():
    rng = np.random.default_rng(20261224)
    fails = 0
    total = 0
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    for mode in MODE_NAMES:
        for pads in [[[1, 1], [1, 1]], [[2, 1], [1, 2]], [[0, 0], [0, 0]], [[3, 0], [0, 3]]]:
            for contig in (True, False):
                for blocks in (1, 2, 3, 8):
                    total += 1
                    r = sim_v1.ref_impl(x, pads, mode, contig, np.float32)
                    k = ker9_impl(x, pads, mode, contig, np.float32, acc_cap=7, blocks=blocks)
                    if sim_v1.compare(k, r, "float32"):
                        fails += 1
                        print("FAIL det", mode, pads, contig, blocks, k, r)
    dtmap = ["float16", "float32", "bf16"]
    for it in range(1200):
        rk = int(rng.integers(1, 7))
        shape = [int(rng.choice([1, 1, 2, 3, 4, 5, 6, 8, 9, 16])) for _ in range(rk)]
        mode = MODE_NAMES[int(rng.integers(0, 6))]
        contig = bool(rng.integers(0, 2))
        pads = []
        for d in range(rk):
            fr = int(rng.integers(0, shape[d]))
            bk = int(rng.integers(0, shape[d] - fr))
            pads.append([fr, bk])
        if any(shape[d] - pads[d][0] - pads[d][1] < 1 for d in range(rk)):
            continue
        dt = dtmap[int(rng.integers(0, 3))]
        acc_cap = int(rng.choice([1, 3, 4, 7, 16, 64, 8192]))
        blocks = int(rng.choice([1, 2, 3, 5, 8]))
        xr = rng.uniform(-1, 1, shape).astype(np.float32)
        pflat = [pads[d][0] for d in range(rk)] + [pads[d][1] for d in range(rk)]
        pinn = np.asarray(pads if contig else pflat, dtype=np.int64).reshape(-1)
        total += 1
        if dt == "bf16":
            x_bf = sim_v1.cast_dtype(xr, "bf16")
            xr_in = x_bf.view(np.float32).reshape(shape)
            r64 = sim_v1.ref_impl(xr_in, pinn, mode, contig, "float32")
            r_dt = sim_v1.cast_dtype(r64.astype(np.float32), "bf16")
            k32 = ker9_impl(xr_in, pinn, mode, contig, "float32", acc_cap=acc_cap, blocks=blocks)
            k_dt = sim_v1.cast_dtype(k32, "bf16")
            bad = sim_v1.compare(k_dt, r_dt, "bf16")
        elif dt == "float16":
            xh = xr.astype(np.float16)
            r = sim_v1.ref_impl(xh, pinn, mode, contig, np.float16)
            k = ker9_impl(xh.astype(np.float32), pinn, mode, contig, "float16", acc_cap=acc_cap, blocks=blocks)
            bad = sim_v1.compare(k, r, "float16")
        else:
            r = sim_v1.ref_impl(xr, pinn, mode, contig, np.float32)
            k = ker9_impl(xr, pinn, mode, contig, "float32", acc_cap=acc_cap, blocks=blocks)
            bad = sim_v1.compare(k, r, "float32")
        if bad:
            fails += 1
            print("FAIL rand", it, mode, contig, shape, pads, dt, "acc", acc_cap, "blk", blocks)
            if fails > 8:
                break
    print(f"checked {total}, fails {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
