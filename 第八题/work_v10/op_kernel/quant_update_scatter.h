/*!
 * \file quant_update_scatter.h
 * \brief QuantUpdateScatter 算子 kernel 实现（向量化 + 多块批处理 + 双缓冲拷贝）
 *
 * 语义与 samples/reference.py 对齐：
 *   1. var_out = var；
 *   2. q = clip(rint(fp32(updates) / scale + zero_point), -128, 127)（fp32 运算，
 *      CAST_RINT 就近取偶）；reciprocal_scale 非 0 时改为乘 scale；
 *   3. 对 p∈[0,pEff)、j∈[0,O)、k∈[0,K)，把 updates[p,j,k,:] 写到
 *      var_out[p,j,idx[p]+k,:]；越界行跳过；
 *   4. 常见路径（L <= TE）：scale/zero_point 预载并周期铺满 UB，
 *      行块合并后整块搬入 -> 向量 Cast/Div/Mul/Add/Mins/Maxs/Cast -> 整块搬出；
 *      按 (p,j) 的 K 行连续目标合并为一个连续 slab 处理，避免逐行 DMA/屏障。
 */

#ifndef QUANTUPDATESCATTER_H
#define QUANTUPDATESCATTER_H

#include <cstdint>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "quant_update_scatter_tiling_data.h"
#include "quant_update_scatter_tiling_key.h"

namespace NsQuantUpdateScatter {

using namespace AscendC;

constexpr int32_t TE = 4096;          // 向量路径单次处理的最大元素数
constexpr int32_t VAR_TILE = 32768;   // var -> var_out 双缓冲每块字节数
constexpr int32_t IDX_BATCH = 256;    // 索引批量缓存元素数

template <typename T>
class QuantUpdateScatter {
public:
    __aicore__ inline QuantUpdateScatter() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR quant_scales,
                                GM_ADDR quant_zero_points, GM_ADDR var_out,
                                const QuantUpdateScatterTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyVarToOut();
    __aicore__ inline int64_t LoadIndex(int64_t p);
    __aicore__ inline void LoadScales(int64_t elemOff, int32_t cnt);
    __aicore__ inline void LoadZeroPoints(int64_t elemOff, int32_t cnt);
    __aicore__ inline void ProcessFast();
    __aicore__ inline void ProcessFastPipelined();
    __aicore__ inline void LoadAndQuant(int64_t srcOff, int64_t cnt64);
    __aicore__ inline void StoreOut(int64_t dstOff, int64_t ubOff, int64_t cnt64);
    __aicore__ inline void QuantizeStore(int64_t srcOff, int64_t dstOff, int32_t cnt);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> rawBuf_;     // T 输入 / 标量转换临时
    TBuf<TPosition::VECCALC> scBuf_;      // 铺满的 scale (TE float)
    TBuf<TPosition::VECCALC> spBuf_;      // 铺满的 zero_point (TE float)
    TBuf<TPosition::VECCALC> f32A_;
    TBuf<TPosition::VECCALC> f32B_;
    TBuf<TPosition::VECCALC> i16Buf_;
    TBuf<TPosition::VECCALC> halfBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> idxBuf_;
    TBuf<TPosition::VECCALC> varBuf_[2];

    GlobalTensor<int8_t> varGm_;
    GlobalTensor<int8_t> outGm_;
    GlobalTensor<T> updGm_;
    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<int64_t> idxGm64_;
    GlobalTensor<float> scGmF_;
    GlobalTensor<uint16_t> scGmU16_;
    GlobalTensor<int32_t> scGmI_;
    GlobalTensor<half> scGmH_;
    GlobalTensor<bfloat16_t> scGmBf_;
    GlobalTensor<int32_t> zpGmI_;
    GlobalTensor<uint16_t> zpGmU16_;
    GlobalTensor<float> zpGmF_;
    GlobalTensor<half> zpGmH_;
    GlobalTensor<bfloat16_t> zpGmBf_;

    const QuantUpdateScatterTilingData* t_ = nullptr;
    int64_t idxBase_ = -1;
    int64_t idxCount_ = 0;
    bool ready_ = false;
    int64_t L_ = 0;
    int64_t inner_ = 0;
    int64_t K_ = 0;
    int64_t O_ = 0;
    int64_t varAx_ = 0;
    int64_t pEff_ = 0;
    int64_t updNumel_ = 0;
    int64_t scaleDtype_ = 0;
    int64_t zpDtype_ = 0;
    bool hasZp_ = false;
    bool recip_ = false;
    bool idxIs64_ = false;
};

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                   GM_ADDR quant_scales, GM_ADDR quant_zero_points,
                                                   GM_ADDR var_out,
                                                   const QuantUpdateScatterTilingData* tilingData)
{
    t_ = tilingData;
    if (tilingData == nullptr) {
        return;
    }
    const int64_t rank = t_->rank;
    if (rank <= 0 || rank > 8) {
        return;
    }

    const int64_t varNumel = (t_->varNumel > 0) ? t_->varNumel : 1;
    const int64_t updNumel = (t_->updNumel > 0) ? t_->updNumel : 1;
    const int64_t idxNumel = (t_->idxNumel > 0) ? t_->idxNumel : 1;
    const int64_t scNumel = (t_->scaleNumel > 0) ? t_->scaleNumel : 1;
    const int64_t zpNumel = (t_->zpNumel > 0) ? t_->zpNumel : 1;

    varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(var), static_cast<uint64_t>(varNumel));
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(var_out), static_cast<uint64_t>(varNumel));
    updGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(updates), static_cast<uint64_t>(updNumel));
    const int64_t idxWords = (t_->idxIs64 != 0) ? idxNumel * 2 : idxNumel;
    idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices), static_cast<uint64_t>(idxWords));
    idxGm64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(indices), static_cast<uint64_t>(idxNumel));

    scGmF_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(quant_scales), static_cast<uint64_t>(scNumel));
    scGmU16_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(quant_scales), static_cast<uint64_t>(scNumel));
    scGmI_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(quant_scales), static_cast<uint64_t>(scNumel));
    scGmH_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(quant_scales), static_cast<uint64_t>(scNumel));
    scGmBf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(quant_scales), static_cast<uint64_t>(scNumel));

    zpGmI_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(quant_zero_points), static_cast<uint64_t>(zpNumel));
    zpGmU16_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(quant_zero_points), static_cast<uint64_t>(zpNumel));
    zpGmF_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(quant_zero_points), static_cast<uint64_t>(zpNumel));
    zpGmH_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(quant_zero_points), static_cast<uint64_t>(zpNumel));
    zpGmBf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(quant_zero_points), static_cast<uint64_t>(zpNumel));

    pipe_.InitBuffer(rawBuf_, static_cast<uint32_t>(TE) * 4U);
    pipe_.InitBuffer(scBuf_, static_cast<uint32_t>(TE) * 4U);
    pipe_.InitBuffer(spBuf_, static_cast<uint32_t>(TE) * 4U);
    pipe_.InitBuffer(f32A_, static_cast<uint32_t>(TE) * 4U);
    pipe_.InitBuffer(f32B_, static_cast<uint32_t>(TE) * 4U);
    pipe_.InitBuffer(i16Buf_, static_cast<uint32_t>(TE) * 2U);
    pipe_.InitBuffer(halfBuf_, static_cast<uint32_t>(TE) * 2U);
    pipe_.InitBuffer(outBuf_, static_cast<uint32_t>(TE));
    pipe_.InitBuffer(varBuf_[0], static_cast<uint32_t>(VAR_TILE));
    ready_ = true;
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::CopyVarToOut()
{
    const int64_t total = t_->varNumel;
    if (total <= 0) {
        return;
    }
    LocalTensor<int8_t> buf = varBuf_[0].Get<int8_t>();
    for (int64_t off = 0; off < total; off += static_cast<int64_t>(VAR_TILE)) {
        const int64_t rem = total - off;
        const uint32_t cnt = static_cast<uint32_t>((rem < static_cast<int64_t>(VAR_TILE))
                                                       ? rem
                                                       : static_cast<int64_t>(VAR_TILE));
        DataCopyExtParams cp{1U, cnt, 0U, 0U, 0U};
        DataCopyPadExtParams<int8_t> pad{};
        DataCopyPad(buf, varGm_[off], cp, pad);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(outGm_[off], buf, cp);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline int64_t QuantUpdateScatter<T>::LoadIndex(int64_t p)
{
    if (idxIs64_) {
        return idxGm64_.GetValue(static_cast<uint32_t>(p));
    }
    return static_cast<int64_t>(idxGm_.GetValue(static_cast<uint32_t>(p)));
}

__aicore__ inline float HalfBitsToFloat(uint16_t h)
{
    const uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1U;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1FU;
    uint32_t man = static_cast<uint32_t>(h) & 0x3FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400U) == 0) {
                man <<= 1;
                exp -= 1;
            }
            man &= 0x3FFU;
            bits = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | (0xFFU << 23) | (man << 13);
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    }
    union { uint32_t u; float f; } cv;
    cv.u = bits;
    return cv.f;
}

__aicore__ inline float Bf16BitsToFloat(uint16_t h)
{
    union { uint32_t u; float f; } cv;
    cv.u = static_cast<uint32_t>(h) << 16;
    return cv.f;
}

__aicore__ inline int32_t RintToInt(float x)
{
    const float magic = 12582912.0f;
    union { float f; int32_t i; } cv;
    cv.f = x + magic;
    return cv.i - 0x4B400000;
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::LoadScales(int64_t elemOff, int32_t cnt)
{
    LocalTensor<float> dst = scBuf_.Get<float>();
    const int64_t dt = scaleDtype_;
    const DataCopyExtParams cp4{1U, static_cast<uint32_t>(cnt) * 4U, 0U, 0U, 0U};
    const DataCopyExtParams cp2{1U, static_cast<uint32_t>(cnt) * 2U, 0U, 0U, 0U};
    if (dt == 0) {
        DataCopyPadExtParams<float> pad{};
        DataCopyPad(dst, scGmF_[elemOff], cp4, pad);
        PipeBarrier<PIPE_ALL>();
    } else if (dt == 1) {
        LocalTensor<bfloat16_t> raw = rawBuf_.Get<bfloat16_t>();
        DataCopyPadExtParams<bfloat16_t> pad{};
        DataCopyPad(raw, scGmBf_[elemOff], cp2, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(dst, raw, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_ALL>();
    } else if (dt == 2) {
        LocalTensor<half> raw = rawBuf_.Get<half>();
        DataCopyPadExtParams<half> pad{};
        DataCopyPad(raw, scGmH_[elemOff], cp2, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(dst, raw, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_ALL>();
    } else {
        LocalTensor<int32_t> raw = rawBuf_.Get<int32_t>();
        DataCopyPadExtParams<int32_t> pad{};
        DataCopyPad(raw, scGmI_[elemOff], cp4, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(dst, raw, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::LoadZeroPoints(int64_t elemOff, int32_t cnt)
{
    LocalTensor<float> dst = spBuf_.Get<float>();
    if (!hasZp_) {
        return;
    }
    const int64_t dt = zpDtype_;
    const DataCopyExtParams cp4{1U, static_cast<uint32_t>(cnt) * 4U, 0U, 0U, 0U};
    const DataCopyExtParams cp2{1U, static_cast<uint32_t>(cnt) * 2U, 0U, 0U, 0U};
    if (dt == 0) {
        LocalTensor<int32_t> raw = rawBuf_.Get<int32_t>();
        DataCopyPadExtParams<int32_t> pad{};
        DataCopyPad(raw, zpGmI_[elemOff], cp4, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(dst, raw, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_ALL>();
    } else if (dt == 1) {
        LocalTensor<bfloat16_t> raw = rawBuf_.Get<bfloat16_t>();
        DataCopyPadExtParams<bfloat16_t> pad{};
        DataCopyPad(raw, zpGmBf_[elemOff], cp2, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(dst, raw, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_ALL>();
    } else if (dt == 2) {
        DataCopyPadExtParams<float> pad{};
        DataCopyPad(dst, zpGmF_[elemOff], cp4, pad);
        PipeBarrier<PIPE_ALL>();
    } else {
        LocalTensor<half> raw = rawBuf_.Get<half>();
        DataCopyPadExtParams<half> pad{};
        DataCopyPad(raw, zpGmH_[elemOff], cp2, pad);
        PipeBarrier<PIPE_ALL>();
        Cast(dst, raw, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::LoadAndQuant(int64_t srcOff, int64_t cnt64)
{
    const int32_t cnt = static_cast<int32_t>(cnt64);
    LocalTensor<T> raw = rawBuf_.Get<T>();
    DataCopyExtParams cpIn{1U, static_cast<uint32_t>(cnt64) * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(raw, updGm_[srcOff], cpIn, pad);
    PipeBarrier<PIPE_ALL>();

    LocalTensor<float> a = f32A_.Get<float>();
    LocalTensor<float> b = f32B_.Get<float>();
    LocalTensor<float> sc = scBuf_.Get<float>();
    LocalTensor<float> sp = spBuf_.Get<float>();
    Cast(a, raw, RoundMode::CAST_NONE, cnt);
    PipeBarrier<PIPE_V>();
    if (recip_) {
        Mul(b, a, sc, cnt);
    } else {
        Div(b, a, sc, cnt);
    }
    PipeBarrier<PIPE_V>();
    if (hasZp_) {
        Add(b, b, sp, cnt);
        PipeBarrier<PIPE_V>();
    }
    Mins(b, b, 127.0f, cnt);
    PipeBarrier<PIPE_V>();
    Maxs(b, b, -128.0f, cnt);
    PipeBarrier<PIPE_V>();

    LocalTensor<int16_t> i16 = i16Buf_.Get<int16_t>();
    Cast(i16, b, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
    LocalTensor<half> hb = halfBuf_.Get<half>();
    Cast(hb, i16, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
    LocalTensor<int8_t> out = outBuf_.Get<int8_t>();
    Cast(out, hb, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::StoreOut(int64_t dstOff, int64_t ubOff, int64_t cnt64)
{
    LocalTensor<int8_t> out = outBuf_.Get<int8_t>();
    LocalTensor<int8_t> src = out[ubOff];
    DataCopyExtParams cpOut{1U, static_cast<uint32_t>(cnt64), 0U, 0U, 0U};
    DataCopyPad(outGm_[dstOff], src, cpOut);
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::ProcessFast()
{
    const int64_t L = L_;
    const int64_t inner = inner_;
    const int64_t K = K_;
    const int64_t O = O_;
    const int64_t varAx = varAx_;
    const int64_t pEff = pEff_;

    LoadScales(0, static_cast<int32_t>(L));
    LoadZeroPoints(0, static_cast<int32_t>(L));
    const int64_t rowsPerP = O * K;
    const int64_t activeRows = pEff * rowsPerP;
    int64_t need = activeRows * inner;
    if (need > static_cast<int64_t>(TE)) {
        need = static_cast<int64_t>(TE);
    }
    if (need < L) {
        need = L;
    }
    // 向量化把 scale/zero_point 周期铺满到 need（严禁标量访问 UB：核上标量读写 UB 极慢）
    if ((L & 7) == 0) {
        LocalTensor<float> sc = scBuf_.Get<float>();
        for (int64_t off = L; off < need;) {
            int64_t nn = need - off;
            if (nn > off) {
                nn = off;
            }
            Muls(sc[off], sc[0], 1.0f, static_cast<int32_t>(nn));
            PipeBarrier<PIPE_V>();
            off += nn;
        }
        if (hasZp_) {
            LocalTensor<float> spp = spBuf_.Get<float>();
            for (int64_t off = L; off < need;) {
                int64_t nn = need - off;
                if (nn > off) {
                    nn = off;
                }
                Muls(spp[off], spp[0], 1.0f, static_cast<int32_t>(nn));
                PipeBarrier<PIPE_V>();
                off += nn;
            }
        }
        PipeBarrier<PIPE_ALL>();
    } else {
        __ubuf__ float* scp = reinterpret_cast<__ubuf__ float*>(scBuf_.Get<float>().GetPhyAddr());
        for (int64_t i = L; i < need; ++i) {
            scp[i] = scp[i - L];
        }
        if (hasZp_) {
            __ubuf__ float* spp = reinterpret_cast<__ubuf__ float*>(spBuf_.Get<float>().GetPhyAddr());
            for (int64_t i = L; i < need; ++i) {
                spp[i] = spp[i - L];
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    const int64_t step = (static_cast<int64_t>(TE) / L) * L;

    // 情形一：整行可放入 UB 且行字节 32B 对齐 —— 多行合批量化、连续目标合并搬出
    if (inner <= static_cast<int64_t>(TE) && (inner % 32) == 0) {
        int64_t rowsPerBatch = static_cast<int64_t>(TE) / inner;
        if (rowsPerBatch > 256) {
            rowsPerBatch = 256;
        }
        int64_t curP = -1;
        int64_t curIdx = 0;
        int64_t p = 0;
        int64_t remP = 0;
        int64_t j = 0;
        int64_t k = 0;
        int64_t r0 = 0;
        while (r0 < activeRows) {
            int64_t g = activeRows - r0;
            if (g > rowsPerBatch) {
                g = rowsPerBatch;
            }
            const int64_t cnt = g * inner;
            LoadAndQuant(r0 * inner, cnt);

            bool open = false;
            int64_t segUb = 0;
            int64_t segDst = 0;
            int64_t segLen = 0;
            for (int64_t i = 0; i < g; ++i) {
                if (p != curP) {
                    curP = p;
                    curIdx = LoadIndex(p);
                }
                const int64_t dax = curIdx + k;
                const int64_t rowUb = i * inner;
                if (dax < 0 || dax >= varAx) {
                    if (open) {
                        StoreOut(segDst, segUb, segLen);
                        open = false;
                    }
                } else {
                    const int64_t dstOff = ((p * O + j) * varAx + dax) * inner;
                    if (open && dstOff == segDst + segLen && rowUb == segUb + segLen) {
                        segLen += inner;
                    } else {
                        if (open) {
                            StoreOut(segDst, segUb, segLen);
                        }
                        open = true;
                        segUb = rowUb;
                        segDst = dstOff;
                        segLen = inner;
                    }
                }
                // odometer: (p, j, k) 递增
                k += 1;
                if (k >= K) {
                    k = 0;
                    j += 1;
                    if (j >= O) {
                        j = 0;
                        p += 1;
                    }
                }
            }
            if (open) {
                StoreOut(segDst, segUb, segLen);
            }
            PipeBarrier<PIPE_ALL>();
            r0 += g;
        }
        (void)remP;
        return;
    }

    // 情形二：逐行（大行分块或行字节未对齐 32B）
    int64_t curP = -1;
    int64_t curIdx = 0;
    int64_t p = 0;
    int64_t j = 0;
    int64_t k = 0;
    for (int64_t r = 0; r < activeRows; ++r) {
        if (p != curP) {
            curP = p;
            curIdx = LoadIndex(p);
        }
        const int64_t dax = curIdx + k;
        if (dax >= 0 && dax < varAx) {
            const int64_t srcRow = r * inner;
            const int64_t dstRow = ((p * O + j) * varAx + dax) * inner;
            int64_t off = 0;
            while (off < inner) {
                int64_t cnt = inner - off;
                if (cnt > step) {
                    cnt = step;
                }
                LoadAndQuant(srcRow + off, cnt);
                StoreOut(dstRow + off, 0, cnt);
                PipeBarrier<PIPE_ALL>();
                off += cnt;
            }
        }
        k += 1;
        if (k >= K) {
            k = 0;
            j += 1;
            if (j >= O) {
                j = 0;
                p += 1;
            }
        }
    }
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::ProcessFastPipelined()
{
    const int64_t L = L_;
    const int64_t inner = inner_;
    const int64_t K = K_;
    const int64_t O = O_;
    const int64_t varAx = varAx_;
    const int64_t pEff = pEff_;
    const int64_t total = t_->varNumel;
    const int64_t updDtypeBytes = static_cast<int64_t>(sizeof(T));

    const int64_t rowsPerP = O * K;
    const int64_t activeRows = pEff * rowsPerP;
    int64_t need = activeRows * inner;
    if (need > static_cast<int64_t>(TE)) {
        need = static_cast<int64_t>(TE);
    }
    if (need < L) {
        need = L;
    }
    int64_t rowsPerBatch = static_cast<int64_t>(TE) / inner;
    if (rowsPerBatch > 256) {
        rowsPerBatch = 256;
    }
    if (rowsPerBatch < 1) {
        rowsPerBatch = 1;
    }
    int64_t g0 = activeRows;
    if (g0 > rowsPerBatch) {
        g0 = rowsPerBatch;
    }

    LocalTensor<float> sc = scBuf_.Get<float>();
    LocalTensor<float> sp = spBuf_.Get<float>();
    LocalTensor<T> raw = rawBuf_.Get<T>();
    LocalTensor<int8_t> vbuf = varBuf_[0].Get<int8_t>();

    // ---------- 1) 并行预取：var / scale / zp / 首批量 updates 一次突发 + 首个索引 ----------
    {
        DataCopyExtParams cpV{1U, static_cast<uint32_t>(total), 0U, 0U, 0U};
        DataCopyPadExtParams<int8_t> padV{};
        DataCopyPad(vbuf, varGm_[0], cpV, padV);
    }
    if (scaleDtype_ == 0) {
        DataCopyExtParams cpS{1U, static_cast<uint32_t>(L) * 4U, 0U, 0U, 0U};
        DataCopyPadExtParams<float> padS{};
        DataCopyPad(sc, scGmF_[0], cpS, padS);
    } else if (scaleDtype_ == 1) {
        DataCopyExtParams cpS{1U, static_cast<uint32_t>(L) * 2U, 0U, 0U, 0U};
        DataCopyPadExtParams<bfloat16_t> padS{};
        DataCopyPad(f32A_.Get<bfloat16_t>(), scGmBf_[0], cpS, padS);
    } else if (scaleDtype_ == 2) {
        DataCopyExtParams cpS{1U, static_cast<uint32_t>(L) * 2U, 0U, 0U, 0U};
        DataCopyPadExtParams<half> padS{};
        DataCopyPad(f32A_.Get<half>(), scGmH_[0], cpS, padS);
    } else {
        DataCopyExtParams cpS{1U, static_cast<uint32_t>(L) * 4U, 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padS{};
        DataCopyPad(f32A_.Get<int32_t>(), scGmI_[0], cpS, padS);
    }
    if (hasZp_) {
        if (zpDtype_ == 0) {
            DataCopyExtParams cpZ{1U, static_cast<uint32_t>(L) * 4U, 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> padZ{};
            DataCopyPad(f32B_.Get<int32_t>(), zpGmI_[0], cpZ, padZ);
        } else if (zpDtype_ == 1) {
            DataCopyExtParams cpZ{1U, static_cast<uint32_t>(L) * 2U, 0U, 0U, 0U};
            DataCopyPadExtParams<bfloat16_t> padZ{};
            DataCopyPad(f32B_.Get<bfloat16_t>(), zpGmBf_[0], cpZ, padZ);
        } else if (zpDtype_ == 2) {
            DataCopyExtParams cpZ{1U, static_cast<uint32_t>(L) * 4U, 0U, 0U, 0U};
            DataCopyPadExtParams<float> padZ{};
            DataCopyPad(sp, zpGmF_[0], cpZ, padZ);
        } else {
            DataCopyExtParams cpZ{1U, static_cast<uint32_t>(L) * 2U, 0U, 0U, 0U};
            DataCopyPadExtParams<half> padZ{};
            DataCopyPad(f32B_.Get<half>(), zpGmH_[0], cpZ, padZ);
        }
    }
    {
        DataCopyExtParams cpU{1U, static_cast<uint32_t>(g0 * inner * updDtypeBytes), 0U, 0U, 0U};
        DataCopyPadExtParams<T> padU{};
        DataCopyPad(raw, updGm_[0], cpU, padU);
    }
    const int64_t firstIdx = LoadIndex(0);
    PipeBarrier<PIPE_ALL>();

    // ---------- 2) var -> var_out 写出：MTE3 异步，与后续向量计算重叠 ----------
    {
        DataCopyExtParams cpO{1U, static_cast<uint32_t>(total), 0U, 0U, 0U};
        DataCopyPad(outGm_[0], vbuf, cpO);
    }

    // ---------- 3) scale / zp 转 fp32 并周期铺满 ----------
    if (scaleDtype_ == 1) {
        Cast(sc, f32A_.Get<bfloat16_t>(), RoundMode::CAST_NONE, static_cast<int32_t>(L));
        PipeBarrier<PIPE_V>();
    } else if (scaleDtype_ == 2) {
        Cast(sc, f32A_.Get<half>(), RoundMode::CAST_NONE, static_cast<int32_t>(L));
        PipeBarrier<PIPE_V>();
    } else if (scaleDtype_ == 3) {
        Cast(sc, f32A_.Get<int32_t>(), RoundMode::CAST_RINT, static_cast<int32_t>(L));
        PipeBarrier<PIPE_V>();
    }
    if (hasZp_) {
        if (zpDtype_ == 0) {
            Cast(sp, f32B_.Get<int32_t>(), RoundMode::CAST_RINT, static_cast<int32_t>(L));
            PipeBarrier<PIPE_V>();
        } else if (zpDtype_ == 1) {
            Cast(sp, f32B_.Get<bfloat16_t>(), RoundMode::CAST_NONE, static_cast<int32_t>(L));
            PipeBarrier<PIPE_V>();
        } else if (zpDtype_ == 3) {
            Cast(sp, f32B_.Get<half>(), RoundMode::CAST_NONE, static_cast<int32_t>(L));
            PipeBarrier<PIPE_V>();
        }
    }
    if ((L & 7) == 0) {
        for (int64_t off = L; off < need;) {
            int64_t nn = need - off;
            if (nn > off) {
                nn = off;
            }
            Muls(sc[off], sc[0], 1.0f, static_cast<int32_t>(nn));
            PipeBarrier<PIPE_V>();
            off += nn;
        }
        if (hasZp_) {
            for (int64_t off = L; off < need;) {
                int64_t nn = need - off;
                if (nn > off) {
                    nn = off;
                }
                Muls(sp[off], sp[0], 1.0f, static_cast<int32_t>(nn));
                PipeBarrier<PIPE_V>();
                off += nn;
            }
        }
    } else {
        __ubuf__ float* scp = reinterpret_cast<__ubuf__ float*>(sc.GetPhyAddr());
        for (int64_t i = L; i < need; ++i) {
            scp[i] = scp[i - L];
        }
        if (hasZp_) {
            __ubuf__ float* spp = reinterpret_cast<__ubuf__ float*>(sp.GetPhyAddr());
            for (int64_t i = L; i < need; ++i) {
                spp[i] = spp[i - L];
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    // ---------- 4) 分批量化 + 合并写回 ----------
    LocalTensor<float> a = f32A_.Get<float>();
    LocalTensor<float> b = f32B_.Get<float>();
    LocalTensor<int16_t> i16 = i16Buf_.Get<int16_t>();
    LocalTensor<half> hb = halfBuf_.Get<half>();
    LocalTensor<int8_t> out = outBuf_.Get<int8_t>();
    int64_t curP = -1;
    int64_t curIdx = 0;
    int64_t p = 0;
    int64_t j = 0;
    int64_t k = 0;
    int64_t r0 = 0;
    while (r0 < activeRows) {
        int64_t g = activeRows - r0;
        if (g > rowsPerBatch) {
            g = rowsPerBatch;
        }
        const int32_t cnt = static_cast<int32_t>(g * inner);
        if (r0 > 0) {
            DataCopyExtParams cpIn{1U, static_cast<uint32_t>(cnt) * static_cast<uint32_t>(updDtypeBytes), 0U, 0U, 0U};
            DataCopyPadExtParams<T> pad{};
            DataCopyPad(raw, updGm_[r0 * inner], cpIn, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        if (r0 > 0) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);  // 上一批 MTE3 读完 outBuf_ 后本批 V 才可写
        }
        Cast(a, raw, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        if (recip_) {
            Mul(b, a, sc, cnt);
        } else {
            Div(b, a, sc, cnt);
        }
        PipeBarrier<PIPE_V>();
        if (hasZp_) {
            Add(b, b, sp, cnt);
            PipeBarrier<PIPE_V>();
        }
        Mins(b, b, 127.0f, cnt);
        PipeBarrier<PIPE_V>();
        Maxs(b, b, -128.0f, cnt);
        PipeBarrier<PIPE_V>();
        Cast(i16, b, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_V>();
        Cast(hb, i16, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_V>();
        Cast(out, hb, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_ALL>();

        bool open = false;
        int64_t segUb = 0;
        int64_t segDst = 0;
        int64_t segLen = 0;
        for (int64_t i = 0; i < g; ++i) {
            if (p != curP) {
                curP = p;
                curIdx = (p == 0) ? firstIdx : LoadIndex(p);
            }
            const int64_t dax = curIdx + k;
            const int64_t rowUb = i * inner;
            if (dax < 0 || dax >= varAx) {
                if (open) {
                    StoreOut(segDst, segUb, segLen);
                    open = false;
                }
            } else {
                const int64_t dstOff = ((p * O + j) * varAx + dax) * inner;
                if (open && dstOff == segDst + segLen && rowUb == segUb + segLen) {
                    segLen += inner;
                } else {
                    if (open) {
                        StoreOut(segDst, segUb, segLen);
                    }
                    open = true;
                    segUb = rowUb;
                    segDst = dstOff;
                    segLen = inner;
                }
            }
            k += 1;
            if (k >= K) {
                k = 0;
                j += 1;
                if (j >= O) {
                    j = 0;
                    p += 1;
                }
            }
        }
        if (open) {
            StoreOut(segDst, segUb, segLen);
        }
        r0 += g;
        if (r0 < activeRows) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);  // MTE3 流水发令牌，替代全流水屏障
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::QuantizeStore(int64_t srcOff, int64_t dstOff, int32_t cnt)
{
    LocalTensor<T> updRaw = rawBuf_.Get<T>();
    DataCopyExtParams cpIn{1U, static_cast<uint32_t>(cnt) * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(updRaw, updGm_[srcOff], cpIn, pad);
    PipeBarrier<PIPE_ALL>();

    __ubuf__ uint16_t* raw = reinterpret_cast<__ubuf__ uint16_t*>(updRaw.GetPhyAddr());
    __ubuf__ float* scp = reinterpret_cast<__ubuf__ float*>(scBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* spp = reinterpret_cast<__ubuf__ float*>(spBuf_.Get<float>().GetPhyAddr());
    LocalTensor<int8_t> outLocal = outBuf_.Get<int8_t>();
    __ubuf__ int8_t* outp = reinterpret_cast<__ubuf__ int8_t*>(outLocal.GetPhyAddr());

    const bool isBf = (t_->updDtype != 0);
    const bool recip = (t_->reciprocal != 0);
    const bool hasZp = (t_->hasZp != 0);

    for (int32_t j = 0; j < cnt; ++j) {
        const float u = isBf ? Bf16BitsToFloat(raw[j]) : HalfBitsToFloat(raw[j]);
        const float s = scp[j];
        const float z = hasZp ? spp[j] : 0.0f;
        float v = recip ? (u * s) : (u / s);
        v = v + z;
        if (v > 127.0f) {
            v = 127.0f;
        }
        if (v < -128.0f) {
            v = -128.0f;
        }
        if (v != v) {
            v = 0.0f;
        }
        outp[j] = static_cast<int8_t>(RintToInt(v));
    }
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams cpOut{1U, static_cast<uint32_t>(cnt), 0U, 0U, 0U};
    DataCopyPad(outGm_[dstOff], outLocal, cpOut);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void QuantUpdateScatter<T>::Process()
{
    if (!ready_ || t_ == nullptr) {
        return;
    }
    const int64_t rank = t_->rank;
    if (rank <= 0 || rank > 8 || t_->varNumel <= 0) {
        return;
    }
    L_ = t_->L;
    inner_ = t_->inner;
    K_ = t_->K;
    O_ = t_->O;
    varAx_ = t_->varAx;
    pEff_ = t_->pEff;
    updNumel_ = t_->updNumel;
    scaleDtype_ = t_->scaleDtype;
    zpDtype_ = t_->zpDtype;
    hasZp_ = (t_->hasZp != 0);
    recip_ = (t_->reciprocal != 0);
    idxIs64_ = (t_->idxIs64 != 0);
    // 并行预取快路径：所有独立 GM 输入一次突发读取，var 写出与向量计算重叠
    const bool pipeOk = (updNumel_ > 0) && (pEff_ > 0) && (L_ > 0) && (L_ <= static_cast<int64_t>(TE))
                        && (inner_ > 0) && (inner_ <= static_cast<int64_t>(TE)) && ((inner_ % L_) == 0)
                        && ((inner_ % 32) == 0) && (K_ > 0) && (O_ > 0) && (varAx_ > 0)
                        && (t_->varNumel > 0) && (t_->varNumel <= static_cast<int64_t>(VAR_TILE));
    if (pipeOk) {
        ProcessFastPipelined();
        return;
    }

    CopyVarToOut();

    if (updNumel_ <= 0 || pEff_ <= 0) {
        return;
    }
    const int64_t L = L_;
    const int64_t inner = inner_;
    const int64_t K = K_;
    const int64_t O = O_;
    const int64_t varAx = varAx_;
    if (L <= 0 || inner <= 0 || K <= 0 || O <= 0 || varAx <= 0 || inner < L) {
        return;
    }

    if (L <= static_cast<int64_t>(TE) && (inner % L) == 0) {
        ProcessFast();
        return;
    }

    // 回退路径：L > TE 或 inner 非 L 整数倍（保持原逐段语义）
    const bool preloaded = (L <= static_cast<int64_t>(TE));
    if (preloaded) {
        LoadScales(0, static_cast<int32_t>(L));
        LoadZeroPoints(0, static_cast<int32_t>(L));
    }
    const int64_t rowsPerP = O * K;
    const int64_t totalRows = t_->updNumel / inner;
    const int64_t segs = inner / L;
    int64_t lastP = -1;
    int64_t curIdx = 0;
    for (int64_t r = 0; r < totalRows; ++r) {
        const int64_t p = r / rowsPerP;
        if (p >= t_->pEff) {
            continue;
        }
        const int64_t rem = r % rowsPerP;
        const int64_t j = rem / K;
        const int64_t k = rem % K;
        if (p != lastP) {
            curIdx = LoadIndex(p);
            lastP = p;
        }
        const int64_t dax = curIdx + k;
        if (dax < 0 || dax >= varAx) {
            continue;
        }
        const int64_t srcRow = r * inner;
        const int64_t dstRow = ((p * O + j) * varAx + dax) * inner;
        if (preloaded) {
            for (int64_t s = 0; s < segs; ++s) {
                const int64_t off = s * L;
                QuantizeStore(srcRow + off, dstRow + off, static_cast<int32_t>(L));
            }
        } else {
            int64_t off = 0;
            while (off < inner) {
                const int64_t m0 = off % L;
                int64_t cnt64 = static_cast<int64_t>(TE);
                if (inner - off < cnt64) {
                    cnt64 = inner - off;
                }
                if (L - m0 < cnt64) {
                    cnt64 = L - m0;
                }
                const int32_t cnt = static_cast<int32_t>(cnt64);
                LoadScales(m0, cnt);
                LoadZeroPoints(m0, cnt);
                QuantizeStore(srcRow + off, dstRow + off, cnt);
                off += cnt64;
            }
        }
    }
}

} // namespace NsQuantUpdateScatter
#endif // QUANTUPDATESCATTER_H
