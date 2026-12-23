/*!
 * \file layer_norm_v3.h
 * \brief LayerNormV3 算子 kernel 类定义
 *
 * 纯标量实现（AIV-only、单核）：
 *   - 按 begin_norm_axis 将 x 展平为 outer 行 × normSize 列；
 *   - 逐行计算均值与方差，fp32 累加，rstd 用牛顿迭代求倒平方根；
 *   - 对 fp16 / bf16 按参考实现（numpy/ml_dtypes）逐步舍入语义对齐：
 *       fp16: mean=round(fp32sum/N)，var 用内部均值 round(round(sum)/N)，
 *             平方差/平方和/除法均按 fp16 舍入；
 *       bf16: 均值与平方和按 bf16 顺序累加并逐步舍入；
 *     y = ((x - mean) * rstd * gamma) + beta 每一步结果舍入回 T；
 *   - gamma/beta 较小时整块缓存，否则按块流式加载；
 *   - normSize 超过 UB 分块容量时流式多遍扫描；
 *   - mean/rstd 结果按批写回 GM。
 */

#ifndef LAYERNORMV3_H
#define LAYERNORMV3_H

#include <cstdint>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "layer_norm_v3_tiling_data.h"
#include "layer_norm_v3_tiling_key.h"

namespace NsLayerNormV3 {

using namespace AscendC;

constexpr int32_t X_TILE_BYTES = 49152;    // x/y 分块缓冲 48KB
constexpr int32_t P_BUF_BYTES = 24576;     // gamma / beta 缓冲各 24KB
constexpr int32_t STATS_BUF_BYTES = 8192;  // mean / rstd 批写缓冲各 8KB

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

/* IEEE float32 -> float16，就近取偶 */
__aicore__ inline uint16_t FloatToHalfBits(float x)
{
    union { float f; uint32_t u; } cv;
    cv.f = x;
    const uint32_t bits = cv.u;
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    const uint32_t exp = (bits >> 23) & 0xFFU;
    uint32_t man = bits & 0x7FFFFFU;
    if (exp == 0xFFU) {
        if (man != 0) {
            return static_cast<uint16_t>(sign | 0x7E00U);
        }
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    int32_t newExp = static_cast<int32_t>(exp) - 127 + 15;
    if (newExp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (newExp <= 0) {
        if (newExp < -10) {
            return sign;
        }
        man |= 0x800000U;
        const int32_t shift = 14 - newExp;
        uint32_t halfMan = man >> shift;
        const uint32_t rem = man & ((1U << shift) - 1U);
        const uint32_t halfWay = 1U << (shift - 1);
        if (rem > halfWay || (rem == halfWay && (halfMan & 1U) != 0U)) {
            halfMan += 1U;
        }
        return static_cast<uint16_t>(sign | (halfMan & 0x03FFU) | (halfMan >= 0x0400U ? 0x0400U : 0U));
    }
    uint32_t half = (static_cast<uint32_t>(newExp) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half & 1U) != 0U)) {
        half += 1U;
    }
    return static_cast<uint16_t>(sign | (half & 0x7FFFU));
}

__aicore__ inline float Bf16BitsToFloat(uint16_t h)
{
    union { uint32_t u; float f; } cv;
    cv.u = static_cast<uint32_t>(h) << 16;
    return cv.f;
}

/* float32 -> bfloat16，就近取偶 */
__aicore__ inline uint16_t FloatToBf16Bits(float x)
{
    union { float f; uint32_t u; } cv;
    cv.f = x;
    uint32_t u = cv.u;
    if ((u & 0x7F800000U) == 0x7F800000U) {
        if ((u & 0x007FFFFFU) != 0U) {
            return static_cast<uint16_t>((u >> 16) | 0x0040U);
        }
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

/* 1/sqrt(x)，位初值 + 牛顿迭代，fp32 精度 */
__aicore__ inline float RsqrtNewton(float x)
{
    if (x <= 0.0f) {
        return 1.0e30f;
    }
    union { uint32_t u; float f; } cv;
    cv.f = x;
    cv.u = 0x5f3759dfU - (cv.u >> 1);
    float y = cv.f;
    const float half = 0.5f * x;
    for (int32_t i = 0; i < 4; ++i) {
        y = y * (1.5f - half * y * y);
    }
    return y;
}

template <typename T>
class LayerNormV3 {
public:
    __aicore__ inline LayerNormV3() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                GM_ADDR mean, GM_ADDR rstd, const LayerNormV3TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadTile(GlobalTensor<T>& gm, int64_t offset, LocalTensor<T>& loc, int32_t cnt);
    __aicore__ inline void StoreTile(GlobalTensor<T>& gm, int64_t offset, LocalTensor<T>& loc, int32_t cnt);
    __aicore__ inline float ReadRaw(__ubuf__ uint8_t* base, int64_t idx) const;
    __aicore__ inline void WriteRaw(__ubuf__ uint8_t* base, int64_t idx, float v) const;
    __aicore__ inline float RoundT(float v) const;
    __aicore__ inline float RstdFromVar(float var) const;
    __aicore__ inline int64_t ParamIdx(int64_t o, int64_t j) const;
    __aicore__ inline void LoadParamsRange(int64_t idx, int32_t cnt);
    __aicore__ inline void AppendStat(float mean, float rstd);
    __aicore__ inline void FlushStats();
    __aicore__ inline void ComputeCached(__ubuf__ uint8_t* xp, int32_t ubOff, int64_t o, int64_t jStart,
                                         int32_t cnt, float mean, float rstd);
    __aicore__ inline void ComputeLoaded(__ubuf__ uint8_t* xp, int32_t ubOff, int32_t cnt,
                                         float mean, float rstd);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> gBuf_;
    TBuf<TPosition::VECCALC> bBuf_;
    TBuf<TPosition::VECCALC> meanBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> gammaGm_;
    GlobalTensor<T> betaGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> meanGm_;
    GlobalTensor<T> rstdGm_;

    const LayerNormV3TilingData* t_ = nullptr;
    __ubuf__ uint8_t* xU_ = nullptr;
    __ubuf__ uint8_t* gU_ = nullptr;
    __ubuf__ uint8_t* bU_ = nullptr;
    __ubuf__ uint8_t* meanU_ = nullptr;
    __ubuf__ uint8_t* rstdU_ = nullptr;

    int32_t dt_ = 1;
    int32_t dbytes_ = 4;
    int32_t xCap_ = 0;
    int32_t pCap_ = 0;
    int32_t statsCap_ = 0;
    int64_t paramsNumel_ = 0;
    float eps_ = 1e-5f;
    bool gammaCached_ = false;
    bool hasMean_ = false;
    bool hasRstd_ = false;
    bool ready_ = false;
    int64_t statBase_ = 0;
    int32_t statCnt_ = 0;
};

template <typename T>
__aicore__ inline void LayerNormV3<T>::Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                            GM_ADDR mean, GM_ADDR rstd, const LayerNormV3TilingData* tilingData)
{
    t_ = tilingData;
    if (tilingData == nullptr) {
        return;
    }
    if (t_->outer <= 0 || t_->normSize <= 0 || t_->xNumel <= 0) {
        return;
    }
    dt_ = static_cast<int32_t>(t_->xDtype);
    dbytes_ = (dt_ == 1) ? 4 : 2;
    xCap_ = X_TILE_BYTES / dbytes_;
    pCap_ = P_BUF_BYTES / dbytes_;
    statsCap_ = STATS_BUF_BYTES / dbytes_;
    paramsNumel_ = (t_->paramsNumel > 0) ? t_->paramsNumel : t_->normSize;
    eps_ = t_->epsilon;
    hasMean_ = (mean != nullptr);
    hasRstd_ = (rstd != nullptr);
    statBase_ = 0;
    statCnt_ = 0;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint64_t>(t_->xNumel));
    gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gamma), static_cast<uint64_t>(paramsNumel_));
    betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta), static_cast<uint64_t>(paramsNumel_));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint64_t>(t_->xNumel));
    if (hasMean_) {
        meanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mean), static_cast<uint64_t>(t_->outer));
    }
    if (hasRstd_) {
        rstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstd), static_cast<uint64_t>(t_->outer));
    }

    pipe_.InitBuffer(xBuf_, static_cast<uint32_t>(X_TILE_BYTES));
    pipe_.InitBuffer(gBuf_, static_cast<uint32_t>(P_BUF_BYTES));
    pipe_.InitBuffer(bBuf_, static_cast<uint32_t>(P_BUF_BYTES));
    pipe_.InitBuffer(meanBuf_, static_cast<uint32_t>(STATS_BUF_BYTES));
    pipe_.InitBuffer(rstdBuf_, static_cast<uint32_t>(STATS_BUF_BYTES));

    xU_ = reinterpret_cast<__ubuf__ uint8_t*>(xBuf_.Get<T>().GetPhyAddr());
    gU_ = reinterpret_cast<__ubuf__ uint8_t*>(gBuf_.Get<T>().GetPhyAddr());
    bU_ = reinterpret_cast<__ubuf__ uint8_t*>(bBuf_.Get<T>().GetPhyAddr());
    meanU_ = reinterpret_cast<__ubuf__ uint8_t*>(meanBuf_.Get<T>().GetPhyAddr());
    rstdU_ = reinterpret_cast<__ubuf__ uint8_t*>(rstdBuf_.Get<T>().GetPhyAddr());
    ready_ = true;
}

template <typename T>
__aicore__ inline void LayerNormV3<T>::LoadTile(GlobalTensor<T>& gm, int64_t offset, LocalTensor<T>& loc, int32_t cnt)
{
    if (cnt <= 0) {
        return;
    }
    DataCopyExtParams cp{1U, static_cast<uint32_t>(static_cast<int64_t>(cnt) * dbytes_), 0U, 0U, 0U};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(loc, gm[offset], cp, pad);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void LayerNormV3<T>::StoreTile(GlobalTensor<T>& gm, int64_t offset, LocalTensor<T>& loc, int32_t cnt)
{
    if (cnt <= 0) {
        return;
    }
    DataCopyExtParams cp{1U, static_cast<uint32_t>(static_cast<int64_t>(cnt) * dbytes_), 0U, 0U, 0U};
    DataCopyPad(gm[offset], loc, cp);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline float LayerNormV3<T>::ReadRaw(__ubuf__ uint8_t* base, int64_t idx) const
{
    if (dt_ == 1) {
        return reinterpret_cast<__ubuf__ float*>(base)[idx];
    }
    const uint16_t bits = reinterpret_cast<__ubuf__ uint16_t*>(base)[idx];
    if (dt_ == 2) {
        return Bf16BitsToFloat(bits);
    }
    return HalfBitsToFloat(bits);
}

template <typename T>
__aicore__ inline void LayerNormV3<T>::WriteRaw(__ubuf__ uint8_t* base, int64_t idx, float v) const
{
    if (dt_ == 1) {
        reinterpret_cast<__ubuf__ float*>(base)[idx] = v;
    } else if (dt_ == 2) {
        reinterpret_cast<__ubuf__ uint16_t*>(base)[idx] = FloatToBf16Bits(v);
    } else {
        reinterpret_cast<__ubuf__ uint16_t*>(base)[idx] = FloatToHalfBits(v);
    }
}

/* 将 fp32 结果按当前输出 dtype 舍入（fp32 直通），返回舍入后的数值 */
template <typename T>
__aicore__ inline float LayerNormV3<T>::RoundT(float v) const
{
    if (dt_ == 1) {
        return v;
    }
    if (dt_ == 2) {
        return Bf16BitsToFloat(FloatToBf16Bits(v));
    }
    return HalfBitsToFloat(FloatToHalfBits(v));
}

/* 由方差计算 rstd：fp32 直接用牛顿迭代；fp16/bf16 按参考实现的逐步舍入 */
template <typename T>
__aicore__ inline float LayerNormV3<T>::RstdFromVar(float var) const
{
    if (dt_ == 1) {
        return RsqrtNewton(var + eps_);
    }
    const float t = RoundT(var + eps_);
    const float r = RsqrtNewton(t);
    const float sq = RoundT(t * r);
    const float inv = (sq > 0.0f) ? (1.0f / sq) : 1.0e30f;
    return RoundT(inv);
}

template <typename T>
__aicore__ inline int64_t LayerNormV3<T>::ParamIdx(int64_t o, int64_t j) const
{
    if (t_->paramsMode == 1) {
        const int64_t pref = (t_->prefixParamsProd > 0) ? t_->prefixParamsProd : 1;
        const int64_t base = (o % pref) * t_->normSize;
        return base + j;
    }
    return (paramsNumel_ > 0) ? (j % paramsNumel_) : 0;
}

template <typename T>
__aicore__ inline void LayerNormV3<T>::LoadParamsRange(int64_t idx, int32_t cnt)
{
    LocalTensor<T> gLoc = gBuf_.Get<T>();
    LocalTensor<T> bLoc = bBuf_.Get<T>();
    LoadTile(gammaGm_, idx, gLoc, cnt);
    LoadTile(betaGm_, idx, bLoc, cnt);
}

template <typename T>
__aicore__ inline void LayerNormV3<T>::AppendStat(float mean, float rstd)
{
    if (statCnt_ >= statsCap_) {
        FlushStats();
    }
    if (hasMean_) {
        WriteRaw(meanU_, statCnt_, mean);
    }
    if (hasRstd_) {
        WriteRaw(rstdU_, statCnt_, rstd);
    }
    statCnt_ += 1;
}

template <typename T>
__aicore__ inline void LayerNormV3<T>::FlushStats()
{
    if (statCnt_ <= 0) {
        return;
    }
    const int32_t cnt = statCnt_;
    if (hasMean_) {
        LocalTensor<T> mLoc = meanBuf_.Get<T>();
        PipeBarrier<PIPE_ALL>();
        StoreTile(meanGm_, statBase_, mLoc, cnt);
    }
    if (hasRstd_) {
        LocalTensor<T> rLoc = rstdBuf_.Get<T>();
        PipeBarrier<PIPE_ALL>();
        StoreTile(rstdGm_, statBase_, rLoc, cnt);
    }
    statBase_ += static_cast<int64_t>(cnt);
    statCnt_ = 0;
}

/* gamma/beta 已完整缓存，x 位于 xp 的 ubOff 起 cnt 个元素；计算并就地写回 y */
template <typename T>
__aicore__ inline void LayerNormV3<T>::ComputeCached(__ubuf__ uint8_t* xp, int32_t ubOff, int64_t o,
                                                     int64_t jStart, int32_t cnt, float mean, float rstd)
{
    for (int32_t k = 0; k < cnt; ++k) {
        const int32_t ubi = ubOff + k;
        const int64_t j = jStart + k;
        const float xv = ReadRaw(xp, ubi);
        const int64_t pidx = ParamIdx(o, j);
        const float g = ReadRaw(gU_, pidx);
        const float b = ReadRaw(bU_, pidx);
        const float d = RoundT(xv - mean);
        float val = (d * rstd) * g + b;
        if (dt_ == 2) {
            const float n = RoundT(d * rstd);
            const float p = RoundT(n * g);
            val = p + b;
        }
        WriteRaw(xp, ubi, val);
    }
}

/* gamma/beta 当前已加载到 gU_/bU_ 起始处，对应局部 jStart..jStart+cnt */
template <typename T>
__aicore__ inline void LayerNormV3<T>::ComputeLoaded(__ubuf__ uint8_t* xp, int32_t ubOff, int32_t cnt,
                                                     float mean, float rstd)
{
    for (int32_t k = 0; k < cnt; ++k) {
        const int32_t ubi = ubOff + k;
        const float xv = ReadRaw(xp, ubi);
        const float g = ReadRaw(gU_, k);
        const float b = ReadRaw(bU_, k);
        const float d = RoundT(xv - mean);
        float val = (d * rstd) * g + b;
        if (dt_ == 2) {
            const float n = RoundT(d * rstd);
            const float p = RoundT(n * g);
            val = p + b;
        }
        WriteRaw(xp, ubi, val);
    }
}

template <typename T>
__aicore__ inline void LayerNormV3<T>::Process()
{
    if (!ready_ || t_ == nullptr) {
        return;
    }
    const int64_t outer = t_->outer;
    const int64_t normSize = t_->normSize;
    const int64_t xNumel = t_->xNumel;
    if (outer <= 0 || normSize <= 0 || xNumel <= 0) {
        return;
    }
    const float Nf = static_cast<float>(normSize);

    /* 参数较小时整块缓存 gamma / beta */
    gammaCached_ = (paramsNumel_ > 0 && paramsNumel_ <= static_cast<int64_t>(pCap_));
    if (gammaCached_) {
        LocalTensor<T> gLoc = gBuf_.Get<T>();
        LocalTensor<T> bLoc = bBuf_.Get<T>();
        LoadTile(gammaGm_, 0, gLoc, static_cast<int32_t>(paramsNumel_));
        LoadTile(betaGm_, 0, bLoc, static_cast<int32_t>(paramsNumel_));
    }

    LocalTensor<T> xLoc = xBuf_.Get<T>();

    if (normSize <= static_cast<int64_t>(xCap_)) {
        int64_t rowsPerTile = static_cast<int64_t>(xCap_) / normSize;
        if (rowsPerTile < 1) {
            rowsPerTile = 1;
        }
        for (int64_t o0 = 0; o0 < outer; o0 += rowsPerTile) {
            int64_t rows = outer - o0;
            if (rows > rowsPerTile) {
                rows = rowsPerTile;
            }
            const int32_t total = static_cast<int32_t>(rows * normSize);
            LoadTile(xGm_, o0 * normSize, xLoc, total);

            for (int64_t rr = 0; rr < rows; ++rr) {
                const int64_t o = o0 + rr;
                const int32_t rowOff = static_cast<int32_t>(rr * normSize);
                float mean = 0.0f;
                float var = 0.0f;
                if (dt_ == 2) {
                    /* bf16: 顺序 bf16 舍入累加 */
                    float s = 0.0f;
                    for (int64_t j = 0; j < normSize; ++j) {
                        s = RoundT(s + ReadRaw(xU_, rowOff + j));
                    }
                    mean = RoundT(s / Nf);
                    float vs = 0.0f;
                    for (int64_t j = 0; j < normSize; ++j) {
                        const float d = RoundT(ReadRaw(xU_, rowOff + j) - mean);
                        const float sq = RoundT(d * d);
                        vs = RoundT(vs + sq);
                    }
                    var = RoundT(vs / Nf);
                } else if (dt_ == 0) {
                    /* fp16: fp32 求和后舍入；方差内部均值再舍入一次 */
                    float s = 0.0f;
                    for (int64_t j = 0; j < normSize; ++j) {
                        s += ReadRaw(xU_, rowOff + j);
                    }
                    mean = RoundT(s / Nf);
                    const float mIn = RoundT(RoundT(s) / Nf);
                    float ss = 0.0f;
                    for (int64_t j = 0; j < normSize; ++j) {
                        const float d = RoundT(ReadRaw(xU_, rowOff + j) - mIn);
                        const float sq = RoundT(d * d);
                        ss += sq;
                    }
                    var = RoundT(RoundT(ss) / Nf);
                } else {
                    float s = 0.0f;
                    for (int64_t j = 0; j < normSize; ++j) {
                        s += ReadRaw(xU_, rowOff + j);
                    }
                    mean = s / Nf;
                    float vs = 0.0f;
                    for (int64_t j = 0; j < normSize; ++j) {
                        const float d = ReadRaw(xU_, rowOff + j) - mean;
                        vs += d * d;
                    }
                    var = vs / Nf;
                }
                const float rstd = RstdFromVar(var);

                if (gammaCached_) {
                    ComputeCached(xU_, rowOff, o, 0, static_cast<int32_t>(normSize), mean, rstd);
                } else {
                    int64_t j0 = 0;
                    while (j0 < normSize) {
                        int64_t rem = normSize - j0;
                        int32_t cnt = (rem < static_cast<int64_t>(pCap_)) ? static_cast<int32_t>(rem) : pCap_;
                        if (t_->paramsMode == 0 && paramsNumel_ > 0) {
                            const int64_t wrap = paramsNumel_ - (j0 % paramsNumel_);
                            if (static_cast<int64_t>(cnt) > wrap) {
                                cnt = static_cast<int32_t>(wrap);
                            }
                        }
                        const int64_t pidx = ParamIdx(o, j0);
                        LoadParamsRange(pidx, cnt);
                        ComputeLoaded(xU_, rowOff + static_cast<int32_t>(j0), cnt, mean, rstd);
                        j0 += static_cast<int64_t>(cnt);
                    }
                }
                AppendStat(mean, rstd);
            }
            StoreTile(yGm_, o0 * normSize, xLoc, total);
        }
    } else {
        for (int64_t o = 0; o < outer; ++o) {
            const int64_t rowBase = o * normSize;
            float mean = 0.0f;
            float var = 0.0f;
            if (dt_ == 2) {
                float s = 0.0f;
                for (int64_t j0 = 0; j0 < normSize; j0 += static_cast<int64_t>(xCap_)) {
                    int64_t rem = normSize - j0;
                    const int32_t cnt = (rem < static_cast<int64_t>(xCap_)) ? static_cast<int32_t>(rem) : xCap_;
                    LoadTile(xGm_, rowBase + j0, xLoc, cnt);
                    for (int32_t k = 0; k < cnt; ++k) {
                        s = RoundT(s + ReadRaw(xU_, k));
                    }
                }
                mean = RoundT(s / Nf);
                float vs = 0.0f;
                for (int64_t j0 = 0; j0 < normSize; j0 += static_cast<int64_t>(xCap_)) {
                    int64_t rem = normSize - j0;
                    const int32_t cnt = (rem < static_cast<int64_t>(xCap_)) ? static_cast<int32_t>(rem) : xCap_;
                    LoadTile(xGm_, rowBase + j0, xLoc, cnt);
                    for (int32_t k = 0; k < cnt; ++k) {
                        const float d = RoundT(ReadRaw(xU_, k) - mean);
                        const float sq = RoundT(d * d);
                        vs = RoundT(vs + sq);
                    }
                }
                var = RoundT(vs / Nf);
            } else if (dt_ == 0) {
                float s = 0.0f;
                for (int64_t j0 = 0; j0 < normSize; j0 += static_cast<int64_t>(xCap_)) {
                    int64_t rem = normSize - j0;
                    const int32_t cnt = (rem < static_cast<int64_t>(xCap_)) ? static_cast<int32_t>(rem) : xCap_;
                    LoadTile(xGm_, rowBase + j0, xLoc, cnt);
                    for (int32_t k = 0; k < cnt; ++k) {
                        s += ReadRaw(xU_, k);
                    }
                }
                mean = RoundT(s / Nf);
                const float mIn = RoundT(RoundT(s) / Nf);
                float ss = 0.0f;
                for (int64_t j0 = 0; j0 < normSize; j0 += static_cast<int64_t>(xCap_)) {
                    int64_t rem = normSize - j0;
                    const int32_t cnt = (rem < static_cast<int64_t>(xCap_)) ? static_cast<int32_t>(rem) : xCap_;
                    LoadTile(xGm_, rowBase + j0, xLoc, cnt);
                    for (int32_t k = 0; k < cnt; ++k) {
                        const float d = RoundT(ReadRaw(xU_, k) - mIn);
                        const float sq = RoundT(d * d);
                        ss += sq;
                    }
                }
                var = RoundT(RoundT(ss) / Nf);
            } else {
                float s = 0.0f;
                for (int64_t j0 = 0; j0 < normSize; j0 += static_cast<int64_t>(xCap_)) {
                    int64_t rem = normSize - j0;
                    const int32_t cnt = (rem < static_cast<int64_t>(xCap_)) ? static_cast<int32_t>(rem) : xCap_;
                    LoadTile(xGm_, rowBase + j0, xLoc, cnt);
                    for (int32_t k = 0; k < cnt; ++k) {
                        s += ReadRaw(xU_, k);
                    }
                }
                mean = s / Nf;
                float vs = 0.0f;
                for (int64_t j0 = 0; j0 < normSize; j0 += static_cast<int64_t>(xCap_)) {
                    int64_t rem = normSize - j0;
                    const int32_t cnt = (rem < static_cast<int64_t>(xCap_)) ? static_cast<int32_t>(rem) : xCap_;
                    LoadTile(xGm_, rowBase + j0, xLoc, cnt);
                    for (int32_t k = 0; k < cnt; ++k) {
                        const float d = ReadRaw(xU_, k) - mean;
                        vs += d * d;
                    }
                }
                var = vs / Nf;
            }
            const float rstd = RstdFromVar(var);

            int64_t j0 = 0;
            while (j0 < normSize) {
                int64_t rem = normSize - j0;
                int64_t maxCnt = static_cast<int64_t>(xCap_);
                if (!gammaCached_ && maxCnt > static_cast<int64_t>(pCap_)) {
                    maxCnt = static_cast<int64_t>(pCap_);
                }
                int32_t cnt = (rem < maxCnt) ? static_cast<int32_t>(rem) : static_cast<int32_t>(maxCnt);
                if (!gammaCached_ && t_->paramsMode == 0 && paramsNumel_ > 0) {
                    const int64_t wrap = paramsNumel_ - (j0 % paramsNumel_);
                    if (static_cast<int64_t>(cnt) > wrap) {
                        cnt = static_cast<int32_t>(wrap);
                    }
                }
                LoadTile(xGm_, rowBase + j0, xLoc, cnt);
                if (gammaCached_) {
                    ComputeCached(xU_, 0, o, j0, cnt, mean, rstd);
                } else {
                    const int64_t pidx = ParamIdx(o, j0);
                    LoadParamsRange(pidx, cnt);
                    ComputeLoaded(xU_, 0, cnt, mean, rstd);
                }
                StoreTile(yGm_, rowBase + j0, xLoc, cnt);
                j0 += static_cast<int64_t>(cnt);
            }
            AppendStat(mean, rstd);
        }
    }
    FlushStats();
}

} // namespace NsLayerNormV3
#endif // LAYERNORMV3_H
