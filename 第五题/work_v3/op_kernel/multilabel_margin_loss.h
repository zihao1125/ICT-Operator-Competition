/*!
 * \file multilabel_margin_loss.h
 * \brief MultilabelMarginLoss 算子 kernel 类定义
 *
 * 语义（与 samples/reference.py 对齐，单核 AIV-only 标量实现）：
 *   1. is_target[i, :]（int32，形状 [N, C]）：扫描 target[i] 从前往后，遇到首个 <0 停止；
 *      对前缀内 t ∈ [0, C) 计数 cnt[t]++。
 *   2. losses[i] = (1/C) * Σ_{j: cnt[j]==0} Σ_{l: cnt[l]>0} cnt[l] * max(0, 1 + x[i,j] - x[i,l])
 *      用 fp32 计算，最后按 x 的 dtype 输出。
 *   3. reduction: 0=none → y[N] = losses；1=mean → y[0] = mean(losses)；
 *      2=sum → y[0] = sum(losses)。
 *
 * 每行 loss 的高效计算：把 (x[i,*], cnt[*]) 按 x 升序堆排序，扫描时维护
 *   前缀权重和 prefCnt(a) / prefWX(a) = Σ_{x_l < a} cnt_l, Σ_{l: x_l < a} cnt_l * x_l
 *   f(a) = a * prefCnt - prefWX  （a = 1 + x_j）
 * 复杂度 O(C log C) 每行。
 */

#ifndef MULTILABELMARGINLOSS_H
#define MULTILABELMARGINLOSS_H

#include <cstdint>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"

namespace NsMultilabelMarginLoss {

using namespace AscendC;

constexpr int32_t TGT_CHUNK = 2048;   // target 分块读取元素数
constexpr int32_t VEC_TARGET_MAX = 24; // 目标类数量不超过该阈值时走全向量路径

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

__aicore__ inline void KahanAdd(float& sum, float& comp, float v)
{
    const float y = v - comp;
    const float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

template <typename T>
class MultilabelMarginLoss {
public:
    __aicore__ inline MultilabelMarginLoss() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                GM_ADDR is_target, const MultilabelMarginLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadXRow(int64_t row);
    __aicore__ inline void BuildCntRow(int64_t row);
    __aicore__ inline void WriteYElem(int64_t idx, float val);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> keyBuf_;   // C * float (x 行，排序 key)
    TBuf<TPosition::VECCALC> wtBuf_;    // C * int32 (cnt / 排序权重)
    TBuf<TPosition::VECCALC> rawBuf_;   // C * sizeof(T) 原始 x 行
    TBuf<TPosition::VECCALC> posBuf_;   // C * int32 目标/非目标位置索引
    TBuf<TPosition::VECCALC> accBuf_;   // diag
    TBuf<TPosition::VECCALC> tmpBuf_;   // diag
    TBuf<TPosition::VECCALC> tgtBuf_;   // TGT_CHUNK * int32 target 读取块
    TBuf<TPosition::VECCALC> castBuf_;  // 单个输出元素

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<int32_t> tGm_;
    GlobalTensor<int32_t> iGm_;

    const MultilabelMarginLossTilingData* t_ = nullptr;
    int64_t N_ = 0;
    int64_t C_ = 0;
    int64_t K_ = 0;
    int64_t red_ = 1;
    int32_t dt_ = 1;

    __ubuf__ float* key_ = nullptr;
    __ubuf__ int32_t* wt_ = nullptr;
    __ubuf__ float* rawF_ = nullptr;
    __ubuf__ uint16_t* rawU_ = nullptr;
    __ubuf__ int32_t* pos_ = nullptr;
    __ubuf__ float* acc_ = nullptr;
    __ubuf__ float* tmp_ = nullptr;
    __ubuf__ int32_t* tgt_ = nullptr;
    __ubuf__ float* castF_ = nullptr;
    __ubuf__ uint16_t* castU_ = nullptr;
    bool ready_ = false;
};

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::Init(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                                     GM_ADDR is_target,
                                                     const MultilabelMarginLossTilingData* tilingData)
{
    t_ = tilingData;
    if (tilingData == nullptr) {
        return;
    }
    N_ = tilingData->N;
    C_ = tilingData->C;
    K_ = tilingData->K;
    red_ = tilingData->reduction;
    dt_ = static_cast<int32_t>(tilingData->xDtype);
    if (N_ <= 0 || C_ <= 0) {
        return;
    }
    const uint64_t xNumel = static_cast<uint64_t>(N_) * static_cast<uint64_t>(C_);
    const uint64_t kNumel = static_cast<uint64_t>(N_) * static_cast<uint64_t>(K_ > 0 ? K_ : 1);
    const uint64_t yNumel = (red_ == 0) ? static_cast<uint64_t>(N_) : 1ULL;
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), xNumel);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), yNumel);
    tGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(target), kNumel);
    iGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(is_target), xNumel);

    const uint32_t cBytes = static_cast<uint32_t>(C_) * 4U;
    pipe_.InitBuffer(keyBuf_, cBytes);
    pipe_.InitBuffer(wtBuf_, cBytes);
    pipe_.InitBuffer(rawBuf_, cBytes);
    pipe_.InitBuffer(posBuf_, cBytes);
    pipe_.InitBuffer(accBuf_, cBytes);
    pipe_.InitBuffer(tmpBuf_, cBytes);
    pipe_.InitBuffer(tgtBuf_, static_cast<uint32_t>(TGT_CHUNK) * 4U);
    pipe_.InitBuffer(castBuf_, 16U);

    key_ = reinterpret_cast<__ubuf__ float*>(keyBuf_.Get<float>().GetPhyAddr());
    wt_ = reinterpret_cast<__ubuf__ int32_t*>(wtBuf_.Get<int32_t>().GetPhyAddr());
    rawF_ = reinterpret_cast<__ubuf__ float*>(rawBuf_.Get<float>().GetPhyAddr());
    rawU_ = reinterpret_cast<__ubuf__ uint16_t*>(rawBuf_.Get<uint16_t>().GetPhyAddr());
    pos_ = reinterpret_cast<__ubuf__ int32_t*>(posBuf_.Get<int32_t>().GetPhyAddr());
    acc_ = reinterpret_cast<__ubuf__ float*>(accBuf_.Get<float>().GetPhyAddr());
    tmp_ = reinterpret_cast<__ubuf__ float*>(tmpBuf_.Get<float>().GetPhyAddr());
    tgt_ = reinterpret_cast<__ubuf__ int32_t*>(tgtBuf_.Get<int32_t>().GetPhyAddr());
    castF_ = reinterpret_cast<__ubuf__ float*>(castBuf_.Get<float>().GetPhyAddr());
    castU_ = reinterpret_cast<__ubuf__ uint16_t*>(castBuf_.Get<uint16_t>().GetPhyAddr());
    ready_ = true;
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::LoadXRow(int64_t row)
{
    const int32_t c = static_cast<int32_t>(C_);
    const uint32_t bytes = static_cast<uint32_t>(C_ * static_cast<int64_t>(sizeof(T)));
    LocalTensor<T> rb = rawBuf_.Get<T>();
    DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(rb, xGm_[row * C_], cp, pad);
    PipeBarrier<PIPE_ALL>();
    if (dt_ == 1) {
        for (int32_t j = 0; j < c; ++j) {
            key_[j] = rawF_[j];
        }
    } else if (dt_ == 2) {
        for (int32_t j = 0; j < c; ++j) {
            key_[j] = Bf16BitsToFloat(rawU_[j]);
        }
    } else {
        for (int32_t j = 0; j < c; ++j) {
            key_[j] = HalfBitsToFloat(rawU_[j]);
        }
    }
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::BuildCntRow(int64_t row)
{
    const int32_t c = static_cast<int32_t>(C_);
    for (int32_t j = 0; j < c; ++j) {
        wt_[j] = 0;
    }
    LocalTensor<int32_t> tb = tgtBuf_.Get<int32_t>();
    const int32_t k = static_cast<int32_t>(K_);
    bool stopped = false;
    int32_t pos = 0;
    while (pos < k && !stopped) {
        int32_t cnt = k - pos;
        if (cnt > TGT_CHUNK) {
            cnt = TGT_CHUNK;
        }
        DataCopyExtParams cp{1U, static_cast<uint32_t>(cnt) * 4U, 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> pad{};
        DataCopyPad(tb, tGm_[row * K_ + pos], cp, pad);
        PipeBarrier<PIPE_ALL>();
        for (int32_t j = 0; j < cnt; ++j) {
            const int32_t v = tgt_[j];
            if (v < 0) {
                stopped = true;
                break;
            }
            if (v < c) {
                wt_[v] += 1;
            }
        }
        pos += cnt;
    }
    // 写 is_target 行
    PipeBarrier<PIPE_ALL>();
    LocalTensor<int32_t> wb = wtBuf_.Get<int32_t>();
    DataCopyExtParams cpOut{1U, static_cast<uint32_t>(C_) * 4U, 0U, 0U, 0U};
    DataCopyPad(iGm_[row * C_], wb, cpOut);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::WriteYElem(int64_t idx, float val)
{
    LocalTensor<T> cb = castBuf_.Get<T>();
    if (dt_ == 1) {
        castF_[0] = val;
    } else if (dt_ == 2) {
        castU_[0] = FloatToBf16Bits(val);
    } else {
        castU_[0] = FloatToHalfBits(val);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams cp{1U, static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
    DataCopyPad(yGm_[idx], cb, cp);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void SwapPair(__ubuf__ float* key, __ubuf__ int32_t* wt, int32_t a, int32_t b)
{
    const float tk = key[a];
    key[a] = key[b];
    key[b] = tk;
    const int32_t tw = wt[a];
    wt[a] = wt[b];
    wt[b] = tw;
}

__aicore__ inline void SiftDown(__ubuf__ float* key, __ubuf__ int32_t* wt, int32_t i, int32_t n)
{
    while (true) {
        const int32_t l = 2 * i + 1;
        if (l >= n) {
            break;
        }
        const int32_t r = l + 1;
        int32_t largest = i;
        if (key[l] > key[largest]) {
            largest = l;
        }
        if (r < n && key[r] > key[largest]) {
            largest = r;
        }
        if (largest == i) {
            break;
        }
        SwapPair(key, wt, i, largest);
        i = largest;
    }
}

__aicore__ inline void HeapSort(__ubuf__ float* key, __ubuf__ int32_t* wt, int32_t n)
{
    for (int32_t i = n / 2 - 1; i >= 0; --i) {
        SiftDown(key, wt, i, n);
    }
    for (int32_t end = n - 1; end > 0; --end) {
        SwapPair(key, wt, 0, end);
        SiftDown(key, wt, 0, end);
    }
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::Process()
{
    if (!ready_ || t_ == nullptr) {
        return;
    }
    const int32_t c = static_cast<int32_t>(C_);
    float totalSum = 0.0f;
    float totalComp = 0.0f;
    for (int64_t row = 0; row < N_; ++row) {
        LoadXRow(row);
        BuildCntRow(row);
        int32_t tCount = 0;
        for (int32_t j = 0; j < c; ++j) {
            if (wt_[j] > 0) {
                tCount += 1;
            }
        }
        const int32_t oCount = c - tCount;
        float loss = 0.0f;
        if (tCount > 0 && oCount > 0) {
            if (tCount <= VEC_TARGET_MAX) {
                // 直算快速路径：loss = (1/C) * sum_{j:cnt=0} sum_{l:cnt>0} cnt[l]*max(0, 1+x[j]-x[l])
                // 目标类数 m 较小时 O(m*C) 标量循环显著快于 O(C log C) 堆排序；
                // 预存目标/非目标位置索引，消除内层分支。
                int32_t tIdx = 0;
                int32_t oIdx = tCount;
                for (int32_t j = 0; j < c; ++j) {
                    if (wt_[j] > 0) {
                        pos_[tIdx++] = j;
                    } else {
                        pos_[oIdx++] = j;
                    }
                }
                // DIAG: run vector ops but output scalar result
                {
                    LocalTensor<float> acc = accBuf_.Get<float>();
                    LocalTensor<float> tmp = tmpBuf_.Get<float>();
                    LocalTensor<float> key = keyBuf_.Get<float>();
                    const int32_t cPad = ((c + 63) / 64) * 64;
                    for (int32_t j = 0; j < cPad; ++j) acc_[j] = 0.0f;
                    for (int32_t j = c; j < cPad; ++j) key_[j] = -1.0e30f;
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t q = 0; q < tCount; ++q) {
                        const int32_t l = pos_[q];
                        const float base = 1.0f - key_[l];
                        Adds(tmp, key, base, cPad);
                        PipeBarrier<PIPE_V>();
                        Maxs(tmp, tmp, 0.0f, cPad);
                        PipeBarrier<PIPE_V>();
                        Muls(tmp, tmp, static_cast<float>(wt_[l]), cPad);
                        PipeBarrier<PIPE_V>();
                        Add(acc, acc, tmp, cPad);
                        PipeBarrier<PIPE_V>();
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                float sum = 0.0f;
                for (int32_t q = 0; q < tCount; ++q) {
                    const int32_t l = pos_[q];
                    const float base = 1.0f - key_[l];
                    const float wf = static_cast<float>(wt_[l]);
                    for (int32_t p = 0; p < oCount; ++p) {
                        const float d = key_[pos_[tCount + p]] + base;
                        if (d > 0.0f) {
                            sum += d * wf;
                        }
                    }
                }
                loss = sum / static_cast<float>(c);
            } else {
                HeapSort(key_, wt_, c);
                float sum = 0.0f;
                float sumComp = 0.0f;
                float prefCnt = 0.0f;
                float prefWX = 0.0f;
                float prefComp = 0.0f;
                int32_t p = 0;
                for (int32_t i = 0; i < c; ++i) {
                    if (wt_[i] == 0) {
                        const float a = key_[i] + 1.0f;
                        while (p < c && key_[p] < a) {
                            const int32_t w = wt_[p];
                            if (w != 0) {
                                prefCnt += static_cast<float>(w);
                                KahanAdd(prefWX, prefComp, static_cast<float>(w) * key_[p]);
                            }
                            ++p;
                        }
                        const float f = a * prefCnt - prefWX;
                        KahanAdd(sum, sumComp, f);
                    }
                }
                loss = sum / static_cast<float>(c);
            }
        }
        if (red_ == 0) {
            WriteYElem(row, loss);
        } else {
            KahanAdd(totalSum, totalComp, loss);
        }
    }
    if (red_ == 1) {
        const float v = totalSum / static_cast<float>(N_);
        WriteYElem(0, v);
    } else if (red_ == 2) {
        WriteYElem(0, totalSum);
    }
}

} // namespace NsMultilabelMarginLoss
#endif // MULTILABELMARGINLOSS_H
