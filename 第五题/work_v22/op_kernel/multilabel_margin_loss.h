/*!
 * \file multilabel_margin_loss.h
 * \brief MultilabelMarginLoss 算子 kernel 类定义（v7：批量 DMA + 单行直算快速路径）
 *
 * 语义（与 samples/reference.py 对齐，单核 AIV-only 标量实现）：
 *   1. is_target[i, :]（int32，形状 [N, C]）：扫描 target[i] 从前往后，遇到首个 <0 停止；
 *      对前缀内 t ∈ [0, C) 计数 cnt[t]++。
 *   2. losses[i] = (1/C) * Σ_{j:cnt[j]==0} Σ_{l:cnt[l]>0} cnt[l] * max(0, 1 + x[i,j] - x[i,l])
 *      用 fp32 计算，最后按 x 的 dtype 输出。
 *   3. reduction: 0=none → y[N] = losses；1=mean → y[0] = mean(losses)；
 *      2=sum → y[0] = sum(losses)。
 *
 * v7 相对 v4 的改动（只改数据搬运，不改数值语义）：
 *   - x / target / is_target / y 按行分块做一次批量 DataCopyPad，
 *     避免逐行 4 次小 DMA + PipeBarrier 的固定开销；
 *   - 行内计算完全在 UB 上完成，沿用 v4 的目标类数<=24 直算公式与堆排序回退。
 */

#ifndef MULTILABELMARGINLOSS_H
#define MULTILABELMARGINLOSS_H

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"

namespace NsMultilabelMarginLoss {

using namespace AscendC;

constexpr int32_t BATCH_BUF_BYTES = 16384;  // x / target / is_target 批量缓冲各 32KB
constexpr int32_t Y_BUF_BYTES = 4096;       // y 批量写出缓冲
constexpr int32_t VEC_TARGET_MAX = 64;      // 目标类数不超过该阈值时走直算公式（向量化后成本 O(tCount*C/64)，放宽阈值）
constexpr int32_t VEC_CHUNK = 1024;         // 直算向量化分块（fp32，4KB 累加缓冲）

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
class MultilabelMarginLoss {
public:
    __aicore__ inline MultilabelMarginLoss() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR y,
                                GM_ADDR is_target, const MultilabelMarginLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline float RowLoss(int32_t c, int32_t k, LocalTensor<float> xBaseF, __ubuf__ float* xRow,
                                    __ubuf__ int32_t* tRow, __ubuf__ int32_t* outRow, int32_t rowOff);
    __aicore__ inline void BatchCopyIn(int64_t r0, int32_t xCnt, int32_t tCnt);
    __aicore__ inline void BatchCopyOut(int64_t r0, int32_t oCnt, int32_t yCnt, int64_t yOff);

    TPipe pipe_;
    // v22：合并缓冲，InitBuffer 由 9 次降为 3 次（降低函数启动开销）
    TBuf<TPosition::VECCALC> fBuf_;   // float 组：xf | acc | red | tmp
    TBuf<TPosition::VECCALC> iBuf_;   // int32 组：wt | tBatch | oBatch
    TBuf<TPosition::VECCALC> xBuf_;   // T 组：xBatch | yBatch
    LocalTensor<float> xfLoc_;        // 2 字节 dtype 的 fp32 解码缓冲
    LocalTensor<float> accLoc_;       // 直算向量化累加缓冲（VEC_CHUNK * fp32）
    LocalTensor<float> redLoc_;       // ReduceSum 结果小块
    LocalTensor<float> tmpLoc_;       // 向量累加临时缓冲（原 posBuf_ 复用）
    LocalTensor<float> oFloatLoc_;    // oBatch_ 的 float 视图（整体清零用）
    LocalTensor<int32_t> tLoc_;
    LocalTensor<int32_t> oLoc_;
    LocalTensor<T> xLoc_;
    LocalTensor<T> yLoc_;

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
    int32_t dbytes_ = 4;
    int32_t batchRows_ = 1;

    __ubuf__ float* xf_ = nullptr;
    __ubuf__ int32_t* wt_ = nullptr;
    __ubuf__ uint8_t* xb_ = nullptr;
    __ubuf__ int32_t* tb_ = nullptr;
    __ubuf__ int32_t* ob_ = nullptr;
    __ubuf__ uint8_t* yb_ = nullptr;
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
    dbytes_ = (dt_ == 1) ? 4 : 2;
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
    const uint32_t cAl = (cBytes + 31U) & ~31U;
    const uint32_t xRowBytes = static_cast<uint32_t>(C_ * dbytes_);
    const uint32_t kRowBytes = static_cast<uint32_t>(C_ > 0 ? K_ : 0) * 4U;
    const uint32_t xBufBytes = (((xRowBytes > BATCH_BUF_BYTES) ? xRowBytes : BATCH_BUF_BYTES) + 31U) & ~31U;
    const uint32_t tBufBytes = (((kRowBytes > BATCH_BUF_BYTES) ? kRowBytes : BATCH_BUF_BYTES) + 31U) & ~31U;
    const uint32_t oBufBytes = (((cBytes > BATCH_BUF_BYTES) ? cBytes : BATCH_BUF_BYTES) + 31U) & ~31U;
    const uint32_t xfBytes = (sizeof(T) == 2) ? (xBufBytes * 2U) : 32U;
    const uint32_t accBytes = static_cast<uint32_t>(VEC_CHUNK) * 4U;
    const uint32_t redBytes = 128U;
    const uint32_t tmpBytes = ((((cBytes > accBytes) ? cBytes : accBytes) + 31U) & ~31U) + 64U;
    pipe_.InitBuffer(fBuf_, xfBytes + accBytes + redBytes + tmpBytes);
    pipe_.InitBuffer(iBuf_, cAl + tBufBytes + oBufBytes);
    pipe_.InitBuffer(xBuf_, xBufBytes + Y_BUF_BYTES);

    LocalTensor<float> fBase = fBuf_.Get<float>();
    LocalTensor<int32_t> iBase = iBuf_.Get<int32_t>();
    LocalTensor<T> xBase = xBuf_.Get<T>();
    const int32_t xfFloats = static_cast<int32_t>(xfBytes / 4U);
    const int32_t accOff = xfFloats;
    const int32_t redOff = accOff + static_cast<int32_t>(accBytes / 4U);
    const int32_t tmpOff = redOff + static_cast<int32_t>(redBytes / 4U);
    xfLoc_ = fBase[0];
    accLoc_ = fBase[accOff];
    redLoc_ = fBase[redOff];
    tmpLoc_ = fBase[tmpOff];
    tLoc_ = iBase[static_cast<int32_t>(cAl / 4U)];
    oLoc_ = iBase[static_cast<int32_t>((cAl + tBufBytes) / 4U)];
    oFloatLoc_ = iBuf_.Get<float>()[static_cast<int32_t>((cAl + tBufBytes) / 4U)];
    xLoc_ = xBase[0];
    yLoc_ = xBase[static_cast<int32_t>(xBufBytes / dbytes_)];

    xf_ = reinterpret_cast<__ubuf__ float*>(xfLoc_.GetPhyAddr());
    wt_ = reinterpret_cast<__ubuf__ int32_t*>(iBase.GetPhyAddr());
    xb_ = reinterpret_cast<__ubuf__ uint8_t*>(xBase.GetPhyAddr());
    tb_ = reinterpret_cast<__ubuf__ int32_t*>(tLoc_.GetPhyAddr());
    ob_ = reinterpret_cast<__ubuf__ int32_t*>(oLoc_.GetPhyAddr());
    yb_ = reinterpret_cast<__ubuf__ uint8_t*>(yLoc_.GetPhyAddr());

    int64_t perRow = static_cast<int64_t>(C_) * dbytes_;
    if (perRow < static_cast<int64_t>(K_) * 4) {
        perRow = static_cast<int64_t>(K_) * 4;
    }
    if (perRow < static_cast<int64_t>(C_) * 4) {
        perRow = static_cast<int64_t>(C_) * 4;
    }
    batchRows_ = static_cast<int32_t>(BATCH_BUF_BYTES / perRow);
    if (batchRows_ > 256) {
        batchRows_ = 256;
    }
    if (batchRows_ < 1) {
        batchRows_ = 1;
    }
    const int32_t yCap = Y_BUF_BYTES / dbytes_;
    if (batchRows_ > yCap) {
        batchRows_ = yCap;
    }
    ready_ = true;
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::BatchCopyIn(int64_t r0, int32_t xCnt, int32_t tCnt)
{
    LocalTensor<T> xLoc = xLoc_;
    DataCopyExtParams cpx{1U, static_cast<uint32_t>(static_cast<int64_t>(xCnt) * dbytes_), 0U, 0U, 0U};
    DataCopyPadExtParams<T> padx{};
    DataCopyPad(xLoc, xGm_[r0 * C_], cpx, padx);

    LocalTensor<int32_t> tLoc = tLoc_;
    if (tCnt > 0) {
        DataCopyExtParams cpt{1U, static_cast<uint32_t>(tCnt) * 4U, 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padt{};
        DataCopyPad(tLoc, tGm_[r0 * K_], cpt, padt);
    }
    PipeBarrier<PIPE_ALL>();
    if constexpr (sizeof(T) == 2) {
        // 2 字节 dtype：向量 Cast 一次性解成 fp32（与 HalfBitsToFloat / Bf16BitsToFloat 逐位等价），
        // 消除 RowLoss 单趟里的逐元素标量解码
        LocalTensor<float> xfLoc = xfLoc_;
        Cast(xfLoc, xLoc, RoundMode::CAST_NONE, xCnt);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::BatchCopyOut(int64_t r0, int32_t oCnt, int32_t yCnt, int64_t yOff)
{
    PipeBarrier<PIPE_ALL>();
    LocalTensor<int32_t> oLoc = oLoc_;
    DataCopyExtParams cpo{1U, static_cast<uint32_t>(static_cast<int64_t>(oCnt) * 4U), 0U, 0U, 0U};
    DataCopyPad(iGm_[r0 * C_], oLoc, cpo);
    if (yCnt > 0) {
        LocalTensor<T> yLoc = yLoc_;
        DataCopyExtParams cpy{1U, static_cast<uint32_t>(static_cast<int64_t>(yCnt) * dbytes_), 0U, 0U, 0U};
        DataCopyPad(yGm_[yOff], yLoc, cpy);
    }
    // 末次屏障由下一次 BatchCopyIn 的屏障（或核退出）统一完成，省一次串行等待
}

template <typename T>
__aicore__ inline float MultilabelMarginLoss<T>::RowLoss(int32_t c, int32_t k,
                                                          LocalTensor<float> xBaseF, __ubuf__ float* xRow,
                                                          __ubuf__ int32_t* tRow,
                                                          __ubuf__ int32_t* outRow, int32_t rowOff)
{
    // 1) 统计目标类计数：直接累加到 is_target 行缓冲（oBatch_ 批首已整体清零），并记录前 VEC_TARGET_MAX 个目标类下标
    int32_t tCount = 0;
    int32_t tgtIdx[VEC_TARGET_MAX];
    const int32_t kk = (k > 0) ? k : 0;
    for (int32_t j = 0; j < kk; ++j) {
        const int32_t v = tRow[j];
        if (v < 0) {
            break;
        }
        if (v < c) {
            if (outRow[v] == 0) {
                if (tCount < VEC_TARGET_MAX) {
                    tgtIdx[tCount] = v;
                }
                tCount += 1;
            }
            outRow[v] = outRow[v] + 1;
        }
    }
    const int32_t oCount = c - tCount;
    const bool doCalc = (tCount > 0 && oCount > 0);
    const bool direct = doCalc && (tCount <= VEC_TARGET_MAX);
    if (!doCalc) {
        return 0.0f;
    }
    if (direct) {
        // 目标类的 base = 1 - x[l]、权重 wf = cnt[l] 放标量栈数组
        float baseA[VEC_TARGET_MAX];
        float wfA[VEC_TARGET_MAX];
        for (int32_t q = 0; q < tCount; ++q) {
            const int32_t l = tgtIdx[q];
            baseA[q] = 1.0f - xRow[l];
            wfA[q] = static_cast<float>(outRow[l]);
        }
        // 2) 对齐中段：只对 32B 对齐、整块落在行内的元素做向量运算；
        //    行首/行尾不足 8 个元素的位置（≤14 个）用标量计算。
        const int32_t a0 = (rowOff + 7) & ~7;
        const int32_t aEnd = (rowOff + c) & ~7;
        float sum = 0.0f;
        if (a0 < aEnd) {
            const int32_t mlen = aEnd - a0;
            LocalTensor<float> tmpLoc = tmpLoc_;
            LocalTensor<float> accLoc = accLoc_;
            LocalTensor<float> redLoc = redLoc_;
            for (int32_t s = 0; s < mlen; s += VEC_CHUNK) {
                const int32_t rem = mlen - s;
                const int32_t clen = (rem < VEC_CHUNK) ? rem : VEC_CHUNK;
                LocalTensor<float> xc = xBaseF[a0 + s];
                Adds(accLoc, xc, baseA[0], clen);
                Maxs(accLoc, accLoc, 0.0f, clen);
                Muls(accLoc, accLoc, wfA[0], clen);
                for (int32_t q = 1; q < tCount; ++q) {
                    Adds(tmpLoc, xc, baseA[q], clen);
                    Maxs(tmpLoc, tmpLoc, 0.0f, clen);
                    Muls(tmpLoc, tmpLoc, wfA[q], clen);
                    Add(accLoc, accLoc, tmpLoc, clen);
                }
                ReduceSum(redLoc, accLoc, tmpLoc, clen);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                sum += redLoc.GetValue(0);
                // 减去该块内目标类位置（目标类不参与求和；acc 中该位置值 = g(x_target)）
                __ubuf__ float* accp = reinterpret_cast<__ubuf__ float*>(accLoc.GetPhyAddr());
                for (int32_t q = 0; q < tCount; ++q) {
                    const int32_t gpos = rowOff + tgtIdx[q];
                    if (gpos >= a0 + s && gpos < a0 + s + clen) {
                        sum -= accp[gpos - (a0 + s)];
                    }
                }
                if (s + VEC_CHUNK < mlen) {
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
            }
        }
        // 3) 行首/行尾非对齐元素标量计算（跳过目标类位置）
        for (int32_t p = rowOff; p < rowOff + c; ++p) {
            if (p >= a0 && p < aEnd) {
                p = aEnd - 1;  // 跳过中段（下一轮从 aEnd 继续）
                continue;
            }
            const int32_t j = p - rowOff;
            if (outRow[j] != 0) {
                continue;
            }
            const float xv = xRow[j];
            float g = 0.0f;
            for (int32_t q = 0; q < tCount; ++q) {
                const float d = xv + baseA[q];
                if (d > 0.0f) {
                    g += d * wfA[q];
                }
            }
            sum += g;
        }
        // 标量已读完 acc/reduce 结果，下一行向量写 accBuf_/posBuf_ 前先做 S->V 同步
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return sum / static_cast<float>(c);
    }
    // 4) 目标类较多：权重拷到 wt_ 后走堆排序 + 前缀和（标量，稀有路径）
    for (int32_t j = 0; j < c; ++j) {
        wt_[j] = outRow[j];
    }
    HeapSort(xRow, wt_, c);
    float sum = 0.0f;
    float sumComp = 0.0f;
    float prefCnt = 0.0f;
    float prefWX = 0.0f;
    float prefComp = 0.0f;
    int32_t p = 0;
    for (int32_t i = 0; i < c; ++i) {
        if (wt_[i] == 0) {
            const float a = xRow[i] + 1.0f;
            while (p < c && xRow[p] < a) {
                const int32_t w = wt_[p];
                if (w != 0) {
                    prefCnt += static_cast<float>(w);
                    KahanAdd(prefWX, prefComp, static_cast<float>(w) * xRow[p]);
                }
                ++p;
            }
            const float f = a * prefCnt - prefWX;
            KahanAdd(sum, sumComp, f);
        }
    }
    return sum / static_cast<float>(c);
}
template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::Process()
{
    if (!ready_ || t_ == nullptr) {
        return;
    }
    const int32_t c = static_cast<int32_t>(C_);
    const int32_t k = static_cast<int32_t>(K_);
    float totalSum = 0.0f;
    float totalComp = 0.0f;
    const int64_t blk = static_cast<int64_t>(GetBlockIdx());
    const int64_t bnum = static_cast<int64_t>(GetBlockNum());
    int64_t rowBegin = 0;
    int64_t rowEnd = N_;
    if (bnum > 1) {
        rowBegin = (N_ * blk) / bnum;
        rowEnd = (N_ * (blk + 1)) / bnum;
    }
    for (int64_t r0 = rowBegin; r0 < rowEnd; r0 += batchRows_) {
        int32_t rows = static_cast<int32_t>(rowEnd - r0);
        if (rows > batchRows_) {
            rows = batchRows_;
        }
        BatchCopyIn(r0, rows * c, rows * k);
        // is_target 批缓冲整体清零（随后各行的目标类计数按稀疏位置累加到对应行）
        LocalTensor<float> oBatchF = oFloatLoc_;
        Duplicate(oBatchF, 0.0f, rows * c);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        LocalTensor<float> xBaseF;
        if constexpr (sizeof(T) == 2) {
            xBaseF = xfLoc_;
        } else {
            xBaseF = xLoc_;
        }
        for (int32_t i = 0; i < rows; ++i) {
            __ubuf__ int32_t* outRow = ob_ + static_cast<int64_t>(i) * c;
            const int32_t rowOff = i * c;
            __ubuf__ float* xRowF;
            if constexpr (sizeof(T) == 2) {
                xRowF = xf_ + static_cast<int64_t>(rowOff);
            } else {
                xRowF = reinterpret_cast<__ubuf__ float*>(xb_ + static_cast<int64_t>(rowOff) * dbytes_);
            }
            const float loss = RowLoss(c, k, xBaseF, xRowF, tb_ + static_cast<int64_t>(i) * k, outRow, rowOff);
            if (red_ == 0) {
                if (dt_ == 1) {
                    reinterpret_cast<__ubuf__ float*>(yb_)[i] = loss;
                } else if (dt_ == 2) {
                    reinterpret_cast<__ubuf__ uint16_t*>(yb_)[i] = FloatToBf16Bits(loss);
                } else {
                    reinterpret_cast<__ubuf__ uint16_t*>(yb_)[i] = FloatToHalfBits(loss);
                }
            } else {
                KahanAdd(totalSum, totalComp, loss);
            }
        }
        // mean/sum 的标量 y 在最后一批的 BatchCopyOut 里与 is_target 共用一个屏障写出，
        // 省掉循环结束后单独的一次 PIPE_ALL + DMA
        int32_t yCnt = (red_ == 0) ? rows : 0;
        int64_t yOff = r0;
        if (red_ != 0 && blk == 0 && r0 + rows >= rowEnd) {
            const float v = (red_ == 1) ? (totalSum / static_cast<float>(N_)) : totalSum;
            if (dt_ == 1) {
                reinterpret_cast<__ubuf__ float*>(yb_)[0] = v;
            } else if (dt_ == 2) {
                reinterpret_cast<__ubuf__ uint16_t*>(yb_)[0] = FloatToBf16Bits(v);
            } else {
                reinterpret_cast<__ubuf__ uint16_t*>(yb_)[0] = FloatToHalfBits(v);
            }
            yCnt = 1;
            yOff = 0;
        }
        BatchCopyOut(r0, rows * c, yCnt, yOff);
    }
}

} // namespace NsMultilabelMarginLoss
#endif // MULTILABELMARGINLOSS_H
