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
    __aicore__ inline float RowLossSum(int32_t c, int32_t k, LocalTensor<float> xBaseF, __ubuf__ float* xRow,
                                       __ubuf__ int32_t* tRow, __ubuf__ int32_t* outRow, int32_t rowOff,
                                       LocalTensor<float> totalVec, LocalTensor<float> tmpRed);
    __aicore__ inline void BatchCopyIn(int64_t r0, int32_t xCnt, int32_t tCnt);
    __aicore__ inline void BatchCopyOut(int64_t r0, int32_t oCnt, int32_t yCnt, int64_t yOff);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xfBuf_;    // 2 字节 dtype：批量 x 的 fp32 解码缓冲（向量 Cast）
    TBuf<TPosition::VECCALC> accBuf_;   // 直算向量化累加缓冲（VEC_CHUNK * fp32）
    TBuf<TPosition::VECCALC> redBuf_;   // ReduceSum 结果小块：slot0 = totalVec，slot1 = tmpRed（各 64B）
    TBuf<TPosition::VECCALC> wtBuf_;    // C * int32 (cnt / 排序权重)
    TBuf<TPosition::VECCALC> posBuf_;   // C * int32 目标/非目标位置索引
    TBuf<TPosition::VECCALC> xBatch_;   // 批量 x
    TBuf<TPosition::VECCALC> tBatch_;   // 批量 target
    TBuf<TPosition::VECCALC> oBatch_;   // 批量 is_target
    TBuf<TPosition::VECCALC> yBatch_;   // 批量 y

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
    __ubuf__ int32_t* pos_ = nullptr;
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
    const uint32_t xRowBytes = static_cast<uint32_t>(C_ * dbytes_);
    const uint32_t kRowBytes = static_cast<uint32_t>(C_ > 0 ? K_ : 0) * 4U;
    const uint32_t xBufBytes = (xRowBytes > BATCH_BUF_BYTES) ? xRowBytes : BATCH_BUF_BYTES;
    const uint32_t tBufBytes = (kRowBytes > BATCH_BUF_BYTES) ? kRowBytes : BATCH_BUF_BYTES;
    const uint32_t oBufBytes = (cBytes > BATCH_BUF_BYTES) ? cBytes : BATCH_BUF_BYTES;
    if constexpr (sizeof(T) == 2) {
        pipe_.InitBuffer(xfBuf_, static_cast<uint32_t>(xBufBytes * 2U));
    } else {
        pipe_.InitBuffer(xfBuf_, 32U);
    }
    pipe_.InitBuffer(accBuf_, static_cast<uint32_t>(VEC_CHUNK) * 4U);
    pipe_.InitBuffer(redBuf_, 128U);
    pipe_.InitBuffer(wtBuf_, cBytes);
    // posBuf_ 复用为向量累加的临时缓冲：至少 VEC_CHUNK 个 float，另留 64B 余量给 ReduceSum 内部临时空间
    const uint32_t tmpBytes = (cBytes > static_cast<uint32_t>(VEC_CHUNK) * 4U) ? cBytes : static_cast<uint32_t>(VEC_CHUNK) * 4U;
    pipe_.InitBuffer(posBuf_, tmpBytes + 64U);
    pipe_.InitBuffer(xBatch_, xBufBytes);
    pipe_.InitBuffer(tBatch_, tBufBytes);
    pipe_.InitBuffer(oBatch_, oBufBytes);
    pipe_.InitBuffer(yBatch_, Y_BUF_BYTES);

    xf_ = reinterpret_cast<__ubuf__ float*>(xfBuf_.Get<float>().GetPhyAddr());
    wt_ = reinterpret_cast<__ubuf__ int32_t*>(wtBuf_.Get<int32_t>().GetPhyAddr());
    pos_ = reinterpret_cast<__ubuf__ int32_t*>(posBuf_.Get<int32_t>().GetPhyAddr());
    xb_ = reinterpret_cast<__ubuf__ uint8_t*>(xBatch_.Get<T>().GetPhyAddr());
    tb_ = reinterpret_cast<__ubuf__ int32_t*>(tBatch_.Get<int32_t>().GetPhyAddr());
    ob_ = reinterpret_cast<__ubuf__ int32_t*>(oBatch_.Get<int32_t>().GetPhyAddr());
    yb_ = reinterpret_cast<__ubuf__ uint8_t*>(yBatch_.Get<T>().GetPhyAddr());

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
    LocalTensor<T> xLoc = xBatch_.Get<T>();
    DataCopyExtParams cpx{1U, static_cast<uint32_t>(static_cast<int64_t>(xCnt) * dbytes_), 0U, 0U, 0U};
    DataCopyPadExtParams<T> padx{};
    DataCopyPad(xLoc, xGm_[r0 * C_], cpx, padx);

    LocalTensor<int32_t> tLoc = tBatch_.Get<int32_t>();
    if (tCnt > 0) {
        DataCopyExtParams cpt{1U, static_cast<uint32_t>(tCnt) * 4U, 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padt{};
        DataCopyPad(tLoc, tGm_[r0 * K_], cpt, padt);
    }
    PipeBarrier<PIPE_ALL>();
    if constexpr (sizeof(T) == 2) {
        // 2 字节 dtype：向量 Cast 一次性解成 fp32（与 HalfBitsToFloat / Bf16BitsToFloat 逐位等价），
        // 消除 RowLoss 单趟里的逐元素标量解码
        LocalTensor<float> xfLoc = xfBuf_.Get<float>();
        Cast(xfLoc, xLoc, RoundMode::CAST_NONE, xCnt);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::BatchCopyOut(int64_t r0, int32_t oCnt, int32_t yCnt, int64_t yOff)
{
    PipeBarrier<PIPE_ALL>();
    LocalTensor<int32_t> oLoc = oBatch_.Get<int32_t>();
    DataCopyExtParams cpo{1U, static_cast<uint32_t>(static_cast<int64_t>(oCnt) * 4U), 0U, 0U, 0U};
    DataCopyPad(iGm_[r0 * C_], oLoc, cpo);
    if (yCnt > 0) {
        LocalTensor<T> yLoc = yBatch_.Get<T>();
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
            LocalTensor<float> tmpLoc = posBuf_.Get<float>();
            LocalTensor<float> accLoc = accBuf_.Get<float>();
            LocalTensor<float> redLoc = redBuf_.Get<float>();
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
__aicore__ inline float MultilabelMarginLoss<T>::RowLossSum(int32_t c, int32_t k,
                                                             LocalTensor<float> xBaseF, __ubuf__ float* xRow,
                                                             __ubuf__ int32_t* tRow,
                                                             __ubuf__ int32_t* outRow, int32_t rowOff,
                                                             LocalTensor<float> totalVec, LocalTensor<float> tmpRed)
{
    // mean/sum 专用：无逐行标量同步。向量和累加到 totalVec（slot0），标量修正量作为返回值，
    // 最后由 Process 用一次 V_S 取回 totalVec[0]，loss = (totalVec[0] - Σcorr) / c。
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
        float baseA[VEC_TARGET_MAX];
        float wfA[VEC_TARGET_MAX];
        for (int32_t q = 0; q < tCount; ++q) {
            const int32_t l = tgtIdx[q];
            baseA[q] = 1.0f - xRow[l];
            wfA[q] = static_cast<float>(outRow[l]);
        }
        const int32_t a0 = (rowOff + 7) & ~7;
        const int32_t aEnd = (rowOff + c) & ~7;
        float corr = 0.0f;
        if (a0 < aEnd) {
            const int32_t mlen = aEnd - a0;
            LocalTensor<float> tmpLoc = posBuf_.Get<float>();
            LocalTensor<float> accLoc = accBuf_.Get<float>();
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
                ReduceSum(tmpRed, accLoc, tmpLoc, clen);
                Add(totalVec, totalVec, tmpRed, 8);
            }
            // 中段内属于目标类的位置：向量和里含 g(x_l)，标量逐位重算并扣除
            for (int32_t q = 0; q < tCount; ++q) {
                const int32_t gpos = rowOff + tgtIdx[q];
                if (gpos >= a0 && gpos < aEnd) {
                    const float xv = xRow[tgtIdx[q]];
                    float g = 0.0f;
                    for (int32_t qq = 0; qq < tCount; ++qq) {
                        const float d = xv + baseA[qq];
                        if (d > 0.0f) {
                            g += d * wfA[qq];
                        }
                    }
                    corr += g;
                }
            }
        }
        // 行首/行尾非对齐元素不进向量和，非目标类直接标量累加（记作负修正）
        for (int32_t p = rowOff; p < rowOff + c; ++p) {
            if (p >= a0 && p < aEnd) {
                p = aEnd - 1;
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
            corr -= g;
        }
        return corr;
    }
    // 目标类较多：堆排序 + 前缀和（标量，稀有路径）；返回 -sum，使 loss = (0 - corr)/c = sum/c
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
    return -sum;
}

template <typename T>
__aicore__ inline void MultilabelMarginLoss<T>::Process()
{
    if (!ready_ || t_ == nullptr) {
        return;
    }
    const int32_t c = static_cast<int32_t>(C_);
    const int32_t k = static_cast<int32_t>(K_);
    const int64_t blk = static_cast<int64_t>(GetBlockIdx());
    const int64_t bnum = static_cast<int64_t>(GetBlockNum());
    int64_t rowBegin = 0;
    int64_t rowEnd = N_;
    if (bnum > 1) {
        rowBegin = (N_ * blk) / bnum;
        rowEnd = (N_ * (blk + 1)) / bnum;
    }
    if (red_ != 0) {
        // mean / sum：单核顺序处理所有行。每行不做标量同步：向量和累加到 totalVec，标量修正量累加到 corrTotal，
        // 全部完成后用一次 V_S 取回 totalVec[0]；loss 总和 = (totalVec[0] - corrTotal) / c。
        LocalTensor<float> redF = redBuf_.Get<float>();
        LocalTensor<float> totalVec = redF;
        LocalTensor<float> tmpRed = redF[16];
        Duplicate(redF, 0.0f, 32);
        float corrTotal = 0.0f;
        for (int64_t r0 = rowBegin; r0 < rowEnd; r0 += batchRows_) {
            int32_t rows = static_cast<int32_t>(rowEnd - r0);
            if (rows > batchRows_) {
                rows = batchRows_;
            }
            BatchCopyIn(r0, rows * c, rows * k);
            LocalTensor<float> oBatchF = oBatch_.Get<float>();
            Duplicate(oBatchF, 0.0f, rows * c);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            LocalTensor<float> xBaseF;
            if constexpr (sizeof(T) == 2) {
                xBaseF = xfBuf_.Get<float>();
            } else {
                xBaseF = xBatch_.Get<float>();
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
                corrTotal += RowLossSum(c, k, xBaseF, xRowF, tb_ + static_cast<int64_t>(i) * k, outRow, rowOff,
                                        totalVec, tmpRed);
            }
            BatchCopyOut(r0, rows * c, 0, r0);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float red = totalVec.GetValue(0);
        const float total = (red - corrTotal) / static_cast<float>(c);
        const float v = (red_ == 1) ? (total / static_cast<float>(N_)) : total;
        if (blk == 0) {
            if (dt_ == 1) {
                reinterpret_cast<__ubuf__ float*>(yb_)[0] = v;
            } else if (dt_ == 2) {
                reinterpret_cast<__ubuf__ uint16_t*>(yb_)[0] = FloatToBf16Bits(v);
            } else {
                reinterpret_cast<__ubuf__ uint16_t*>(yb_)[0] = FloatToHalfBits(v);
            }
            PipeBarrier<PIPE_ALL>();
            LocalTensor<T> yLoc = yBatch_.Get<T>();
            DataCopyExtParams cpy{1U, static_cast<uint32_t>(dbytes_), 0U, 0U, 0U};
            DataCopyPad(yGm_[0], yLoc, cpy);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    // reduction=none：按行多核，y 随每批 is_target 一起写出
    for (int64_t r0 = rowBegin; r0 < rowEnd; r0 += batchRows_) {
        int32_t rows = static_cast<int32_t>(rowEnd - r0);
        if (rows > batchRows_) {
            rows = batchRows_;
        }
        BatchCopyIn(r0, rows * c, rows * k);
        LocalTensor<float> oBatchF = oBatch_.Get<float>();
        Duplicate(oBatchF, 0.0f, rows * c);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        LocalTensor<float> xBaseF;
        if constexpr (sizeof(T) == 2) {
            xBaseF = xfBuf_.Get<float>();
        } else {
            xBaseF = xBatch_.Get<float>();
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
            if (dt_ == 1) {
                reinterpret_cast<__ubuf__ float*>(yb_)[i] = loss;
            } else if (dt_ == 2) {
                reinterpret_cast<__ubuf__ uint16_t*>(yb_)[i] = FloatToBf16Bits(loss);
            } else {
                reinterpret_cast<__ubuf__ uint16_t*>(yb_)[i] = FloatToHalfBits(loss);
            }
        }
        BatchCopyOut(r0, rows * c, rows, r0);
    }
}

} // namespace NsMultilabelMarginLoss
#endif // MULTILABELMARGINLOSS_H
