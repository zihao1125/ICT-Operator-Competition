/*!
 * \file sync_batch_norm_gather_stats.h
 * \brief SyncBatchNormGatherStats 算子 kernel 类实现
 *
 * 与 samples/reference.py（910B 内置 TBE 核行为）逐位对齐：
 *   1. 浮点输入量化到 fp16 网格：T=half 本身即 fp16；T=float 做 fp32->fp16(RNE)->fp32；
 *   2. 中间量按 fp32 顺序计算（每个元素上的运算与顺序均与参考实现逐位一致）；
 *   3. 四个输出再按 fp16(RNE) 舍入后写出：
 *        batch_mean / batch_invstd 用输入 dtype(T)；new_mean / new_variance 恒 float32。
 *
 * 本版本只重排向量指令调度：把互不依赖的向量指令成组发射、减少 PipeBarrier<PIPE_V>
 * 的层数，从而缩短关键路径；每个元素上的操作序列与旧版逐条相同。
 */

#ifndef SYNCBATCHNORMGATHERSTATS_H
#define SYNCBATCHNORMGATHERSTATS_H

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_tiling_data.h"
#include "sync_batch_norm_gather_stats_tiling_key.h"

namespace NsSyncBatchNormGatherStats {

using namespace AscendC;

constexpr uint32_t CNT_BUF_BYTES = 256U;
constexpr uint32_t ALIGN_BYTES = 32U;

__aicore__ inline uint32_t AlignUp32(uint32_t x)
{
    return (x + ALIGN_BYTES - 1U) & ~(ALIGN_BYTES - 1U);
}

__aicore__ inline bool IsFiniteF(float x)
{
    union { float f; uint32_t u; } c;
    c.f = x;
    return (c.u & 0x7f800000U) != 0x7f800000U;
}

__aicore__ inline float MakeInfF(bool negative)
{
    union { float f; uint32_t u; } c;
    c.u = negative ? 0xff800000U : 0x7f800000U;
    return c.f;
}

/* Dekker split：a = hi + lo（hi/lo 各占 12bit 尾数，使部分积在 fp32 内精确） */
__aicore__ inline void SplitF(float a, float& hi, float& lo)
{
    const float c = 4097.0f * a;
    const float t = c - a;
    hi = c - t;
    lo = a - hi;
}

/* p + e == a * b（精确；要求无溢出、无下溢） */
__aicore__ inline void TwoProdF(float a, float b, float& p, float& e)
{
    float ah = 0.0f;
    float al = 0.0f;
    float bh = 0.0f;
    float bl = 0.0f;
    SplitF(a, ah, al);
    SplitF(b, bh, bl);
    p = a * b;
    float t = ah * bh;
    t = t - p;
    float t1 = ah * bl;
    t = t + t1;
    float t2 = al * bh;
    t = t + t2;
    float t3 = al * bl;
    e = t + t3;
}

/* s + e == a + b（Knuth TwoSum，精确） */
__aicore__ inline void TwoSumF(float a, float b, float& s, float& e)
{
    s = a + b;
    const float bb = s - a;
    const float t1 = s - bb;
    const float d1 = a - t1;
    const float d2 = b - bb;
    e = d1 + d2;
}

template <typename T>
class SyncBatchNormGatherStats {
public:
    __aicore__ inline SyncBatchNormGatherStats() {}

    __aicore__ inline void Init(GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count,
                                GM_ADDR mean, GM_ADDR variance, GM_ADDR batch_mean, GM_ADDR batch_invstd,
                                GM_ADDR new_mean, GM_ADDR new_variance,
                                const SyncBatchNormGatherStatsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInRaw(const GlobalTensor<T>& gm, int64_t offsetElem, int64_t len, int32_t rawSlot);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> cntBuf_;
    TBuf<TPosition::VECCALC> rawBuf_[4];     // 0:sum 1:sq 2:mean 3:var (T)
    TBuf<TPosition::VECCALC> outRawBuf_[2];  // batch_mean / batch_invstd (T)
    TBuf<TPosition::VECCALC> halfBuf_[4];    // 独立 half 临时缓冲，便于成组 Cast
    TBuf<TPosition::VECCALC> f32Buf_[22];

    GlobalTensor<T> sumGm_;
    GlobalTensor<T> sqGm_;
    GlobalTensor<T> meanGm_;
    GlobalTensor<T> varGm_;
    GlobalTensor<T> batchMeanGm_;
    GlobalTensor<T> batchInvstdGm_;
    GlobalTensor<float> newMeanGm_;
    GlobalTensor<float> newVarGm_;
    GlobalTensor<int32_t> cntGm_;
    GlobalTensor<int64_t> cntGm64_;

    const SyncBatchNormGatherStatsTilingData* tiling_ = nullptr;

    float n32_ = 1.0f;
    float eps32_ = 1e-5f;
    float c1_ = 0.9f;
    float c2_ = 0.1f;
    float alphaHi_ = 0.0f;
    float alphaLo_ = 0.0f;
    float betaHi_ = 1.0f;
    float betaLo_ = 0.0f;
    float alphaOne_ = 0.0f;
    bool cntIsOne_ = false;
    bool cntIsGtOne_ = false;
};

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::Init(GM_ADDR total_sum, GM_ADDR total_square_sum,
                                                         GM_ADDR sample_count, GM_ADDR mean, GM_ADDR variance,
                                                         GM_ADDR batch_mean, GM_ADDR batch_invstd, GM_ADDR new_mean,
                                                         GM_ADDR new_variance,
                                                         const SyncBatchNormGatherStatsTilingData* tilingData)
{
    tiling_ = tilingData;
    if (tilingData == nullptr) {
        return;
    }
    const int64_t cNum = (tilingData->cNum > 0) ? tilingData->cNum : 0;
    const int64_t rows = (tilingData->rows > 0) ? tilingData->rows : 1;
    const int64_t cntNum = (tilingData->cntNum > 0) ? tilingData->cntNum : 0;
    uint64_t tile = static_cast<uint64_t>(tilingData->tileLen);
    if (tile < 1U) {
        tile = 1U;
    }
    if (tile > 65536U) {
        tile = 65536U;
    }

    const uint64_t sumElems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cNum);
    sumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(total_sum), sumElems);
    sqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(total_square_sum), sumElems);
    meanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mean), static_cast<uint64_t>(cNum));
    varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(variance), static_cast<uint64_t>(cNum));
    batchMeanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(batch_mean), static_cast<uint64_t>(cNum));
    batchInvstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(batch_invstd), static_cast<uint64_t>(cNum));
    newMeanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(new_mean), static_cast<uint64_t>(cNum));
    newVarGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(new_variance), static_cast<uint64_t>(cNum));
    const uint64_t cntWordNum = (static_cast<uint64_t>(cntNum) * (tilingData->countIsInt64 != 0 ? 2ULL : 1ULL)) + 8ULL;
    cntGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sample_count), cntWordNum);
    cntGm64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sample_count), static_cast<uint64_t>(cntNum > 0 ? cntNum : 1));

    const uint32_t f32Len = AlignUp32(static_cast<uint32_t>(tile * sizeof(float)));
    const uint32_t rawLen = AlignUp32(static_cast<uint32_t>(tile * sizeof(T)));
    const uint32_t halfLen = AlignUp32(static_cast<uint32_t>(tile * sizeof(half)));
    uint32_t cntRawBytes = AlignUp32(static_cast<uint32_t>(cntNum * (tilingData->countIsInt64 != 0 ? 8 : 4)));
    if (cntRawBytes < CNT_BUF_BYTES) {
        cntRawBytes = CNT_BUF_BYTES;
    }
    if (cntRawBytes > 65536U) {
        cntRawBytes = 65536U;
    }

    pipe_.InitBuffer(cntBuf_, cntRawBytes);
    for (int32_t i = 0; i < 4; ++i) {
        pipe_.InitBuffer(rawBuf_[i], rawLen);
        pipe_.InitBuffer(halfBuf_[i], halfLen);
    }
    for (int32_t i = 0; i < 2; ++i) {
        pipe_.InitBuffer(outRawBuf_[i], rawLen);
    }
    for (int32_t i = 0; i < 22; ++i) {
        pipe_.InitBuffer(f32Buf_[i], f32Len);
    }
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::CopyInRaw(const GlobalTensor<T>& gm, int64_t offsetElem,
                                                               int64_t len, int32_t rawSlot)
{
    LocalTensor<T> local = rawBuf_[rawSlot].Get<T>();
    const uint32_t bytes = static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T)));
    DataCopyExtParams params{1U, bytes, 0U, 0U, 0U};
    DataCopyPadExtParams<T> padParams{};
    DataCopyPad(local, gm[offsetElem], params, padParams);
}

template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::Process()
{
    const SyncBatchNormGatherStatsTilingData* tl = tiling_;
    if (tl == nullptr) {
        return;
    }
    const int64_t cNum = tl->cNum;
    const int64_t rows = (tl->rows > 0) ? tl->rows : 1;
    const int64_t cntNum = tl->cntNum;
    const int64_t tile = (tl->tileLen > 0) ? tl->tileLen : 1;
    const bool cntIsInt64 = (tl->countIsInt64 != 0);
    if (cNum <= 0) {
        return;
    }

    // ---------- 1. sample_count 求和得到样本总数 count（int64） ----------
    int64_t cnt64 = 0;
    if (cntNum > 0) {
        if (cntIsInt64) {
            for (int64_t i = 0; i < cntNum; ++i) {
                cnt64 += cntGm64_.GetValue(static_cast<uint32_t>(i));
            }
        } else {
            for (int64_t i = 0; i < cntNum; ++i) {
                cnt64 += static_cast<int64_t>(cntGm_.GetValue(static_cast<uint32_t>(i)));
            }
        }
    }
    PipeBarrier<PIPE_ALL>();

    // ---------- 2. 标量系数（参考实现语义） ----------
    n32_ = static_cast<float>(cnt64);
    const float m = tl->momentum;
    eps32_ = tl->eps;
    c2_ = m;
    c1_ = 1.0f - m;

    cntIsOne_ = (cnt64 == 1);
    cntIsGtOne_ = (cnt64 > 1);
    if (cntIsOne_) {
        if (m > 0.0f) {
            alphaOne_ = MakeInfF(false);
        } else if (m < 0.0f) {
            alphaOne_ = MakeInfF(true);
        } else {
            const float infVal = MakeInfF(false);
            alphaOne_ = infVal * 0.0f;
        }
        TwoSumF(1.0f, -m, betaHi_, betaLo_);
    } else if (cntIsGtOne_) {
        const int64_t d = cnt64 - 1;
        const int64_t qFix = (1LL << 42) / d;
        const int64_t hiI = qFix >> 20;
        const int64_t loI = qFix - (hiI << 20);
        const float invHi = static_cast<float>(hiI) * 2.384185791015625e-07f;  // 2^-22
        const float invLo = static_cast<float>(loI) * 2.2737367544323206e-13f; // 2^-42
        float sHi = 0.0f;
        float sLo = 0.0f;
        TwoSumF(1.0f, invHi, sHi, sLo);
        const float rLo = sLo + invLo;
        float p = 0.0f;
        float e = 0.0f;
        TwoProdF(m, sHi, p, e);
        const float t = m * rLo;
        alphaHi_ = p;
        alphaLo_ = e + t;
        TwoSumF(1.0f, -m, betaHi_, betaLo_);
    } else {
        alphaHi_ = 0.0f;
        alphaLo_ = 0.0f;
        TwoSumF(1.0f, -m, betaHi_, betaLo_);
    }

    // ---------- 3. 按通道分块处理（多核按通道区间划分） ----------
    const uint32_t bIdx = GetBlockIdx();
    const uint32_t bNum = GetBlockNum();
    int64_t perCore = (cNum + static_cast<int64_t>(bNum) - 1) / static_cast<int64_t>(bNum);
    int64_t beginC = static_cast<int64_t>(bIdx) * perCore;
    int64_t endC = beginC + perCore;
    if (endC > cNum) {
        endC = cNum;
    }
    for (int64_t start = beginC; start < endC; start += tile) {
        const int64_t len64 = ((endC - start) < tile) ? (endC - start) : tile;
        const int32_t n = static_cast<int32_t>(len64);

        // ---- CopyIn：4 路输入 ----
        CopyInRaw(sumGm_, start, len64, 0);
        CopyInRaw(sqGm_, start, len64, 1);
        CopyInRaw(meanGm_, start, len64, 2);
        CopyInRaw(varGm_, start, len64, 3);
        PipeBarrier<PIPE_ALL>();

        LocalTensor<T> rawSum = rawBuf_[0].Get<T>();
        LocalTensor<T> rawSq = rawBuf_[1].Get<T>();
        LocalTensor<T> rawMn = rawBuf_[2].Get<T>();
        LocalTensor<T> rawVr = rawBuf_[3].Get<T>();

        LocalTensor<half> h0 = halfBuf_[0].Get<half>();
        LocalTensor<half> h1 = halfBuf_[1].Get<half>();
        LocalTensor<half> h2 = halfBuf_[2].Get<half>();
        LocalTensor<half> h3 = halfBuf_[3].Get<half>();

        LocalTensor<float> tS = f32Buf_[0].Get<float>();
        LocalTensor<float> tQ = f32Buf_[1].Get<float>();
        LocalTensor<float> tM = f32Buf_[2].Get<float>();
        LocalTensor<float> tV = f32Buf_[3].Get<float>();
        LocalTensor<float> meanAll = f32Buf_[4].Get<float>();
        LocalTensor<float> invstd = f32Buf_[5].Get<float>();
        LocalTensor<float> newMean = f32Buf_[6].Get<float>();
        LocalTensor<float> newVar = f32Buf_[7].Get<float>();
        LocalTensor<float> qMean = f32Buf_[8].Get<float>();
        LocalTensor<float> qInv = f32Buf_[9].Get<float>();
        LocalTensor<float> qNMean = f32Buf_[10].Get<float>();
        LocalTensor<float> qNVar = f32Buf_[11].Get<float>();
        LocalTensor<float> nVec = f32Buf_[12].Get<float>();
        LocalTensor<float> oneVec = f32Buf_[13].Get<float>();
        LocalTensor<float> s0 = f32Buf_[14].Get<float>();
        LocalTensor<float> s1 = f32Buf_[15].Get<float>();
        LocalTensor<float> s2 = f32Buf_[16].Get<float>();
        LocalTensor<float> s3 = f32Buf_[17].Get<float>();
        LocalTensor<float> s4 = f32Buf_[18].Get<float>();
        LocalTensor<float> s5 = f32Buf_[19].Get<float>();
        LocalTensor<float> s6 = f32Buf_[20].Get<float>();
        LocalTensor<float> s7 = f32Buf_[21].Get<float>();

        // ---- 量化输入到 fp16 网格（fp32），并准备两个常量向量 ----
        if constexpr (std::is_same<T, half>::value) {
            Cast(tS, rawSum, RoundMode::CAST_NONE, n);
            Cast(tQ, rawSq, RoundMode::CAST_NONE, n);
            Cast(tM, rawMn, RoundMode::CAST_NONE, n);
            Cast(tV, rawVr, RoundMode::CAST_NONE, n);
            Duplicate(nVec, n32_, n);
            Duplicate(oneVec, 1.0f, n);
            PipeBarrier<PIPE_V>();
        } else {
            Cast(h0, rawSum, RoundMode::CAST_RINT, n);
            Cast(h1, rawSq, RoundMode::CAST_RINT, n);
            Cast(h2, rawMn, RoundMode::CAST_RINT, n);
            Cast(h3, rawVr, RoundMode::CAST_RINT, n);
            Duplicate(nVec, n32_, n);
            Duplicate(oneVec, 1.0f, n);
            PipeBarrier<PIPE_V>();
            Cast(tS, h0, RoundMode::CAST_NONE, n);
            Cast(tQ, h1, RoundMode::CAST_NONE, n);
            Cast(tM, h2, RoundMode::CAST_NONE, n);
            Cast(tV, h3, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
        }

        // rows > 1（[N, C] 输入）：按行累加 fp32（常规样例 rows == 1）
        if (rows > 1) {
            for (int64_t r = 1; r < rows; ++r) {
                const int64_t off = r * cNum + start;
                CopyInRaw(sumGm_, off, len64, 0);
                CopyInRaw(sqGm_, off, len64, 1);
                PipeBarrier<PIPE_ALL>();
                if constexpr (std::is_same<T, half>::value) {
                    Cast(s0, rawSum, RoundMode::CAST_NONE, n);
                    Cast(s1, rawSq, RoundMode::CAST_NONE, n);
                    PipeBarrier<PIPE_V>();
                } else {
                    Cast(h0, rawSum, RoundMode::CAST_RINT, n);
                    Cast(h1, rawSq, RoundMode::CAST_RINT, n);
                    PipeBarrier<PIPE_V>();
                    Cast(s0, h0, RoundMode::CAST_NONE, n);
                    Cast(s1, h1, RoundMode::CAST_NONE, n);
                    PipeBarrier<PIPE_V>();
                }
                Add(tS, tS, s0, n);
                Add(tQ, tQ, s1, n);
                PipeBarrier<PIPE_V>();
            }
        }

        // ---- 统计量阶段（每层内多个独立向量指令成组发射） ----
        // L1: meanAll = S/n ; sqAll = Q/n ; newMean = c1 * M
        Div(meanAll, tS, nVec, n);
        Div(qMean, tQ, nVec, n);          // qMean 暂作 sqAll
        Muls(newMean, tM, c1_, n);
        PipeBarrier<PIPE_V>();
        // L2: meanSq = meanAll^2 ; newMean += c2 * meanAll
        Mul(qInv, meanAll, meanAll, n);   // qInv 暂作 meanSq
        Axpy(newMean, meanAll, c2_, n);
        PipeBarrier<PIPE_V>();
        // L3: varRes = sqAll - meanSq  (存 qNMean)
        Sub(qNMean, qMean, qInv, n);      // qNMean 暂作 varRes
        PipeBarrier<PIPE_V>();

        if (cntIsGtOne_) {
            float sAHi = 0.0f, sALo = 0.0f, sBHi = 0.0f, sBLo = 0.0f;
            SplitF(alphaHi_, sAHi, sALo);
            SplitF(betaHi_, sBHi, sBLo);

            // L4: varEps, split tA, alpha p1, beta p2, grid tA, alphaLo*x, betaLo*V, grid tB
            Adds(s3, qNMean, eps32_, n);          // varEps (s3)
            Muls(s4, qNMean, 4097.0f, n);         // split tA (s4)
            Muls(tS, qNMean, alphaHi_, n);        // alpha p1 (tS 覆盖 S)
            Muls(tM, tV, betaHi_, n);             // beta p2 (tM 覆盖 M)
            Muls(s0, tV, sBHi, n);                // grid tA (s0)
            Muls(s5, qNMean, alphaLo_, n);        // alphaLo * varRes (s5)
            Muls(s6, tV, betaLo_, n);             // betaLo * V (s6)
            Muls(s1, tV, sBLo, n);                // grid tB = V * bL (s1)
            PipeBarrier<PIPE_V>();
            // L5: split tB, grid tA -= p2, root = sqrt(varEps)
            Sub(s2, s4, qNMean, n);               // split tB (s2)
            Sub(s0, s0, tM, n);                   // grid tA - p2
            Sqrt(tQ, s3, n);                      // root = sqrt(varEps) (tQ 覆盖 Q)
            PipeBarrier<PIPE_V>();
            // L6: hi = tA - tB ; grid e = tA + tB
            Sub(s4, s4, s2, n);                   // hi (s4)
            Add(s0, s0, s1, n);                   // e2 = grid tA + tB (s0)
            PipeBarrier<PIPE_V>();
            // L7: lo = x - hi (s2) ; invstd = 1/root ; aH * hi (s3)
            Sub(s2, qNMean, s4, n);               // lo (s2)
            Div(invstd, oneVec, tQ, n);           // invstd
            Muls(s3, s4, sAHi, n);                // aH * hi (s3)
            PipeBarrier<PIPE_V>();
            // L8: t = aH*hi - p1 ; aH*lo (s1) ; aL*hi (s7) ; aL*lo (qInv) ; betaLo 项
            Sub(s3, s3, tS, n);                   // t = aH*hi - p1 (s3)
            Muls(s1, s2, sAHi, n);                 // aH*lo -> s1
            Muls(s7, s4, sALo, n);                // aL*hi -> s7
            Muls(qInv, s2, sALo, n);              // aL*lo -> qInv
            if (betaLo_ != 0.0f) {
                Add(s0, s0, s6, n);               // e2 += betaLo*V
            }
            PipeBarrier<PIPE_V>();
            // L9..L11: alpha TwoProd 累加
            Add(s3, s3, s1, n);                   // t += aH*lo
            PipeBarrier<PIPE_V>();
            Add(s3, s3, s7, n);                   // t += aL*hi
            PipeBarrier<PIPE_V>();
            Add(s3, s3, qInv, n);                 // e1 = t + aL*lo (s3)
            PipeBarrier<PIPE_V>();
            if (alphaLo_ != 0.0f) {
                Add(s3, s3, s5, n);               // e1 += alphaLo*x
                PipeBarrier<PIPE_V>();
            }
            // TwoSum(p1=tS, p2=tM): s 存 s4（hi 已用完）
            Add(s4, tS, tM, n);                   // s = p1 + p2
            PipeBarrier<PIPE_V>();
            Sub(s2, s4, tS, n);                   // bb = s - p1 (s2)
            PipeBarrier<PIPE_V>();
            Sub(s1, s4, s2, n);                   // t1 = s - bb (s1)
            PipeBarrier<PIPE_V>();
            Sub(s7, tS, s1, n);                   // d1 = p1 - t1 (s7)
            Sub(s5, tM, s2, n);                   // d2 = p2 - bb (s5)
            PipeBarrier<PIPE_V>();
            Add(s1, s7, s5, n);                   // t1 = d1 + d2
            PipeBarrier<PIPE_V>();
            Add(s1, s1, s3, n);                   // t1 += e1
            PipeBarrier<PIPE_V>();
            Add(s1, s1, s0, n);                   // t1 += e2
            PipeBarrier<PIPE_V>();
            Add(newVar, s4, s1, n);               // newVar = s + t1
            PipeBarrier<PIPE_V>();
        } else if (cntIsOne_) {
            // L4
            Adds(s3, qNMean, eps32_, n);          // varEps
            Muls(s4, qNMean, alphaOne_, n);       // varRes * alphaOne
            Muls(s0, tV, betaHi_, n);             // V * betaHi
            Muls(s1, tV, betaLo_, n);             // V * betaLo
            PipeBarrier<PIPE_V>();
            // L5
            Sqrt(tQ, s3, n);                      // root
            Add(s0, s0, s1, n);                   // V*betaHi + V*betaLo
            PipeBarrier<PIPE_V>();
            // L6
            Div(invstd, oneVec, tQ, n);           // invstd
            Add(newVar, s4, s0, n);               // newVar
            PipeBarrier<PIPE_V>();
        } else {
            // cnt <= 0
            Adds(s3, qNMean, eps32_, n);          // varEps
            Muls(newVar, tV, betaHi_, n);         // newVar = V * betaHi
            PipeBarrier<PIPE_V>();
            Sqrt(tQ, s3, n);
            PipeBarrier<PIPE_V>();
            Div(invstd, oneVec, tQ, n);
            PipeBarrier<PIPE_V>();
        }

        // ---- 输出按 fp16 舍入（RNE）：4 路成组 Cast ----
        Cast(h0, meanAll, RoundMode::CAST_RINT, n);
        Cast(h1, invstd, RoundMode::CAST_RINT, n);
        Cast(h2, newMean, RoundMode::CAST_RINT, n);
        Cast(h3, newVar, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        Cast(qMean, h0, RoundMode::CAST_NONE, n);
        Cast(qInv, h1, RoundMode::CAST_NONE, n);
        Cast(qNMean, h2, RoundMode::CAST_NONE, n);
        Cast(qNVar, h3, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();

        // ---- CopyOut ----
        const uint32_t outBytesT = static_cast<uint32_t>(len64 * static_cast<int64_t>(sizeof(T)));
        const uint32_t outBytesF = static_cast<uint32_t>(len64 * 4);
        DataCopyExtParams cpT{1U, outBytesT, 0U, 0U, 0U};
        DataCopyExtParams cpF{1U, outBytesF, 0U, 0U, 0U};
        if constexpr (std::is_same<T, half>::value) {
            LocalTensor<half> outMean = outRawBuf_[0].Get<half>();
            LocalTensor<half> outInv = outRawBuf_[1].Get<half>();
            Cast(outMean, qMean, RoundMode::CAST_RINT, n);
            Cast(outInv, qInv, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(batchMeanGm_[start], outMean, cpT);
            DataCopyPad(batchInvstdGm_[start], outInv, cpT);
        } else {
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(batchMeanGm_[start], qMean, cpT);
            DataCopyPad(batchInvstdGm_[start], qInv, cpT);
        }
        DataCopyPad(newMeanGm_[start], qNMean, cpF);
        DataCopyPad(newVarGm_[start], qNVar, cpF);
        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace NsSyncBatchNormGatherStats
#endif // SYNCBATCHNORMGATHERSTATS_H
