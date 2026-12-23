/*!
 * \file sync_batch_norm_gather_stats.h
 * \brief SyncBatchNormGatherStats 算子 kernel 类实现（v4：DMA 提前 + 输出提前写 + 分批 Cast）
 *
 * 与 samples/reference.py（910B 内置 TBE 核行为）逐位对齐：
 *   1. 浮点输入量化到 fp16 网格：T=half 本身即 fp16；T=float 做 fp32->fp16(RNE)->fp32；
 *   2. 中间量按 fp32 顺序计算：
 *        meanAll  = quant(total_sum) / (float)count          (向量 Div)
 *        sqAll    = quant(total_square_sum) / (float)count   (向量 Div)
 *        varRes   = sqAll - meanAll * meanAll                (Mul 后 Sub)
 *        invstd   = 1.0f / sqrtf(varRes + eps)               (Adds -> Sqrt -> Div)
 *        newMean  = float32(1-m) * quant(mean) + float32(m) * meanAll
 *        newVar   = float32( double(alpha)*double(varRes) + double(beta)*double(quant(var)) )
 *                   alpha = (n/(n-1)) * momentum, beta = 1 - momentum（double 语义）
 *   3. 四个输出再按 fp16(RNE) 舍入后写出：
 *        batch_mean / batch_invstd 用输入 dtype(T)；new_mean / new_variance 恒 float32。
 *
 * newVar 的 double 语义不依赖编译器 double：
 *   - 系数 alpha/beta 在标量端用 TwoProd/TwoSum（float32 误差自由变换）表示成 (hi, lo)；
 *     alpha 中的 1/(n-1) 通过 42bit 整数定点除法取高精度；beta = 1 - m 用 TwoSum 精确拆分。
 *   - 每通道把 alpha*varRes + beta*vr 用 Dekker 双浮点（TwoProd/TwoSum）算到 ~2^-46 精度，
 *     再一次性舍入回 float32，与参考实现 float64 计算 + 单次舍入语义一致。
 *
 * v4 相对 submit 只调整调度，不改任何逐元素运算顺序/舍入：
 *   - 4 路输入 DMA 在标量读取 sample_count / 计算系数之前就发出，与标量阶段重叠；
 *   - 输入/输出量化 Cast 用 4 个独立 half 临时缓冲成组发射，减少 PipeBarrier 层数；
 *   - batch_mean / batch_invstd / new_mean 在 invstd、newMean 算好后立刻 Cast 并
 *     发出 DataCopyPad，与随后耗时的 newVar Dekker 计算链重叠（V 与 MTE3 并行）；
 *   - newVar 链使用独立 scratch（tA/tB/root/meanSq/varEps），不与已写出的输出缓冲冲突；
 *   - 每 tile 末尾仍以 PipeBarrier<PIPE_ALL> 收尾，保证下一 tile 复用 UB 前写回完成。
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
    __aicore__ inline void ComputeCoefficients(int64_t cnt64);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> cntBuf_;
    TBuf<TPosition::VECCALC> rawBuf_[4];    // 0:sum 1:sq 2:mean 3:var (T)
    TBuf<TPosition::VECCALC> halfBuf_[4];   // 独立 half 临时缓冲（输入/输出量化成组 Cast）
    TBuf<TPosition::VECCALC> f32Buf_[21];   // 0..17 原有工作区 + 18 nOne + 19 tA + 20 tB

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
    for (int32_t i = 0; i < 21; ++i) {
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

/* 标量系数（参考实现语义）。只依赖 sample_count 与 tiling 属性，与缓冲区无关。 */
template <typename T>
__aicore__ inline void SyncBatchNormGatherStats<T>::ComputeCoefficients(int64_t cnt64)
{
    const SyncBatchNormGatherStatsTilingData* tl = tiling_;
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
            alphaOne_ = infVal * 0.0f; // nan，与 double inf*0 一致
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

    const uint32_t bIdx = GetBlockIdx();
    const uint32_t bNum = GetBlockNum();
    int64_t perCore = (cNum + static_cast<int64_t>(bNum) - 1) / static_cast<int64_t>(bNum);
    int64_t beginC = static_cast<int64_t>(bIdx) * perCore;
    int64_t endC = beginC + perCore;
    if (endC > cNum) {
        endC = cNum;
    }

    bool coeffReady = false;
    for (int64_t start = beginC; start < endC; start += tile) {
        const int64_t len64 = ((endC - start) < tile) ? (endC - start) : tile;
        const int32_t n = static_cast<int32_t>(len64);

        // ---- CopyIn：4 路输入先发出，和随后的标量 count 读取/系数计算重叠 ----
        CopyInRaw(sumGm_, start, len64, 0);
        CopyInRaw(sqGm_, start, len64, 1);
        CopyInRaw(meanGm_, start, len64, 2);
        CopyInRaw(varGm_, start, len64, 3);

        // ---- 首 tile：标量读取 sample_count 求和并算系数（与 MTE2 搬运并行） ----
        if (!coeffReady) {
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
            ComputeCoefficients(cnt64);
            coeffReady = true;
        }

        // 等 4 路输入搬运完成（同时覆盖之前的标量阶段）
        PipeBarrier<PIPE_ALL>();

        LocalTensor<T> rawSum = rawBuf_[0].Get<T>();
        LocalTensor<T> rawSq = rawBuf_[1].Get<T>();
        LocalTensor<T> rawMn = rawBuf_[2].Get<T>();
        LocalTensor<T> rawVr = rawBuf_[3].Get<T>();

        LocalTensor<float> S = f32Buf_[0].Get<float>();
        LocalTensor<float> Q = f32Buf_[1].Get<float>();
        LocalTensor<float> M = f32Buf_[2].Get<float>();
        LocalTensor<float> V = f32Buf_[3].Get<float>();
        LocalTensor<float> nVec = f32Buf_[4].Get<float>();
        LocalTensor<float> meanAll = f32Buf_[5].Get<float>();
        LocalTensor<float> sqAll = f32Buf_[6].Get<float>();
        LocalTensor<float> meanSq = f32Buf_[7].Get<float>();
        LocalTensor<float> varRes = f32Buf_[8].Get<float>();
        LocalTensor<float> varEps = f32Buf_[9].Get<float>();
        LocalTensor<float> root = f32Buf_[10].Get<float>();
        LocalTensor<float> invstd = f32Buf_[11].Get<float>();
        LocalTensor<float> newMean = f32Buf_[12].Get<float>();
        LocalTensor<float> newVar = f32Buf_[13].Get<float>();
        LocalTensor<float> qMean = f32Buf_[14].Get<float>();
        LocalTensor<float> qInv = f32Buf_[15].Get<float>();
        LocalTensor<float> qNMean = f32Buf_[16].Get<float>();
        LocalTensor<float> qNVar = f32Buf_[17].Get<float>();
        LocalTensor<float> nOne = f32Buf_[18].Get<float>();
        LocalTensor<float> tA = f32Buf_[19].Get<float>();
        LocalTensor<float> tB = f32Buf_[20].Get<float>();
        LocalTensor<half> h0 = halfBuf_[0].Get<half>();
        LocalTensor<half> h1 = halfBuf_[1].Get<half>();
        LocalTensor<half> h2 = halfBuf_[2].Get<half>();
        LocalTensor<half> h3 = halfBuf_[3].Get<half>();

        // ---- 输入量化到 fp16 网格 + 转 fp32（成组 Cast，仅一次屏障） ----
        if constexpr (std::is_same<T, half>::value) {
            Cast(S, rawSum, RoundMode::CAST_NONE, n);
            Cast(Q, rawSq, RoundMode::CAST_NONE, n);
            Cast(M, rawMn, RoundMode::CAST_NONE, n);
            Cast(V, rawVr, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
        } else {
            Cast(h0, rawSum, RoundMode::CAST_RINT, n);
            Cast(h1, rawSq, RoundMode::CAST_RINT, n);
            Cast(h2, rawMn, RoundMode::CAST_RINT, n);
            Cast(h3, rawVr, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_V>();
            Cast(S, h0, RoundMode::CAST_NONE, n);
            Cast(Q, h1, RoundMode::CAST_NONE, n);
            Cast(M, h2, RoundMode::CAST_NONE, n);
            Cast(V, h3, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
        }

        // rows > 1（[N, C] 输入）：按行累加 fp32（常规样例 rows == 1）
        if (rows > 1) {
            LocalTensor<float> tmpS = f32Buf_[18].Get<float>();
            LocalTensor<float> tmpQ = f32Buf_[19].Get<float>();
            for (int64_t r = 1; r < rows; ++r) {
                const int64_t off = r * cNum + start;
                CopyInRaw(sumGm_, off, len64, 0);
                CopyInRaw(sqGm_, off, len64, 1);
                PipeBarrier<PIPE_ALL>();
                if constexpr (std::is_same<T, half>::value) {
                    Cast(tmpS, rawSum, RoundMode::CAST_NONE, n);
                    Cast(tmpQ, rawSq, RoundMode::CAST_NONE, n);
                } else {
                    Cast(h0, rawSum, RoundMode::CAST_RINT, n);
                    Cast(h1, rawSq, RoundMode::CAST_RINT, n);
                    PipeBarrier<PIPE_V>();
                    Cast(tmpS, h0, RoundMode::CAST_NONE, n);
                    Cast(tmpQ, h1, RoundMode::CAST_NONE, n);
                }
                PipeBarrier<PIPE_V>();
                Add(S, S, tmpS, n);
                Add(Q, Q, tmpQ, n);
                PipeBarrier<PIPE_V>();
            }
        }

        // ---- 中间量计算（fp32 顺序与参考一致） ----
        Duplicate(nVec, n32_, n);
        Duplicate(nOne, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Div(meanAll, S, nVec, n);
        Div(sqAll, Q, nVec, n);
        Muls(newMean, M, c1_, n);      // c1 * mean_q（与 Div 无依赖，成组发射）
        PipeBarrier<PIPE_V>();
        Mul(meanSq, meanAll, meanAll, n);
        Axpy(newMean, meanAll, c2_, n); // + c2 * meanAll
        PipeBarrier<PIPE_V>();
        Sub(varRes, sqAll, meanSq, n);
        Adds(varEps, varRes, eps32_, n);
        PipeBarrier<PIPE_V>();
        Sqrt(root, varEps, n);
        PipeBarrier<PIPE_V>();
        Div(invstd, nOne, root, n);
        PipeBarrier<PIPE_V>();

        // ---- 先完成与 newVar 无关的 3 个输出：Cast 并立即发出写回，与 newVar 链重叠 ----
        const uint32_t outBytesT = static_cast<uint32_t>(len64 * static_cast<int64_t>(sizeof(T)));
        const uint32_t outBytesF = static_cast<uint32_t>(len64 * 4);
        DataCopyExtParams cpT{1U, outBytesT, 0U, 0U, 0U};
        DataCopyExtParams cpF{1U, outBytesF, 0U, 0U, 0U};

        Cast(h0, meanAll, RoundMode::CAST_RINT, n);
        Cast(h1, invstd, RoundMode::CAST_RINT, n);
        Cast(h2, newMean, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        if constexpr (std::is_same<T, half>::value) {
            Cast(qNMean, h2, RoundMode::CAST_NONE, n);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(batchMeanGm_[start], h0, cpT);
            DataCopyPad(batchInvstdGm_[start], h1, cpT);
            DataCopyPad(newMeanGm_[start], qNMean, cpF);
        } else {
            Cast(qMean, h0, RoundMode::CAST_NONE, n);
            Cast(qInv, h1, RoundMode::CAST_NONE, n);
            Cast(qNMean, h2, RoundMode::CAST_NONE, n);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(batchMeanGm_[start], qMean, cpT);
            DataCopyPad(batchInvstdGm_[start], qInv, cpT);
            DataCopyPad(newMeanGm_[start], qNMean, cpF);
        }

        // ---- newVar：向量化 Dekker double-double（与标量 NewVarDD 运算顺序一致） ----
        // 输出缓冲 qMean/qInv/qNMean 已被 MTE3 取走，这里只用 S/Q/M/V/.../tA/tB 等 scratch。
        if (cntIsOne_) {
            Muls(S, V, betaHi_, n);
            Muls(Q, V, betaLo_, n);
            PipeBarrier<PIPE_V>();
            Add(S, S, Q, n);
            PipeBarrier<PIPE_V>();
            Muls(newVar, varRes, alphaOne_, n);
            PipeBarrier<PIPE_V>();
            Add(newVar, newVar, S, n);
            PipeBarrier<PIPE_V>();
        } else if (cntIsGtOne_) {
            float aH = 0.0f;
            float aL = 0.0f;
            float bH = 0.0f;
            float bL = 0.0f;
            SplitF(alphaHi_, aH, aL);
            SplitF(betaHi_, bH, bL);
            // ---- TwoProd(alpha, varRes): p1=S, e1=Q；hi=meanSq, lo=varEps, scratch=tA/tB ----
            Muls(tA, varRes, 4097.0f, n);
            PipeBarrier<PIPE_V>();
            Sub(tB, tA, varRes, n);
            PipeBarrier<PIPE_V>();
            Sub(meanSq, tA, tB, n);        // hi
            PipeBarrier<PIPE_V>();
            Sub(varEps, varRes, meanSq, n); // lo
            PipeBarrier<PIPE_V>();
            Muls(S, varRes, alphaHi_, n);  // p = alphaHi * x
            PipeBarrier<PIPE_V>();
            Muls(tA, meanSq, aH, n);
            PipeBarrier<PIPE_V>();
            Sub(tA, tA, S, n);
            PipeBarrier<PIPE_V>();
            Muls(tB, varEps, aH, n);
            PipeBarrier<PIPE_V>();
            Add(tA, tA, tB, n);
            PipeBarrier<PIPE_V>();
            Muls(tB, meanSq, aL, n);
            PipeBarrier<PIPE_V>();
            Add(tA, tA, tB, n);
            PipeBarrier<PIPE_V>();
            Muls(tB, varEps, aL, n);
            PipeBarrier<PIPE_V>();
            Add(Q, tA, tB, n);             // e1
            PipeBarrier<PIPE_V>();
            if (alphaLo_ != 0.0f) {
                Muls(root, varRes, alphaLo_, n);
                PipeBarrier<PIPE_V>();
                Add(Q, Q, root, n);
                PipeBarrier<PIPE_V>();
            }
            // ---- TwoProd(beta, V): V 为 fp16 网格，无需拆分；p2=M, e2=sqAll ----
            Muls(M, V, betaHi_, n);
            Muls(tA, V, bH, n);
            PipeBarrier<PIPE_V>();
            Sub(tA, tA, M, n);
            Muls(tB, V, bL, n);
            PipeBarrier<PIPE_V>();
            Add(sqAll, tA, tB, n);
            PipeBarrier<PIPE_V>();
            if (betaLo_ != 0.0f) {
                Muls(root, V, betaLo_, n);
                PipeBarrier<PIPE_V>();
                Add(sqAll, sqAll, root, n);
                PipeBarrier<PIPE_V>();
            }
            // ---- TwoSum(p1, p2): s=root, bb=meanSq, t1=varEps, d1=tA, d2=tB ----
            Add(root, S, M, n);
            PipeBarrier<PIPE_V>();
            Sub(meanSq, root, S, n);
            PipeBarrier<PIPE_V>();
            Sub(varEps, root, meanSq, n);
            PipeBarrier<PIPE_V>();
            Sub(tA, S, varEps, n);
            Sub(tB, M, meanSq, n);
            PipeBarrier<PIPE_V>();
            Add(varEps, tA, tB, n);
            PipeBarrier<PIPE_V>();
            Add(varEps, varEps, Q, n);
            PipeBarrier<PIPE_V>();
            Add(varEps, varEps, sqAll, n);
            PipeBarrier<PIPE_V>();
            Add(newVar, root, varEps, n);
            PipeBarrier<PIPE_V>();
        } else {
            Muls(newVar, V, betaHi_, n);
            PipeBarrier<PIPE_V>();
        }

        // ---- new_variance 输出：fp16(RNE) 舍入后按 float32 写出 ----
        Cast(h3, newVar, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        Cast(qNVar, h3, RoundMode::CAST_NONE, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(newVarGm_[start], qNVar, cpF);

        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace NsSyncBatchNormGatherStats
#endif // SYNCBATCHNORMGATHERSTATS_H
