/*!
 * \file strided_slice_grad.h
 * \brief StridedSliceGrad 算子 kernel 实现
 *
 * 语义与 TensorFlow strided_slice_grad（reference.py 的 TF golden）对齐：
 *   1. 从 GM 读取 shape/begin/end/strides 数据（支持 int32/int64 各自独立 dtype）；
 *   2. 按 TF ValidateStridedSliceOp 的规则展开 ellipsis/new_axis/shrink_axis/begin/end mask，
 *      并对每个输入轴做 canonical 钳制与切片长度计算（dense spec）；
 *   3. 计算 TF final_shape，与 dy 的静态 shape 比对：
 *      - 一致且四个规格输入 dtype 相同 → 按 TF dense spec 散射（Path A）；
 *      - 否则按 reference.py 的 numpy 回退语义（忽略 ellipsis/new_axis，按位序直接解释，
 *        仅归一化负索引与 Python 切片钳制）散射（Path B）；
 *   4. 输出 y 先整体清零，再把 dy（按 processing_shape 行主序）写到对应位置。
 *      dy 与 y 仅做字节搬运，元素类型按字节宽度泛化为 uint16_t / uint32_t。
 *
 * 散射实现：把切片轴按行主序分解，去掉长度 1 的轴（并入固定偏移），对最内轴做
 * span 缓冲分块写出（span 内的空隙写 0，且不同外层行的 span 互不重叠）。
 */

#ifndef STRIDEDSLICEGRAD_H
#define STRIDEDSLICEGRAD_H

#include <cstdint>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "strided_slice_grad_tiling_data.h"
#include "strided_slice_grad_tiling_key.h"

namespace NsStridedSliceGrad {

using namespace AscendC;

constexpr int32_t MAX_AXES = 16;
constexpr int32_t MAX_FINAL = 24;
constexpr int32_t TILE_BYTES = 90112;   // 2*88KB + 1KB specBuf < 192KB UB（更大 dy 预取/清零块）

__aicore__ inline int64_t FloorDivI(int64_t a, int64_t b)
{
    int64_t q = a / b;
    int64_t rem = a % b;
    if (rem != 0 && a < 0) {
        q -= 1;
    }
    return q;
}

__aicore__ inline int64_t CeilDivI(int64_t a, int64_t b)
{
    int64_t q = a / b;
    int64_t rem = a % b;
    if (rem != 0 && a > 0) {
        q += 1;
    }
    return q;
}

template <typename T>
class StridedSliceGrad {
public:
    __aicore__ inline StridedSliceGrad() {}

    __aicore__ inline void Init(GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y,
                                const StridedSliceGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadSpec(const GlobalTensor<int32_t>& gm32, const GlobalTensor<int64_t>& gm64,
                                    int64_t count, bool is64, int64_t* out);
    __aicore__ inline void IssueSpecDma(int64_t count, bool is64, const GlobalTensor<int32_t>& gm32, int32_t wordOff);
    __aicore__ inline void ReadSpecUb(int32_t wordOff, int64_t count, bool is64, int64_t* out);
    __aicore__ inline void CopyGmToUb(const LocalTensor<T>& dst, const GlobalTensor<T>& src, int64_t off, int32_t cnt);
    __aicore__ inline void CopyUbToGm(const GlobalTensor<T>& dst, int64_t off, const LocalTensor<T>& src, int32_t cnt);
    __aicore__ inline void ZeroOutput(int64_t yNumel);
    __aicore__ inline void CopyRangeBuffered(int64_t srcOff, int64_t dstOff, int64_t lenElems);
    __aicore__ inline void Scatter(const int64_t* denseB, const int64_t* denseS, const int64_t* denseCnt,
                                    const int64_t* yStride, int32_t r, int64_t yNumel);
    __aicore__ inline int64_t CanonValue(int64_t x, bool isEnd, bool masked, int64_t stride, int64_t dim);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> dyBuf_;
    TBuf<TPosition::VECCALC> yBuf_;
    TBuf<TPosition::VECCALC> specBuf_;   // 4 路规格张量并行 DMA 预取缓冲（shape/begin/end/strides）

    GlobalTensor<int32_t> shapeGm_;
    GlobalTensor<int32_t> beginGm_;
    GlobalTensor<int32_t> endGm_;
    GlobalTensor<int32_t> stridesGm_;
    GlobalTensor<int64_t> shapeGm64_;
    GlobalTensor<int64_t> beginGm64_;
    GlobalTensor<int64_t> endGm64_;
    GlobalTensor<int64_t> stridesGm64_;
    GlobalTensor<T> dyGm_;
    GlobalTensor<T> yGm_;

    const StridedSliceGradTilingData* t_ = nullptr;
    GM_ADDR yAddr_ = nullptr;
    int32_t tileElems_ = 64;
    bool dyInUb_ = false;        // 整块 dy 已随规格张量一起 MTE2 预取到 dyBuf_
    int64_t dyInUbLen_ = 0;      // 预取的元素数
};

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::Init(GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides,
                                                 GM_ADDR dy, GM_ADDR y,
                                                 const StridedSliceGradTilingData* tilingData)
{
    t_ = tilingData;
    yAddr_ = y;
    if (tilingData == nullptr) {
        return;
    }
    int64_t r = tilingData->rank;
    if (r < 0) {
        r = 0;
    }
    int64_t m = tilingData->specLen;
    if (m < 0) {
        m = 0;
    }
    const int64_t shapeWords = r * ((tilingData->shapeIsInt64 != 0) ? 2 : 1) + 2;
    const int64_t beginWords = m * ((tilingData->beginIsInt64 != 0) ? 2 : 1) + 2;
    const int64_t endWords = m * ((tilingData->endIsInt64 != 0) ? 2 : 1) + 2;
    const int64_t stridesWords = m * ((tilingData->stridesIsInt64 != 0) ? 2 : 1) + 2;
    shapeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shape), static_cast<uint64_t>(shapeWords));
    beginGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(begin), static_cast<uint64_t>(beginWords));
    endGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(end), static_cast<uint64_t>(endWords));
    stridesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(strides), static_cast<uint64_t>(stridesWords));
    shapeGm64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(shape), static_cast<uint64_t>(shapeWords));
    beginGm64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(begin), static_cast<uint64_t>(beginWords));
    endGm64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(end), static_cast<uint64_t>(endWords));
    stridesGm64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(strides), static_cast<uint64_t>(stridesWords));
    int64_t dyNumel = tilingData->dyNumel;
    if (dyNumel < 0) {
        dyNumel = 0;
    }
    dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dy), static_cast<uint64_t>(dyNumel));

    int32_t bytesTarget = TILE_BYTES;
    tileElems_ = bytesTarget / static_cast<int32_t>(sizeof(T));
    if (tileElems_ < 64) {
        tileElems_ = 64;
    }
    pipe_.InitBuffer(dyBuf_, static_cast<uint32_t>(tileElems_) * static_cast<uint32_t>(sizeof(T)));
    pipe_.InitBuffer(yBuf_, static_cast<uint32_t>(tileElems_) * static_cast<uint32_t>(sizeof(T)));
    pipe_.InitBuffer(specBuf_, 1024U);
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::LoadSpec(const GlobalTensor<int32_t>& gm32,
                                                      const GlobalTensor<int64_t>& gm64, int64_t count,
                                                      bool is64, int64_t* out)
{
    int64_t n = count;
    if (n > MAX_AXES) {
        n = MAX_AXES;
    }
    if (n <= 0) {
        return;
    }
    if (is64) {
        for (int64_t i = 0; i < n; ++i) {
            out[i] = gm64.GetValue(static_cast<uint32_t>(i));
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            out[i] = static_cast<int64_t>(gm32.GetValue(static_cast<uint32_t>(i)));
        }
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::IssueSpecDma(int64_t count, bool is64,
                                                         const GlobalTensor<int32_t>& gm32, int32_t wordOff)
{
    int64_t n = count;
    if (n > MAX_AXES) {
        n = MAX_AXES;
    }
    if (n <= 0) {
        return;
    }
    LocalTensor<int32_t> sb = specBuf_.Get<int32_t>();
    const uint32_t bytes = static_cast<uint32_t>(n * (is64 ? 8 : 4));
    DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> pad{};
    DataCopyPad(sb[wordOff], gm32[0], cp, pad);
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ReadSpecUb(int32_t wordOff, int64_t count, bool is64, int64_t* out)
{
    int64_t n = count;
    if (n > MAX_AXES) {
        n = MAX_AXES;
    }
    if (n <= 0) {
        return;
    }
    LocalTensor<int32_t> sb = specBuf_.Get<int32_t>();
    __ubuf__ int32_t* p = reinterpret_cast<__ubuf__ int32_t*>(sb.GetPhyAddr()) + wordOff;
    if (is64) {
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t lo = static_cast<uint32_t>(p[2 * i]);
            const uint32_t hi = static_cast<uint32_t>(p[2 * i + 1]);
            out[i] = static_cast<int64_t>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            out[i] = static_cast<int64_t>(p[i]);
        }
    }
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::CopyGmToUb(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                                        int64_t off, int32_t cnt)
{
    const uint32_t bytes = static_cast<uint32_t>(static_cast<int64_t>(cnt) * static_cast<int64_t>(sizeof(T)));
    DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
    DataCopyPadExtParams<T> pad{};
    DataCopyPad(dst, src[off], cp, pad);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::CopyUbToGm(const GlobalTensor<T>& dst, int64_t off,
                                                        const LocalTensor<T>& src, int32_t cnt)
{
    const uint32_t bytes = static_cast<uint32_t>(static_cast<int64_t>(cnt) * static_cast<int64_t>(sizeof(T)));
    DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
    DataCopyPad(dst[off], src, cp);
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::ZeroOutput(int64_t yNumel)
{
    if (yNumel <= 0) {
        return;
    }
    LocalTensor<T> zb = yBuf_.Get<T>();
    const int32_t tile = tileElems_;
    const int32_t zeroCnt = static_cast<int32_t>((yNumel < static_cast<int64_t>(tile)) ? yNumel
                                                                                     : static_cast<int64_t>(tile));
    Duplicate(zb, static_cast<T>(0), zeroCnt);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    int64_t issued = 0;
    for (int64_t off = 0; off < yNumel; off += static_cast<int64_t>(tile)) {
        const int64_t rem = yNumel - off;
        const int32_t n = static_cast<int32_t>((rem < static_cast<int64_t>(tile)) ? rem : static_cast<int64_t>(tile));
        const uint32_t bytes = static_cast<uint32_t>(static_cast<int64_t>(n) * static_cast<int64_t>(sizeof(T)));
        DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
        DataCopyPad(yGm_[off], zb, cp);
        issued++;
        if (issued >= 64) {
            PipeBarrier<PIPE_MTE3>();
            issued = 0;
        }
    }
    // 清零 DMA 先不阻塞标量阶段：发 MTE3_S 令牌，等 dense spec 标量解析完、
    // 真正要散射写 y 之前再 WaitFlag，使清零写回与标量计算重叠。
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::CopyRangeBuffered(int64_t srcOff, int64_t dstOff, int64_t lenElems)
{
    if (lenElems <= 0) {
        return;
    }
    // 快路径：整块 dy 已在 UB 且源偏移 32B 对齐 -> 直接 UB->GM 写出，不再读 GM
    if (dyInUb_ && srcOff >= 0 && srcOff + lenElems <= dyInUbLen_ &&
        ((static_cast<uint64_t>(srcOff) * static_cast<uint64_t>(sizeof(T))) & 31ULL) == 0ULL) {
        LocalTensor<T> srcUb = dyBuf_.Get<T>();
        const uint32_t bytes = static_cast<uint32_t>(lenElems * static_cast<int64_t>(sizeof(T)));
        DataCopyExtParams cpUb{1U, bytes, 0U, 0U, 0U};
        DataCopyPad(yGm_[dstOff], srcUb[static_cast<uint32_t>(srcOff)], cpUb);
        return;
    }
    const int32_t tile = tileElems_;
    LocalTensor<T> a = dyBuf_.Get<T>();
    LocalTensor<T> b = yBuf_.Get<T>();
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    const int64_t chunks = (lenElems + static_cast<int64_t>(tile) - 1) / static_cast<int64_t>(tile);
    for (int64_t i = 0; i < chunks; ++i) {
        const int64_t off = i * static_cast<int64_t>(tile);
        const int64_t rem = lenElems - off;
        const int32_t n = static_cast<int32_t>((rem < static_cast<int64_t>(tile)) ? rem : static_cast<int64_t>(tile));
        const uint32_t bytes = static_cast<uint32_t>(static_cast<int64_t>(n) * static_cast<int64_t>(sizeof(T)));
        DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
        DataCopyPadExtParams<T> pad{};
        if ((i & 1) == 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            DataCopyPad(a, dyGm_[srcOff + off], cp, pad);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyExtParams cpOut{1U, bytes, 0U, 0U, 0U};
            DataCopyPad(yGm_[dstOff + off], a, cpOut);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            DataCopyPad(b, dyGm_[srcOff + off], cp, pad);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
            DataCopyExtParams cpOut{1U, bytes, 0U, 0U, 0U};
            DataCopyPad(yGm_[dstOff + off], b, cpOut);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename T>
__aicore__ inline int64_t StridedSliceGrad<T>::CanonValue(int64_t x, bool isEnd, bool masked, int64_t stride,
                                                           int64_t dim)
{
    const int64_t lo = (stride > 0) ? 0 : -1;
    const int64_t hi = (stride > 0) ? dim : (dim - 1);
    if (masked) {
        if (stride > 0) {
            return isEnd ? hi : lo;
        }
        return isEnd ? lo : hi;
    }
    const int64_t xf = (x < 0) ? (dim + x) : x;
    if (xf < lo) {
        return lo;
    }
    if (xf > hi) {
        return hi;
    }
    return xf;
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::Scatter(const int64_t* denseB, const int64_t* denseS,
                                                     const int64_t* denseCnt, const int64_t* yStride, int32_t r,
                                                     int64_t yNumel)
{
    // ---- 压缩：长度为 1 的轴并入固定偏移，长度 0 直接无数据 ----
    int64_t fixed = 0;
    int32_t K = 0;
    int64_t ab[MAX_AXES];
    int64_t as[MAX_AXES];
    int64_t ac[MAX_AXES];
    int64_t ay[MAX_AXES];
    bool empty = false;
    for (int32_t i = 0; i < r; ++i) {
        const int64_t c = (denseCnt[i] > 0) ? denseCnt[i] : 0;
        if (c == 0) {
            empty = true;
        } else if (c == 1) {
            fixed += denseB[i] * yStride[i];
        } else {
            if (K >= MAX_AXES) {
                empty = true;
                break;
            }
            ab[K] = denseB[i];
            as[K] = denseS[i];
            ac[K] = c;
            ay[K] = yStride[i];
            K++;
        }
    }
    const int64_t totalDy = t_->dyNumel;
    if (empty || totalDy <= 0) {
        return;
    }

    if (K == 0) {
        if (fixed >= 0 && fixed < yNumel) {
            LocalTensor<T> db = dyBuf_.Get<T>();
            if (!(dyInUb_ && dyInUbLen_ >= 1)) {
                CopyGmToUb(db, dyGm_, 0, 1);
            }
            CopyUbToGm(yGm_, fixed, db, 1);
        }
        return;
    }

    const int32_t tile = tileElems_;
    int64_t rows = 1;
    for (int32_t i = 0; i < K - 1; ++i) {
        rows *= ac[i];
    }
    const int64_t cInner = ac[K - 1];
    const int64_t ywInner = ay[K - 1];
    const int64_t stepY = as[K - 1] * ywInner;

    int64_t rowBase = fixed + ab[K - 1] * ywInner;
    int64_t tOuter[MAX_AXES];
    for (int32_t i = 0; i < K - 1; ++i) {
        rowBase += ab[i] * ay[i];
        tOuter[i] = 0;
    }

    int64_t pendDy = -1;
    int64_t pendBase = 0;
    int64_t pendLen = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t rowDyOff = row * cInner;
        if (rowDyOff >= totalDy) {
            break;
        }
        int64_t cEff = cInner;
        if (rowDyOff + cEff > totalDy) {
            cEff = totalDy - rowDyOff;
        }
        if (cEff <= 0) {
            break;
        }

        if (stepY == 1) {
            // 连续段：dy[rowDyOff, +cEff) -> y[rowBase, +cEff)；相邻行目标连续时合并成一次搬运
            if (pendLen > 0 && rowDyOff == pendDy + pendLen && rowBase == pendBase + pendLen) {
                pendLen += cEff;
            } else {
                if (pendLen > 0) {
                    CopyRangeBuffered(pendDy, pendBase, pendLen);
                }
                pendDy = rowDyOff;
                pendBase = rowBase;
                pendLen = cEff;
            }
        } else {
            // 步长散点：dyBuf_/yBuf_ 双缓冲 + MTE2_MTE3/MTE3_MTE2 事件逐元素流水，
            // 用一次性缓冲令牌替代每个元素的两次 PIPE_ALL（与 CopyRangeBuffered 同款写法）
            LocalTensor<T> sbufA = dyBuf_.Get<T>();
            LocalTensor<T> sbufB = yBuf_.Get<T>();
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            DataCopyExtParams cpOne{1U, static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
            DataCopyPadExtParams<T> pad{};
            int64_t seq = 0;
            for (int64_t q = 0; q < cEff; ++q) {
                const int64_t pos = rowBase + q * stepY;
                if (pos < 0 || pos >= yNumel) {
                    continue;
                }
                if ((seq & 1) == 0) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    DataCopyPad(sbufA, dyGm_[rowDyOff + q], cpOne, pad);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                    DataCopyPad(yGm_[pos], sbufA, cpOne);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                } else {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                    DataCopyPad(sbufB, dyGm_[rowDyOff + q], cpOne, pad);
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                    DataCopyPad(yGm_[pos], sbufB, cpOne);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                }
                ++seq;
            }
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }

        // 外层 odometer 前进
        for (int32_t i = K - 2; i >= 0; --i) {
            tOuter[i] += 1;
            rowBase += as[i] * ay[i];
            if (tOuter[i] < ac[i]) {
                break;
            }
            tOuter[i] = 0;
            rowBase -= ac[i] * as[i] * ay[i];
        }
    }
    if (pendLen > 0) {
        CopyRangeBuffered(pendDy, pendBase, pendLen);
    }
    (void)ywInner;
}

template <typename T>
__aicore__ inline void StridedSliceGrad<T>::Process()
{
    const StridedSliceGradTilingData* t = t_;
    if (t == nullptr) {
        return;
    }
    int64_t r = t->rank;
    if (r < 0) {
        r = 0;
    }
    if (r > MAX_AXES) {
        r = MAX_AXES;
    }
    int64_t m = t->specLen;
    if (m < 0) {
        m = 0;
    }
    if (m > MAX_AXES) {
        m = MAX_AXES;
    }
    const int64_t totalDy = (t->dyNumel > 0) ? t->dyNumel : 0;

    // ---------- 0. 标量情况（rank == 0） ----------
    if (r <= 0) {
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr_), 1ULL);
        if (totalDy > 0) {
            LocalTensor<T> db = dyBuf_.Get<T>();
            CopyGmToUb(db, dyGm_, 0, 1);
            CopyUbToGm(yGm_, 0, db, 1);
        }
        return;
    }

    // ---------- 1. 读取 shape / begin / end / strides ----------
    int64_t specVals[MAX_AXES];
    for (int32_t i = 0; i < MAX_AXES; ++i) {
        specVals[i] = 0;
    }
    // 4 路规格张量并行 DMA 预取（一次 GM 往返），再在 UB 内按标量解析
    IssueSpecDma(r, t->shapeIsInt64 != 0, shapeGm_, 0);
    IssueSpecDma(m, t->beginIsInt64 != 0, beginGm_, 64);
    IssueSpecDma(m, t->endIsInt64 != 0, endGm_, 128);
    IssueSpecDma(m, t->stridesIsInt64 != 0, stridesGm_, 192);
    // 整块 dy 能放进 UB 时与规格 DMA 同批发出（重叠标量解析 + 清零写回）
    if (totalDy > 0 && totalDy <= static_cast<int64_t>(tileElems_)) {
        LocalTensor<T> db = dyBuf_.Get<T>();
        DataCopyExtParams cpDy{1U, static_cast<uint32_t>(totalDy * static_cast<int64_t>(sizeof(T))), 0U, 0U, 0U};
        DataCopyPadExtParams<T> padDy{};
        DataCopyPad(db, dyGm_[0], cpDy, padDy);
        dyInUb_ = true;
        dyInUbLen_ = totalDy;
    }
    PipeBarrier<PIPE_ALL>();
    ReadSpecUb(0, r, t->shapeIsInt64 != 0, specVals);
    int64_t dims[MAX_AXES];
    for (int32_t i = 0; i < r; ++i) {
        dims[i] = specVals[i];
    }

    int64_t beg[MAX_AXES];
    int64_t endv[MAX_AXES];
    int64_t str[MAX_AXES];
    for (int32_t i = 0; i < MAX_AXES; ++i) {
        beg[i] = 0;
        endv[i] = 0;
        str[i] = 1;
    }
    ReadSpecUb(64, m, t->beginIsInt64 != 0, beg);
    ReadSpecUb(128, m, t->endIsInt64 != 0, endv);
    ReadSpecUb(192, m, t->stridesIsInt64 != 0, str);

    // ---------- 2. 输出 shape / 步长 ----------
    int64_t yStride[MAX_AXES];
    int64_t yNumel = 1;
    bool shapeValid = true;
    for (int32_t i = 0; i < r; ++i) {
        if (dims[i] < 0) {
            shapeValid = false;
        }
        if (dims[i] == 0) {
            yNumel = 0;
            shapeValid = false;
        }
    }
    if (shapeValid) {
        yStride[r - 1] = 1;
        for (int32_t i = r - 2; i >= 0; --i) {
            yStride[i] = yStride[i + 1] * dims[i + 1];
        }
        yNumel = yStride[0] * dims[0];
    } else {
        yNumel = 0;
        for (int32_t i = 0; i < r; ++i) {
            yStride[i] = 1;
        }
    }
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yAddr_), static_cast<uint64_t>(yNumel));

    // ---------- 3. 清零输出 ----------
    ZeroOutput(yNumel);
    if (yNumel <= 0 || totalDy <= 0 || !shapeValid) {
        if (yNumel > 0) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        return;
    }

    // ---------- 4. 构造 TF dense spec ----------
    const uint32_t bMask = static_cast<uint32_t>(t->beginMask);
    const uint32_t eMask = static_cast<uint32_t>(t->endMask);
    const uint32_t ellMask = static_cast<uint32_t>(t->ellipsisMask);
    const uint32_t newMask = static_cast<uint32_t>(t->newAxisMask);
    const uint32_t shrMask = static_cast<uint32_t>(t->shrinkMask);

    int64_t denseB[MAX_AXES];
    int64_t denseE[MAX_AXES];
    int64_t denseS[MAX_AXES];
    int64_t denseCnt[MAX_AXES];
    for (int32_t i = 0; i < MAX_AXES; ++i) {
        denseB[i] = 0;
        denseE[i] = 0;
        denseS[i] = 1;
        denseCnt[i] = 0;
    }

    bool valid = true;
    if (m > 31) {
        valid = false;
    }
    uint32_t ellEff = ellMask;
    int32_t ellDims = static_cast<int32_t>(m);
    int32_t numAddAfter = 0;
    if (valid) {
        if (ellMask != 0U && ((ellMask & (ellMask - 1U)) != 0U)) {
            valid = false;
        }
    }
    if (valid) {
        bool ellSeen = false;
        for (int32_t i = 0; i < static_cast<int32_t>(m); ++i) {
            if (ellSeen && (((1U << i) & newMask) != 0U)) {
                numAddAfter += 1;
            }
            if (((1U << i) & ellMask) != 0U) {
                ellSeen = true;
            }
        }
        if (!ellSeen) {
            if (m >= 31) {
                valid = false;
            } else {
                ellEff |= (1U << static_cast<uint32_t>(m));
                ellDims = static_cast<int32_t>(m) + 1;
            }
        }
    }

    uint32_t dBMask = 0U;
    uint32_t dEMask = 0U;
    uint32_t dShrMask = 0U;
    int32_t gather[MAX_FINAL];
    for (int32_t i = 0; i < MAX_FINAL; ++i) {
        gather[i] = -3;
    }
    int32_t gabLen = 0;

    if (valid) {
        int32_t full = 0;
        for (int32_t i = 0; i < ellDims && valid; ++i) {
            if (((1U << i) & ellEff) != 0U) {
                int32_t nextIndex = static_cast<int32_t>(r) - (ellDims - i) + 1 + numAddAfter;
                if (nextIndex > static_cast<int32_t>(r)) {
                    nextIndex = static_cast<int32_t>(r);
                }
                if (nextIndex < full) {
                    nextIndex = full;
                }
                for (; full < nextIndex; ++full) {
                    denseB[full] = 0;
                    denseE[full] = 0;
                    denseS[full] = 1;
                    dBMask |= (1U << full);
                    dEMask |= (1U << full);
                    if (gabLen < MAX_FINAL) {
                        gather[gabLen++] = full;
                    }
                }
            } else if (((1U << i) & newMask) != 0U) {
                if (gabLen < MAX_FINAL) {
                    gather[gabLen++] = -2;
                }
            } else {
                if (full >= r || i >= static_cast<int32_t>(m)) {
                    valid = false;
                    break;
                }
                const int32_t sv = i;
                denseB[full] = beg[sv];
                denseE[full] = endv[sv];
                denseS[full] = str[sv];
                if (((bMask >> sv) & 1U) != 0U) {
                    dBMask |= (1U << full);
                }
                if (((eMask >> sv) & 1U) != 0U) {
                    dEMask |= (1U << full);
                }
                if (((shrMask >> sv) & 1U) != 0U) {
                    dShrMask |= (1U << full);
                    if (gabLen < MAX_FINAL) {
                        gather[gabLen++] = -1;
                    }
                } else {
                    if (gabLen < MAX_FINAL) {
                        gather[gabLen++] = full;
                    }
                }
                full += 1;
            }
        }
        if (valid && full < r) {
            valid = false;
        }
        if (valid && gabLen < r) {
            valid = false;
        }
    }

    // canonical 钳制 + 切片长度
    if (valid) {
        for (int32_t i = 0; i < r; ++i) {
            const int64_t dim = dims[i];
            const int64_t s = denseS[i];
            if (s == 0) {
                valid = false;
                break;
            }
            const bool shr = ((dShrMask >> i) & 1U) != 0U;
            if (shr) {
                if (s <= 0) {
                    valid = false;
                    break;
                }
                const int64_t xf = (denseB[i] < 0) ? (dim + denseB[i]) : denseB[i];
                denseB[i] = xf;
                denseE[i] = xf + 1;
                if (xf < 0 || xf >= dim) {
                    valid = false;
                    break;
                }
                denseCnt[i] = 1;
            } else {
                denseB[i] = CanonValue(denseB[i], false, ((dBMask >> i) & 1U) != 0U, s, dim);
                denseE[i] = CanonValue(denseE[i], true, ((dEMask >> i) & 1U) != 0U, s, dim);
                const int64_t iv = denseE[i] - denseB[i];
                int64_t cntv = 0;
                if (!(iv == 0 || ((iv < 0) != (s < 0)))) {
                    cntv = iv / s + (((iv % s) != 0) ? 1 : 0);
                }
                denseCnt[i] = cntv;
            }
        }
    }

    // 校验 TF final_shape 与 dy 静态 shape 是否一致
    bool shapeMatch = valid;
    if (shapeMatch) {
        int32_t outIdx = 0;
        for (int32_t j = 0; j < gabLen && shapeMatch; ++j) {
            const int32_t g = gather[j];
            if (g == -1) {
                continue;
            }
            const int64_t dv = (g == -2) ? 1 : denseCnt[g];
            if (outIdx >= 8 || t->dyDims[outIdx] != dv) {
                shapeMatch = false;
                break;
            }
            outIdx += 1;
        }
        if (outIdx != static_cast<int32_t>(t->dyRank)) {
            shapeMatch = false;
        }
    }

    const bool tfPath = shapeMatch && (t->specDtypeSame != 0);
    if (!tfPath) {
        // ---------- Path B：reference.py numpy 回退语义 ----------
        bool validB = (m >= r);
        for (int32_t i = 0; i < MAX_AXES; ++i) {
            denseB[i] = 0;
            denseE[i] = 0;
            denseS[i] = 1;
            denseCnt[i] = 0;
        }
        for (int32_t i = 0; i < r && validB; ++i) {
            const int64_t dim = dims[i];
            const bool shr = ((shrMask >> i) & 1U) != 0U;
            if (shr) {
                int64_t bb = beg[i];
                if (bb < 0) {
                    bb += dim;
                }
                if (bb < 0 || bb >= dim) {
                    validB = false;
                    break;
                }
                denseB[i] = bb;
                denseS[i] = 1;
                denseCnt[i] = 1;
            } else {
                int64_t bb = (((bMask >> i) & 1U) != 0U) ? 0 : beg[i];
                int64_t ee = (((eMask >> i) & 1U) != 0U) ? dim : endv[i];
                const int64_t ss = str[i];
                if (ss == 0) {
                    validB = false;
                    break;
                }
                if (bb < 0) {
                    bb += dim;
                }
                if (ee < 0) {
                    ee += dim;
                }
                if (ss > 0) {
                    if (bb < 0) bb = 0;
                    if (bb > dim) bb = dim;
                    if (ee < 0) ee = 0;
                    if (ee > dim) ee = dim;
                } else {
                    if (bb < -1) bb = -1;
                    if (bb > dim - 1) bb = dim - 1;
                    if (ee < -1) ee = -1;
                    if (ee > dim - 1) ee = dim - 1;
                }
                int64_t cntv = 0;
                if (ss > 0) {
                    if (ee > bb) {
                        cntv = (ee - bb + ss - 1) / ss;
                    }
                } else {
                    const int64_t h = -ss;
                    if (bb > ee) {
                        cntv = (bb - ee + h - 1) / h;
                    }
                }
                denseB[i] = bb;
                denseS[i] = ss;
                denseCnt[i] = cntv;
            }
        }
        if (!validB) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            return;
        }
    }
    // 清零写回完成后再散射（同一 GM 区域先写 0 后写有效值，必须保证顺序）
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    Scatter(denseB, denseS, denseCnt, yStride, static_cast<int32_t>(r), yNumel);
}

} // namespace NsStridedSliceGrad
#endif // STRIDEDSLICEGRAD_H
