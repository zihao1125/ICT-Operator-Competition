/*!
 * \file pad_v3_grad.h
 * \brief PadV3Grad 算子 kernel 类定义（v2：标量热路径优化 + constant 快速路径）
 *
 * 与 v1 语义完全一致（见 samples/reference.py）：
 *   mode=constant：y[i] = x[i + front]（中心裁剪），实现为按行的 DMA 拷贝（可合并连续行）；
 *   其他模式：每维映射 idx_d(p) 按周期折叠，y[i] = Σ_{p: idx(p)=i} x[p]。
 *
 * v2 相对 v1 的改动（只改性能，不改数值语义）：
 *   1. constant 模式不再逐元素标量扫描 x，而是按行做 GM→UB→GM 的 DMA 拷贝并合并连续行；
 *   2. 非 constant 模式：
 *      - 坐标映射改为“增量状态机”（bounce/circular/edge），消除热循环中的 64 位取模；
 *      - 进位里程表拆成“内维逐元素增量 + 外维按行推进”，每行只走一次外维；
 *      - 越界检查合并为一次无符号比较；dtype 分支用 if constexpr 在编译期展开；
 *      - fp16→fp32 改为无循环的快速转换（次正规数/inf 走稀有分支）；
 *      - 多核：按 y 的 ACC_CAP 分块（tile）切分，各核处理互不相交的 tile，写出互不冲突。
 */
#ifndef PADV3GRAD_H
#define PADV3GRAD_H
#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pad_v3_grad_tiling_data.h"
#include "pad_v3_grad_tiling_key.h"
namespace NsPadV3Grad {
using namespace AscendC;
constexpr int32_t ACC_CAP = 8192;        // y 累加器容量（fp32 96KB）
constexpr int32_t X_TILE_BYTES = 32768;   // x 读入 / y 写出分块字节数
constexpr int32_t MAX_RANK = 8;
constexpr int32_t PAD_BUF_BYTES = 256;    // 最多 2*8 个 int64 = 128B
/* fp16 bits -> fp32：常规数路径 5 条整数指令；次正规数/0/inf 走稀有分支 */
__aicore__ inline float HalfBitsToFloat(uint16_t h)
{
    const uint32_t u = static_cast<uint32_t>(h);
    const uint32_t sign = (u & 0x8000U) << 16;
    const uint32_t exp = (u >> 10) & 0x1FU;
    const uint32_t man = u & 0x3FFU;
    uint32_t bits = sign | ((exp + 112U) << 23) | (man << 13);
    if (exp == 0U) {
        if (man == 0U) {
            bits = sign;
        } else {
            const int32_t manI = static_cast<int32_t>(man);
            const float f = static_cast<float>(manI) * 5.9604644775390625e-8f;  // 2^-24
            union { uint32_t u; float f; } cv;
            cv.f = (sign != 0U) ? -f : f;
            bits = cv.u;
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (man << 13);
    }
    union { uint32_t u; float f; } cv;
    cv.u = bits;
    return cv.f;
}
/* IEEE float32 -> float16，就近取偶，与 numpy/torch 的 astype(float16) 一致 */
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
template <typename T>
__aicore__ inline float LoadAsFloat(__ubuf__ T* p, int32_t idx)
{
    if constexpr (std::is_same<T, float>::value) {
        return p[idx];
    } else if constexpr (std::is_same<T, half>::value) {
        return HalfBitsToFloat(reinterpret_cast<__ubuf__ uint16_t*>(p)[idx]);
    } else {
        return Bf16BitsToFloat(reinterpret_cast<__ubuf__ uint16_t*>(p)[idx]);
    }
}
template <typename T>
class PadV3Grad {
public:
    __aicore__ inline PadV3Grad() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y,
                                const PadV3GradTilingData* tilingData);
    __aicore__ inline void Process();
private:
    __aicore__ inline void LoadPaddings();
    __aicore__ inline int64_t ModPos(int64_t a, int64_t p) const;
    __aicore__ inline int64_t InitMapM(int32_t d, int32_t& dir) const;
    __aicore__ inline int64_t StepMapD(int32_t d, int64_t coord, int64_t oldm, int32_t& dir) const;
    __aicore__ inline void CopyConstant();
    __aicore__ inline void AdvanceOuter(int32_t r, int64_t& destBase, int64_t* coord, int64_t* mapv,
                                        int32_t* dirs) const;
    template <int32_t MODE>
    __aicore__ inline void ScatterTile(int64_t tileStart, int32_t tileLen, bool firstChunkReady);
    __aicore__ inline void WriteTile(int64_t tileStart, int32_t tileLen);
    TPipe pipe_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> padBuf_;
    TBuf<TPosition::VECCALC> xfBuf_;   // half/bf16 输入向量 Cast 成 fp32 的临时缓冲（32KB）
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<int32_t> padGm_;
    const PadV3GradTilingData* t_ = nullptr;
    int64_t front_[MAX_RANK];
    int64_t back_[MAX_RANK];
    int64_t yStride_[MAX_RANK];
    __ubuf__ float* acc_ = nullptr;
    bool ready_ = false;
    bool xPrefetched_ = false;
};
template <typename T>
__aicore__ inline void PadV3Grad<T>::Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y,
                                          const PadV3GradTilingData* tilingData)
{
    t_ = tilingData;
    if (tilingData == nullptr) {
        return;
    }
    const int64_t rank = t_->rank;
    if (rank <= 0 || rank > MAX_RANK) {
        return;
    }
    const int64_t xNumel = (t_->xNumel > 0) ? t_->xNumel : 1;
    const int64_t yNumel = (t_->yNumel > 0) ? t_->yNumel : 1;
    const int64_t padWords = (t_->padsIs64 != 0) ? (rank * 4) : (rank * 2);
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint64_t>(xNumel));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint64_t>(yNumel));
    padGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(paddings), static_cast<uint64_t>(padWords));
    pipe_.InitBuffer(accBuf_, static_cast<uint32_t>(ACC_CAP) * 4U);
    pipe_.InitBuffer(xBuf_, static_cast<uint32_t>(X_TILE_BYTES));
    pipe_.InitBuffer(padBuf_, static_cast<uint32_t>(PAD_BUF_BYTES));
    pipe_.InitBuffer(xfBuf_, static_cast<uint32_t>(X_TILE_BYTES));
    acc_ = reinterpret_cast<__ubuf__ float*>(accBuf_.Get<float>().GetPhyAddr());
    ready_ = true;
}
template <typename T>
__aicore__ inline void PadV3Grad<T>::LoadPaddings()
{
    const int32_t r = static_cast<int32_t>(t_->rank);
    const bool is64 = (t_->padsIs64 != 0);
    const uint32_t bytes = static_cast<uint32_t>(2 * r * (is64 ? 8 : 4));
    LocalTensor<int32_t> pb = padBuf_.Get<int32_t>();
    DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> pad{};
    DataCopyPad(pb, padGm_[0], cp, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    // 非 constant 模式：与 paddings 并行把 x 的首个分块搬入 UB，省去一次串行 DMA 往返
    xPrefetched_ = false;
    if (static_cast<int32_t>(t_->mode) != 0 && t_->xNumel > 0) {
        int32_t xChunk = X_TILE_BYTES / static_cast<int32_t>(sizeof(T));
        if constexpr (!std::is_same<T, float>::value) {
            if (xChunk > 8192) {
                xChunk = 8192;   // fp32 临时缓冲 32KB = 8192 floats
            }
        }
        if (xChunk < 1) {
            xChunk = 1;
        }
        const int64_t xNumel = t_->xNumel;
        const int32_t cnt = static_cast<int32_t>((xNumel < xChunk) ? xNumel : xChunk);
        LocalTensor<T> xb = xBuf_.Get<T>();
        DataCopyExtParams cpIn{1U, static_cast<uint32_t>(cnt * static_cast<int32_t>(sizeof(T))), 0U, 0U, 0U};
        DataCopyPadExtParams<T> padIn{};
        DataCopyPad(xb, xGm_[0], cpIn, padIn);
        if constexpr (std::is_same<T, float>::value) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        } else {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        xPrefetched_ = true;
    }
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ int32_t* p = reinterpret_cast<__ubuf__ int32_t*>(pb.GetPhyAddr());
    int64_t flat[16];
    for (int32_t i = 0; i < 2 * r; ++i) {
        if (is64) {
            const uint32_t lo = static_cast<uint32_t>(p[2 * i]);
            const uint32_t hi = static_cast<uint32_t>(p[2 * i + 1]);
            flat[i] = static_cast<int64_t>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
        } else {
            flat[i] = static_cast<int64_t>(p[i]);
        }
    }
    for (int32_t d = 0; d < r; ++d) {
        if (t_->padsContig != 0) {
            front_[d] = flat[2 * d];
            back_[d] = flat[2 * d + 1];
        } else {
            front_[d] = flat[d];
            back_[d] = flat[r + d];
        }
    }
}
template <typename T>
__aicore__ inline int64_t PadV3Grad<T>::ModPos(int64_t a, int64_t p) const
{
    int64_t k = a % p;
    if (k < 0) {
        k += p;
    }
    return k;
}
/* p = 0 处的映射坐标与方向（仅初始化 / 外维回绕时调用，可承受取模） */
template <typename T>
__aicore__ inline int64_t PadV3Grad<T>::InitMapM(int32_t d, int32_t& dir) const
{
    const int64_t yd = t_->yDims[d];
    const int64_t j = -front_[d];
    const int32_t mode = static_cast<int32_t>(t_->mode);
    dir = 0;
    if (mode == 1) {  // edge / replicate
        if (j < 0) {
            return 0;
        }
        if (j >= yd) {
            return yd - 1;
        }
        return j;
    }
    if (yd <= 1) {
        return 0;
    }
    if (mode == 2) {  // reflect
        const int64_t P = 2 * (yd - 1);
        const int64_t k = ModPos(j, P);
        dir = (k < yd - 1) ? 1 : -1;
        return (k < yd) ? k : (P - k);
    }
    if (mode == 3) {  // symmetric
        const int64_t P = 2 * yd;
        const int64_t k = ModPos(j, P);
        dir = (k < yd) ? 1 : -1;
        return (k < yd) ? k : (P - 1 - k);
    }
    dir = 1;  // circular
    return ModPos(j, yd);
}
/* 某一维坐标 +1（未回绕）后的映射坐标：增量更新，无取模 */
template <typename T>
__aicore__ inline int64_t PadV3Grad<T>::StepMapD(int32_t d, int64_t coord, int64_t oldm, int32_t& dir) const
{
    const int64_t yd = t_->yDims[d];
    const int32_t mode = static_cast<int32_t>(t_->mode);
    if (mode == 1) {
        const int64_t j = coord - front_[d];
        if (j < 0) {
            return 0;
        }
        if (j >= yd) {
            return yd - 1;
        }
        return j;
    }
    if (mode == 4) {
        const int64_t nm = oldm + 1;
        return (nm >= yd) ? 0 : nm;
    }
    // reflect / symmetric：在 [0, yd) 上往返弹跳
    //   reflect：不重复端点，到边界直接折返并前进（flip & step）
    //   symmetric：重复端点，到边界原地折返（flip & stay）
    int64_t nm = oldm + dir;
    if (nm < 0 || nm >= yd) {
        dir = -dir;
        nm = (mode == 2) ? (oldm + dir) : oldm;
    }
    return nm;
}
/* ---------------- constant 模式：y = x 中心裁剪，按行 DMA 拷贝 ---------------- */
template <typename T>
__aicore__ inline void PadV3Grad<T>::CopyConstant()
{
    const int32_t r = static_cast<int32_t>(t_->rank);
    const int64_t yLast = t_->yDims[r - 1];
    if (yLast <= 0) {
        return;
    }
    if (t_->yNumel % yLast != 0) {
        return;
    }
    const int64_t rows = t_->yNumel / yLast;
    const int64_t blk = static_cast<int64_t>(GetBlockIdx());
    const int64_t bnum = static_cast<int64_t>(GetBlockNum());
    int64_t r0 = 0;
    int64_t r1 = rows;
    if (bnum > 1) {
        r0 = (rows * blk) / bnum;
        r1 = (rows * (blk + 1)) / bnum;
    }
    if (r0 >= r1) {
        return;
    }

    int64_t xStride[MAX_RANK];
    xStride[r - 1] = 1;
    for (int32_t d = r - 2; d >= 0; --d) {
        xStride[d] = xStride[d + 1] * t_->xDims[d + 1];
    }
    int64_t coord[MAX_RANK];
    for (int32_t d = 0; d < MAX_RANK; ++d) {
        coord[d] = 0;
    }
    // 起始行 r0 分解为外维多维坐标（行主序）
    int64_t rr = r0;
    for (int32_t d = r - 2; d >= 0; --d) {
        coord[d] = rr % t_->yDims[d];
        rr /= t_->yDims[d];
    }
    int64_t xRow = front_[r - 1];
    for (int32_t d = 0; d < r - 1; ++d) {
        xRow += (front_[d] + coord[d]) * xStride[d];
    }

    const int32_t dbytes = static_cast<int32_t>(sizeof(T));
    int32_t chunk = X_TILE_BYTES / dbytes;
    if (chunk < 1) {
        chunk = 1;
    }

    int64_t runX = xRow;
    int64_t runY = r0 * yLast;
    int64_t runLen = yLast;
    LocalTensor<T> ub = xBuf_.Get<T>();

    for (int64_t k = r0 + 1; k < r1; ++k) {
        // 外维里程表 +1（内维在 y 行内已走完）
        int64_t nxt = xRow;
        for (int32_t d = r - 2; d >= 0; --d) {
            coord[d] += 1;
            if (coord[d] < t_->yDims[d]) {
                nxt += xStride[d];
                break;
            }
            coord[d] = 0;
            nxt -= (t_->yDims[d] - 1) * xStride[d];
        }
        // 当前行与上一连续段的 x 起点相接 → 合并为一次连续 DMA
        if (nxt == runX + runLen) {
            runLen += yLast;
            xRow = nxt;
            continue;
        }
        // flush 当前连续段
        for (int64_t off = 0; off < runLen; off += chunk) {
            const int64_t rem = runLen - off;
            const uint32_t cnt = static_cast<uint32_t>((rem < chunk) ? rem : chunk);
            DataCopyExtParams cpin{1U, cnt * static_cast<uint32_t>(dbytes), 0U, 0U, 0U};
            DataCopyPadExtParams<T> pad{};
            DataCopyPad(ub, xGm_[runX + off], cpin, pad);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyExtParams cpout{1U, cnt * static_cast<uint32_t>(dbytes), 0U, 0U, 0U};
            DataCopyPad(yGm_[runY + off], ub, cpout);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        xRow = nxt;
        runX = xRow;
        runY = k * yLast;
        runLen = yLast;
    }
    // flush 最后一段
    for (int64_t off = 0; off < runLen; off += chunk) {
        const int64_t rem = runLen - off;
        const uint32_t cnt = static_cast<uint32_t>((rem < chunk) ? rem : chunk);
        DataCopyExtParams cpin{1U, cnt * static_cast<uint32_t>(dbytes), 0U, 0U, 0U};
        DataCopyPadExtParams<T> pad{};
        DataCopyPad(ub, xGm_[runX + off], cpin, pad);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyExtParams cpout{1U, cnt * static_cast<uint32_t>(dbytes), 0U, 0U, 0U};
        DataCopyPad(yGm_[runY + off], ub, cpout);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

/* ---------------- 非 constant 模式：单个 tile 的 x 扫描累加 ---------------- */
template <typename T>
__aicore__ inline void PadV3Grad<T>::AdvanceOuter(int32_t r, int64_t& destBase, int64_t* coord, int64_t* mapv,
                                                  int32_t* dirs) const
{
    for (int32_t d = r - 2; d >= 0; --d) {
        coord[d] += 1;
        int64_t nm;
        if (coord[d] < t_->xDims[d]) {
            nm = StepMapD(d, coord[d], mapv[d], dirs[d]);
        } else {
            coord[d] = 0;
            int32_t dd = 0;
            nm = InitMapM(d, dd);
            dirs[d] = dd;
        }
        if (nm != mapv[d]) {
            destBase += (nm - mapv[d]) * yStride_[d];
            mapv[d] = nm;
        }
        if (coord[d] != 0) {
            break;
        }
    }
}
template <typename T>
template <int32_t MODE>
__aicore__ inline void PadV3Grad<T>::ScatterTile(int64_t tileStart, int32_t tileLen, bool firstChunkReady)
{
    const int32_t r = static_cast<int32_t>(t_->rank);
    const int32_t di = r - 1;
    const int64_t xLast = t_->xDims[di];
    const int64_t yLast = t_->yDims[di];
    const int64_t frontI = front_[di];
    const uint64_t tileLenU = static_cast<uint64_t>(tileLen);
    // 1) 清零本 tile 的累加器（向量 Duplicate 替代标量循环）
    LocalTensor<float> accLoc = accBuf_.Get<float>();
    Duplicate(accLoc, 0.0f, tileLen);
    // 2) 初始化外维里程表状态（0..r-2）与内维映射状态（r-1）
    int64_t coord[MAX_RANK];
    int64_t mapv[MAX_RANK];
    int32_t dirs[MAX_RANK];
    int64_t destBase = 0;
    for (int32_t d = 0; d < r - 1; ++d) {
        coord[d] = 0;
        int32_t dd = 0;
        mapv[d] = InitMapM(d, dd);
        dirs[d] = dd;
        destBase += mapv[d] * yStride_[d];
    }
    int32_t dirStartI = 0;
    const int64_t mStartI = InitMapM(di, dirStartI);
    int64_t mI = mStartI;
    int32_t dirI = dirStartI;
    int64_t rawI = -frontI;  // 仅 MODE==1（edge）使用
    int64_t baseMinusTile = destBase - tileStart;
    int64_t remRow = xLast;
    // 本 x 行映射到的 y 行区间 [destBase, destBase+yLast) 是否与当前 tile 相交；不相交则整行跳过
    bool rowActive = (baseMinusTile < static_cast<int64_t>(tileLen)) && (baseMinusTile + yLast > 0);
    // 整行都落在当前 tile 内 → 可用无分支的分区间快路径（行内散射位置恒在 [0,tileLen)）
    bool rowFullyIn = (baseMinusTile >= 0) && (baseMinusTile + yLast <= static_cast<int64_t>(tileLen));
    // 分区间公式要求 pad 不超过一维长度（reflect <= yd-1，symmetric <= yd），否则退回通用状态机
    const int64_t backI0 = xLast - frontI - yLast;
    bool padOk = true;
    if constexpr (MODE == 2) {
        padOk = (frontI <= yLast - 1) && (backI0 <= yLast - 1);
    } else if constexpr (MODE == 3) {
        padOk = (frontI <= yLast) && (backI0 <= yLast);
    }
    // 3) 分块读 x，逐元素散射累加（仅处理与 tile 相交的 x 行）
    const int32_t dbytes = static_cast<int32_t>(sizeof(T));
    int32_t xChunk = X_TILE_BYTES / dbytes;
    if constexpr (!std::is_same<T, float>::value) {
        if (xChunk > 8192) {
            xChunk = 8192;   // fp32 临时缓冲 32KB = 8192 floats
        }
    }
    if (xChunk < 1) {
        xChunk = 1;
    }
    const int64_t xNumel = t_->xNumel;
    __ubuf__ float* accp = acc_;
    LocalTensor<T> xb = xBuf_.Get<T>();
    LocalTensor<float> xfLoc = xfBuf_.Get<float>();
    __ubuf__ float* xfp = reinterpret_cast<__ubuf__ float*>(xfLoc.GetPhyAddr());
    // 首块已在 LoadPaddings 中预取（或由本函数发起）；细粒度事件同步替代 PIPE_ALL 停顿
    if (!firstChunkReady) {
        const int32_t cnt0 = static_cast<int32_t>((xNumel < xChunk) ? xNumel : xChunk);
        DataCopyExtParams cpIn0{1U, static_cast<uint32_t>(cnt0 * dbytes), 0U, 0U, 0U};
        DataCopyPadExtParams<T> padIn0{};
        DataCopyPad(xb, xGm_[0], cpIn0, padIn0);
        if constexpr (std::is_same<T, float>::value) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        } else {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
    }
    if constexpr (std::is_same<T, float>::value) {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);   // 等 Duplicate 清零完成
    } else {
        // half/bf16 -> fp32 向量无损转换（1 条 Cast 指令替代逐元素标量解码）
        const int32_t cnt0 = static_cast<int32_t>((xNumel < xChunk) ? xNumel : xChunk);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(xfLoc, xb, RoundMode::CAST_NONE, cnt0);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    for (int64_t cs = 0; cs < xNumel; cs += xChunk) {
        const int64_t rem = xNumel - cs;
        const int32_t cnt = static_cast<int32_t>((rem < xChunk) ? rem : xChunk);
        if (cs > 0) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            DataCopyExtParams cpIn{1U, static_cast<uint32_t>(cnt * dbytes), 0U, 0U, 0U};
            DataCopyPadExtParams<T> pad{};
            DataCopyPad(xb, xGm_[cs], cpIn, pad);
            if constexpr (std::is_same<T, float>::value) {
                SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
            } else {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(xfLoc, xb, RoundMode::CAST_NONE, cnt);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }
        }
        __ubuf__ T* xp = reinterpret_cast<__ubuf__ T*>(xb.GetPhyAddr());
        (void)xp;
        int32_t j = 0;
        while (j < cnt) {
            if (!rowActive) {
                // 本行不落在当前 tile：整行跳过（可跨块），只推进状态
                const int32_t leftInChunk = cnt - j;
                const int32_t skip = (remRow < static_cast<int64_t>(leftInChunk)) ? static_cast<int32_t>(remRow) : leftInChunk;
                j += skip;
                remRow -= skip;
                if (remRow <= 0) {
                    remRow = xLast;
                    mI = mStartI;
                    dirI = dirStartI;
                    rawI = -frontI;
                    AdvanceOuter(r, destBase, coord, mapv, dirs);
                    baseMinusTile = destBase - tileStart;
                    rowActive = (baseMinusTile < static_cast<int64_t>(tileLen)) && (baseMinusTile + yLast > 0);
                    rowFullyIn = (baseMinusTile >= 0) && (baseMinusTile + yLast <= static_cast<int64_t>(tileLen));
                }
                continue;
            }
            if (rowFullyIn && padOk && remRow == xLast && static_cast<int64_t>(j) + xLast <= static_cast<int64_t>(cnt)) {
                // ---- 快路径：整行在 tile 内且整行在当前 chunk 内，按映射分区间无分支散射 ----
                const int32_t jb = j;
                __ubuf__ float* xsrc;
                if constexpr (std::is_same<T, float>::value) {
                    xsrc = reinterpret_cast<__ubuf__ float*>(xp);
                } else {
                    xsrc = xfp;
                }
                if constexpr (MODE == 1) {
                    for (int32_t c = 0; c < frontI; ++c) {
                        accp[baseMinusTile] += xsrc[jb + c];
                    }
                    for (int64_t c = 0; c < yLast; ++c) {
                        accp[baseMinusTile + c] += xsrc[jb + frontI + c];
                    }
                    for (int64_t c = frontI + yLast; c < xLast; ++c) {
                        accp[baseMinusTile + yLast - 1] += xsrc[jb + c];
                    }
                } else if constexpr (MODE == 2) {
                    for (int32_t c = 0; c < frontI; ++c) {
                        accp[baseMinusTile + (frontI - c)] += xsrc[jb + c];
                    }
                    for (int64_t c = 0; c < yLast; ++c) {
                        accp[baseMinusTile + c] += xsrc[jb + frontI + c];
                    }
                    for (int64_t c = frontI + yLast; c < xLast; ++c) {
                        accp[baseMinusTile + (2 * (yLast - 1) - (c - frontI))] += xsrc[jb + c];
                    }
                } else if constexpr (MODE == 3) {
                    for (int32_t c = 0; c < frontI; ++c) {
                        accp[baseMinusTile + (frontI - 1 - c)] += xsrc[jb + c];
                    }
                    for (int64_t c = 0; c < yLast; ++c) {
                        accp[baseMinusTile + c] += xsrc[jb + frontI + c];
                    }
                    for (int64_t c = frontI + yLast; c < xLast; ++c) {
                        accp[baseMinusTile + (yLast - 1 - (c - frontI - yLast))] += xsrc[jb + c];
                    }
                } else {
                    int64_t m = mStartI;
                    for (int64_t c = 0; c < xLast; ++c) {
                        accp[baseMinusTile + m] += xsrc[jb + c];
                        ++m;
                        if (m >= yLast) {
                            m = 0;
                        }
                    }
                }
                j += static_cast<int32_t>(xLast);
                remRow = xLast;
                mI = mStartI;
                dirI = dirStartI;
                rawI = -frontI;
                AdvanceOuter(r, destBase, coord, mapv, dirs);
                baseMinusTile = destBase - tileStart;
                rowActive = (baseMinusTile < static_cast<int64_t>(tileLen)) && (baseMinusTile + yLast > 0);
                rowFullyIn = (baseMinusTile >= 0) && (baseMinusTile + yLast <= static_cast<int64_t>(tileLen));
                continue;
            }
            float v;
            if constexpr (std::is_same<T, float>::value) {
                v = xp[j];
            } else {
                v = xfp[j];
            }
            const int64_t off = baseMinusTile + mI;
            if (static_cast<uint64_t>(off) < tileLenU) {
                accp[off] += v;
            }
            ++j;
            --remRow;
            if (remRow > 0) {
                if constexpr (MODE == 1) {
                    ++rawI;
                    mI = (rawI < 0) ? 0 : ((rawI >= yLast) ? (yLast - 1) : rawI);
                } else if constexpr (MODE == 4) {
                    const int64_t nm = mI + 1;
                    mI = (nm >= yLast) ? 0 : nm;
                } else {
                    int64_t nm = mI + dirI;
                    if (nm < 0 || nm >= yLast) {
                        dirI = -dirI;
                        nm = (MODE == 2) ? (mI + dirI) : mI;
                    }
                    mI = nm;
                }
            } else {
                // 内维行结束：复位内维状态，推进外维里程表
                remRow = xLast;
                mI = mStartI;
                dirI = dirStartI;
                rawI = -frontI;
                AdvanceOuter(r, destBase, coord, mapv, dirs);
                baseMinusTile = destBase - tileStart;
                rowActive = (baseMinusTile < static_cast<int64_t>(tileLen)) && (baseMinusTile + yLast > 0);
                rowFullyIn = (baseMinusTile >= 0) && (baseMinusTile + yLast <= static_cast<int64_t>(tileLen));
            }
        }
    }
}
template <typename T>
__aicore__ inline void PadV3Grad<T>::WriteTile(int64_t tileStart, int32_t tileLen)
{
    LocalTensor<float> accLoc = accBuf_.Get<float>();
    if constexpr (std::is_same<T, float>::value) {
        // float：acc_ 本身就是 UB 中连续的 fp32 结果，直接整块 DMA 写出
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);  // 标量累加写入 UB 完成后再交给 MTE3
        DataCopyExtParams cpOut{1U, static_cast<uint32_t>(static_cast<int64_t>(tileLen) * 4), 0U, 0U, 0U};
        DataCopyPad(yGm_[tileStart], accLoc, cpOut);
        return;
    } else {
        // half / bf16：向量 Cast 成目标类型后整块 DMA 写出（替代逐元素标量转换循环）
        LocalTensor<T> ob = xBuf_.Get<T>();
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);  // 标量累加写入 UB 完成后再交给向量单元
        Cast(ob, accLoc, RoundMode::CAST_NONE, tileLen);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);  // Cast 完成后再交给 MTE3
        DataCopyExtParams cpOut{1U, static_cast<uint32_t>(static_cast<int64_t>(tileLen) * static_cast<int32_t>(sizeof(T))), 0U, 0U, 0U};
        DataCopyPad(yGm_[tileStart], ob, cpOut);
        return;
    }
}
template <typename T>
__aicore__ inline void PadV3Grad<T>::Process()
{
    if (!ready_ || t_ == nullptr) {
        return;
    }
    if (t_->rank <= 0 || t_->rank > MAX_RANK) {
        return;
    }
    if (t_->yNumel <= 0 || t_->xNumel <= 0) {
        return;
    }
    LoadPaddings();
    const int32_t r = static_cast<int32_t>(t_->rank);
    yStride_[r - 1] = 1;
    for (int32_t d = r - 2; d >= 0; --d) {
        yStride_[d] = yStride_[d + 1] * t_->yDims[d + 1];
    }
    const int32_t mode = static_cast<int32_t>(t_->mode);
    if (mode == 0) {
        CopyConstant();
        return;
    }
    // 按 y 线性分块（tile）：各核分到的 tile 尽量小且负载均衡（tile = yNumel / (bnum * k)），
    // 配合 ScatterTile 的行级跳过，每核只处理本 tile 覆盖的 x 行。
    const int64_t blk = static_cast<int64_t>(GetBlockIdx());
    const int64_t bnum = static_cast<int64_t>(GetBlockNum());
    const int64_t yNumel = t_->yNumel;
    const int64_t kPerCore = (yNumel + bnum * ACC_CAP - 1) / (bnum * ACC_CAP);
    const int64_t numTiles = bnum * kPerCore;
    bool first = true;
    for (int64_t t = blk; t < numTiles; t += bnum) {
        // 边界按比例均分：numTiles <= yNumel，故每个 tile 非空（避免有空核提前退出、留下未消费的预取事件）
        const int64_t tileStart = (yNumel * t) / numTiles;
        const int64_t tileEnd = (yNumel * (t + 1)) / numTiles;
        const int32_t tileLen = static_cast<int32_t>(tileEnd - tileStart);
        if (tileLen <= 0) {
            continue;
        }
        if (mode == 1) {
            ScatterTile<1>(tileStart, tileLen, first && xPrefetched_);
        } else if (mode == 2) {
            ScatterTile<2>(tileStart, tileLen, first && xPrefetched_);
        } else if (mode == 3) {
            ScatterTile<3>(tileStart, tileLen, first && xPrefetched_);
        } else {
            ScatterTile<4>(tileStart, tileLen, first && xPrefetched_);
        }
        WriteTile(tileStart, tileLen);
        if (t + bnum < numTiles) {
            PipeBarrier<PIPE_ALL>();  // 下一 tile 复用 accBuf/xBuf，等本次搬出完成
        }
        first = false;
    }
}
} // namespace NsPadV3Grad
#endif // PADV3GRAD_H
