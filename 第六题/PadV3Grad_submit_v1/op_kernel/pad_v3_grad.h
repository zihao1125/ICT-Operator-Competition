/*!
 * \file pad_v3_grad.h
 * \brief PadV3Grad 算子 kernel 类定义
 *
 * 纯标量实现（只用 DataCopyPad 搬运，避免依赖向量 Cast/Div 在该 CANN 版本的实现差异）：
 *   1. 从 GM 读 paddings（int32/int64），按 paddings_contiguous 拆成每维 (front, back)；
 *   2. 对 x 的每个元素（保序里程表遍历各维坐标，无需除法）：
 *        - constant：坐标落在 [front, front+Y) 内才累加到 y[coord-front]；
 *        - edge/replicate/reflect/symmetric/circular：按周期折叠得到原坐标 m_d，
 *          累加到 y[Σ m_d * yStride_d]（y 以 fp32 累加，最后一次性转回 T）；
 *   3. 若 y 元素数超过 UB 累加器容量（ACC_CAP = 24576 个 fp32），按 y 线性分块多遍扫描 x。
 *   4. 单核（blockDim = 1）、AIV-only。
 */

#ifndef PADV3GRAD_H
#define PADV3GRAD_H

#include <cstdint>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pad_v3_grad_tiling_data.h"
#include "pad_v3_grad_tiling_key.h"

namespace NsPadV3Grad {

using namespace AscendC;

constexpr int32_t ACC_CAP = 24576;        // y 累加器容量（fp32 96KB）
constexpr int32_t X_TILE_BYTES = 32768;   // x 读入 / y 写出分块字节数
constexpr int32_t MAX_RANK = 8;
constexpr int32_t PAD_BUF_BYTES = 256;    // 最多 2*8 个 int64 = 128B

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
            return static_cast<uint16_t>(sign | 0x7E00U | (man >> 13 > 0 ? 0U : 0U));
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
class PadV3Grad {
public:
    __aicore__ inline PadV3Grad() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y,
                                const PadV3GradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadPaddings();
    __aicore__ inline int64_t MapCoord(int64_t p, int32_t d) const;
    __aicore__ inline void ScatterPass(int64_t tileStart, int32_t tileLen);
    __aicore__ inline void WriteTile(int64_t tileStart, int32_t tileLen);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> padBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<int32_t> padGm_;

    const PadV3GradTilingData* t_ = nullptr;
    int64_t front_[MAX_RANK];
    int64_t back_[MAX_RANK];
    int64_t yStride_[MAX_RANK];
    __ubuf__ float* acc_ = nullptr;
    bool ready_ = false;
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
    PipeBarrier<PIPE_ALL>();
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
__aicore__ inline int64_t PadV3Grad<T>::MapCoord(int64_t p, int32_t d) const
{
    const int64_t yd = t_->yDims[d];
    const int64_t j = p - front_[d];
    const int64_t mode = t_->mode;
    if (mode == 0) {
        return (j >= 0 && j < yd) ? j : -1;
    }
    if (mode == 1) {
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
    if (mode == 2) {
        const int64_t P = 2 * (yd - 1);
        int64_t k = j % P;
        if (k < 0) {
            k += P;
        }
        return (k < yd) ? k : (P - k);
    }
    if (mode == 3) {
        const int64_t P = 2 * yd;
        int64_t k = j % P;
        if (k < 0) {
            k += P;
        }
        return (k < yd) ? k : (P - 1 - k);
    }
    int64_t k = j % yd;
    if (k < 0) {
        k += yd;
    }
    return k;
}

template <typename T>
__aicore__ inline void PadV3Grad<T>::ScatterPass(int64_t tileStart, int32_t tileLen)
{
    const int32_t r = static_cast<int32_t>(t_->rank);
    const int32_t dbytes = static_cast<int32_t>(sizeof(T));
    int32_t xChunk = X_TILE_BYTES / dbytes;
    if (xChunk < 1) {
        xChunk = 1;
    }
    for (int32_t i = 0; i < tileLen; ++i) {
        acc_[i] = 0.0f;
    }

    int64_t coord[MAX_RANK];
    int64_t curMap[MAX_RANK];
    int32_t invalid = 0;
    int64_t dest = 0;
    for (int32_t d = 0; d < r; ++d) {
        coord[d] = 0;
        const int64_t m = MapCoord(0, d);
        curMap[d] = m;
        if (m < 0) {
            invalid += 1;
        }
        dest += m * yStride_[d];
    }

    const int64_t tileEnd = tileStart + static_cast<int64_t>(tileLen);
    const int64_t xNumel = t_->xNumel;
    const int32_t dt = static_cast<int32_t>(t_->xDtype);
    for (int64_t cs = 0; cs < xNumel; cs += static_cast<int64_t>(xChunk)) {
        const int64_t rem = xNumel - cs;
        const int32_t cnt = static_cast<int32_t>((rem < static_cast<int64_t>(xChunk)) ? rem
                                                                                      : static_cast<int64_t>(xChunk));
        LocalTensor<T> xb = xBuf_.Get<T>();
        DataCopyExtParams cpIn{1U, static_cast<uint32_t>(static_cast<int64_t>(cnt) * dbytes), 0U, 0U, 0U};
        DataCopyPadExtParams<T> pad{};
        DataCopyPad(xb, xGm_[cs], cpIn, pad);
        PipeBarrier<PIPE_ALL>();
        __ubuf__ float* xf = reinterpret_cast<__ubuf__ float*>(xb.GetPhyAddr());
        __ubuf__ uint16_t* xu = reinterpret_cast<__ubuf__ uint16_t*>(xb.GetPhyAddr());
        for (int32_t j = 0; j < cnt; ++j) {
            float v = 0.0f;
            if (dt == 1) {
                v = xf[j];
            } else if (dt == 2) {
                v = Bf16BitsToFloat(xu[j]);
            } else {
                v = HalfBitsToFloat(xu[j]);
            }
            if (invalid == 0 && dest >= tileStart && dest < tileEnd) {
                acc_[dest - tileStart] += v;
            }
            int32_t d = r - 1;
            while (d >= 0) {
                const int64_t nc = coord[d] + 1;
                int64_t nm = 0;
                bool wrapped = false;
                if (nc < t_->xDims[d]) {
                    coord[d] = nc;
                    nm = MapCoord(nc, d);
                } else {
                    coord[d] = 0;
                    nm = MapCoord(0, d);
                    wrapped = true;
                }
                if (nm != curMap[d]) {
                    if (curMap[d] < 0) {
                        invalid -= 1;
                    }
                    if (nm < 0) {
                        invalid += 1;
                    }
                    dest += (nm - curMap[d]) * yStride_[d];
                    curMap[d] = nm;
                }
                if (!wrapped) {
                    break;
                }
                d -= 1;
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void PadV3Grad<T>::WriteTile(int64_t tileStart, int32_t tileLen)
{
    const int32_t dbytes = static_cast<int32_t>(sizeof(T));
    int32_t outChunk = X_TILE_BYTES / dbytes;
    if (outChunk < 1) {
        outChunk = 1;
    }
    const int32_t dt = static_cast<int32_t>(t_->xDtype);
    for (int32_t o = 0; o < tileLen; o += outChunk) {
        int32_t ocnt = tileLen - o;
        if (ocnt > outChunk) {
            ocnt = outChunk;
        }
        LocalTensor<T> ob = xBuf_.Get<T>();
        __ubuf__ float* of = reinterpret_cast<__ubuf__ float*>(ob.GetPhyAddr());
        __ubuf__ uint16_t* ou = reinterpret_cast<__ubuf__ uint16_t*>(ob.GetPhyAddr());
        for (int32_t k = 0; k < ocnt; ++k) {
            const float val = acc_[o + k];
            if (dt == 1) {
                of[k] = val;
            } else if (dt == 2) {
                ou[k] = FloatToBf16Bits(val);
            } else {
                ou[k] = FloatToHalfBits(val);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cpOut{1U, static_cast<uint32_t>(static_cast<int64_t>(ocnt) * dbytes), 0U, 0U, 0U};
        DataCopyPad(yGm_[tileStart + o], ob, cpOut);
        PipeBarrier<PIPE_ALL>();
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
    if (t_->yNumel <= 0) {
        return;
    }
    if (t_->xNumel <= 0) {
        return;
    }
    LoadPaddings();
    const int32_t r = static_cast<int32_t>(t_->rank);
    yStride_[r - 1] = 1;
    for (int32_t d = r - 2; d >= 0; --d) {
        yStride_[d] = yStride_[d + 1] * t_->yDims[d + 1];
    }
    for (int64_t tileStart = 0; tileStart < t_->yNumel; tileStart += static_cast<int64_t>(ACC_CAP)) {
        const int64_t rem = t_->yNumel - tileStart;
        const int32_t tileLen = static_cast<int32_t>((rem < static_cast<int64_t>(ACC_CAP)) ? rem
                                                                                          : static_cast<int64_t>(ACC_CAP));
        ScatterPass(tileStart, tileLen);
        WriteTile(tileStart, tileLen);
    }
}

} // namespace NsPadV3Grad
#endif // PADV3GRAD_H
