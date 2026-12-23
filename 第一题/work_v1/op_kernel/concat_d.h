/*!
 * \file concat_d.h
 * \brief ConcatD 算子 kernel 类定义（v1：手动双缓冲事件流水 + 缓存寻址，语义不变）
 *
 * 实现思路（纯数据搬运，无任何数值运算 ⇒ 精度 bit 精确）：
 *   把张量按 concat 轴展平成"行"：
 *     outer       = concat 轴之前所有维度的乘积
 *     innerTail   = concat 轴之后所有维度的乘积
 *     rowBytes[i] = shape[i][axis] * innerTail * dtypeSize          （输入 i 的行字节数）
 *     outRowBytes = Σ rowBytes[i]                                    （输出一行的字节数）
 *   第 i 个输入的第 o 行在输出中的起点 = o * outRowBytes + prefix[i]，
 *   prefix[i] = Σ_{j<i} rowBytes[j]。
 *
 * 多核切分（当前 tiling 固定单核）：
 *   记总字节数 totalBytes = outer * outRowBytes。把 [0, totalBytes) 按核数均分，
 *   每个核只写自己那一段（严格不重叠、不遗漏）。
 *
 * 搬运原语：
 *   常规情况把同一输入的连续若干行合成一次 DMA（blockCount = rows，
 *   blockLen = rowBytes，dstStride = outRowBytes - rowBytes）；
 *   行字节数超过 UB 时按 tileBytes 切段。
 *   源/目的地址与长度均 32B 对齐时走 DataCopy（最快），否则走 DataCopyPad。
 *
 * v1 改动（仅调度/开销，不改变搬运的字节与顺序）：
 *   - 用 2 个静态 TBuf + 手动 SetFlag/WaitFlag<HardEvent::MTE2_MTE3 / MTE3_MTE2>
 *     取代 TQueBind（省掉 TQue 的事件管理与 Alloc/EnQue/DeQue/FreeTensor 开销，
 *     且 MTE2→MTE3 直接握手，不经过 Vector 流水）；
 *   - 环形 pending 槽位（pendSlot）避免 CopyDesc 结构体搬移；
 *   - LocateStart 对 byteBegin==0 走无除法快路径（单核时恒成立）；
 *   - NextDesc 缓存当前输入的 GM 基址与行字节数，且单行/单行剩余场景跳过除法；
 *   - Process 收尾按对消费事件并 PipeBarrier。
 */

#ifndef CONCATD_H
#define CONCATD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "concat_d_tiling_data.h"
#include "concat_d_tiling_key.h"

/* 动态输入（tensor list）需用 ListTensorDesc 解析每个 tensor 的 GM 地址，
 * 不同 CANN 版本头文件路径略有差异，这里做兼容。 */
#if defined(__has_include)
#if __has_include("interface/kernel_operator_list_tensor_intf.h")
#include "interface/kernel_operator_list_tensor_intf.h"
#else
#include "kernel_operator_list_tensor_intf.h"
#endif
#else
#include "kernel_operator_list_tensor_intf.h"
#endif

namespace NsConcatD {

using namespace AscendC;

constexpr uint64_t BLOCK_BYTES = 32ULL;            // 一个 DMA block 的字节数
constexpr uint32_t MAX_COPY_BLOCK_COUNT = 65535U;  // DataCopyExtParams.blockCount 上限
constexpr uint64_t MAX_UINT32_BYTES = 0xFFFFFFFFULL;

/*! 一次 DMA 搬运的描述：rows 行，每行 rowBytes 字节，行间间隔（字节）由 dstGap 指出 */
struct CopyDesc {
    __gm__ uint8_t* src;
    __gm__ uint8_t* dst;
    uint32_t rows;
    uint32_t rowBytes;
    uint32_t dstGap;
    bool fast;  // 源、目的、长度均 32B 对齐时走 DataCopy 快路径
};

class ConcatD {
public:
    __aicore__ inline ConcatD() {}

    __aicore__ inline void Init(GM_ADDR input_values, GM_ADDR output_data, const ConcatDTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline __gm__ uint8_t* InputAddr(uint32_t tensorIdx);
    __aicore__ inline bool LocateStart(uint64_t byteBegin);
    __aicore__ inline bool NextDesc(CopyDesc& desc);
    __aicore__ inline uint32_t SpanElems(const CopyDesc& desc, bool isSrc) const;
    __aicore__ inline void CopyIn(const LocalTensor<uint16_t>& local, const CopyDesc& desc);
    __aicore__ inline void CopyOut(const LocalTensor<uint16_t>& local, const CopyDesc& desc);

    __aicore__ static inline uint32_t AlignUp32(uint64_t value)
    {
        return static_cast<uint32_t>((value + BLOCK_BYTES - 1ULL) & (~(BLOCK_BYTES - 1ULL)));
    }

    /*! 判断一次连续搬运能否走 DataCopy（要求源、目的地址与长度均 32B 对齐）。
     *  GM 张量基址由运行时按 512B 对齐分配，故只要"相对基址的字节偏移"与长度都 32B 对齐，
     *  绝对地址必然对齐；这里用整数偏移判断，避免对 __gm__ 指针做整型转换。 */
    __aicore__ static inline bool IsAligned(uint64_t srcOff, uint64_t dstOff, uint64_t bytes)
    {
        const uint64_t mask = BLOCK_BYTES - 1ULL;
        return bytes >= BLOCK_BYTES && ((srcOff | dstOff | bytes) & mask) == 0ULL;
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> buf_[2];  // 2 级手动双缓冲
    ListTensorDesc inputList_;
    const ConcatDTilingData* tiling_ = nullptr;
    __gm__ uint8_t* y_ = nullptr;

    uint64_t blockIdx_ = 0U;
    uint64_t blockNum_ = 1U;
    int64_t inputNum_ = 0;
    uint64_t outer_ = 0U;
    uint64_t outRowBytes_ = 0U;
    uint64_t tileBytes_ = 0U;

    uint64_t byteEnd_ = 0U;       // 本核负责字节区间的右边界（不含）
    uint64_t cursor_ = 0U;        // 线性字节游标，始终等于"已搬完的字节数 + 起点"
    uint32_t curTensor_ = 0U;     // 当前输入下标
    uint64_t curOuter_ = 0U;      // 当前行号
    uint64_t prefix_ = 0U;        // 当前输入在输出行内的起始字节偏移
    uint64_t rowOffset_ = 0U;     // 行内字节偏移（起点落在行中间时非 0）
    uint64_t curRowBytes_ = 0U;   // 当前输入的行字节数（缓存，避免每次读 tiling）
    __gm__ uint8_t* curSrc_ = nullptr;  // 当前输入的 GM 基址（缓存）
};

__aicore__ inline void ConcatD::Init(GM_ADDR input_values, GM_ADDR output_data, const ConcatDTilingData* tilingData)
{
    tiling_ = tilingData;
    y_ = reinterpret_cast<__gm__ uint8_t*>(output_data);
    inputList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(input_values));
    const uint32_t tileBytes = static_cast<uint32_t>(tilingData->tileBytes);
    pipe_.InitBuffer(buf_[0], tileBytes);
    pipe_.InitBuffer(buf_[1], tileBytes);
    blockIdx_ = static_cast<uint64_t>(GetBlockIdx());
    blockNum_ = static_cast<uint64_t>(GetBlockNum());
    if (blockNum_ == 0U) {
        blockNum_ = 1U;
    }
}

__aicore__ inline __gm__ uint8_t* ConcatD::InputAddr(uint32_t tensorIdx)
{
    return inputList_.GetDataPtr<uint8_t>(tensorIdx);
}

/*!
 * \brief 把线性字节下标 byteBegin 映射成 (输入下标, 行号, 行内偏移)
 *        线性顺序为 i-major：先放输入 0 的全部行的有效字节，再放输入 1……
 */
__aicore__ inline bool ConcatD::LocateStart(uint64_t byteBegin)
{
    if (byteBegin == 0U) {
        // 单核（blockDim=1）时恒为 0：找第一个非空输入即可，无需除法
        for (uint32_t i = 0U; i < static_cast<uint32_t>(inputNum_); ++i) {
            const uint64_t rb = static_cast<uint64_t>(tiling_->inputRowBytes[i]);
            if (rb != 0U) {
                curTensor_ = i;
                curOuter_ = 0U;
                rowOffset_ = 0U;
                prefix_ = 0U;
                curRowBytes_ = rb;
                curSrc_ = InputAddr(i);
                return true;
            }
        }
        return false;
    }
    uint64_t remain = byteBegin;
    prefix_ = 0U;
    for (uint32_t i = 0U; i < static_cast<uint32_t>(inputNum_); ++i) {
        const uint64_t rowBytes = static_cast<uint64_t>(tiling_->inputRowBytes[i]);
        if (rowBytes == 0U) {
            continue;
        }
        const uint64_t tensorBytes = outer_ * rowBytes;
        if (remain < tensorBytes) {
            curTensor_ = i;
            curOuter_ = remain / rowBytes;
            rowOffset_ = remain % rowBytes;
            curRowBytes_ = rowBytes;
            curSrc_ = InputAddr(i);
            return true;
        }
        remain -= tensorBytes;
        prefix_ += rowBytes;
    }
    return false;  // byteBegin 已到末尾，本核无任务
}

/*!
 * \brief 生成下一段拷贝描述；返回 false 表示本核负责的字节区间已全部覆盖
 */
__aicore__ inline bool ConcatD::NextDesc(CopyDesc& desc)
{
    while (cursor_ < byteEnd_) {
        // 当前输入已处理完（或该输入在 concat 轴上长度为 0），切到下一个输入
        if (curOuter_ >= outer_ || curRowBytes_ == 0U) {
            if (curRowBytes_ != 0U) {
                prefix_ += curRowBytes_;
            }
            ++curTensor_;
            curOuter_ = 0U;
            rowOffset_ = 0U;
            if (curTensor_ >= static_cast<uint32_t>(inputNum_)) {
                return false;
            }
            const uint64_t rb = static_cast<uint64_t>(tiling_->inputRowBytes[curTensor_]);
            curRowBytes_ = rb;
            curSrc_ = (rb != 0U) ? InputAddr(curTensor_) : nullptr;
            continue;
        }

        const uint64_t rowBytesU = curRowBytes_;
        const uint64_t remainInRow = rowBytesU - rowOffset_;
        const uint64_t budget = byteEnd_ - cursor_;
        const uint64_t gap = outRowBytes_ - rowBytesU;

        // 常规路径：从行首开始、整行可放进 UB、且行间隔与预算都够 ⇒ 多行合批
        if (rowOffset_ == 0U && remainInRow <= tileBytes_ && gap <= MAX_UINT32_BYTES) {
            uint64_t rows = 0U;
            if (budget >= rowBytesU) {
                const uint64_t rowsLeft = outer_ - curOuter_;
                if (rowsLeft == 1U) {
                    rows = 1U;  // 常见单行场景：跳过所有除法
                } else {
                    rows = budget / rowBytesU;
                    if (rows > rowsLeft) {
                        rows = rowsLeft;
                    }
                    if (rows > 1U) {
                        const uint32_t ubRowBytes = AlignUp32(rowBytesU);
                        uint32_t perBatch = (ubRowBytes == 0U) ? 1U : static_cast<uint32_t>(tileBytes_ / ubRowBytes);
                        if (perBatch == 0U) {
                            perBatch = 1U;
                        }
                        if (perBatch > MAX_COPY_BLOCK_COUNT) {
                            perBatch = MAX_COPY_BLOCK_COUNT;
                        }
                        if (rows > static_cast<uint64_t>(perBatch)) {
                            rows = static_cast<uint64_t>(perBatch);
                        }
                    }
                }
            }
            if (rows >= 1U) {
                desc.src = curSrc_ + curOuter_ * rowBytesU;
                desc.dst = y_ + curOuter_ * outRowBytes_ + prefix_;
                desc.rows = static_cast<uint32_t>(rows);
                desc.rowBytes = static_cast<uint32_t>(rowBytesU);
                desc.dstGap = static_cast<uint32_t>(gap);
                desc.fast = (rows == 1U) && IsAligned(curOuter_ * rowBytesU, curOuter_ * outRowBytes_ + prefix_, rowBytesU);
                cursor_ += rows * rowBytesU;
                curOuter_ += rows;
                return true;
            }
        }

        // 行内切段：单行超过 UB，或本核起点落在行中间（含预算不足一整行的情况）
        uint64_t chunk = remainInRow;
        if (chunk > tileBytes_) {
            chunk = tileBytes_;
        }
        if (chunk > budget) {
            chunk = budget;
        }
        desc.src = curSrc_ + curOuter_ * rowBytesU + rowOffset_;
        desc.dst = y_ + curOuter_ * outRowBytes_ + prefix_ + rowOffset_;
        desc.rows = 1U;
        desc.rowBytes = static_cast<uint32_t>(chunk);
        desc.dstGap = 0U;
        desc.fast = IsAligned(curOuter_ * rowBytesU + rowOffset_, curOuter_ * outRowBytes_ + prefix_ + rowOffset_, chunk);
        cursor_ += chunk;
        rowOffset_ += chunk;
        if (rowOffset_ >= rowBytesU) {
            rowOffset_ = 0U;
            ++curOuter_;
        }
        return true;
    }
    return false;
}

__aicore__ inline uint32_t ConcatD::SpanElems(const CopyDesc& desc, bool isSrc) const
{
    uint64_t span = static_cast<uint64_t>(desc.rowBytes);
    if (desc.rows > 1U) {
        const uint64_t gap = isSrc ? 0ULL : static_cast<uint64_t>(desc.dstGap);
        span += static_cast<uint64_t>(desc.rows - 1U) * (static_cast<uint64_t>(desc.rowBytes) + gap);
    }
    const uint64_t elems = (span + 1ULL) >> 1ULL;  // 以 uint16 作为搬运载体
    return (elems > 0x7FFFFFFFULL) ? 0x7FFFFFFFUL : static_cast<uint32_t>(elems);
}

__aicore__ inline void ConcatD::CopyIn(const LocalTensor<uint16_t>& local, const CopyDesc& desc)
{
    GlobalTensor<uint16_t> srcGm;
    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(desc.src), SpanElems(desc, true));
    if (desc.fast) {
        DataCopy(local, srcGm, static_cast<uint32_t>(desc.rowBytes >> 1U));
        return;
    }
    // 源侧各行连续（同一输入的行在输入张量内紧邻），故 srcStride = 0
    DataCopyExtParams params{static_cast<uint16_t>(desc.rows), desc.rowBytes, 0U, 0U, 0U};
    DataCopyPadExtParams<uint16_t> padParams{false, 0U, 0U, 0U};
    DataCopyPad(local, srcGm, params, padParams);
}

__aicore__ inline void ConcatD::CopyOut(const LocalTensor<uint16_t>& local, const CopyDesc& desc)
{
    GlobalTensor<uint16_t> dstGm;
    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(desc.dst), SpanElems(desc, false));
    if (desc.fast) {
        DataCopy(dstGm, local, static_cast<uint32_t>(desc.rowBytes >> 1U));
        return;
    }
    DataCopyExtParams params{static_cast<uint16_t>(desc.rows), desc.rowBytes, 0U, desc.dstGap, 0U};
    DataCopyPad(dstGm, local, params);
}

__aicore__ inline void ConcatD::Process()
{
    inputNum_ = tiling_->inputNum;
    outer_ = static_cast<uint64_t>(tiling_->outer);
    outRowBytes_ = static_cast<uint64_t>(tiling_->outputRowBytes);
    tileBytes_ = static_cast<uint64_t>(tiling_->tileBytes);
    if (inputNum_ <= 0 || inputNum_ > CONCAT_D_MAX_INPUT_NUM || outer_ == 0U || outRowBytes_ == 0U ||
        tileBytes_ == 0U) {
        return;
    }

    const uint64_t totalBytes = outer_ * outRowBytes_;
    const uint64_t byteBegin = totalBytes * blockIdx_ / blockNum_;
    byteEnd_ = totalBytes * (blockIdx_ + 1ULL) / blockNum_;
    if (byteBegin >= byteEnd_ || !LocateStart(byteBegin)) {
        return;
    }
    cursor_ = byteBegin;

    // 手动双缓冲流水：MTE2 搬入与 MTE3 搬出按 (事件, 槽位) 直接握手，不经过 Vector 流水。
    const LocalTensor<uint16_t> b0 = buf_[0].Get<uint16_t>();
    const LocalTensor<uint16_t> b1 = buf_[1].Get<uint16_t>();
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    bool hasPending = false;
    CopyDesc pendDesc;
    uint32_t pendSlot = 0U;
    uint32_t slot = 0U;
    CopyDesc desc;
    while (NextDesc(desc)) {
        if (slot == 0U) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            CopyIn(b0, desc);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            CopyIn(b1, desc);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        }
        if (hasPending) {
            if (pendSlot == 0U) {
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                CopyOut(b0, pendDesc);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            } else {
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                CopyOut(b1, pendDesc);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
        pendDesc = desc;
        pendSlot = slot;
        hasPending = true;
        slot ^= 1U;
    }
    if (hasPending) {
        if (pendSlot == 0U) {
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            CopyOut(b0, pendDesc);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else {
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
            CopyOut(b1, pendDesc);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }
    // 按对消费预置事件，保证事件状态平衡，并等待全部搬运完成
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

} // namespace NsConcatD
#endif // CONCATD_H
