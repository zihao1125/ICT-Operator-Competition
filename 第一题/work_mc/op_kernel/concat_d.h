/*!
 * \file concat_d.h
 * \brief ConcatD 算子 kernel 类定义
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
 * 多核切分：
 *   记总字节数 totalBytes = outer * outRowBytes。把 [0, totalBytes) 按核数均分，
 *   每个核只写自己那一段（严格不重叠、不遗漏）。核内再按 (输入, 行) 顺序推进，
 *   把"行号 + 行内偏移"映射到线性字节游标上，因此天然负载均衡；
 *   无论 concat 轴在哪一维、各输入大小是否悬殊，各核搬运的字节数都一致。
 *
 * 搬运原语：
 *   常规情况把同一输入的连续若干行合成一次 DMA（blockCount = rows，
 *   blockLen = rowBytes，dstStride = outRowBytes - rowBytes）；
 *   行字节数超过 UB 时按 tileBytes 切段。
 *   源/目的地址与长度均 32B 对齐时走 DataCopy（最快），否则走 DataCopyPad
 *   （支持任意字节粒度，保证非对齐 shape 也正确）。
 *
 * 流水：TQueBind 2 级缓冲，最多 2 个 DMA 在飞，MTE2 搬入与 MTE3 搬出互相重叠。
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

constexpr int32_t BUFFER_NUM = 2;                  // 2 级流水缓冲
constexpr uint64_t BLOCK_BYTES = 32ULL;            // 一个 DMA block 的字节数
constexpr uint32_t MAX_COPY_BLOCK_COUNT = 65535U;  // DataCopyExtParams.blockCount 上限
constexpr uint64_t MAX_UINT32_BYTES = 0xFFFFFFFFULL;

/*! 一次 DMA 搬运的描述：rows 行，每行 rowBytes 字节，行间间隔（字节）由 gap 指出 */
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
    TQueBind<TPosition::VECIN, TPosition::VECOUT, BUFFER_NUM> copyQueue_;
    ListTensorDesc inputList_;
    const ConcatDTilingData* tiling_ = nullptr;
    __gm__ uint8_t* y_ = nullptr;

    uint64_t blockIdx_ = 0U;
    uint64_t blockNum_ = 1U;
    int64_t inputNum_ = 0;
    uint64_t outer_ = 0U;
    uint64_t outRowBytes_ = 0U;
    uint64_t tileBytes_ = 0U;

    uint64_t byteEnd_ = 0U;    // 本核负责字节区间的右边界（不含）
    uint64_t cursor_ = 0U;     // 线性字节游标，始终等于"已搬完的字节数 + 起点"
    uint32_t curTensor_ = 0U;  // 当前输入下标
    uint64_t curOuter_ = 0U;   // 当前行号
    uint64_t prefix_ = 0U;     // 当前输入在输出行内的起始字节偏移
    uint64_t rowOffset_ = 0U;  // 行内字节偏移（起点落在行中间时非 0）
};

__aicore__ inline void ConcatD::Init(GM_ADDR input_values, GM_ADDR output_data, const ConcatDTilingData* tilingData)
{
    tiling_ = tilingData;
    y_ = reinterpret_cast<__gm__ uint8_t*>(output_data);
    inputList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(input_values));
    pipe_.InitBuffer(copyQueue_, BUFFER_NUM, static_cast<uint32_t>(tilingData->tileBytes));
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
        const int64_t rowBytes = tiling_->inputRowBytes[curTensor_];
        // 当前输入已处理完（或该输入在 concat 轴上长度为 0），切到下一个输入
        if (curOuter_ >= outer_ || rowBytes <= 0) {
            if (rowBytes > 0) {
                prefix_ += static_cast<uint64_t>(rowBytes);
            }
            ++curTensor_;
            curOuter_ = 0U;
            rowOffset_ = 0U;
            if (curTensor_ >= static_cast<uint32_t>(inputNum_)) {
                return false;
            }
            continue;
        }

        const uint64_t rowBytesU = static_cast<uint64_t>(rowBytes);
        const uint64_t remainInRow = rowBytesU - rowOffset_;
        const uint64_t budget = byteEnd_ - cursor_;
        const uint64_t gap = outRowBytes_ - rowBytesU;
        __gm__ uint8_t* srcBase = InputAddr(curTensor_);

        // 常规路径：从行首开始、整行可放进 UB、且行间隔与预算都够 ⇒ 多行合批
        if (rowOffset_ == 0U && remainInRow <= tileBytes_ && gap <= MAX_UINT32_BYTES && budget >= rowBytesU) {
            const uint32_t ubRowBytes = AlignUp32(rowBytesU);
            uint32_t perBatch = (ubRowBytes == 0U) ? 1U : static_cast<uint32_t>(tileBytes_ / ubRowBytes);
            if (perBatch == 0U) {
                perBatch = 1U;
            }
            if (perBatch > MAX_COPY_BLOCK_COUNT) {
                perBatch = MAX_COPY_BLOCK_COUNT;
            }
            uint64_t rows = budget / rowBytesU;                       // 预算允许的行数（>=1）
            const uint64_t rowsLeft = outer_ - curOuter_;             // 当前输入剩余行数
            if (rows > rowsLeft) {
                rows = rowsLeft;
            }
            if (rows > static_cast<uint64_t>(perBatch)) {
                rows = static_cast<uint64_t>(perBatch);
            }
            desc.src = srcBase + curOuter_ * rowBytesU;
            desc.dst = y_ + curOuter_ * outRowBytes_ + prefix_;
            desc.rows = static_cast<uint32_t>(rows);
            desc.rowBytes = static_cast<uint32_t>(rowBytesU);
            desc.dstGap = static_cast<uint32_t>(gap);
            desc.fast = (rows == 1U) && IsAligned(curOuter_ * rowBytesU, curOuter_ * outRowBytes_ + prefix_, rowBytesU);
            cursor_ += rows * rowBytesU;
            curOuter_ += rows;
            return true;
        }

        // 行内切段：单行超过 UB，或本核起点落在行中间（含预算不足一整行的情况）
        uint64_t chunk = remainInRow;
        if (chunk > tileBytes_) {
            chunk = tileBytes_;
        }
        if (chunk > budget) {
            chunk = budget;
        }
        desc.src = srcBase + curOuter_ * rowBytesU + rowOffset_;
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

    // 软件流水：最多 2 个 DMA 在飞，MTE2(搬入) 与 MTE3(搬出) 相互重叠
    CopyDesc pending[BUFFER_NUM];
    uint32_t pendingNum = 0U;
    CopyDesc desc;
    while (NextDesc(desc)) {
        if (pendingNum == static_cast<uint32_t>(BUFFER_NUM)) {
            LocalTensor<uint16_t> done = copyQueue_.DeQue<uint16_t>();
            CopyOut(done, pending[0]);
            copyQueue_.FreeTensor(done);
            if (pendingNum > 1U) {
                pending[0] = pending[1];
            }
            --pendingNum;
        }
        LocalTensor<uint16_t> local = copyQueue_.AllocTensor<uint16_t>();
        CopyIn(local, desc);
        copyQueue_.EnQue(local);
        pending[pendingNum] = desc;
        ++pendingNum;
    }
    while (pendingNum > 0U) {
        LocalTensor<uint16_t> done = copyQueue_.DeQue<uint16_t>();
        CopyOut(done, pending[0]);
        copyQueue_.FreeTensor(done);
        if (pendingNum > 1U) {
            pending[0] = pending[1];
        }
        --pendingNum;
    }
}

} // namespace NsConcatD
#endif // CONCATD_H
