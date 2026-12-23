#pragma once
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace {
using namespace AscendC;

// Decode only the outer coordinates. Within a row the input stride is constant.
__aicore__ inline int64_t RowOffset(int64_t row, const ConfusionTransposeDTilingData& data)
{
    int64_t offset = 0;
    for (int axis = static_cast<int>(data.rank) - 2; axis >= 0; --axis) {
        offset += (row % data.dims[axis]) * data.strides[axis];
        row /= data.dims[axis];
    }
    return offset;
}

template <typename T>
__aicore__ inline void RunTranspose(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData& data)
{
    int64_t pos = static_cast<int64_t>(GetBlockIdx()) * data.blockElements;
    if (pos >= data.totalNum) return;
    const int64_t length = data.totalNum - pos;
    const int64_t end = pos + (length < data.blockElements ? length : data.blockElements);

    GlobalTensor<T> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), data.totalNum);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), data.totalNum);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, data.tileElements * sizeof(T));
    LocalTensor<T> tile = buffer.Get<T>();
    const int64_t rowLength = data.rank ? data.dims[data.rank - 1] : 1;
    const int64_t step = data.rank ? data.strides[data.rank - 1] : 1;
    // For long contiguous rows DMA directly. For short or strided rows, gather
    // several rows into UB and issue a single exactly-sized output transfer.
    const bool dma = step == 1 && (data.rank <= 1 || rowLength >= 256);
    while (pos < end) {
        int64_t count = end - pos < data.tileElements ? end - pos : data.tileElements;
        int64_t row = pos / rowLength;
        int64_t col = pos % rowLength;
        if (dma) {
            if (count > rowLength - col) count = rowLength - col;
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(tile, src[RowOffset(row, data) + col], params, DataCopyPadExtParams<T>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        } else {
            int64_t written = 0;
            while (written < count) {
                int64_t n = rowLength - col;
                if (n > count - written) n = count - written;
                int64_t offset = RowOffset(row, data) + col * step;
                for (int64_t i = 0; i < n; ++i) {
                    tile.SetValue(written + i, src.GetValue(offset + i * step));
                }
                written += n;
                ++row;
                col = 0;
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst[pos], tile, params);
        if (dma) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        pos += count;
    }
}
} // namespace
