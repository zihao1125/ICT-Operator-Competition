/*!
 * \file strided_slice_grad_tiling_data.h
 * \brief StridedSliceGrad tiling data struct
 */

#ifndef _STRIDEDSLICEGRAD_TILING_DATA_H_
#define _STRIDEDSLICEGRAD_TILING_DATA_H_

struct StridedSliceGradTilingData {
    int64_t rank;            // shape 张量元素个数（输出秩 r）
    int64_t specLen;         // begin/end/strides 元素个数 m
    int64_t dyNumel;         // dy 元素总数
    int64_t dyRank;          // dy 维数
    int64_t beginMask;
    int64_t endMask;
    int64_t ellipsisMask;
    int64_t newAxisMask;
    int64_t shrinkMask;
    int64_t shapeIsInt64;    // shape 输入 dtype 是否为 int64
    int64_t beginIsInt64;    // begin 输入 dtype 是否为 int64
    int64_t endIsInt64;      // end 输入 dtype 是否为 int64
    int64_t stridesIsInt64;  // strides 输入 dtype 是否为 int64
    int64_t specDtypeSame;   // shape/begin/end/strides 四者 dtype 是否一致
    int64_t elemBytes;       // dy / y 元素字节数（2 或 4）
    int64_t reserved;
    int64_t dyDims[8];       // dy 静态 shape 维度（前 dyRank 个有效）
};
#endif
