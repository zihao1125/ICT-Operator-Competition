/*!
 * \file strided_slice_grad.cpp
 * \brief StridedSliceGrad 算子 kernel 入口
 */

#include "strided_slice_grad.h"

enum class StridedSliceGradTilingKey : uint32_t
{
    TILING_KEY_STRIDEDSLICEGRAD_MODE_0 = 0,
    TILING_KEY_STRIDEDSLICEGRAD_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void strided_slice_grad(GM_ADDR shape, GM_ADDR begin, GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(StridedSliceGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(StridedSliceGradTilingData, tilingData, tiling);
    /* 纯 Vector(AIV) 任务：纯标量 + 搬运，规避 MIX 模式 blockDim 语义问题 */
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    if (tilingData.elemBytes <= 0 || tilingData.rank < 0 || tilingData.specLen < 0) {
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(StridedSliceGradTilingKey::TILING_KEY_STRIDEDSLICEGRAD_MODE_0)) {
        NsStridedSliceGrad::StridedSliceGrad<uint16_t> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(StridedSliceGradTilingKey::TILING_KEY_STRIDEDSLICEGRAD_MODE_1)) {
        NsStridedSliceGrad::StridedSliceGrad<uint32_t> op;
        op.Init(shape, begin, end, strides, dy, y, &tilingData);
        op.Process();
    }
}
