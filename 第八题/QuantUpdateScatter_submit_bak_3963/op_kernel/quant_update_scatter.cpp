/*!
 * \file quant_update_scatter.cpp
 * \brief QuantUpdateScatter 算子 kernel 入口
 */

#include "quant_update_scatter.h"

using namespace AscendC;

enum class QuantUpdateScatterTilingKey : uint32_t
{
    TILING_KEY_QUANTUPDATESCATTER_MODE_0 = 0,
    TILING_KEY_QUANTUPDATESCATTER_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void quant_update_scatter(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR quant_scales, GM_ADDR quant_zero_points, GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantUpdateScatterTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantUpdateScatterTilingData, tilingData, tiling);
    /* 纯 Vector(AIV) 任务 */
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    if constexpr (schMode == static_cast<uint32_t>(QuantUpdateScatterTilingKey::TILING_KEY_QUANTUPDATESCATTER_MODE_0)) {
        NsQuantUpdateScatter::QuantUpdateScatter<half> op;
        op.Init(var, indices, updates, quant_scales, quant_zero_points, var_out, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(QuantUpdateScatterTilingKey::TILING_KEY_QUANTUPDATESCATTER_MODE_1)) {
        NsQuantUpdateScatter::QuantUpdateScatter<bfloat16_t> op;
        op.Init(var, indices, updates, quant_scales, quant_zero_points, var_out, &tilingData);
        op.Process();
    }
}
