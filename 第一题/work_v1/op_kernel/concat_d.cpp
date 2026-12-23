/*!
 * \file concat_d.cpp
 * \brief ConcatD 算子 kernel 入口
 *
 * 说明：
 *   ConcatD 是纯搬运算子，kernel 逻辑与元素类型无关（全部按字节搬运），
 *   因此两个 tilingKey（按 dtype 位宽分组：MODE_0 为 2 字节及以下，
 *   MODE_1 为 4 字节及以上）实例化同一套通用实现，用于后续按位宽做差异化优化，
 *   当前不影响正确性。
 */

#include "concat_d.h"

enum class ConcatDTilingKey : uint32_t
{
    TILING_KEY_CONCATD_MODE_0 = 0,
    TILING_KEY_CONCATD_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void concat_d(GM_ADDR input_values, GM_ADDR output_data, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConcatDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConcatDTilingData, tilingData, tiling);
    /* 关键：声明本 kernel 为纯 Vector(AIV) 任务。
     * 不声明时默认按 MIX(1 AIC + 2 AIV) 编译/下发：
     *   - blockDim 语义变成 AI Core 数（<=24），而 tiling 里按 GetCoreNumAiv()（AIV 数，910B 为 48）给，
     *     blockDim 超过 mix 核数即启动失败 -> Runtime Error；
     *   - 且 AIC 侧也会执行到仅 AIV 合法的 UB/Vector 指令。
     * 官方 ops-math concat_d 入口同样显式 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)。 */
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    if constexpr (schMode == static_cast<uint32_t>(ConcatDTilingKey::TILING_KEY_CONCATD_MODE_0) ||
                  schMode == static_cast<uint32_t>(ConcatDTilingKey::TILING_KEY_CONCATD_MODE_1)) {
        if (tilingData.tilingVersion != CONCAT_D_TILING_VERSION || tilingData.tileBytes <= 0) {
            return;
        }
        NsConcatD::ConcatD op;
        op.Init(input_values, output_data, &tilingData);
        op.Process();
    }
}
