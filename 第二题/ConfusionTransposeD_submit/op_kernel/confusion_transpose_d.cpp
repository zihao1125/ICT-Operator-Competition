#include "confusion_transpose_d.h"

template <uint32_t widthKey>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, data, tiling);
    if constexpr (widthKey == 0) RunTranspose<uint8_t>(x, y, data);
    if constexpr (widthKey == 1) RunTranspose<uint16_t>(x, y, data);
    if constexpr (widthKey == 2) RunTranspose<uint32_t>(x, y, data);
    if constexpr (widthKey == 3) RunTranspose<uint64_t>(x, y, data);
}
