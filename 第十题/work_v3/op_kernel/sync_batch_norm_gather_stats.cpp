/*!
 * \file sync_batch_norm_gather_stats.cpp
 * \brief SyncBatchNormGatherStats 算子 kernel 入口
 */

#include "sync_batch_norm_gather_stats.h"

enum class SyncBatchNormGatherStatsTilingKey : uint32_t
{
    TILING_KEY_SYNCBATCHNORMGATHERSTATS_MODE_0 = 0,
    TILING_KEY_SYNCBATCHNORMGATHERSTATS_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void sync_batch_norm_gather_stats(GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count, GM_ADDR mean, GM_ADDR variance, GM_ADDR batch_mean, GM_ADDR batch_invstd, GM_ADDR new_mean, GM_ADDR new_variance, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsTilingData, tilingData, tiling);
    /* 纯 Vector(AIV) 任务：与内置 TBE 核运行在 AIV 上一致，避免默认 MIX 模式下
     * blockDim 语义按 AI Core 数计算导致下发失败，且防止 AIC 侧执行 UB/Vector 指令。 */
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;
    if (tilingData.cNum <= 0 || tilingData.tileLen <= 0) {
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(SyncBatchNormGatherStatsTilingKey::TILING_KEY_SYNCBATCHNORMGATHERSTATS_MODE_0)) {
        NsSyncBatchNormGatherStats::SyncBatchNormGatherStats<half> op;
        op.Init(total_sum, total_square_sum, sample_count, mean, variance, batch_mean, batch_invstd, new_mean, new_variance, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SyncBatchNormGatherStatsTilingKey::TILING_KEY_SYNCBATCHNORMGATHERSTATS_MODE_1)) {
        NsSyncBatchNormGatherStats::SyncBatchNormGatherStats<float> op;
        op.Init(total_sum, total_square_sum, sample_count, mean, variance, batch_mean, batch_invstd, new_mean, new_variance, &tilingData);
        op.Process();
    }
}
