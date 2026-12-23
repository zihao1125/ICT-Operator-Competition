/*!
 * \file sync_batch_norm_gather_stats_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_
#define _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_

struct SyncBatchNormGatherStatsTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
