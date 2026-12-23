/*!
 * \file sync_batch_norm_gather_stats_tiling_data.h
 * \brief SyncBatchNormGatherStats tiling data struct
 *
 * 语义与 samples/reference.py 对齐：
 *   - 910B 内置核按 fp16 精度执行：浮点输入先量化到 fp16 网格，中间量按 fp32 计算，
 *     输出再按 fp16 舍入后以声明 dtype 写出。
 *   - cNum     : 通道数 C（mean/variance 元素数，也等于输出长度）
 *   - rows     : total_sum / total_square_sum 的行数 N（设备维；常规用例为 1）
 *   - cntNum   : sample_count 元素个数
 *   - tileLen  : 单次 UB 分块处理的通道数
 *   - countIsInt64 : sample_count 数据类型（1: int64, 0: int32）
 */

#ifndef _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_
#define _SYNCBATCHNORMGATHERSTATS_TILING_DATA_H_

struct SyncBatchNormGatherStatsTilingData {
    int64_t cNum;
    int64_t rows;
    int64_t cntNum;
    int64_t tileLen;
    int64_t countIsInt64;
    int64_t reserved;
    float momentum;
    float eps;
};
#endif
