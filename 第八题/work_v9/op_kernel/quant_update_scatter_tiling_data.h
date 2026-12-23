/*!
 * \file quant_update_scatter_tiling_data.h
 * \brief QuantUpdateScatter tiling data struct
 *
 * 语义（与 samples/reference.py 对齐）：
 *   q = clip(rint(fp32(updates) / fp32(scales) + fp32(zero_points)), -128, 127)
 *   y = var; for p in 0..min(len(indices), updates.shape[0])-1:
 *        for k in 0..updates.shape[axis]-1:
 *          y[p, :, idx[p]+k, :] = q[p, :, k, :]
 * updates 除 axis 轴外每一维与 var 对应维相等，dim0 按 p 对齐，其余轴整块写入。
 */

#ifndef _QUANTUPDATESCATTER_TILING_DATA_H_
#define _QUANTUPDATESCATTER_TILING_DATA_H_

struct QuantUpdateScatterTilingData {
    int64_t rank = 0;         // updates/var 秩（1..8）
    int64_t varNumel = 0;     // var 元素总数（int8，字节数）
    int64_t updNumel = 0;     // updates 元素总数
    int64_t idxNumel = 0;     // indices 元素总数（1 维长度或 2 维展平长度）
    int64_t pEff = 0;         // 有效写入的 dim0 片数 = min(idxNumel, dims[0])
    int64_t ax = 0;           // 归一化后的 axis（updates 上的散射轴）
    int64_t O = 0;            // prod(dims[1..ax-1])，axis 之前（不含 dim0）的尺寸积
    int64_t K = 0;            // dims[ax]，沿散射轴每片写入的行数
    int64_t inner = 0;        // prod(dims[ax+1..rank-1])，每次连续写入的字节数（int8）
    int64_t L = 0;            // dims[rank-1]，量化广播周期（= scales 元素数）
    int64_t varAx = 0;        // var 在 axis 轴上的长度
    int64_t idxIs64 = 0;      // indices dtype 是否 int64
    int64_t updDtype = 0;     // updates dtype: 0=FLOAT16, 1=BFLOAT16
    int64_t scaleDtype = 0;   // quant_scales dtype: 0=FLOAT32, 1=BF16, 2=FLOAT16, 3=INT32
    int64_t zpDtype = 0;      // quant_zero_points dtype: 0=INT32, 1=BF16, 2=FLOAT32, 3=FLOAT16
    int64_t hasZp = 0;        // 是否提供 quant_zero_points
    int64_t scaleNumel = 0;   // quant_scales 元素总数
    int64_t zpNumel = 0;      // quant_zero_points 元素总数
    int64_t reciprocal = 0;   // reciprocal_scale 属性
    int64_t reserved = 0;
    int64_t dims[8] = {0};    // updates 各维
    int64_t varDims[8] = {0}; // var 各维
};
#endif
