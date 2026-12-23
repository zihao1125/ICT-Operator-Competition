/*!
 * \file layer_norm_v3_tiling_data.h
 * \brief LayerNormV3 tiling data struct
 */

#ifndef _LAYERNORMV3_TILING_DATA_H_
#define _LAYERNORMV3_TILING_DATA_H_

struct LayerNormV3TilingData {
    int64_t xNumel = 0;           // x 元素总数
    int64_t outer = 0;            // beginNormAxis 之前各维乘积（归一化行数）
    int64_t normSize = 0;         // beginNormAxis 起各维乘积（每行归一化长度）
    int64_t paramsNumel = 0;      // gamma / beta 元素数
    int64_t prefixParamsProd = 0; // beginParamsAxis < beginNormAxis 时中间维乘积，否则 1
    int64_t rank = 0;             // x 的维度数
    int64_t beginNormAxis = 0;    // 归一化起始轴（已归一化为非负）
    int64_t beginParamsAxis = 0;  // 参数起始轴（已归一化为非负）
    int64_t paramsMode = 0;       // 0: beginParamsAxis >= beginNormAxis（按 j % paramsNumel）
                                  // 1: beginParamsAxis < beginNormAxis（按 row 前缀偏移 + j）
    int64_t xDtype = 0;           // 0=FLOAT16, 1=FLOAT, 2=BF16
    float epsilon = 1e-05f;       // 数值稳定项
    float reserved = 0.0f;
};
#endif
