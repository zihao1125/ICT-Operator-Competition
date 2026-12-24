/*!
 * \file pad_v3_grad_tiling_data.h
 * \brief PadV3Grad tiling data struct
 *
 * 语义（与 samples/reference.py 对齐）：
 *   x 为 PadV3 正向输出（形状 X），paddings 给出每维 front/back，y 形状 Y[d] = X[d]-front-back；
 *   mode=constant：y[i] = x[i + front]（中心裁剪）；
 *   其他模式：每维映射 idx_d(p) 按周期折叠，y[i] = Σ_{p: idx(p)=i} x[p]（可重复下标累加）。
 */

#ifndef _PADV3GRAD_TILING_DATA_H_
#define _PADV3GRAD_TILING_DATA_H_

struct PadV3GradTilingData {
    int64_t rank = 0;         // 维度数（1..8）
    int64_t xNumel = 0;       // 输入 x 元素总数
    int64_t yNumel = 0;       // 输出 y 元素总数
    int64_t mode = 0;         // 0=constant, 1=edge/replicate, 2=reflect, 3=symmetric, 4=circular
    int64_t padsContig = 1;   // paddings_contiguous 属性
    int64_t padsIs64 = 0;     // paddings dtype 是否 int64
    int64_t xDtype = 0;       // 0=FLOAT16, 1=FLOAT, 2=BF16
    int64_t reserved = 0;
    int64_t xDims[8] = {0};   // x 各维
    int64_t yDims[8] = {0};   // y 各维
};
#endif
