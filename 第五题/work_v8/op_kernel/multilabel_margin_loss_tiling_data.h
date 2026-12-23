/*!
 * \file multilabel_margin_loss_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _MULTILABELMARGINLOSS_TILING_DATA_H_
#define _MULTILABELMARGINLOSS_TILING_DATA_H_

struct MultilabelMarginLossTilingData {
    int64_t N = 0;           // batch
    int64_t C = 0;           // 类别数
    int64_t K = 0;           // target 每行长度
    int64_t reduction = 1;   // 0=none, 1=mean, 2=sum
    int64_t xDtype = 1;      // 0=FLOAT16, 1=FLOAT32, 2=BF16
    int64_t reserved = 0;
};
#endif
