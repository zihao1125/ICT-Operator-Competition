#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

// 0=FP32, 1=FP16, 2=BF16, 3/4=low precision x with FP32 parameters and statistics.
// 5/6=low precision x and statistics, FP32 parameters.
ASCENDC_TPL_ARGS_DECL(LayerNormV3,
    ASCENDC_TPL_UINT_DECL(mode, 3, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6)));
