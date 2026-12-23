#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

// log2(element width in bytes). The kernel only moves the bit representation.
ASCENDC_TPL_ARGS_DECL(ConfusionTransposeD,
    ASCENDC_TPL_UINT_DECL(widthKey, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(widthKey, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3)));
