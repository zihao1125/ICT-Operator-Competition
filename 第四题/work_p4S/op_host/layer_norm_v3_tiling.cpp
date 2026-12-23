/*!
 * \file layer_norm_v3_tiling.cpp
 * \brief LayerNormV3 算子 Tiling 实现
 */

#include <cstdint>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/layer_norm_v3_tiling_data.h"
#include "../op_kernel/layer_norm_v3_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_RANK = 16;

static int64_t ShapeNumel(const gert::StorageShape* shape)
{
    if (shape == nullptr) {
        return 0;
    }
    const gert::Shape& s = shape->GetStorageShape();
    int64_t numel = 1;
    for (size_t i = 0; i < s.GetDimNum(); ++i) {
        const int64_t d = s.GetDim(i);
        if (d < 0) {
            return 0;
        }
        numel *= d;
    }
    return numel;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LayerNormV3TilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    LayerNormV3TilingData* tiling = context->GetTilingData<LayerNormV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    int64_t dims[MAX_RANK];
    int64_t rank = 0;
    for (int64_t i = 0; i < MAX_RANK; ++i) {
        dims[i] = 1;
    }
    if (xShape != nullptr) {
        const gert::Shape& xs = xShape->GetStorageShape();
        rank = static_cast<int64_t>(xs.GetDimNum());
        if (rank > MAX_RANK) {
            rank = MAX_RANK;
        }
        for (int64_t i = 0; i < rank; ++i) {
            dims[i] = xs.GetDim(i);
        }
    }

    int64_t beginNormAxis = 1;
    int64_t beginParamsAxis = 1;
    float epsilon = 1e-5f;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* nax = attrs->GetAttrPointer<int64_t>(0);
        if (nax != nullptr) {
            beginNormAxis = *nax;
        }
        const int64_t* pax = attrs->GetAttrPointer<int64_t>(1);
        if (pax != nullptr) {
            beginParamsAxis = *pax;
        }
        const float* ep = attrs->GetAttrPointer<float>(2);
        if (ep != nullptr) {
            epsilon = *ep;
        }
    }
    if (beginNormAxis < 0) {
        beginNormAxis += rank;
    }
    if (beginParamsAxis < 0) {
        beginParamsAxis += rank;
    }
    if (beginNormAxis < 0) {
        beginNormAxis = 0;
    }
    if (beginParamsAxis < 0) {
        beginParamsAxis = 0;
    }
    if (beginNormAxis > rank) {
        beginNormAxis = rank;
    }
    if (beginParamsAxis > rank) {
        beginParamsAxis = rank;
    }

    int64_t xNumel = 1;
    for (int64_t i = 0; i < rank; ++i) {
        xNumel *= dims[i];
    }
    int64_t outer = 1;
    for (int64_t i = 0; i < beginNormAxis; ++i) {
        outer *= dims[i];
    }
    int64_t normSize = 1;
    for (int64_t i = beginNormAxis; i < rank; ++i) {
        normSize *= dims[i];
    }

    int64_t gammaNumel = ShapeNumel(context->GetInputShape(1));
    int64_t betaNumel = ShapeNumel(context->GetInputShape(2));
    (void)betaNumel;
    int64_t paramsNumel = (gammaNumel > 0) ? gammaNumel : normSize;
    if (paramsNumel <= 0 && betaNumel > 0) {
        paramsNumel = betaNumel;
    }

    int64_t paramsMode = (beginParamsAxis >= beginNormAxis) ? 0 : 1;
    int64_t prefixParamsProd = 1;
    if (paramsMode == 1) {
        for (int64_t i = beginParamsAxis; i < beginNormAxis && i < rank; ++i) {
            prefixParamsProd *= dims[i];
        }
        if (prefixParamsProd <= 0) {
            prefixParamsProd = 1;
        }
    }

    ge::DataType xDt = ge::DT_FLOAT;
    if (context->GetInputDesc(0) != nullptr) {
        xDt = context->GetInputDesc(0)->GetDataType();
    }
    int64_t xDtype = 1;
    uint64_t tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_1);
    if (xDt == ge::DT_FLOAT16) {
        xDtype = 0;
        tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_0);
    } else if (xDt == ge::DT_BF16) {
        xDtype = 2;
        tilingKey = GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_2);
    }

    tiling->xNumel = xNumel;
    tiling->outer = outer;
    tiling->normSize = normSize;
    tiling->paramsNumel = paramsNumel;
    tiling->prefixParamsProd = prefixParamsProd;
    tiling->rank = rank;
    tiling->beginNormAxis = beginNormAxis;
    tiling->beginParamsAxis = beginParamsAxis;
    tiling->paramsMode = paramsMode;
    tiling->xDtype = xDtype;
    tiling->epsilon = epsilon;
    tiling->reserved = 0.0f;

    context->SetBlockDim(1U);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLayerNormV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LayerNormV3CompileInfo {};

IMPL_OP_OPTILING(LayerNormV3).Tiling(LayerNormV3TilingFunc).TilingParse<LayerNormV3CompileInfo>(TilingParseForLayerNormV3);

} // namespace optiling
