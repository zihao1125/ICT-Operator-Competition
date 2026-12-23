/*!
 * \file quant_update_scatter_tiling.cpp
 * \brief QuantUpdateScatter 算子 Tiling 实现
 *
 * 单核（blockDim = 1）+ AIV-only 任务。
 * tiling 只传递元信息：
 *   - updates / var 的秩与各维尺寸、axis 归一化后的 O/K/inner/L/varAx；
 *   - 各输入 dtype 编码（indices 是否 int64、updates/scales/zp 类型）；
 *   - pEff = min(indices 元素数, updates.shape[0])。
 * tilingKey 仅按 updates dtype 区分：MODE_0 = FLOAT16，MODE_1 = BFLOAT16。
 */

#include <cstdint>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/quant_update_scatter_tiling_data.h"
#include "../op_kernel/quant_update_scatter_tiling_key.h"

namespace optiling {

using namespace ge;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_RANK = 8;

static int64_t ShapeNumel(const gert::StorageShape* shape)
{
    if (shape == nullptr) {
        return 0;
    }
    const gert::Shape& s = shape->GetStorageShape();
    int64_t numel = 1;
    for (size_t i = 0; i < s.GetDimNum(); ++i) {
        const int64_t d = s.GetDim(i);
        if (d <= 0) {
            return 0;
        }
        if (numel > INT64_MAX / d) {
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

static int64_t MapScaleDtype(ge::DataType dt)
{
    if (dt == ge::DT_FLOAT) {
        return 0;
    }
    if (dt == ge::DT_BF16) {
        return 1;
    }
    if (dt == ge::DT_FLOAT16) {
        return 2;
    }
    if (dt == ge::DT_INT32) {
        return 3;
    }
    return 0;
}

static int64_t MapZpDtype(ge::DataType dt)
{
    if (dt == ge::DT_INT32) {
        return 0;
    }
    if (dt == ge::DT_BF16) {
        return 1;
    }
    if (dt == ge::DT_FLOAT) {
        return 2;
    }
    if (dt == ge::DT_FLOAT16) {
        return 3;
    }
    return 0;
}

static ge::graphStatus QuantUpdateScatterTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    QuantUpdateScatterTilingData* tiling = context->GetTilingData<QuantUpdateScatterTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* varShape = context->GetInputShape(0);
    const gert::StorageShape* idxShape = context->GetInputShape(1);
    const gert::StorageShape* updShape = context->GetInputShape(2);
    const gert::StorageShape* scShape = context->GetInputShape(3);
    const gert::StorageShape* zpShape = context->GetOptionalInputShape(4);

    const int64_t varNumel = ShapeNumel(varShape);
    const int64_t idxNumel = ShapeNumel(idxShape);
    const int64_t updNumel = ShapeNumel(updShape);
    const int64_t scNumel = ShapeNumel(scShape);
    const int64_t zpNumel = ShapeNumel(zpShape);

    int64_t rank = 0;
    int64_t dims[MAX_RANK];
    int64_t varDims[MAX_RANK];
    for (int64_t i = 0; i < MAX_RANK; ++i) {
        dims[i] = 1;
        varDims[i] = 1;
    }
    if (updShape != nullptr) {
        const gert::Shape& us = updShape->GetStorageShape();
        rank = static_cast<int64_t>(us.GetDimNum());
        if (rank > MAX_RANK) {
            rank = MAX_RANK;
        }
        for (int64_t i = 0; i < rank; ++i) {
            dims[i] = us.GetDim(i);
        }
    }
    if (varShape != nullptr) {
        const gert::Shape& vs = varShape->GetStorageShape();
        const int64_t vrank = static_cast<int64_t>(vs.GetDimNum());
        for (int64_t i = 0; i < rank && i < vrank; ++i) {
            varDims[i] = vs.GetDim(i);
        }
    }

    // 属性：reduce(str, idx0), axis(idx1), quant_axis(idx2), reciprocal_scale(idx3)
    int64_t axis = -2;
    int64_t quantAxis = -1;
    int64_t reciprocal = 0;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pa = attrs->GetAttrPointer<int64_t>(1);
        if (pa != nullptr) {
            axis = *pa;
        }
        const int64_t* pq = attrs->GetAttrPointer<int64_t>(2);
        if (pq != nullptr) {
            quantAxis = *pq;
        }
        const bool* pr = attrs->GetAttrPointer<bool>(3);
        if (pr != nullptr) {
            reciprocal = (*pr) ? 1 : 0;
        }
    }

    // 输入 dtype
    ge::DataType idxDt = ge::DT_INT32;
    ge::DataType updDt = ge::DT_FLOAT16;
    ge::DataType scDt = ge::DT_FLOAT;
    ge::DataType zpDt = ge::DT_INT32;
    if (context->GetInputDesc(1) != nullptr) {
        idxDt = context->GetInputDesc(1)->GetDataType();
    }
    if (context->GetInputDesc(2) != nullptr) {
        updDt = context->GetInputDesc(2)->GetDataType();
    }
    if (context->GetInputDesc(3) != nullptr) {
        scDt = context->GetInputDesc(3)->GetDataType();
    }
    if (zpShape != nullptr && context->GetInputDesc(4) != nullptr) {
        zpDt = context->GetInputDesc(4)->GetDataType();
    }

    int64_t ax = 0;
    if (rank > 0) {
        ax = ((axis % rank) + rank) % rank;
    }

    int64_t L = (rank > 0) ? dims[rank - 1] : 0;
    int64_t K = (ax >= 0 && ax < rank) ? dims[ax] : 0;
    int64_t O = 1;
    for (int64_t i = 1; i < ax && i < rank; ++i) {
        O *= dims[i];
    }
    int64_t inner = 1;
    for (int64_t i = ax + 1; i < rank; ++i) {
        inner *= dims[i];
    }
    int64_t varAx = (ax >= 0 && ax < rank) ? varDims[ax] : 0;

    int64_t pEff = idxNumel;
    if (rank > 0 && dims[0] < pEff) {
        pEff = dims[0];
    }
    if (pEff < 0) {
        pEff = 0;
    }

    const bool hasZp = (zpShape != nullptr && zpNumel > 0) ? true : false;

    tiling->rank = rank;
    tiling->varNumel = varNumel;
    tiling->updNumel = updNumel;
    tiling->idxNumel = idxNumel;
    tiling->pEff = pEff;
    tiling->ax = ax;
    tiling->O = O;
    tiling->K = K;
    tiling->inner = inner;
    tiling->L = L;
    tiling->varAx = varAx;
    tiling->idxIs64 = (idxDt == ge::DT_INT64) ? 1 : 0;
    tiling->updDtype = (updDt == ge::DT_BF16) ? 1 : 0;
    tiling->scaleDtype = MapScaleDtype(scDt);
    tiling->zpDtype = MapZpDtype(zpDt);
    tiling->hasZp = hasZp ? 1 : 0;
    tiling->scaleNumel = scNumel;
    tiling->zpNumel = zpNumel;
    tiling->reciprocal = reciprocal;
    tiling->reserved = 0;
    for (int64_t i = 0; i < MAX_RANK; ++i) {
        tiling->dims[i] = dims[i];
        tiling->varDims[i] = varDims[i];
    }

    context->SetBlockDim(1U);
    uint64_t tilingKey = GET_TPL_TILING_KEY(QUANTUPDATESCATTER_TPL_SCH_MODE_1);
    if (updDt == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(QUANTUPDATESCATTER_TPL_SCH_MODE_0);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantUpdateScatter([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantUpdateScatterCompileInfo {};

IMPL_OP_OPTILING(QuantUpdateScatter).Tiling(QuantUpdateScatterTilingFunc).TilingParse<QuantUpdateScatterCompileInfo>(TilingParseForQuantUpdateScatter);

} // namespace optiling
