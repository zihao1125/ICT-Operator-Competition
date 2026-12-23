/*!
 * \file strided_slice_grad_tiling.cpp
 * \brief StridedSliceGrad 算子 Tiling 实现
 *
 * 该算子为纯数据搬运算子（把 dy 按 slice 规格散射回 shape 描述的输出，其余写 0）：
 *   - shape/begin/end/strides 是 GM 上的数据张量，其“值”只能在 kernel 侧读取，
 *     因此 tiling 只负责传递元信息（秩、规格长度、各输入 dtype、5 个 mask、dy 形状）；
 *   - 单核（blockDim = 1）+ AIV-only 任务；
 *   - tilingKey 只按 dy 字节宽度区分：MODE_0 = 2B（fp16/bf16），MODE_1 = 4B（fp32）。
 */

#include <cstdint>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/strided_slice_grad_tiling_data.h"
#include "../op_kernel/strided_slice_grad_tiling_key.h"

namespace optiling {

using namespace ge;

constexpr uint32_t WS_SYS_SIZE = 0U;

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

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum <= 0) {
        coreNum = 1;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus StridedSliceGradTilingFunc(gert::TilingContext* context)
{
    int64_t coreNum = 1;
    OP_CHECK_IF(
        GetPlatformInfo(context, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    StridedSliceGradTilingData* tiling = context->GetTilingData<StridedSliceGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* shapeShape = context->GetInputShape(0);
    const gert::StorageShape* beginShape = context->GetInputShape(1);
    const gert::StorageShape* endShape = context->GetInputShape(2);
    const gert::StorageShape* stridesShape = context->GetInputShape(3);
    const gert::StorageShape* dyShape = context->GetInputShape(4);

    const int64_t rank = ShapeNumel(shapeShape);
    const int64_t beginNumel = ShapeNumel(beginShape);
    const int64_t endNumel = ShapeNumel(endShape);
    const int64_t stridesNumel = ShapeNumel(stridesShape);
    const int64_t dyNumel = ShapeNumel(dyShape);
    (void)endNumel;

    int64_t specLen = beginNumel;
    if (specLen <= 0) {
        specLen = stridesNumel;
    }

    int64_t dyRank = 0;
    for (int32_t i = 0; i < 8; ++i) {
        tiling->dyDims[i] = 1;
    }
    if (dyShape != nullptr) {
        const gert::Shape& ds = dyShape->GetStorageShape();
        dyRank = static_cast<int64_t>(ds.GetDimNum());
        if (dyRank > 8) {
            dyRank = 8;
        }
        for (int64_t i = 0; i < dyRank; ++i) {
            tiling->dyDims[i] = ds.GetDim(i);
        }
    }

    // 5 个 mask 属性
    int64_t masks[5] = {0, 0, 0, 0, 0};
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        for (int32_t i = 0; i < 5; ++i) {
            const int64_t* p = attrs->GetAttrPointer<int64_t>(i);
            if (p != nullptr) {
                masks[i] = *p;
            }
        }
    }

    // 各输入 dtype
    ge::DataType specDt[4] = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
    for (int32_t i = 0; i < 4; ++i) {
        const gert::CompileTimeTensorDesc* desc = context->GetInputDesc(i);
        if (desc != nullptr) {
            specDt[i] = desc->GetDataType();
        }
    }
    const bool dtypeSame = (specDt[0] == specDt[1]) && (specDt[0] == specDt[2]) && (specDt[0] == specDt[3]);
    const bool specValidDtype = (specDt[0] == ge::DT_INT32 || specDt[0] == ge::DT_INT64) &&
                                (specDt[1] == ge::DT_INT32 || specDt[1] == ge::DT_INT64) &&
                                (specDt[2] == ge::DT_INT32 || specDt[2] == ge::DT_INT64) &&
                                (specDt[3] == ge::DT_INT32 || specDt[3] == ge::DT_INT64);

    // dy 元素字节数 & tilingKey
    int64_t elemBytes = 4;
    uint64_t tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_1);
    const gert::CompileTimeTensorDesc* dyDesc = context->GetInputDesc(4);
    if (dyDesc != nullptr) {
        const ge::DataType dt = dyDesc->GetDataType();
        if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
            elemBytes = 2;
            tilingKey = GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_0);
        }
    }

    tiling->rank = rank;
    tiling->specLen = specLen;
    tiling->dyNumel = dyNumel;
    tiling->dyRank = dyRank;
    tiling->beginMask = masks[0];
    tiling->endMask = masks[1];
    tiling->ellipsisMask = masks[2];
    tiling->newAxisMask = masks[3];
    tiling->shrinkMask = masks[4];
    tiling->shapeIsInt64 = (specDt[0] == ge::DT_INT64) ? 1 : 0;
    tiling->beginIsInt64 = (specDt[1] == ge::DT_INT64) ? 1 : 0;
    tiling->endIsInt64 = (specDt[2] == ge::DT_INT64) ? 1 : 0;
    tiling->stridesIsInt64 = (specDt[3] == ge::DT_INT64) ? 1 : 0;
    tiling->specDtypeSame = (dtypeSame && specValidDtype) ? 1 : 0;
    tiling->elemBytes = elemBytes;
    tiling->reserved = 0;

    /* 多核：kernel 按 y 的线性区间无同步切分（各核写互不重叠区间）。
     * yNumel 只能在 kernel 侧由 shape 数据算得，故这里固定给 8 核上限；
     * kernel 内对 yNumel < 4096 的小输出自动退化为仅 block 0 工作。 */
    constexpr int64_t MAX_BLOCKS = 8;
    int64_t blocks = 1;
    if (coreNum > 1) {
        blocks = (coreNum < MAX_BLOCKS) ? coreNum : MAX_BLOCKS;
    }
    if (blocks < 1) {
        blocks = 1;
    }
    context->SetBlockDim(static_cast<uint32_t>(blocks));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForStridedSliceGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct StridedSliceGradCompileInfo {};

IMPL_OP_OPTILING(StridedSliceGrad).Tiling(StridedSliceGradTilingFunc).TilingParse<StridedSliceGradCompileInfo>(TilingParseForStridedSliceGrad);

} // namespace optiling
