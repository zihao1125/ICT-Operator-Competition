/*!
 * \file multilabel_margin_loss_tiling.cpp
 * \brief MultilabelMarginLoss 算子 Tiling 实现
 *
 * 单核（blockDim=1）AIV-only 标量实现。
 * tiling 只传元信息：N、C、K、reduction 编码、x dtype 编码。
 * tilingKey：MODE_0=FLOAT16, MODE_1=FLOAT32, MODE_2=BF16。
 */

#include <cstdint>
#include <cstring>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/multilabel_margin_loss_tiling_data.h"
#include "../op_kernel/multilabel_margin_loss_tiling_key.h"

namespace optiling {

using namespace ge;

constexpr uint32_t WS_SYS_SIZE = 512U;  // 多核 mean/sum 软同步：flag 区 0..255B + 各核部分和 256..287B
constexpr int64_t MULTI_CORE_MIN_N = 2;  // mean/sum 行数达到该阈值即按行多核（软同步归约）
constexpr int64_t MAX_BLOCKS = 8;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t& coreNum)
{
    coreNum = 1;
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const int64_t n = ascendcPlatform.GetCoreNumAiv();
    if (n > 0) {
        coreNum = n;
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

static int64_t ReductionCode(const char* s)
{
    if (s == nullptr) {
        return 1;
    }
    if (strcmp(s, "none") == 0) {
        return 0;
    }
    if (strcmp(s, "sum") == 0) {
        return 2;
    }
    if (strcmp(s, "mean") == 0) {
        return 1;
    }
    return 1;
}

static ge::graphStatus MultilabelMarginLossTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    MultilabelMarginLossTilingData* tiling = context->GetTilingData<MultilabelMarginLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* tShape = context->GetInputShape(1);

    int64_t N = 1;
    int64_t C = 0;
    if (xShape != nullptr) {
        const gert::Shape& xs = xShape->GetStorageShape();
        const size_t rank = xs.GetDimNum();
        if (rank >= 2) {
            N = xs.GetDim(0);
            C = xs.GetDim(1);
        } else if (rank == 1) {
            N = 1;
            C = xs.GetDim(0);
        }
    }
    int64_t K = 0;
    if (tShape != nullptr) {
        const gert::Shape& ts = tShape->GetStorageShape();
        const size_t rank = ts.GetDimNum();
        if (rank >= 2) {
            K = ts.GetDim(1);
        } else if (rank == 1) {
            K = ts.GetDim(0);
        }
    }

    int64_t reduction = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* rs = attrs->GetAttrPointer<char>(0);
        if (rs != nullptr) {
            reduction = ReductionCode(rs);
        }
    }

    ge::DataType xDt = ge::DT_FLOAT;
    if (context->GetInputDesc(0) != nullptr) {
        xDt = context->GetInputDesc(0)->GetDataType();
    }
    int64_t xDtype = 1;
    uint64_t tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_1);
    if (xDt == ge::DT_FLOAT16) {
        xDtype = 0;
        tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_0);
    } else if (xDt == ge::DT_BF16) {
        xDtype = 2;
        tilingKey = GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_2);
    }

    tiling->N = N;
    tiling->C = C;
    tiling->K = K;
    tiling->reduction = reduction;
    tiling->xDtype = xDtype;
    tiling->reserved = 0;

    // reduction=none 时各行输出互不依赖，可按行无同步多核切分；
    // mean/sum 在 N >= MULTI_CORE_MIN_N 时也按行多核，循环结束后用 workspace + 软件 SyncAll 归约各核部分和。
    uint32_t blockDim = 1U;
    const bool multiCore = (reduction == 0) ? (N >= 2 && C > 0) : (N >= MULTI_CORE_MIN_N && C > 0);
    if (multiCore) {
        int64_t coreNum = 1;
        (void)GetPlatformInfo(context, coreNum);
        int64_t blocks = N;
        if (blocks > coreNum) {
            blocks = coreNum;
        }
        if (blocks > MAX_BLOCKS) {
            blocks = MAX_BLOCKS;
        }
        if (blocks < 1) {
            blocks = 1;
        }
        blockDim = static_cast<uint32_t>(blocks);
    }
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMultilabelMarginLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MultilabelMarginLossCompileInfo {};

IMPL_OP_OPTILING(MultilabelMarginLoss).Tiling(MultilabelMarginLossTilingFunc).TilingParse<MultilabelMarginLossCompileInfo>(TilingParseForMultilabelMarginLoss);

} // namespace optiling
