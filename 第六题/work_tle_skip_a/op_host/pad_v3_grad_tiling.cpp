/*!
 * \file pad_v3_grad_tiling.cpp
 * \brief PadV3Grad 算子 Tiling 实现
 *
 * 单核（blockDim = 1）+ AIV-only 任务。
 * paddings 是 GM 上的数据张量（kernel 侧读取），tiling 只传元信息：
 *   rank、x/y 各维与元素总数、mode 编码、paddings_contiguous、paddings 是否 int64、x dtype 编码。
 * tilingKey：MODE_0=FLOAT16, MODE_1=FLOAT, MODE_2=BF16。
 */

#include <cstdint>
#include <cstring>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/pad_v3_grad_tiling_data.h"
#include "../op_kernel/pad_v3_grad_tiling_key.h"

namespace optiling {

using namespace ge;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_RANK = 8;
constexpr int64_t ACC_CAP_T = 8192;   // 与 kernel 侧 ACC_CAP 一致：y 累加分块容量
constexpr int64_t MAX_BLOCKS = 8;      // 非 constant 模式多核上限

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

static int64_t ModeCode(const char* s)
{
    if (s == nullptr) {
        return 2;
    }
    if (strcmp(s, "constant") == 0) {
        return 0;
    }
    if (strcmp(s, "edge") == 0 || strcmp(s, "replicate") == 0) {
        return 1;
    }
    if (strcmp(s, "reflect") == 0) {
        return 2;
    }
    if (strcmp(s, "symmetric") == 0) {
        return 3;
    }
    if (strcmp(s, "circular") == 0) {
        return 4;
    }
    return 2;
}

static ge::graphStatus PadV3GradTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    PadV3GradTilingData* tiling = context->GetTilingData<PadV3GradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* pShape = context->GetInputShape(1);
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    (void)pShape;

    int64_t rank = 0;
    int64_t xDims[MAX_RANK];
    int64_t yDims[MAX_RANK];
    for (int64_t i = 0; i < MAX_RANK; ++i) {
        xDims[i] = 1;
        yDims[i] = 1;
    }
    if (xShape != nullptr) {
        const gert::Shape& xs = xShape->GetStorageShape();
        rank = static_cast<int64_t>(xs.GetDimNum());
        if (rank > MAX_RANK) {
            rank = MAX_RANK;
        }
        for (int64_t i = 0; i < rank; ++i) {
            xDims[i] = xs.GetDim(i);
        }
    }
    if (yShape != nullptr) {
        const gert::Shape& ys = yShape->GetStorageShape();
        const int64_t yrank = static_cast<int64_t>(ys.GetDimNum());
        for (int64_t i = 0; i < rank && i < yrank; ++i) {
            yDims[i] = ys.GetDim(i);
        }
    }
    const int64_t xNumel = ShapeNumel(xShape);
    const int64_t yNumel = ShapeNumel(yShape);

    int64_t mode = 2;
    int64_t padsContig = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* ms = attrs->GetAttrPointer<char>(0);
        if (ms != nullptr) {
            mode = ModeCode(ms);
        }
        const bool* pc = attrs->GetAttrPointer<bool>(1);
        if (pc != nullptr) {
            padsContig = (*pc) ? 1 : 0;
        }
    }

    ge::DataType xDt = ge::DT_FLOAT;
    ge::DataType pDt = ge::DT_INT32;
    if (context->GetInputDesc(0) != nullptr) {
        xDt = context->GetInputDesc(0)->GetDataType();
    }
    if (context->GetInputDesc(1) != nullptr) {
        pDt = context->GetInputDesc(1)->GetDataType();
    }
    int64_t xDtype = 1;
    uint64_t tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_1);
    if (xDt == ge::DT_FLOAT16) {
        xDtype = 0;
        tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_0);
    } else if (xDt == ge::DT_BF16) {
        xDtype = 2;
        tilingKey = GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_2);
    }

    tiling->rank = rank;
    tiling->xNumel = xNumel;
    tiling->yNumel = yNumel;
    tiling->mode = mode;
    tiling->padsContig = padsContig;
    tiling->padsIs64 = (pDt == ge::DT_INT64) ? 1 : 0;
    tiling->xDtype = xDtype;
    tiling->reserved = 0;
    for (int64_t i = 0; i < MAX_RANK; ++i) {
        tiling->xDims[i] = xDims[i];
        tiling->yDims[i] = yDims[i];
    }

    // 多核：非 constant 模式按 y 线性分块（tile）切分（tile 由 kernel 按 core 数均分），各核写互不相交的 tile；
    // constant 模式按 y 行切分，各核写互不相交的行段。
    uint32_t blockDim = 1U;
    int64_t coreNum = 1;
    (void)GetPlatformInfo(context, coreNum);
    if (coreNum < 1) {
        coreNum = 1;
    }
    if (yNumel > 0) {
        int64_t blocks = coreNum;
        if (blocks > MAX_BLOCKS) {
            blocks = MAX_BLOCKS;
        }
        if (mode != 0) {
            if (blocks > yNumel) {
                blocks = yNumel;
            }
        } else {
            const int64_t yLast = yDims[rank > 0 ? rank - 1 : 0];
            if (yLast <= 0 || yNumel % yLast != 0) {
                blocks = 1;
            } else {
                const int64_t rows = yNumel / yLast;
                if (blocks > rows) {
                    blocks = rows;
                }
            }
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

static ge::graphStatus TilingParseForPadV3Grad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct PadV3GradCompileInfo {};

IMPL_OP_OPTILING(PadV3Grad).Tiling(PadV3GradTilingFunc).TilingParse<PadV3GradCompileInfo>(TilingParseForPadV3Grad);

} // namespace optiling
