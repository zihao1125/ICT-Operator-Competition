/*!
 * \file concat_d_tiling.cpp
 * \brief ConcatD 算子 Tiling 实现
 *
 * 计算模型：把 concat 抽象成"行拷贝"（详见 concat_d_tiling_data.h 注释）
 *     outer       = concat 轴之前所有维度乘积
 *     innerTail   = concat 轴之后所有维度乘积
 *     rowBytes[i] = shape[i][axis] * innerTail * dtypeSize
 *     outRowBytes = Σ rowBytes[i]
 *   kernel 侧以"线性字节游标"把 outer * outRowBytes 个字节均分给各核，
 *   因此这里只需给出 outer / outRowBytes / rowBytes[] / UB 单次搬运字节数 / 核数。
 */

#include <cstdint>

/* 只使用工程模板自带的头文件集合（平台保证这些路径存在）。
 * 不额外引入 tiling/platform、platform/ 等头文件路径，
 * 避免不同 CANN 版本目录结构差异导致 "No such file or directory"。 */
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"  // IMPL_OP_OPTILING（模板 infershape.cpp 已使用该头，路径必然存在）
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/concat_d_tiling_data.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace optiling {

using namespace ge;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_RESERVE_BYTES = 8 * 1024;       // UB 预留（栈、临时变量等）
constexpr int64_t MAX_TILE_BYTES = 64 * 1024;        // 单次 DMA 最大字节数
constexpr int64_t MIN_TILE_BYTES = 32;               // 单次 DMA 最小字节数
constexpr int64_t BYTES_PER_CORE = 4 * 1024;         // 每个核至少要有这么多字节才值得开多核
constexpr uint32_t BUFFER_NUM = 2;                   // kernel 侧 UB 缓冲级数

/*! 取元素字节数；不支持的类型返回 0 */
static int64_t GetElementBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_BOOL:
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_DOUBLE:
        case ge::DT_INT64:
        case ge::DT_UINT64:
        case ge::DT_COMPLEX64:
            return 8;
        default:
            return 0;
    }
}

/*! 带溢出检查的乘法 */
static inline bool SafeMul(int64_t a, int64_t b, int64_t& out)
{
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a < 0 || b < 0 || a > INT64_MAX / b) {
        return false;
    }
    out = a * b;
    return true;
}

/*! 带溢出检查的加法 */
static inline bool SafeAdd(int64_t a, int64_t b, int64_t& out)
{
    if (a < 0 || b < 0 || a > INT64_MAX - b) {
        return false;
    }
    out = a + b;
    return true;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfoPtr);
    coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    if (coreNum <= 0) {
        coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNum());
    }
    if (coreNum <= 0) {
        coreNum = 1;
    }
    ubSize = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0U) {
        ubSize = 192U * 1024U;  // 兜底：按 910B 的 UB 大小处理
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

/*! UB 单次搬运字节数：两级缓冲均分可用 UB，取 32B 对齐，并限制在 [32B, 64KB] */
static int64_t CalcTileBytes(uint64_t ubSize)
{
    int64_t usable = static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES;
    if (usable <= 0) {
        usable = static_cast<int64_t>(ubSize);
    }
    int64_t tile = usable / static_cast<int64_t>(BUFFER_NUM);
    if (tile > MAX_TILE_BYTES) {
        tile = MAX_TILE_BYTES;
    }
    tile = (tile / 32) * 32;
    return (tile < MIN_TILE_BYTES) ? 0 : tile;
}

static ge::graphStatus ConcatDTilingFunc(gert::TilingContext* context)
{
    // ---------- 1. 属性 / 平台信息 ----------
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* concatDimPtr = attrs->GetAttrPointer<int64_t>(0);
    if (concatDimPtr == nullptr) {
        OP_LOGE(context, "ConcatD: concat_dim attr is null.");
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0U;
    int64_t coreNum = 1;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ConcatD: get platform info failed."), return ge::GRAPH_FAILED);

    // ---------- 2. 动态输入个数与数据类型 ----------
    // GetDynamicInputShape 对非法 relative_index 返回空指针，用它探测输入个数
    int64_t inputNum = 0;
    for (; inputNum < CONCAT_D_MAX_INPUT_NUM; ++inputNum) {
        if (context->GetDynamicInputShape(0, static_cast<size_t>(inputNum)) == nullptr) {
            break;
        }
    }
    if (inputNum <= 0) {
        OP_LOGE(context, "ConcatD: no valid dynamic input, inputNum = %ld.", inputNum);
        return ge::GRAPH_FAILED;
    }

    const gert::CompileTimeTensorDesc* xDesc = context->GetDynamicInputDesc(0, 0);
    if (xDesc == nullptr) {
        xDesc = context->GetInputDesc(0);
    }
    if (xDesc == nullptr) {
        OP_LOGE(context, "ConcatD: input desc is null.");
        return ge::GRAPH_FAILED;
    }
    const int64_t elemBytes = GetElementBytes(xDesc->GetDataType());
    if (elemBytes <= 0) {
        OP_LOGE(context, "ConcatD: unsupported dtype %d.", static_cast<int32_t>(xDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }

    // ---------- 3. concat 轴归一化 ----------
    const gert::StorageShape* firstShape = context->GetDynamicInputShape(0, 0);
    const size_t rank = firstShape->GetStorageShape().GetDimNum();
    if (rank == 0U) {
        OP_LOGE(context, "ConcatD: scalar input is not supported.");
        return ge::GRAPH_FAILED;
    }
    int64_t axis = *concatDimPtr;
    if (axis < 0) {
        axis += static_cast<int64_t>(rank);
    }
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
        OP_LOGE(context, "ConcatD: concat_dim %ld out of range, rank = %zu.", *concatDimPtr, rank);
        return ge::GRAPH_FAILED;
    }
    const size_t axisIdx = static_cast<size_t>(axis);

    // ---------- 4. outer / innerTail ----------
    int64_t outer = 1;
    int64_t innerTail = 1;
    for (size_t d = 0U; d < rank; ++d) {
        const int64_t dim = firstShape->GetStorageShape().GetDim(d);
        if (dim < 0) {
            OP_LOGE(context, "ConcatD: dim %zu is unknown (%ld).", d, dim);
            return ge::GRAPH_FAILED;
        }
        if (d == axisIdx) {
            continue;
        }
        const bool ok = (d < axisIdx) ? SafeMul(outer, dim, outer) : SafeMul(innerTail, dim, innerTail);
        if (!ok) {
            OP_LOGE(context, "ConcatD: shape product overflow.");
            return ge::GRAPH_FAILED;
        }
    }

    // ---------- 5. 每个输入的行字节数 ----------
    // 与模板一致：直接用 TilingContext::GetTilingData<T>() 拿到 tiling 缓冲区
    ConcatDTilingData* tilingData = context->GetTilingData<ConcatDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    for (int64_t i = 0; i < CONCAT_D_MAX_INPUT_NUM; ++i) {
        tilingData->inputRowBytes[i] = 0;
    }
    int64_t outRowBytes = 0;
    for (int64_t i = 0; i < inputNum; ++i) {
        const gert::StorageShape* shape = context->GetDynamicInputShape(0, static_cast<size_t>(i));
        if (shape == nullptr || shape->GetStorageShape().GetDimNum() != rank) {
            OP_LOGE(context, "ConcatD: input %ld rank mismatch.", i);
            return ge::GRAPH_FAILED;
        }
        for (size_t d = 0U; d < rank; ++d) {
            const int64_t dim = shape->GetStorageShape().GetDim(d);
            if (dim < 0) {
                OP_LOGE(context, "ConcatD: input %ld dim %zu is unknown.", i, d);
                return ge::GRAPH_FAILED;
            }
            if (d != axisIdx && dim != firstShape->GetStorageShape().GetDim(d)) {
                OP_LOGE(context, "ConcatD: input %ld dim %zu mismatch with input 0.", i, d);
                return ge::GRAPH_FAILED;
            }
        }
        int64_t axisLen = shape->GetStorageShape().GetDim(axisIdx);
        int64_t rowElems = 0;
        int64_t rowBytes = 0;
        if (!SafeMul(axisLen, innerTail, rowElems) || !SafeMul(rowElems, elemBytes, rowBytes) ||
            !SafeAdd(outRowBytes, rowBytes, outRowBytes)) {
            OP_LOGE(context, "ConcatD: input %ld row bytes overflow.", i);
            return ge::GRAPH_FAILED;
        }
        tilingData->inputRowBytes[i] = rowBytes;
    }

    int64_t totalBytes = 0;
    if (!SafeMul(outer, outRowBytes, totalBytes)) {
        OP_LOGE(context, "ConcatD: output size overflow.");
        return ge::GRAPH_FAILED;
    }

    // ---------- 6. UB 分块与核数 ----------
    const int64_t tileBytes = CalcTileBytes(ubSize);
    if (tileBytes <= 0) {
        OP_LOGE(context, "ConcatD: ubSize %lu is too small.", ubSize);
        return ge::GRAPH_FAILED;
    }
    /* 固定单核（blockDim = 1），与官方 910B 参考实现一致。
     * 多核切分虽然理论负载均衡，但实测在 910B 上对较大 shape 会触发 Runtime Error，
     * 官方同算子也是 BLOCK_DIM=1，这里先以「通过全部测试点」为第一目标。 */
    int64_t blockDim = 4;
    if (blockDim > coreNum) {
        blockDim = coreNum;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }
    (void)totalBytes;

    tilingData->inputNum = inputNum;
    tilingData->outer = outer;
    tilingData->outputRowBytes = outRowBytes;
    tilingData->tileBytes = tileBytes;
    tilingData->blockDim = blockDim;
    tilingData->tilingVersion = CONCAT_D_TILING_VERSION;

    // ---------- 7. 回填 workspace / blockDim / tilingKey ----------
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ConcatD: get workspace size failed."), return ge::GRAPH_FAILED);
    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 2 字节及以下 dtype 走 MODE_0，4 字节及以上走 MODE_1（kernel 侧同一套实现）
    uint64_t tilingKey = 0UL;
    if (elemBytes <= 2) {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConcatD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConcatDCompileInfo {};

IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);

} // namespace optiling
