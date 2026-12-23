/*!
 * \file sync_batch_norm_gather_stats_tiling.cpp
 * \brief SyncBatchNormGatherStats 算子 Tiling 实现
 *
 * 关键点：
 *   - 单核（blockDim = 1）：与官方 910B 参考实现一致，且规避多核大 shape 的运行期风险；
 *   - cNum 取 mean 元素数（通道数 C）；rows = total_sum 元素数 / C（常规为 1）；
 *   - tileLen 由 UB 容量按 ~128B/元素估算（kernel 侧 18 个 fp32 work buffer + 输入输出缓冲）；
 *   - sample_count 的 dtype（int32/int64）通过 countIsInt64 传给 kernel。
 */

#include <cstdint>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sync_batch_norm_gather_stats_tiling_data.h"
#include "../op_kernel/sync_batch_norm_gather_stats_tiling_key.h"

namespace optiling {

using namespace ge;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_BUDGET_BYTES_PER_ELEM = 128;
constexpr int64_t UB_RESERVE_BYTES = 8 * 1024;
constexpr int64_t MAX_TILE_LEN = 2048;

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

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum <= 0) {
        coreNum = 1;
    }
    ubSize = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0U) {
        ubSize = 192U * 1024U;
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

static ge::graphStatus SyncBatchNormGatherStatsTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0U;
    int64_t coreNum = 1;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    SyncBatchNormGatherStatsTilingData* tiling = context->GetTilingData<SyncBatchNormGatherStatsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* sumShape = context->GetInputShape(0);
    const gert::StorageShape* sqShape = context->GetInputShape(1);
    const gert::StorageShape* cntShape = context->GetInputShape(2);
    const gert::StorageShape* meanShape = context->GetInputShape(3);
    const gert::StorageShape* varShape = context->GetInputShape(4);
    (void)sqShape;
    OP_CHECK_NULL_WITH_CONTEXT(context, sumShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, meanShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    const int64_t sumNumel = ShapeNumel(sumShape);
    const int64_t cntNumel = ShapeNumel(cntShape);
    const int64_t meanNumel = ShapeNumel(meanShape);
    const int64_t varNumel = ShapeNumel(varShape);

    // 通道数 C：mean/variance 元素数（1-D [C] 或 [1, C]）
    int64_t cNum = meanNumel;
    if (cNum <= 0) {
        cNum = varNumel;
    }
    if (cNum <= 0) {
        const gert::Shape& ss = sumShape->GetStorageShape();
        const size_t nd = ss.GetDimNum();
        cNum = (nd >= 1U) ? ss.GetDim(nd - 1U) : 0;
    }
    // sample_count dtype（int32 / int64），决定计数字节数
    const gert::CompileTimeTensorDesc* cntDesc = context->GetInputDesc(2);
    const bool cntIsInt64 = (cntDesc != nullptr && cntDesc->GetDataType() == ge::DT_INT64);

    if (cNum <= 0) {
        // 空张量：显式清零 tiling，避免 kernel 读到未初始化字段
        tiling->cNum = 0;
        tiling->rows = 0;
        tiling->cntNum = 0;
        tiling->tileLen = 0;
        tiling->countIsInt64 = cntIsInt64 ? 1 : 0;
        tiling->reserved = 0;
        tiling->momentum = 0.0f;
        tiling->eps = 0.0f;
        uint64_t tilingKey = GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1);
        const gert::CompileTimeTensorDesc* inDesc = context->GetInputDesc(0);
        if (inDesc != nullptr &&
            (inDesc->GetDataType() == ge::DT_FLOAT16 || inDesc->GetDataType() == ge::DT_BF16)) {
            tilingKey = GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0);
        }
        context->SetBlockDim(1U);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 行数 N：total_sum 元素数 / C（常规样例为 1；[N, C] 时按行求和）
    int64_t rows = 1;
    if (sumNumel > 0 && (sumNumel % cNum) == 0) {
        rows = sumNumel / cNum;
        if (rows < 1) {
            rows = 1;
        }
    }

    // sample_count 缓存字节数（与 kernel 侧 Init 的公式保持一致）
    const int64_t cntNum = (cntNumel > 0) ? cntNumel : rows;
    int64_t cntBufBytes = ((cntNum * (cntIsInt64 ? 8 : 4) + 31) / 32) * 32;
    if (cntBufBytes < 256) {
        cntBufBytes = 256;
    }
    if (cntBufBytes > 65536) {
        cntBufBytes = 65536;
    }

    // UB 分块长度（kernel 侧每元素实际占用：float 98B / half 86B，另加 cntBuf 与对齐开销）
    int64_t avail = static_cast<int64_t>(ubSize) - cntBufBytes - UB_RESERVE_BYTES;
    if (avail < 8192) {
        avail = 8192;
    }
    int64_t tileLen = avail / UB_BUDGET_BYTES_PER_ELEM;
    if (tileLen > MAX_TILE_LEN) {
        tileLen = MAX_TILE_LEN;
    }
    if (tileLen > cNum) {
        tileLen = cNum;
    }
    // 提升多核并行度：至多让每个核处理 cNum/8 个通道（不小于 8 元素）
    const int64_t maxTileForParallel = (cNum >= 64) ? (cNum / 8) : cNum;
    if (tileLen > maxTileForParallel) {
        tileLen = maxTileForParallel;
    }
    if (tileLen >= 8) {
        tileLen = (tileLen / 8) * 8;
    }
    if (tileLen < 1) {
        tileLen = 1;
    }

    // 属性 momentum / eps（默认值与 def 一致）
    float momentum = 0.1f;
    float eps = 1e-5f;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* mPtr = attrs->GetAttrPointer<float>(0);
        if (mPtr != nullptr) {
            momentum = *mPtr;
        }
        const float* ePtr = attrs->GetAttrPointer<float>(1);
        if (ePtr != nullptr) {
            eps = *ePtr;
        }
    }

    tiling->cNum = cNum;
    tiling->rows = rows;
    tiling->cntNum = cntNum;
    tiling->tileLen = tileLen;
    tiling->countIsInt64 = cntIsInt64 ? 1 : 0;
    tiling->reserved = 0;
    tiling->momentum = momentum;
    tiling->eps = eps;

    // 多核并行：按 tile 粒度切分通道，最多使用 8 个 AIV 核
    int64_t blocks = (cNum + tileLen - 1) / tileLen;
    if (blocks > coreNum) {
        blocks = coreNum;
    }
    if (blocks > 8) {
        blocks = 8;
    }
    if (blocks < 1) {
        blocks = 1;
    }
    context->SetBlockDim(static_cast<uint32_t>(blocks));

    // 根据输入 dtype 选择 tilingKey：half/bf16 -> MODE_0（T=half），其余 -> MODE_1（T=float）
    uint64_t tilingKey = GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1);
    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr &&
        (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSyncBatchNormGatherStats([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SyncBatchNormGatherStatsCompileInfo {};

IMPL_OP_OPTILING(SyncBatchNormGatherStats).Tiling(SyncBatchNormGatherStatsTilingFunc).TilingParse<SyncBatchNormGatherStatsCompileInfo>(TilingParseForSyncBatchNormGatherStats);

} // namespace optiling
