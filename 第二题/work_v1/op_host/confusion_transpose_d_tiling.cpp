#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "confusion_transpose_d_shape.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"
#include <algorithm>

namespace optiling {
static int WidthKey(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT8: case ge::DT_UINT8: return 0;
        case ge::DT_FLOAT16: case ge::DT_BF16: case ge::DT_INT16: case ge::DT_UINT16: return 1;
        case ge::DT_FLOAT: case ge::DT_INT32: case ge::DT_UINT32: return 2;
        case ge::DT_INT64: case ge::DT_UINT64: return 3;
        default: return -1;
    }
}

static void SetPermutation(const confusion::Layout& layout, ConfusionTransposeDTilingData& data)
{
    if (layout.elements == 0) return;
    const int rank = static_cast<int>(layout.source.GetDimNum());
    int64_t sourceStride[CONFUSION_MAX_RANK];
    int64_t stride = 1;
    for (int axis = rank - 1; axis >= 0; --axis) {
        sourceStride[axis] = stride;
        stride *= layout.source.GetDim(axis);
    }
    for (int i = 0; i < rank; ++i) {
        const auto axis = layout.axes[i];
        const int64_t dim = layout.source.GetDim(axis);
        if (dim == 1) continue;
        // Adjacent axes that are contiguous in input remain one contiguous run.
        if (data.rank && data.strides[data.rank - 1] == sourceStride[axis] * dim) {
            data.dims[data.rank - 1] *= dim;
            data.strides[data.rank - 1] = sourceStride[axis];
        } else {
            data.dims[data.rank] = dim;
            data.strides[data.rank++] = sourceStride[axis];
        }
    }
}

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* output = context->GetOutputShape(0);
    const auto* desc = context->GetInputDesc(0);
    auto* platformInfo = context->GetPlatformInfo();
    auto* data = context->GetTilingData<ConfusionTransposeDTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    confusion::Layout layout;
    if (!input || !output || !desc || !platformInfo || !data || !workspace ||
        !confusion::MakeLayout(input->GetStorageShape(), context->GetAttrs(), layout) ||
        layout.elements < 0 || output->GetStorageShape() != layout.output) return ge::GRAPH_FAILED;
    const int key = WidthKey(desc->GetDataType());
    if (key < 0 || layout.elements > (std::numeric_limits<int64_t>::max() >> key))
        return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const auto cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (!cores || ubBytes < 32) return ge::GRAPH_FAILED;

    *data = {};
    data->totalNum = layout.elements;
    SetPermutation(layout, *data);
    const int64_t tileBytes = std::min<uint64_t>(ubBytes, 8192) / 32 * 32;
    data->tileElements = tileBytes >> key;
    const int64_t tiles = layout.elements ? 1 + (layout.elements - 1) / data->tileElements : 1;
    const int64_t blocks = std::min<int64_t>(cores, tiles);
    data->blockElements = blocks == 1 ? std::max<int64_t>(layout.elements, 1)
                                      : (1 + (tiles - 1) / blocks) * data->tileElements;
    context->SetBlockDim(layout.elements ? 1 + (layout.elements - 1) / data->blockElements : 1);
    context->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(key)));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};
static ge::graphStatus TilingParseForConfusionTransposeD(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(ConfusionTransposeD).Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);
} // namespace optiling
