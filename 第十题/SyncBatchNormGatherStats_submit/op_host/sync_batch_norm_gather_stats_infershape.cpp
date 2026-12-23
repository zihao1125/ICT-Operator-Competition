/*!
 * \file sync_batch_norm_gather_stats_infershape.cpp
 * \brief SyncBatchNormGatherStats 算子形状推导实现
 *
 * 语义（与官方 op_host/sync_batch_norm_gather_stats_infershape.cpp 一致）：
 *   输入 total_sum / total_square_sum: [N, C]（兼容 1-D [C]）
 *        sample_count: [N]
 *        mean / variance: [C]
 *   输出 batch_mean / batch_invstd / new_mean / new_variance 均为 1-D [C]。
 */

#include <cstdint>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeSyncBatchNormGatherStats(gert::InferShapeContext* context)
{
    const gert::Shape* sumShape = context->GetInputShape(0);
    const gert::Shape* sqShape = context->GetInputShape(1);
    const gert::Shape* cntShape = context->GetInputShape(2);
    const gert::Shape* meanShape = context->GetInputShape(3);
    const gert::Shape* varShape = context->GetInputShape(4);
    (void)sqShape;
    (void)cntShape;

    // 通道数 C：优先取 mean / variance 的最后一维；回退到 total_sum 的最后一维
    int64_t channel = -1;
    if (meanShape != nullptr && meanShape->GetDimNum() >= 1U) {
        channel = meanShape->GetDim(meanShape->GetDimNum() - 1U);
    }
    if (channel <= 0 && varShape != nullptr && varShape->GetDimNum() >= 1U) {
        channel = varShape->GetDim(varShape->GetDimNum() - 1U);
    }
    if (channel <= 0 && sumShape != nullptr && sumShape->GetDimNum() >= 1U) {
        channel = sumShape->GetDim(sumShape->GetDimNum() - 1U);
    }

    // 四个输出恒为 1-D [C]
    for (size_t i = 0; i < 4; ++i) {
        gert::Shape* outShape = context->GetOutputShape(i);
        if (outShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        outShape->SetDimNum(1U);
        outShape->SetDim(0U, channel);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SyncBatchNormGatherStats).InferShape(InferShapeSyncBatchNormGatherStats);

} // namespace ops
