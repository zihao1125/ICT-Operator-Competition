/*!
 * \file concat_d_infershape.cpp
 * \brief ConcatD 算子形状推导实现
 *
 * 规则（与 TBE/Ascend C 原生 ConcatD 完全一致）：
 *   1. 所有输入秩相同；除 concat 轴外，各维长度必须一致；
 *   2. 输出形状 = 输入 0 的形状，仅 concat 轴长度变为所有输入该轴长度之和；
 *   3. concat_dim 允许为负（-rank <= concat_dim < rank）。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "../op_kernel/concat_d_tiling_data.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeConcatD(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* concatDimPtr = attrs->GetAttrPointer<int64_t>(0);
    if (concatDimPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outShape = context->GetOutputShape(0);
    const gert::Shape* firstShape = context->GetDynamicInputShape(0, 0);
    if (outShape == nullptr || firstShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const size_t rank = firstShape->GetDimNum();
    if (rank == 0U) {
        // 0 维标量无法 concat
        return ge::GRAPH_FAILED;
    }
    int64_t axis = *concatDimPtr;
    if (axis < 0) {
        axis += static_cast<int64_t>(rank);
    }
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
        return ge::GRAPH_FAILED;
    }
    const size_t axisIdx = static_cast<size_t>(axis);

    // 动态输入个数：GetDynamicInputShape 对非法 relative_index 返回空指针，用它做上界探测
    int64_t inputNum = 0;
    for (; inputNum < CONCAT_D_MAX_INPUT_NUM; ++inputNum) {
        if (context->GetDynamicInputShape(0, static_cast<size_t>(inputNum)) == nullptr) {
            break;
        }
    }
    if (inputNum <= 0) {
        return ge::GRAPH_FAILED;
    }

    int64_t axisSum = 0;
    for (int64_t i = 0; i < inputNum; ++i) {
        const gert::Shape* shape = context->GetDynamicInputShape(0, static_cast<size_t>(i));
        if (shape == nullptr || shape->GetDimNum() != rank) {
            return ge::GRAPH_FAILED;
        }
        for (size_t d = 0U; d < rank; ++d) {
            if (d != axisIdx && shape->GetDim(d) != firstShape->GetDim(d)) {
                // 非 concat 轴长度必须一致
                return ge::GRAPH_FAILED;
            }
        }
        axisSum += shape->GetDim(axisIdx);
    }

    *outShape = *firstShape;
    outShape->SetDim(axisIdx, axisSum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD);

} // namespace ops
