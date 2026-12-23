/*!
 * \file layer_norm_v3_infershape.cpp
 * \brief LayerNormV3 算子形状推导实现
 *
 * y 形状与 x 相同；mean / rstd 形状为 x 在 begin_norm_axis 及之后各维置 1。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeLayerNormV3(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    gert::Shape* mean_shape = context->GetOutputShape(1);
    gert::Shape* rstd_shape = context->GetOutputShape(2);
    if (x_shape == nullptr || y_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *y_shape = *x_shape;

    int64_t rank = static_cast<int64_t>(x_shape->GetDimNum());
    int64_t beginNormAxis = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* p = attrs->GetAttrPointer<int64_t>(0);
        if (p != nullptr) {
            beginNormAxis = *p;
        }
    }
    if (beginNormAxis < 0) {
        beginNormAxis += rank;
    }
    if (beginNormAxis < 0) {
        beginNormAxis = 0;
    }
    if (beginNormAxis > rank) {
        beginNormAxis = rank;
    }

    if (mean_shape != nullptr) {
        mean_shape->SetDimNum(static_cast<size_t>(rank));
        for (int64_t i = 0; i < rank; ++i) {
            mean_shape->SetDim(static_cast<size_t>(i), (i >= beginNormAxis) ? 1 : x_shape->GetDim(static_cast<size_t>(i)));
        }
    }
    if (rstd_shape != nullptr) {
        rstd_shape->SetDimNum(static_cast<size_t>(rank));
        for (int64_t i = 0; i < rank; ++i) {
            rstd_shape->SetDim(static_cast<size_t>(i), (i >= beginNormAxis) ? 1 : x_shape->GetDim(static_cast<size_t>(i)));
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LayerNormV3).InferShape(InferShapeLayerNormV3);

} // namespace ops
