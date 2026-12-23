#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeLayerNormV3(gert::InferShapeContext *ctx)
{
    const auto *x = ctx->GetInputShape(0);
    const auto *attrs = ctx->GetAttrs();
    auto *y = ctx->GetOutputShape(0);
    if (!x || !attrs || !y || !attrs->GetInt(0) || !attrs->GetInt(1)) return ge::GRAPH_FAILED;
    *y = *x;
    gert::Shape stats = *x;
    if (!(x->GetDimNum() == 1 && x->GetDim(0) == -2)) {
        const int64_t rank = x->GetDimNum();
        int64_t axis = *attrs->GetInt(0), param = *attrs->GetInt(1);
        if (axis < 0) axis += rank;
        if (param < 0) param += rank;
        if (axis < 0 || axis >= rank || param < 0 || param >= rank) return ge::GRAPH_FAILED;
        for (int64_t i=axis; i<rank; ++i) stats.SetDim(i,1);
    }
    for (int i=1; i<=2; ++i) {
        auto *out=ctx->GetOutputShape(i);
        if (out) *out=stats;
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LayerNormV3).InferShape(InferShapeLayerNormV3);
} // namespace ops
