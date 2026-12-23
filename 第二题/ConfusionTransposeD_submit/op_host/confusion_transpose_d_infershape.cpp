#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "confusion_transpose_d_shape.h"

namespace ops {
static ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    confusion::Layout layout;
    if (!input || !output || !confusion::MakeLayout(*input, context->GetAttrs(), layout))
        return ge::GRAPH_FAILED;
    *output = layout.output;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ConfusionTransposeD).InferShape(InferShapeConfusionTransposeD);
} // namespace ops
