#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include <limits>

namespace ops {
static ge::graphStatus InferShapeCtcLossV2(gert::InferShapeContext* ctx)
{
    const auto *x = ctx->GetInputShape(0);
    const auto *y = ctx->GetInputShape(1);
    auto *loss = ctx->GetOutputShape(0);
    auto *alpha = ctx->GetOutputShape(1);
    if (!x || !y || !loss || !alpha || x->GetDimNum()!=3 ||
        (y->GetDimNum()!=1 && y->GetDimNum()!=2)) return ge::GRAPH_FAILED;
    const int64_t n = x->GetDim(1);
    // Only the last output dimension depends on target_lengths.
    int64_t width = -1;
    const auto *lens = ctx->GetInputTensor(3);
    if (n > 0 && lens && lens->GetData<uint8_t>() && lens->GetShapeSize()==n) {
        int64_t s = 0;
        for (int64_t i=0; i<n; ++i) {
            int64_t len = lens->GetDataType()==ge::DT_INT64 ?
                lens->GetData<int64_t>()[i] : lens->GetData<int32_t>()[i];
            if (len < 0 || len > (std::numeric_limits<int64_t>::max()-1)/2) return ge::GRAPH_FAILED;
            if (len > s) s = len;
        }
        width = 2*s+1;
    }
    *loss = gert::Shape{n};
    *alpha = gert::Shape{n, x->GetDim(0), width};
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(CtcLossV2).InferShape(InferShapeCtcLossV2).InputsDataDependency({3});
} // namespace ops
