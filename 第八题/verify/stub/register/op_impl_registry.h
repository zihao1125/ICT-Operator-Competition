#pragma once
#include "ge_types.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tiling_context.h"

struct ImplOpInferShapeHelper {
    explicit ImplOpInferShapeHelper(const char*) {}
    ImplOpInferShapeHelper& InferShape(ge::graphStatus (*)(gert::InferShapeContext*)) { return *this; }
};
struct ImplOpTilingHelper {
    explicit ImplOpTilingHelper(const char*) {}
    ImplOpTilingHelper& Tiling(ge::graphStatus (*)(gert::TilingContext*)) { return *this; }
    template <typename T> ImplOpTilingHelper& TilingParse(ge::graphStatus (*)(gert::TilingParseContext*))
    { return *this; }
};
#define IMPL_OP_INFERSHAPE(op) static ImplOpInferShapeHelper g_infer_##op = ImplOpInferShapeHelper(#op)
#define IMPL_OP_OPTILING(op) static ImplOpTilingHelper g_tiling_##op = ImplOpTilingHelper(#op)
