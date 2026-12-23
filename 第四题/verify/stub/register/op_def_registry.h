#pragma once
#include "ge_types.h"
#include "exe_graph/runtime/tiling_context.h"
struct ImplOpTilingHelper2 {
    explicit ImplOpTilingHelper2(const char*) {}
    ImplOpTilingHelper2& Tiling(ge::graphStatus (*)(gert::TilingContext*)) { return *this; }
    template <typename T> ImplOpTilingHelper2& TilingParse(ge::graphStatus (*)(gert::TilingParseContext*)) { return *this; }
};
#ifndef IMPL_OP_OPTILING
#define IMPL_OP_OPTILING(op) static ImplOpTilingHelper2 g_optiling_##op = ImplOpTilingHelper2(#op)
#endif
