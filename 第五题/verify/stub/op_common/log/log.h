#pragma once
#include "ge_types.h"
#define OP_LOGE(ctx, fmt, ...) ((void)(ctx))
#define OP_CHECK_IF(cond, logExpr, action) \
    do { if (cond) { logExpr; action; } } while (0)
#define OP_CHECK_NULL_WITH_CONTEXT(ctx, ptr) \
    do { if ((ptr) == nullptr) { return ge::GRAPH_FAILED; } } while (0)
