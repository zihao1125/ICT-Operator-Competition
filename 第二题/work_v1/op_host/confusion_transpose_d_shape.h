#pragma once
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include <limits>

namespace confusion {
static_assert(gert::Shape::kMaxDimNum <= CONFUSION_MAX_RANK, "tiling must hold a full GE shape");

struct Layout {
    gert::Shape source;  // Shape immediately before permute.
    gert::Shape output;
    int64_t axes[CONFUSION_MAX_RANK]{};
    int64_t elements = -1;
};

inline bool Multiply(int64_t& product, int64_t factor)
{
    if (factor && product > std::numeric_limits<int64_t>::max() / factor) return false;
    product *= factor;
    return true;
}

inline bool MakeLayout(const gert::Shape& input, const gert::RuntimeAttrs* attrs, Layout& layout)
{
    if (!attrs || attrs->GetAttrNum() < 3) return false;
    const auto* perm = attrs->GetListInt(0);
    const auto* shape = attrs->GetListInt(1);
    const auto* first = attrs->GetBool(2);
    if (!perm || !shape || !first || shape->GetSize() > gert::Shape::kMaxDimNum ||
        perm->GetSize() > gert::Shape::kMaxDimNum) return false;

    const bool unknownRank = input.GetDimNum() == 1 && input.GetDim(0) == -2;
    bool unknown = unknownRank;
    bool empty = false;
    for (size_t i = 0; i < input.GetDimNum() && !unknownRank; ++i) {
        const auto dim = input.GetDim(i);
        if (dim < -1) return false;
        unknown |= dim == -1;
        empty |= dim == 0;
    }
    layout.elements = empty ? 0 : (unknown ? -1 : input.GetShapeSize());
    if (!unknown && layout.elements < 0) return false;

    gert::Shape reshaped;
    int inferred = -1;
    int64_t product = 1;
    reshaped.SetDimNum(shape->GetSize());
    for (size_t i = 0; i < shape->GetSize(); ++i) {
        const int64_t dim = shape->GetData()[i];
        reshaped.SetDim(i, dim);
        if (dim == -1 && inferred == -1) inferred = static_cast<int>(i);
        else if (dim < 0 || !Multiply(product, dim)) return false;
    }
    if (inferred >= 0) {
        if (product == 0) return false;
        if (layout.elements >= 0) {
            if (layout.elements % product) return false;
            reshaped.SetDim(inferred, layout.elements / product);
        }
    } else if (layout.elements >= 0 && product != layout.elements) {
        return false;
    }

    layout.source = *first ? input : reshaped;
    const int64_t rank = static_cast<int64_t>(perm->GetSize());
    if (*first && unknownRank) {
        layout.source.SetDimNum(rank);
        for (int64_t i = 0; i < rank; ++i) layout.source.SetDim(i, -1);
    }
    if (static_cast<size_t>(rank) != layout.source.GetDimNum()) return false;
    bool used[CONFUSION_MAX_RANK]{};
    layout.output = reshaped;
    for (int64_t i = 0; i < rank; ++i) {
        int64_t axis = perm->GetData()[i];
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank || used[axis]) return false;
        used[axis] = true;
        layout.axes[i] = axis;
        if (!*first) layout.output.SetDim(i, reshaped.GetDim(axis));
    }
    return true;
}
} // namespace confusion
