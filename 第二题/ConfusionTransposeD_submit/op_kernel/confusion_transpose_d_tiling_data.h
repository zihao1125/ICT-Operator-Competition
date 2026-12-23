#pragma once
#include <cstdint>

constexpr int32_t CONFUSION_MAX_RANK = 25; // gert::Shape::kMaxDimNum

struct ConfusionTransposeDTilingData {
    int64_t totalNum;
    int64_t blockElements;
    int64_t tileElements;
    int64_t rank;
    // Permuted dimensions and corresponding strides into the contiguous input.
    int64_t dims[CONFUSION_MAX_RANK];
    int64_t strides[CONFUSION_MAX_RANK];
};
