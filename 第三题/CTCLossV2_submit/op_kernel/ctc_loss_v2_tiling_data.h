#pragma once
#include <cstdint>
struct CtcLossV2TilingData {
    int64_t time, batch, classes, targetStride, width;
    int64_t blank, zeroInfinity, capacity;
    int64_t input64, target64;
};
