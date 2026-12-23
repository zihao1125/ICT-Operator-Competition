#pragma once
#include <cstdint>
struct LayerNormV3TilingData {
    int64_t rows, cols, params, tile;
    float epsilon;
    uint32_t repeats;
};
