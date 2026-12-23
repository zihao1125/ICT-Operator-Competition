#pragma once
#include <cstring>
#include "kernel_operator.h"

#define REGISTER_TILING_DEFAULT(type)
#define GET_TILING_DATA_WITH_STRUCT(structType, varName, tilingPtr) \
    structType varName;                                              \
    (void)std::memcpy(&varName, reinterpret_cast<const void*>(tilingPtr), sizeof(structType))
