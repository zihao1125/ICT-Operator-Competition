#pragma once
#include <cstdint>
#include <cstddef>
namespace ge {
enum graphStatus { GRAPH_SUCCESS = 0, GRAPH_FAILED = 1, GRAPH_NOT_CHANGED = 2 };
enum DataType {
    DT_FLOAT = 0, DT_FLOAT16 = 1, DT_INT8 = 2, DT_INT16 = 3, DT_UINT8 = 4, DT_UINT16 = 5,
    DT_INT32 = 6, DT_INT64 = 7, DT_UINT32 = 8, DT_UINT64 = 9, DT_DOUBLE = 10, DT_BOOL = 11,
    DT_BF16 = 12, DT_COMPLEX64 = 13, DT_UNDEFINED = 14
};
enum Format { FORMAT_ND = 0 };
} // namespace ge
