#pragma once
#include <cstdint>
#include <cstddef>
#include "ge_types.h"

namespace gert {
class Shape {
public:
    size_t GetDimNum() const { return 0U; }
    int64_t GetDim(size_t) const { return 0; }
    void SetDim(size_t, int64_t) {}
    void SetDimNum(size_t) {}
};
class StorageShape {
public:
    const Shape& GetStorageShape() const { const static Shape s; return s; }
};
class RuntimeAttrs {
public:
    template <typename T> const T* GetAttrPointer(size_t) const { return nullptr; }
};
class InferShapeContext {
public:
    const RuntimeAttrs* GetAttrs() const { return nullptr; }
    Shape* GetOutputShape(size_t) { return nullptr; }
    const Shape* GetInputShape(size_t) const { return nullptr; }
    const Shape* GetDynamicInputShape(size_t, size_t) const { return nullptr; }
};
class TilingParseContext {};
} // namespace gert
