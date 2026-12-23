#pragma once
#include <cstdint>
#include <cstddef>
#include "ge_types.h"
#include "infer_shape_context.h"

namespace fe { class PlatFormInfos {}; }

namespace gert {
class CompileTimeTensorDesc {
public:
    ge::DataType GetDataType() const { return ge::DT_UNDEFINED; }
};
class TilingData {
public:
    void* GetData() { return nullptr; }
    size_t GetCapacity() const { return 0U; }
    size_t GetDataSize() const { return 0U; }
    void SetDataSize(size_t) {}
};
class TilingContext {
public:
    const RuntimeAttrs* GetAttrs() const { return nullptr; }
    const StorageShape* GetDynamicInputShape(size_t, size_t) const { return nullptr; }
    const CompileTimeTensorDesc* GetDynamicInputDesc(size_t, size_t) const { return nullptr; }
    const CompileTimeTensorDesc* GetInputDesc(size_t) const { return nullptr; }
    const StorageShape* GetInputShape(size_t) const { return nullptr; }
    const StorageShape* GetOptionalInputShape(size_t) const { return nullptr; }
    fe::PlatFormInfos* GetPlatformInfo() const { return nullptr; }
    TilingData* GetRawTilingData() { return nullptr; }
    template <typename T> T* GetTilingData() { return nullptr; }
    size_t* GetWorkspaceSizes(size_t) { return nullptr; }
    void SetBlockDim(uint32_t) {}
    void SetTilingKey(uint64_t) {}
};
} // namespace gert
