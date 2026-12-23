#pragma once
#include "kernel_operator.h"
namespace AscendC {
class ListTensorDesc {
public:
    __aicore__ inline ListTensorDesc() {}
    __aicore__ inline explicit ListTensorDesc(const __gm__ void* data) { (void)data; }
    template <typename T> __aicore__ inline __gm__ T* GetDataPtr(uint32_t index)
    { (void)index; return nullptr; }
};
} // namespace AscendC
