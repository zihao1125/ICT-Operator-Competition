// 仅用于语法自检的最小 AscendC 桩实现（不参与实际编译）
#pragma once
#include <cstdint>
#include <cstddef>

#ifndef __aicore__
#define __aicore__
#endif
#ifndef __gm__
#define __gm__
#endif
#ifndef __ubuf__
#define __ubuf__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __host__
#define __host__
#endif

using GM_ADDR = __gm__ uint8_t*;

namespace AscendC {
__aicore__ inline uint32_t GetBlockIdx() { return 0U; }
__aicore__ inline uint32_t GetBlockNum() { return 1U; }

template <typename T> class GlobalTensor {
public:
    __aicore__ inline void SetGlobalBuffer(__gm__ T* ptr, uint32_t len) { (void)ptr; (void)len; }
};

template <typename T> class LocalTensor {
public:
    __aicore__ inline T* GetPhyAddr() const { return nullptr; }
    __aicore__ inline LocalTensor<T> operator[](int32_t) const { return *this; }
};

struct DataCopyParams {
    uint16_t blockCount; uint16_t blockLen; uint16_t srcStride; uint16_t dstStride;
};
struct DataCopyExtParams {
    uint16_t blockCount; uint32_t blockLen; uint32_t srcStride; uint32_t dstStride; uint32_t rsv;
};
template <typename T> struct DataCopyPadExtParams {
    bool isPad; uint8_t leftPadding; uint8_t rightPadding; T paddingValue;
};

template <typename T>
__aicore__ inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, const uint32_t count)
{ (void)dst; (void)src; (void)count; }
template <typename T>
__aicore__ inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const uint32_t count)
{ (void)dst; (void)src; (void)count; }
template <typename T>
__aicore__ inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyParams& p)
{ (void)dst; (void)src; (void)p; }
template <typename T>
__aicore__ inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyParams& p)
{ (void)dst; (void)src; (void)p; }
template <typename T>
__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                   const DataCopyExtParams& p, const DataCopyPadExtParams<T>& pad)
{ (void)dst; (void)src; (void)p; (void)pad; }
template <typename T>
__aicore__ inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyExtParams& p)
{ (void)dst; (void)src; (void)p; }

enum TPosition { VECIN = 0, VECOUT = 1, VECCALC = 2 };
enum class QuePosition { VECIN, VECOUT, VECCALC };
enum class KernelMode { AIV_MODE, AIC_MODE };
inline void SetKernelMode(KernelMode) {}

template <TPosition srcPos, TPosition dstPos, int32_t bufNum = 2> class TQueBind {
public:
    template <typename T> __aicore__ inline LocalTensor<T> AllocTensor() { return LocalTensor<T>(); }
    template <typename T> __aicore__ inline void EnQue(const LocalTensor<T>& t) { (void)t; }
    template <typename T> __aicore__ inline LocalTensor<T> DeQue() { return LocalTensor<T>(); }
    template <typename T> __aicore__ inline void FreeTensor(const LocalTensor<T>& t) { (void)t; }
};

template <QuePosition pos, int32_t bufNum = 2> class TQue {
public:
    template <typename T> __aicore__ inline LocalTensor<T> AllocTensor() { return LocalTensor<T>(); }
    template <typename T> __aicore__ inline void EnQue(const LocalTensor<T>& t) { (void)t; }
    template <typename T> __aicore__ inline LocalTensor<T> DeQue() { return LocalTensor<T>(); }
    template <typename T> __aicore__ inline void FreeTensor(const LocalTensor<T>& t) { (void)t; }
};

class TPipe {
public:
    template <TPosition a, TPosition b, int32_t c>
    __aicore__ inline void InitBuffer(TQueBind<a, b, c>& q, int32_t num, uint32_t size)
    { (void)q; (void)num; (void)size; }
};
} // namespace AscendC

#ifndef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(t)
enum class KERNEL_TASK_TYPE_ENUM { KERNEL_TYPE_AIV_ONLY, KERNEL_TYPE_MIX_AIC_1_2 };
#define KERNEL_TYPE_AIV_ONLY KERNEL_TASK_TYPE_ENUM::KERNEL_TYPE_AIV_ONLY
#endif
