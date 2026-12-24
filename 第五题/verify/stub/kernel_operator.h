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

struct half {
    uint16_t bits;
    half() : bits(0) {}
    half(int) : bits(0) {}
};

struct bfloat16_t {
    uint16_t bits;
    bfloat16_t() : bits(0) {}
    bfloat16_t(int) : bits(0) {}
};

namespace AscendC {
__aicore__ inline uint32_t GetBlockIdx() { return 0U; }
__aicore__ inline uint32_t GetBlockNum() { return 1U; }

template <typename T> class GlobalTensor {
public:
    __aicore__ inline void SetGlobalBuffer(__gm__ T* ptr, uint32_t len) { (void)ptr; (void)len; }
    __aicore__ inline void SetGlobalBuffer(__gm__ T* ptr, uint64_t len) { (void)ptr; (void)len; }
    __aicore__ inline GlobalTensor<T> operator[](int64_t) const { return *this; }
    __aicore__ inline T GetValue(int64_t) const { return T(); }
    __aicore__ inline void SetValue(int64_t, T) {}
};

template <typename T> class LocalTensor {
public:
    __aicore__ inline LocalTensor() {}
    __aicore__ inline T* GetPhyAddr() const { return nullptr; }
    __aicore__ inline T GetValue(int32_t) const { return T(); }
    __aicore__ inline void SetValue(int32_t, T) {}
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

enum RoundMode { CAST_NONE = 0, CAST_RINT = 1, CAST_ROUND = 2 };
enum pipe_t { PIPE_S = 0, PIPE_V = 1, PIPE_M = 2, PIPE_MTE1 = 3, PIPE_MTE2 = 4, PIPE_MTE3 = 5, PIPE_ALL = 6 };
enum class HardEvent { MTE2_V, V_MTE2, MTE2_S, S_MTE2, V_S, S_V, MTE3_V, V_MTE3, MTE2_MTE3, MTE3_MTE2 };
enum TEventID { EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_ID2 = 2, EVENT_ID3 = 3 };

template <pipe_t P> __aicore__ inline void PipeBarrier() {}
template <HardEvent evt> __aicore__ inline void SetFlag(TEventID) {}
template <HardEvent evt> __aicore__ inline void WaitFlag(TEventID) {}

template <typename T>
__aicore__ inline void Duplicate(const LocalTensor<T>& dst, T value, int32_t count)
{ (void)dst; (void)value; (void)count; }
template <typename D, typename S>
__aicore__ inline void Cast(const LocalTensor<D>& dst, const LocalTensor<S>& src, RoundMode mode, int32_t count)
{ (void)dst; (void)src; (void)mode; (void)count; }
template <typename T>
__aicore__ inline void Div(const LocalTensor<T>& dst, const LocalTensor<T>& s0, const LocalTensor<T>& s1, int32_t count)
{ (void)dst; (void)s0; (void)s1; (void)count; }
template <typename T>
__aicore__ inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& s0, const LocalTensor<T>& s1, int32_t count)
{ (void)dst; (void)s0; (void)s1; (void)count; }
template <typename T>
__aicore__ inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& s0, const LocalTensor<T>& s1, int32_t count)
{ (void)dst; (void)s0; (void)s1; (void)count; }
template <typename T>
__aicore__ inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& s0, const LocalTensor<T>& s1, int32_t count)
{ (void)dst; (void)s0; (void)s1; (void)count; }
template <typename T>
__aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                 const LocalTensor<T>& work, int32_t count)
{ (void)dst; (void)src; (void)work; (void)count; }
template <typename T>
__aicore__ inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalar, int32_t count)
{ (void)dst; (void)src; (void)scalar; (void)count; }
template <typename T>
__aicore__ inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalar, int32_t count)
{ (void)dst; (void)src; (void)scalar; (void)count; }
template <typename T>
__aicore__ inline void Maxs(const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalar, int32_t count)
{ (void)dst; (void)src; (void)scalar; (void)count; }
template <typename T>
__aicore__ inline void Mins(const LocalTensor<T>& dst, const LocalTensor<T>& src, T scalar, int32_t count)
{ (void)dst; (void)src; (void)scalar; (void)count; }
template <typename T>
__aicore__ inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, int32_t count)
{ (void)dst; (void)src; (void)count; }

template <TPosition pos> class TBuf {
public:
    template <typename T> __aicore__ inline LocalTensor<T> Get() { return LocalTensor<T>(); }
    template <typename T> __aicore__ inline LocalTensor<T> Get() const { return LocalTensor<T>(); }
};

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
    template <TPosition pos>
    __aicore__ inline void InitBuffer(TBuf<pos>& buf, uint32_t size)
    { (void)buf; (void)size; }
};
} // namespace AscendC

#ifndef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(t)
enum class KERNEL_TASK_TYPE_ENUM { KERNEL_TYPE_AIV_ONLY, KERNEL_TYPE_MIX_AIC_1_2 };
#define KERNEL_TYPE_AIV_ONLY KERNEL_TASK_TYPE_ENUM::KERNEL_TYPE_AIV_ONLY
#endif

__aicore__ inline void SyncAll() {}
template <bool isAIVOnly = true>
__aicore__ inline void SyncAll(const AscendC::GlobalTensor<int32_t>& gm, const AscendC::LocalTensor<int32_t>& ub, int32_t usedCores = 0)
{ (void)gm; (void)ub; (void)usedCores; }
