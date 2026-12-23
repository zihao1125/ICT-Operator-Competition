#pragma once
#include "kernel_operator.h"
#include <type_traits>
#include "kernel_tiling/kernel_tiling.h"
#include "layer_norm_v3_tiling_key.h"
#include "layer_norm_v3_tiling_data.h"

namespace {
using namespace AscendC;

template<HardEvent E>
__aicore__ inline void LnFence()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

template<class X, class P, class S=P>
class LayerRows {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    GlobalTensor<X> input, output;
    GlobalTensor<P> scale, shift;
    GlobalTensor<S> means, rstds;
    LocalTensor<float> x, temp, w, b, sumWork, raw, scalar, statistic;
    LayerNormV3TilingData d;
    bool hasMean, hasRstd;
    int64_t cached=-1;
    int32_t cachedCount=0;

    template<class T>
    __aicore__ inline void Read(LocalTensor<float> dst, GlobalTensor<T>& src, int64_t offset, int32_t n)
    {
        auto local=dst.ReinterpretCast<T>();
        if constexpr (sizeof(T)==2) local=raw.ReinterpretCast<T>();
        DataCopyExtParams p{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
        LnFence<HardEvent::V_MTE2>();
        DataCopyPad(local,src[offset],p,DataCopyPadExtParams<T>{false,0,0,0});
        LnFence<HardEvent::MTE2_V>();
        if constexpr (sizeof(T)==2) {
            Cast(dst,local,RoundMode::CAST_NONE,n);
            PipeBarrier<PIPE_V>();
        }
    }

    template<class T>
    __aicore__ inline void Write(GlobalTensor<T>& dst, int64_t offset, LocalTensor<T> src, int32_t n)
    {
        DataCopyExtParams p{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
        LnFence<HardEvent::V_MTE3>();
        DataCopyPad(dst[offset],src,p);
        LnFence<HardEvent::MTE3_V>();
    }

    // Statistics are written using the declared output type.
    __aicore__ inline void Stat(GlobalTensor<S>& dst, bool present, int64_t r, float v)
    {
        if (!present) return;
        Duplicate(scalar,v,8);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(S)==4) {
            Write(dst,r,scalar,1);
        } else {
            auto low=statistic.ReinterpretCast<S>();
            Cast(low,scalar,RoundMode::CAST_RINT,8);
            PipeBarrier<PIPE_V>();
            Write(dst,r,low,1);
        }
    }

    __aicore__ inline float Sum(LocalTensor<float> vec,int32_t n)
    {
        ReduceSum(scalar,vec,sumWork,n);
        LnFence<HardEvent::V_S>();
        float v=scalar.GetValue(0);
        LnFence<HardEvent::S_V>();
        return v;
    }

    __aicore__ inline int32_t Count(int64_t pos)
    {
        return static_cast<int32_t>(d.cols-pos<d.tile ? d.cols-pos : d.tile);
    }

    __aicore__ inline void Params(int64_t off,int32_t n)
    {
        const int64_t start=(off/d.repeats)%d.params;
        if (cached==start && cachedCount==n && d.repeats==1) return;
        if (d.repeats==1 && d.params-start>=n) {
            Read(w,scale,start,n);
            Read(b,shift,start,n);
        } else {
            // Broadcast across a parameter boundary or expand a short prefix.
            auto gw=w.ReinterpretCast<P>();
            auto gb=b.ReinterpretCast<P>();
            LnFence<HardEvent::V_S>();
            for (int32_t j=0;j<n;++j) {
                int64_t k=((off+j)/d.repeats)%d.params;
                gw.SetValue(j,scale.GetValue(k));
                gb.SetValue(j,shift.GetValue(k));
            }
            LnFence<HardEvent::S_V>();
            if constexpr (sizeof(P)==2) {
                Cast(raw,gw,RoundMode::CAST_NONE,n);
                PipeBarrier<PIPE_V>();
                Adds(w,raw,0.0f,n);
                PipeBarrier<PIPE_V>();
                Cast(raw,gb,RoundMode::CAST_NONE,n);
                PipeBarrier<PIPE_V>();
                Adds(b,raw,0.0f,n);
                PipeBarrier<PIPE_V>();
            }
        }
        cached=start;
        cachedCount=n;
    }

    // NumPy uses sequential BF16 reductions. Round each addition to nearest-even.
    __aicore__ inline float RoundBF(float v)
    {
        union Bits { float f; uint32_t u; } bits;
        bits.f=v;
        if ((bits.u&0x7f800000u)!=0x7f800000u) {
            bits.u=(bits.u+0x7fffu+((bits.u>>16)&1u))&0xffff0000u;
        }
        return bits.f;
    }

    __aicore__ inline float SumBF(LocalTensor<float> v, int32_t n, float acc)
    {
        LnFence<HardEvent::V_S>();
        for (int32_t j=0;j<n;++j) acc=RoundBF(acc+v.GetValue(j));
        LnFence<HardEvent::S_V>();
        return acc;
    }

    __aicore__ inline float RoundHalf(float v)
    {
        Duplicate(scalar,v,8);
        PipeBarrier<PIPE_V>();
        RoundVec(scalar,8);
        LnFence<HardEvent::V_S>();
        float result=scalar.GetValue(0);
        LnFence<HardEvent::S_V>();
        return result;
    }

    __aicore__ inline void RoundVec(LocalTensor<float> v,int32_t n)
    {
        auto low=raw.ReinterpretCast<X>();
        Cast(low,v,RoundMode::CAST_RINT,n);
        PipeBarrier<PIPE_V>();
        Cast(v,low,RoundMode::CAST_NONE,n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessRow(int64_t r)
    {
        constexpr bool same16=sizeof(X)==2;
        constexpr bool bf=same16 && std::is_same<X,bfloat16_t>::value;
        constexpr bool fp16=same16 && !bf;
        const int64_t base=r*d.cols;
        const float inv=1.0f/static_cast<float>(d.cols);
        float mean=0;
        for (int64_t i=0;i<d.cols;i+=d.tile) {
            int32_t n=Count(i);
            Read(x,input,base+i,n);
            if constexpr (bf) mean=SumBF(x,n,mean);
            else mean+=Sum(x,n);
        }
        float center=mean*inv;
        if constexpr (bf) center=RoundBF(center);
        if constexpr (fp16) center=RoundHalf(RoundHalf(mean)*inv);
        mean*=inv;
        if constexpr (fp16) mean=RoundHalf(mean);
        if constexpr (bf) mean=RoundBF(mean);
        Stat(means,hasMean,r,mean);
        float var=0;
        // Center before squaring to avoid cancellation near a large mean.
        for (int64_t i=0;i<d.cols;i+=d.tile) {
            int32_t n=Count(i);
            if (d.cols>d.tile) Read(x,input,base+i,n);
            Adds(temp,x,-center,n);
            PipeBarrier<PIPE_V>();
            if constexpr (same16) RoundVec(temp,n);
            Mul(temp,temp,temp,n);
            PipeBarrier<PIPE_V>();
            if constexpr (same16) RoundVec(temp,n);
            if constexpr (bf) var=SumBF(temp,n,var);
            else var+=Sum(temp,n);
        }
        float arg=var*inv+d.epsilon;
        if constexpr (bf) arg=RoundBF(var*inv)+d.epsilon;
        if constexpr (fp16) {
            const float variance=RoundHalf(RoundHalf(var)*inv);
            const float eps=RoundHalf(d.epsilon);
            arg=RoundHalf(variance+eps);
        }
        Duplicate(scalar,arg,8);
        PipeBarrier<PIPE_V>();
        Sqrt(scalar,scalar,8);
        LnFence<HardEvent::V_S>();
        float denom=scalar.GetValue(0);
        LnFence<HardEvent::S_V>();
        if constexpr (fp16) denom=RoundHalf(denom);
        float invStd=1.0f/denom;
        if constexpr (fp16) invStd=RoundHalf(invStd);
        // The BF16 reference promotes variance + epsilon to float for normalization.
        Stat(rstds,hasRstd,r,bf ? RoundBF(invStd) : invStd);

        for (int64_t i=0;i<d.cols;i+=d.tile) {
            const int32_t n=Count(i);
            if (d.cols>d.tile) Read(x,input,base+i,n);
            Adds(x,x,-mean,n);
            PipeBarrier<PIPE_V>();
            if constexpr (same16) RoundVec(x,n);
            Params(base+i,n);
            Muls(x,x,invStd,n);
            PipeBarrier<PIPE_V>();
            if constexpr (fp16) RoundVec(x,n);
            Mul(x,x,w,n);
            PipeBarrier<PIPE_V>();
            if constexpr (fp16 && sizeof(P)==2) RoundVec(x,n);
            Add(x,x,b,n);
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(X)==4) Write(output,base+i,x,n);
            else {
                auto out=raw.ReinterpretCast<X>();
                Cast(out,x,RoundMode::CAST_RINT,n);
                Write(output,base+i,out,n);
            }
        }
    }
public:
    __aicore__ inline void Run(GM_ADDR in, GM_ADDR g, GM_ADDR beta, GM_ADDR y, GM_ADDR mu,
                               GM_ADDR rs, const LayerNormV3TilingData& data)
    {
        d=data;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ X*>(in));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ X*>(y));
        scale.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(g));
        shift.SetGlobalBuffer(reinterpret_cast<__gm__ P*>(beta));
        hasMean=mu!=nullptr;
        hasRstd=rs!=nullptr;
        if (hasMean) means.SetGlobalBuffer(reinterpret_cast<__gm__ S*>(mu));
        if (hasRstd) rstds.SetGlobalBuffer(reinterpret_cast<__gm__ S*>(rs));
        const uint32_t cap=static_cast<uint32_t>(d.tile);
        pipe.InitBuffer(buf,(6*cap+32)*sizeof(float));
        x=buf.Get<float>();
        temp=x[cap]; w=x[2*cap]; b=x[3*cap]; sumWork=x[4*cap]; raw=x[5*cap];
        scalar=x[6*cap]; statistic=x[6*cap+16];
        for (int64_t r=GetBlockIdx();r<d.rows;r+=GetBlockNum()) ProcessRow(r);
    }
};
} // namespace
