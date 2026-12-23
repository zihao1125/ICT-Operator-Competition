#pragma once
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ctc_loss_v2_tiling_data.h"
#include "ctc_loss_v2_tiling_key.h"

namespace {
using namespace AscendC;
constexpr float POS_INF = __builtin_inff();

template<HardEvent E>
__aicore__ inline void Fence()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

template<class I>
class CtcForward {
    GlobalTensor<float> prob, loss, alpha, scratch;
    GlobalTensor<I> labels;
    GlobalTensor<int32_t> il32, sl32;
    GlobalTensor<int64_t> il64, sl64;
    LocalTensor<float> row, a, b, c, emit, peak;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    CtcLossV2TilingData d;
    int64_t labelBase, rowStride, total;
    float lastBlank, lastLabel;

    __aicore__ inline int64_t Label(int64_t i)
    {
        return labels.GetValue(labelBase+i);
    }

    // A blank separates two identical labels. Distinct labels can skip it.
    // The trace for the right edge starts one step later than the left.
    __aicore__ inline int64_t Next(int64_t state, int64_t s)
    {
        if ((state&1) && state/2+1<s && Label(state/2)!=Label(state/2+1)) return state+2;
        return state+1;
    }

    __aicore__ inline void LogAdd(int32_t count)
    {
        Fence<HardEvent::S_V>();
        Max(peak,a,b,count);
        PipeBarrier<PIPE_V>();
        Max(peak,peak,c,count);
        PipeBarrier<PIPE_V>();
        Sub(a,a,peak,count);
        Sub(b,b,peak,count);
        Sub(c,c,peak,count);
        PipeBarrier<PIPE_V>();
        Exp(a,a,count);
        Exp(b,b,count);
        Exp(c,c,count);
        PipeBarrier<PIPE_V>();
        Add(a,a,b,count);
        PipeBarrier<PIPE_V>();
        Add(a,a,c,count);
        PipeBarrier<PIPE_V>();
        Ln(a,a,count);
        PipeBarrier<PIPE_V>();
        Add(a,a,peak,count);
        PipeBarrier<PIPE_V>();
        Add(row,a,emit,count);
        Fence<HardEvent::V_S>();
    }

    __aicore__ inline void Store(GlobalTensor<float>& dst, int64_t at, int32_t n)
    {
        if (n<=0) return;
        Fence<HardEvent::S_MTE3>();
        DataCopyExtParams p{1,static_cast<uint32_t>(n*4),0,0,0};
        DataCopyPad(dst[at],row,p);
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void Clear(int64_t begin, int64_t limit)
    {
        if (begin>=limit) return;
        Fence<HardEvent::S_V>();
        Duplicate(row,0.0f,static_cast<int32_t>(d.capacity));
        Fence<HardEvent::V_S>();
        for (int64_t i=begin;i<limit;i+=d.capacity)
            Store(alpha,i,static_cast<int32_t>(limit-i<d.capacity ? limit-i : d.capacity));
    }

    __aicore__ inline float Finish(int64_t t, int64_t s)
    {
        float v;
        if (t<s) v=POS_INF;
        else if (t==0) v=0.0f;
        else if (lastBlank==-POS_INF && lastLabel==-POS_INF) v=POS_INF;
        else {
            a.SetValue(0,lastBlank);
            b.SetValue(0,lastLabel);
            c.SetValue(0,-POS_INF);
            emit.SetValue(0,0.0f);
            LogAdd(1);
            v=-row.GetValue(0);
        }
        return d.zeroInfinity && v==POS_INF ? 0.0f : v;
    }

    __aicore__ inline void Sample(int64_t n)
    {
        int64_t tLen=d.input64 ? il64.GetValue(n) : il32.GetValue(n);
        int64_t s=d.target64 ? sl64.GetValue(n) : sl32.GetValue(n);
        if (tLen<0) tLen=0;
        if (tLen>d.time) tLen=d.time;
        if (s<0) s=0;
        if (s>d.width/2) s=d.width/2;
        labelBase=n*d.targetStride;
        // Match the legacy sample stride, clipping every store to the physical output.
        const int64_t base=n*d.time*rowStride;
        const int64_t bound=base+d.time*rowStride;
        const int64_t limit=bound<total ? bound : total;
        const int64_t rows=tLen<s ? 0 : tLen;
        Clear(base+rows*d.width,limit);
        int64_t steps=s;
        for (int64_t i=1;i<s;++i) if (Label(i)==Label(i-1)) ++steps;
        int64_t left=0, right=s ? 2 : 1;
        int64_t trace=0;
        if (steps>=tLen && s>0) {
            left=1;
            for (int64_t i=0;i<=steps-tLen && i<steps;++i) trace=Next(trace,s);
        }
        lastBlank=lastLabel=-POS_INF;
        for (int64_t t=0;t<rows;++t) {
            if (t>0 && s>0) {
                if (steps-tLen+t>=0) {
                    int64_t after=Next(trace,s);
                    left+=after-trace;
                    trace=after;
                }
                if (t<=steps) right=Next(right-1,s)+1;
            }
            const int64_t frame=(t*d.batch+n)*d.classes;
            const float blank=prob.GetValue(frame+d.blank);
            float prev2=-POS_INF, prev1=-POS_INF;
            for (int64_t off=0;off<d.width;off+=d.capacity) {
                int32_t count=static_cast<int32_t>(d.width-off<d.capacity ? d.width-off : d.capacity);
                if (t==0) {
                    for (int32_t j=0;j<count;++j) row.SetValue(j,-POS_INF);
                    if (!off) {
                        row.SetValue(0,blank);
                        if (d.width>1 && d.targetStride>0) {
                            int64_t k=Label(0);
                            row.SetValue(1,k>=0 && k<d.classes ? prob.GetValue(frame+k) : blank);
                        }
                    }
                } else {
                    if (d.width>d.capacity) {
                        Fence<HardEvent::S_MTE2>();
                        DataCopyExtParams p{1,static_cast<uint32_t>(count*4),0,0,0};
                        DataCopyPad(row,scratch[off],p,DataCopyPadExtParams<float>{false,0,0,0});
                        Fence<HardEvent::MTE2_S>();
                    }
                    // Carry two states across tiles before overwriting the previous row.
                    for (int32_t j=0;j<count;++j) {
                        int64_t u=off+j;
                        float p=row.GetValue(j);
                        float stay=0.0f, step=-POS_INF, skip=-POS_INF, value=-POS_INF;
                        if (u>=left && u<right) {
                            stay=p;
                            step=prev1;
                            value=blank;
                            if (u&1) {
                                int64_t k=Label(u/2);
                                value=prob.GetValue(frame+(k>=0 && k<d.classes ? k : 0));
                                if (u>1 && k!=Label(u/2-1)) skip=prev2;
                            }
                        }
                        a.SetValue(j,stay);
                        b.SetValue(j,step);
                        c.SetValue(j,skip);
                        emit.SetValue(j,value);
                        prev2=prev1;
                        prev1=p;
                    }
                    const float first=row.GetValue(0)+blank;
                    LogAdd(count);
                    if (!off && !left) row.SetValue(0,first);
                }
                if (t==rows-1) {
                    int64_t k=2*s-off;
                    if (k>=0 && k<count) lastBlank=row.GetValue(k);
                    if (s && k>=1 && k<=count) lastLabel=row.GetValue(k-1);
                }
                if (d.width>d.capacity && t+1<rows) Store(scratch,off,count);
                int64_t at=base+t*d.width+off;
                if (at<limit) Store(alpha,at,static_cast<int32_t>(limit-at<count ? limit-at : count));
            }
        }
        const float result=Finish(tLen,s);
        row.SetValue(0,result);
        Store(loss,n,1);
    }
public:
    __aicore__ inline void Run(GM_ADDR x,GM_ADDR y,GM_ADDR il,GM_ADDR sl,GM_ADDR l,GM_ADDR out,
                               GM_ADDR work,const CtcLossV2TilingData& cfg)
    {
        d=cfg;
        rowStride=(d.width+7)/8*8;
        total=d.time*d.batch*d.width;
        prob.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        labels.SetGlobalBuffer(reinterpret_cast<__gm__ I*>(y));
        il32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(il));
        sl32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sl));
        il64.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(il));
        sl64.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sl));
        loss.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(l));
        alpha.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out));
        if (d.width>d.capacity)
            scratch.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(work)+GetBlockIdx()*rowStride);
        const uint32_t cap=static_cast<uint32_t>(d.capacity);
        pipe.InitBuffer(storage,6*cap*sizeof(float));
        row=storage.Get<float>();
        a=row[cap]; b=row[2*cap]; c=row[3*cap]; emit=row[4*cap]; peak=row[5*cap];
        for (int64_t n=GetBlockIdx();n<d.batch;n+=GetBlockNum()) Sample(n);
    }
};
} // namespace
