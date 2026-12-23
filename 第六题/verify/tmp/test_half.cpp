#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "pad_v3_grad.h"
int main(){
    int bad=0;
    for (uint32_t h=0; h<65536; ++h){
        float f = NsPadV3Grad::HalfBitsToFloat((uint16_t)h);
        // reference decode
        uint32_t s=(h>>15)&1, e=(h>>10)&0x1f, m=h&0x3ff;
        double v;
        if(e==0) v = (double)m * 0x1p-24;
        else if(e==31) v = m? NAN : INFINITY;
        else v = (1.0 + (double)m/1024.0) * ldexp(1.0, (int)e-15);
        if (s) v = -v;
        float ref=(float)v;
        if (e==31 && m) { if (!(f!=f)) { bad++; if(bad<5) printf("nan fail %04x\n",h);} continue; }
        uint32_t a,b; memcpy(&a,&f,4); memcpy(&b,&ref,4);
        if(a!=b){ bad++; if(bad<10) printf("fail h=%04x got=%08x ref=%08x\n",h,a,b); }
    }
    printf("half_bits_to_float mismatches=%d\n", bad);
    return bad?1:0;
}
