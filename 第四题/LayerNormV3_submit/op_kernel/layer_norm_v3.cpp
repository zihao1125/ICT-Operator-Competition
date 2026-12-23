#include "layer_norm_v3.h"

template <uint32_t mode>
__global__ __aicore__ void layer_norm_v3(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                        GM_ADDR mean, GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LayerNormV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(LayerNormV3TilingData, data, tiling);
    if constexpr (mode==0) LayerRows<float,float>().Run(x,gamma,beta,y,mean,rstd,data);
    if constexpr (mode==1) LayerRows<half,half>().Run(x,gamma,beta,y,mean,rstd,data);
    if constexpr (mode==2) LayerRows<bfloat16_t,bfloat16_t>().Run(x,gamma,beta,y,mean,rstd,data);
    if constexpr (mode==3) LayerRows<half,float>().Run(x,gamma,beta,y,mean,rstd,data);
    if constexpr (mode==4) LayerRows<bfloat16_t,float>().Run(x,gamma,beta,y,mean,rstd,data);
    if constexpr (mode==5) LayerRows<half,float,half>().Run(x,gamma,beta,y,mean,rstd,data);
    if constexpr (mode==6) LayerRows<bfloat16_t,float,bfloat16_t>().Run(x,gamma,beta,y,mean,rstd,data);
}
