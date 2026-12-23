#include "ctc_loss_v2.h"

template <uint32_t schMode>
__global__ __aicore__ void ctc_loss_v2(GM_ADDR log_probs, GM_ADDR targets, GM_ADDR input_lengths,
    GM_ADDR target_lengths, GM_ADDR neg_log_likelihood, GM_ADDR log_alpha, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CtcLossV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(CtcLossV2TilingData, data, tiling);
    if constexpr (schMode==1) {
        CtcForward<int32_t> op;
        op.Run(log_probs,targets,input_lengths,target_lengths,neg_log_likelihood,log_alpha,workspace,data);
    } else {
        CtcForward<int64_t> op;
        op.Run(log_probs,targets,input_lengths,target_lengths,neg_log_likelihood,log_alpha,workspace,data);
    }
}
