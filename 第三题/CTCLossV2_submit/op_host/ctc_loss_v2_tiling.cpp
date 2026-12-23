#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/ctc_loss_v2_tiling_data.h"
#include "../op_kernel/ctc_loss_v2_tiling_key.h"
#include <algorithm>
#include <limits>

namespace optiling {
static ge::graphStatus CtcLossV2TilingFunc(gert::TilingContext* ctx)
{
    auto *d = ctx->GetTilingData<CtcLossV2TilingData>();
    auto *ws = ctx->GetWorkspaceSizes(1);
    const auto *attr = ctx->GetAttrs();
    if (!d || !ws || !ctx->GetPlatformInfo() || !attr) return ge::GRAPH_FAILED;
    for (size_t i=0;i<4;++i)
        if (!ctx->GetInputShape(i) || !ctx->GetInputDesc(i)) return ge::GRAPH_FAILED;
    if (!ctx->GetOutputShape(0) || !ctx->GetOutputShape(1)) return ge::GRAPH_FAILED;
    const auto &x = ctx->GetInputShape(0)->GetStorageShape();
    const auto &y = ctx->GetInputShape(1)->GetStorageShape();
    const auto &a = ctx->GetOutputShape(1)->GetStorageShape();
    if (x.GetDimNum()!=3 || a.GetDimNum()!=3 || (y.GetDimNum()!=1 && y.GetDimNum()!=2))
        return ge::GRAPH_FAILED;
    const int64_t t=x.GetDim(0), n=x.GetDim(1), c=x.GetDim(2), u=a.GetDim(2);
    const int64_t stride=y.GetDimNum()==2 ? y.GetDim(1) : (n==1 ? y.GetDim(0) : 1);
    const auto *blank=attr->GetInt(0);
    const auto *zero=attr->GetBool(2);
    const int64_t b=blank ? *blank : 0;
    const auto ilType=ctx->GetInputDesc(2)->GetDataType();
    const auto slType=ctx->GetInputDesc(3)->GetDataType();
    const auto dtype=ctx->GetInputDesc(1)->GetDataType();
    if (t<0 || n<=0 || b<0 || b>=c || stride<0 || u<1 || !(u&1) || u/2>stride ||
        a.GetDim(0)!=n || a.GetDim(1)!=t || y.GetShapeSize()/n!=stride ||
        ctx->GetOutputShape(0)->GetStorageShape().GetShapeSize()!=n ||
        ctx->GetInputShape(2)->GetStorageShape().GetShapeSize()!=n ||
        ctx->GetInputShape(3)->GetStorageShape().GetShapeSize()!=n ||
        (dtype!=ge::DT_INT32 && dtype!=ge::DT_INT64) ||
        (ilType!=ge::DT_INT32 && ilType!=ge::DT_INT64) ||
        (slType!=ge::DT_INT32 && slType!=ge::DT_INT64) ||
        u>std::numeric_limits<int64_t>::max()-7 ||
        t>std::numeric_limits<int64_t>::max()/n/std::max(c,u+7)) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    uint64_t ub=0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ub);
    int64_t cores=std::min<int64_t>(n,platform.GetCoreNumAiv());
    // Six float buffers, all starts aligned to 32 bytes.
    const int64_t cap=std::min<int64_t>({(u+7)/8*8,4096,static_cast<int64_t>(ub/256)*8});
    if (!cores || cap<8) return ge::GRAPH_FAILED;
    *d={t,n,c,stride,u,b,zero && *zero ? 1 : 0,cap};
    d->input64=ilType==ge::DT_INT64;
    d->target64=slType==ge::DT_INT64;
    ws[0]=0;
    if (u>cap) {
        if (u+7>std::numeric_limits<int64_t>::max()/cores/4) return ge::GRAPH_FAILED;
        ws[0]=((u+7)/8*8)*cores*sizeof(float);
    }
    ctx->SetBlockDim(cores);
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(dtype==ge::DT_INT32)));
    return ge::GRAPH_SUCCESS;
}
struct CtcLossV2CompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) {return ge::GRAPH_SUCCESS;}
IMPL_OP_OPTILING(CtcLossV2).Tiling(CtcLossV2TilingFunc).TilingParse<CtcLossV2CompileInfo>(Parse);
} // namespace optiling
