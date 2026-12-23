#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/layer_norm_v3_tiling_data.h"
#include "../op_kernel/layer_norm_v3_tiling_key.h"
#include <algorithm>
#include <limits>

namespace optiling {
static int Mode(ge::DataType x, ge::DataType p)
{
    if (x==ge::DT_FLOAT && p==x) return 0;
    if (x==ge::DT_FLOAT16 && p==x) return 1;
    if (x==ge::DT_BF16 && p==x) return 2;
    if (x==ge::DT_FLOAT16 && p==ge::DT_FLOAT) return 3;
    if (x==ge::DT_BF16 && p==ge::DT_FLOAT) return 4;
    return -1;
}

static ge::graphStatus LayerNormV3TilingFunc(gert::TilingContext *ctx)
{
    auto *data=ctx->GetTilingData<LayerNormV3TilingData>();
    auto *ws=ctx->GetWorkspaceSizes(1);
    const auto *attrs=ctx->GetAttrs();
    if (!data || !ws || !attrs || !attrs->GetInt(0) || !attrs->GetInt(1) ||
        !ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    for (int i=0;i<3;++i) if (!ctx->GetInputShape(i) || !ctx->GetInputDesc(i)) return ge::GRAPH_FAILED;
    const auto &x=ctx->GetInputShape(0)->GetStorageShape();
    const auto &gamma=ctx->GetInputShape(1)->GetStorageShape();
    const auto &beta=ctx->GetInputShape(2)->GetStorageShape();
    const auto p=ctx->GetInputDesc(1)->GetDataType();
    int key=Mode(ctx->GetInputDesc(0)->GetDataType(),p);
    if (key<0 || ctx->GetInputDesc(2)->GetDataType()!=p || gamma!=beta) return ge::GRAPH_FAILED;
    // A mixed call may request statistics in parameter or input precision.
    const auto inputType=ctx->GetInputDesc(0)->GetDataType();
    auto statsType=ge::DT_UNDEFINED;
    for (int i=1;i<=2;++i) {
        const auto *out=ctx->GetOutputDesc(i);
        if (!out || out->GetDataType()==ge::DT_UNDEFINED) continue;
        if (statsType!=ge::DT_UNDEFINED && statsType!=out->GetDataType()) return ge::GRAPH_FAILED;
        statsType=out->GetDataType();
    }
    if (statsType!=ge::DT_UNDEFINED && statsType!=p) {
        if (inputType!=statsType || key<3) return ge::GRAPH_FAILED;
        key+=2;
    }
    const int64_t rank=x.GetDimNum();
    int64_t axis=*attrs->GetInt(0), param=*attrs->GetInt(1);
    if (axis<0) axis+=rank;
    if (param<0) param+=rank;
    if (axis<0 || axis>=rank || param<0 || param>=rank) return ge::GRAPH_FAILED;
    int64_t total=1, cols=1, suffix=1;
    for (int64_t i=rank-1;i>=0;--i) {
        const int64_t dim=x.GetDim(i);
        if (dim<=0 || total>std::numeric_limits<int64_t>::max()/dim) return ge::GRAPH_FAILED;
        total*=dim;
        if (i==axis) cols=total;
        if (i==param) suffix=total;
    }
    const int64_t params=gamma.GetShapeSize();
    int64_t repeat=1;
    if (params!=suffix) {
        // Some reference inputs specify leading normalization dimensions only.
        const int64_t dims=gamma.GetDimNum();
        if (params<=0 || dims>rank-axis || cols%params) return ge::GRAPH_FAILED;
        for (int64_t i=0;i<dims;++i)
            if (x.GetDim(axis+i)!=gamma.GetDim(i)) return ge::GRAPH_FAILED;
        repeat=cols/params;
        if (repeat>std::numeric_limits<uint32_t>::max()) return ge::GRAPH_FAILED;
    }
    const auto *eps=attrs->GetFloat(2);
    const float epsilon=eps ? *eps : 1e-5f;
    if (!(epsilon>=0)) return ge::GRAPH_FAILED;
    const int64_t rows=total/cols;
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const auto cores=platform.GetCoreNumAiv();
    uint64_t ub=0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ub);
    // Reserve six 32-bit buffers and room for aligned one-element statistics.
    if (!cores || ub<4096) return ge::GRAPH_FAILED;
    int64_t tile=std::min<int64_t>(4096, (ub-2048)/32/64*64);
    tile=std::min(tile, ((std::min<int64_t>(cols,4096)+63)/64)*64);
    *data={rows,cols,params,tile,epsilon,static_cast<uint32_t>(repeat)};
    ctx->SetBlockDim(std::min<int64_t>(cores,rows));
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(key)));
    ws[0]=0;
    return ge::GRAPH_SUCCESS;
}
struct LayerNormV3CompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) {return ge::GRAPH_SUCCESS;}
IMPL_OP_OPTILING(LayerNormV3).Tiling(LayerNormV3TilingFunc).TilingParse<LayerNormV3CompileInfo>(Parse);
} // namespace optiling
