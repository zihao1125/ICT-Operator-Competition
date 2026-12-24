#include <gtest/gtest.h>
#include "infershape_case_executor.h"
#include "tiling_case_executor.h"
#include "confusion_transpose_d_tiling_data.h"

namespace {
using Ops::Math::AnyValue;
using Dims = std::vector<int64_t>;
template<class Context>
std::vector<typename Context::OpAttr> Attrs(Dims perm, Dims shape, bool first)
{
    return {{"perm", AnyValue::CreateFrom(perm)}, {"shape", AnyValue::CreateFrom(shape)},
            {"transpose_first", AnyValue::CreateFrom(first)}};
}

void CheckShape(std::initializer_list<int64_t> x, Dims perm, Dims shape,
                bool first, Dims expected, ge::graphStatus status = ge::GRAPH_SUCCESS)
{
    using Context = gert::InfershapeContextPara;
    gert::StorageShape in{x, x};
    gert::StorageShape out{};
    Context context("ConfusionTransposeD", {{in, ge::DT_FLOAT, ge::FORMAT_ND}},
                    {{out, ge::DT_FLOAT, ge::FORMAT_ND}}, Attrs<Context>(perm, shape, first));
    ExecuteTestCase(context, status, {expected});
}

TEST(ConfusionTransposeDHost, InferShape)
{
    CheckShape({2,3,4,5}, {0,2,1,3}, {10,-1}, true, {10,12});
    CheckShape({120}, {0,-1,1}, {2,-1,5}, false, {2,5,12});
    CheckShape({-1,3}, {1,0}, {-1,2}, true, {-1,2});
    CheckShape({0,3}, {1,0}, {2,-1}, false, {0,2});
    CheckShape({}, {}, {}, true, {});
    CheckShape({2,3}, {0,0}, {6}, true, {}, ge::GRAPH_FAILED);
    CheckShape({2,3}, {0,1}, {4,-1}, true, {}, ge::GRAPH_FAILED);
    CheckShape({0,3}, {0,1}, {0,-1}, false, {}, ge::GRAPH_FAILED);
}

TEST(ConfusionTransposeDHost, Tiling)
{
    using Context = gert::TilingContextPara;
    const gert::StorageShape in{{120}, {120}};
    const gert::StorageShape out{{2,4,3,5}, {2,4,3,5}};
    const std::vector<std::pair<ge::DataType, int>> types{
        {ge::DT_UINT8,0}, {ge::DT_INT8,0}, {ge::DT_FLOAT16,1}, {ge::DT_BF16,1},
        {ge::DT_INT16,1}, {ge::DT_UINT16,1}, {ge::DT_FLOAT,2}, {ge::DT_INT32,2},
        {ge::DT_UINT32,2}, {ge::DT_INT64,3}, {ge::DT_UINT64,3}};
    struct {} compileInfo;
    for (auto [dtype, key] : types) {
        Context context("ConfusionTransposeD", {{in, dtype, ge::FORMAT_ND}},
                        {{out, dtype, ge::FORMAT_ND}},
                        Attrs<Context>({0,2,1,3}, {2,3,4,-1}, false), &compileInfo);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(context, info));
        EXPECT_EQ(info.tilingKey, key);
        EXPECT_EQ(info.blockNum, 1);
        EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>{0});
        ASSERT_EQ(info.tilingDataSize, sizeof(ConfusionTransposeDTilingData));
        ConfusionTransposeDTilingData data;
        std::memcpy(&data, info.tilingData.get(), sizeof(data));
        EXPECT_EQ(data.totalNum, 120);
        EXPECT_EQ(data.tileElements, 8192 >> key);
        ASSERT_EQ(data.rank, 4);
        EXPECT_EQ(Dims(data.dims, data.dims + 4), (Dims{2,4,3,5}));
        EXPECT_EQ(Dims(data.strides, data.strides + 4), (Dims{60,5,20,1}));
    }
}
} // namespace
