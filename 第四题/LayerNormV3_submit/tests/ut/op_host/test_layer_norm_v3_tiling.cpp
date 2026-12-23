#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "infershape_case_executor.h"
#include "layer_norm_v3_tiling_data.h"

namespace LayerNormV3UT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "LayerNormV3";

struct LayerNormV3TestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> gammaShape;
    ge::DataType gammaDtype;
    ge::Format gammaFormat;
    std::initializer_list<int64_t> betaShape;
    ge::DataType betaDtype;
    ge::Format betaFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::initializer_list<int64_t> meanShape;
    ge::DataType meanDtype;
    ge::Format meanFormat;
    std::initializer_list<int64_t> rstdShape;
    ge::DataType rstdDtype;
    ge::Format rstdFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

TEST(LayerNormShape, NegativeAxes)
{
    using Para = gert::InfershapeContextPara;
    vector<Para::TensorDescription> inputs = {
        {{{4,6,8},{4,6,8}},DT_FLOAT16,FORMAT_ND},
        {{{8},{8}},DT_FLOAT,FORMAT_ND}, {{{8},{8}},DT_FLOAT,FORMAT_ND}};
    vector<Para::TensorDescription> outputs = {
        {{{4,6,8},{4,6,8}},DT_FLOAT16,FORMAT_ND},
        {{{4,1,1},{4,1,1}},DT_FLOAT,FORMAT_ND}, {{{4,1,1},{4,1,1}},DT_FLOAT,FORMAT_ND}};
    vector<Para::OpAttr> attrs = {
        {"begin_norm_axis",Ops::Math::AnyValue::CreateFrom<int64_t>(-2)},
        {"begin_params_axis",Ops::Math::AnyValue::CreateFrom<int64_t>(-1)}};
    Para p(OP_NAME,inputs,outputs,attrs);
    ExecuteTestCase(p,ge::GRAPH_SUCCESS,{{4,6,8},{4,1,1},{4,1,1}});
}

static LayerNormV3TestParam testCases[] = {
    {"layer_norm_v3_0", {4, 6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 1, 1}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 1, 1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "4 48 48 64 5220320684 ", {0}, 64, 262144, 4096},
    {"layer_norm_v3_3", {4, 6, 8}, ge::DT_FLOAT16, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 6, 8}, ge::DT_FLOAT16, ge::FORMAT_ND, {4, 1, 1}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 1, 1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 3UL, "4 48 48 64 5220320684 ", {0}, 64, 262144, 4096},
    {"layer_norm_v3_4", {4, 6, 8}, ge::DT_BF16, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 6, 8}, ge::DT_BF16, ge::FORMAT_ND, {4, 1, 1}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 1, 1}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 4UL, "4 48 48 64 5220320684 ", {0}, 64, 262144, 4096},
    {"layer_norm_v3_5", {4, 6, 8}, ge::DT_FLOAT16, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 6, 8}, ge::DT_FLOAT16, ge::FORMAT_ND, {4, 1, 1}, ge::DT_FLOAT16, ge::FORMAT_ND, {4, 1, 1}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 5UL, "4 48 48 64 5220320684 ", {0}, 64, 262144, 4096},
    {"layer_norm_v3_6", {4, 6, 8}, ge::DT_BF16, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {6, 8}, ge::DT_FLOAT, ge::FORMAT_ND, {4, 6, 8}, ge::DT_BF16, ge::FORMAT_ND, {4, 1, 1}, ge::DT_BF16, ge::FORMAT_ND, {4, 1, 1}, ge::DT_BF16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 6UL, "4 48 48 64 5220320684 ", {0}, 64, 262144, 4096},
};

class LayerNormV3TilingTest : public testing::TestWithParam<LayerNormV3TestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "LayerNormV3TilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "LayerNormV3TilingTest TearDown." << std::endl;
    }
};

struct LayerNormV3CompileInfo {} compileInfo;

static void TestOneParamCase(const LayerNormV3TestParam &param)
{
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape gammaShape = {param.gammaShape, param.gammaShape};
    gert::StorageShape betaShape = {param.betaShape, param.betaShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    gert::StorageShape meanShape = {param.meanShape, param.meanShape};
    gert::StorageShape rstdShape = {param.rstdShape, param.rstdShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat},
        {gammaShape, param.gammaDtype, param.gammaFormat},
        {betaShape, param.betaDtype, param.betaFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat},
        {meanShape, param.meanDtype, param.meanFormat},
        {rstdShape, param.rstdDtype, param.rstdFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("begin_norm_axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("begin_params_axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-05f)));
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST_P(LayerNormV3TilingTest, tiling_test)
{
    const LayerNormV3TestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    LayerNormV3TilingTests,
    LayerNormV3TilingTest,
    testing::ValuesIn(testCases));

}
