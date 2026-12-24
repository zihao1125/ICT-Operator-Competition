#include "confusion_transpose_d_tiling.h"
#include "../../../op_kernel/confusion_transpose_d.cpp"
#include <gtest/gtest.h>
#include <cstdlib>
#include <fstream>
#include <vector>

namespace {
template<uint32_t key>
void RunKernel(const std::vector<uint8_t>& input, std::vector<uint8_t>& output,
         const ConfusionTransposeDTilingData& data)
{
    constexpr size_t guard = 64;
    const size_t bytes = input.size();
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(bytes + guard));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(bytes + guard));
    auto* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(data)));
    if (bytes) std::memcpy(x, input.data(), bytes);
    std::memset(y, 0xa5, bytes + guard);
    std::memcpy(tiling, &data, sizeof(data));
    const uint32_t blocks = data.totalNum ? 1 + (data.totalNum - 1) / data.blockElements : 1;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(key);
    uint8_t* workspace = nullptr;
    ICPU_RUN_KF((confusion_transpose_d<key>), blocks, x, y, workspace, tiling);
    output.assign(y, y + bytes);
    EXPECT_EQ(std::vector<uint8_t>(y + bytes, y + bytes + guard),
              std::vector<uint8_t>(guard, 0xa5));
    AscendC::GmFree(tiling);
    AscendC::GmFree(y);
    AscendC::GmFree(x);
}

TEST(ConfusionTransposeDKernel, PublicSample)
{
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    std::ifstream in(root + "/input/x.bin", std::ios::binary);
    std::vector<uint8_t> x(480), y;
    ASSERT_TRUE(in.read(reinterpret_cast<char*>(x.data()), x.size()));
    RunKernel<2>(x, y, {120, 2048, 2048, 4, {2,4,3,5}, {60,5,20,1}});
    std::ofstream out(root + "/output/y.bin", std::ios::binary);
    ASSERT_TRUE(out.write(reinterpret_cast<const char*>(y.data()), y.size()));
}

template<uint32_t key>
void CheckTranspose(int64_t rows, int64_t cols, int64_t inner)
{
    constexpr int64_t width = 1 << key;
    const int64_t n = rows * cols * inner;
    std::vector<uint8_t> x(n * width), expected(x.size()), actual;
    for (size_t i = 0; i < x.size(); ++i) x[i] = (i * 131 + i / 17) & 255;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c)
            std::memcpy(expected.data() + (c * rows + r) * inner * width,
                        x.data() + (r * cols + c) * inner * width, inner * width);
    RunKernel<key>(x, actual, {n, 1024, 256, 3, {cols,rows,inner}, {inner,cols*inner,1}});
    EXPECT_EQ(actual, expected);
}

TEST(ConfusionTransposeDKernel, RawWidthsAndTail)
{
    CheckTranspose<0>(17, 23, 5);
    CheckTranspose<1>(17, 23, 5);
    CheckTranspose<2>(17, 23, 5);
    CheckTranspose<3>(17, 23, 5);
}

TEST(ConfusionTransposeDKernel, LongContiguousRows)
{
    CheckTranspose<1>(3, 5, 259);
}

TEST(ConfusionTransposeDKernel, EmptyScalarAndStrided)
{
    std::vector<uint8_t> actual;
    RunKernel<0>({}, actual, {0,32,32,0,{},{}});
    EXPECT_TRUE(actual.empty());
    RunKernel<0>({234}, actual, {1,32,32,0,{},{}});
    EXPECT_EQ(actual, (std::vector<uint8_t>{234}));
    RunKernel<0>({0,1,2,3,4,5}, actual, {6,32,32,2,{3,2},{1,3}});
    EXPECT_EQ(actual, (std::vector<uint8_t>{0,3,1,4,2,5}));
}
} // namespace
