/*!
 * \file test_layer_norm_v3.cpp
 * \brief LayerNormV3 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "layer_norm_v3_tiling.h"
#include "../../../op_kernel/layer_norm_v3.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class LayerNormV3KernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "LayerNormV3KernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "LayerNormV3KernelTest TearDown" << endl;
    }
};

TEST_F(LayerNormV3KernelTest, test_kernel_run)
{
    constexpr size_t size = 192;
    constexpr size_t tilingDataSize = sizeof(LayerNormV3TilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 192 * 4;
    constexpr size_t gammaByteSize = 48 * 4;
    constexpr size_t betaByteSize = 48 * 4;
    constexpr size_t yByteSize = 192 * 4;
    constexpr size_t meanByteSize = 4 * 4;
    constexpr size_t rstdByteSize = 4 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> gammaHost(gammaByteSize);
    std::vector<uint8_t> betaHost(betaByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    std::vector<uint8_t> meanHost(meanByteSize);
    std::vector<uint8_t> rstdHost(rstdByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(betaByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(meanByteSize);
    uint8_t* rstd = (uint8_t*)AscendC::GmAlloc(rstdByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 768); ASSERT_EQ(f.gcount(), 768); }
    { std::ifstream f(root + "/input/gamma.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(gamma), 192); ASSERT_EQ(f.gcount(), 192); }
    { std::ifstream f(root + "/input/beta.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(beta), 192); ASSERT_EQ(f.gcount(), 192); }
    
    LayerNormV3TilingData cfg{4,48,48,64,1e-5f,1};
    memcpy(tiling,&cfg,sizeof(cfg));
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((layer_norm_v3<0>), numBlocks, x, gamma, beta, y, mean, rstd, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    memcpy(meanHost.data(), mean, meanByteSize);
    { std::ofstream _ofs((root + "/output/mean.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(meanHost.data()), meanByteSize); }
    memcpy(rstdHost.data(), rstd, rstdByteSize);
    { std::ofstream _ofs((root + "/output/rstd.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(rstdHost.data()), rstdByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(gamma);
    AscendC::GmFree(beta);
    AscendC::GmFree(y);
    AscendC::GmFree(mean);
    AscendC::GmFree(rstd);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(LayerNormV3KernelTest, differential)
{
    if (!std::getenv("LN_CASES")) GTEST_SKIP();
    const std::string root=std::getenv("LN_CASES");
    std::ifstream list(root+"/cases.txt");
    ASSERT_TRUE(list.good());
    int id, mode, blocks;
    LayerNormV3TilingData d{};
    while (list >> id >> mode >> blocks >> d.rows >> d.cols >> d.params >> d.tile >> d.epsilon >> d.repeats) {
        SCOPED_TRACE(id);
        std::string dir=root+"/"+std::to_string(id)+"/";
        size_t xbytes=(mode==0 ? 4 : 2)*d.rows*d.cols;
        size_t item=(mode==1 || mode==2) ? 2 : 4;
        size_t stat=mode>=5 ? 2 : item;
        size_t sizes[]={xbytes,item*d.params,item*d.params,xbytes,stat*d.rows,stat*d.rows,32,sizeof(d)};
        uint8_t* p[8];
        for(int i=0;i<8;++i) {
            p[i]=(uint8_t*)AscendC::GmAlloc(sizes[i]+32);
            memset(p[i],0x53,sizes[i]+32);
            if(i<3) {
                std::ifstream file(dir+std::to_string(i),std::ios::binary);
                ASSERT_TRUE(file.read((char*)p[i],sizes[i]));
            }
        }
        memcpy(p[7],&d,sizeof(d));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
#define RUN_LN(K) case K: { ICPU_SET_TILING_KEY(K); ICPU_RUN_KF((layer_norm_v3<K>),blocks,p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]); break; }
        switch(mode) {
            RUN_LN(0)
            RUN_LN(1)
            RUN_LN(2)
            RUN_LN(3)
            RUN_LN(4)
            RUN_LN(5)
            RUN_LN(6)
            default: FAIL();
        }
#undef RUN_LN
        for(int i=0;i<8;i++) {
            if(i>=3 && i<=5) std::ofstream(dir+std::to_string(i),std::ios::binary).write((char*)p[i],sizes[i]);
            for(int j=0;j<32;j++) ASSERT_EQ(p[i][sizes[i]+j],0x53);
            AscendC::GmFree(p[i]);
        }
    }
}
