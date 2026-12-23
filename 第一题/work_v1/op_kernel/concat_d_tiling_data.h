/*!
 * \file concat_d_tiling_data.h
 * \brief ConcatD tiling 数据结构（host 与 kernel 共用的纯 POD，二进制布局严格一致）
 *
 * 计算模型（把 concat 抽象成"行拷贝"）：
 *   把 concat 轴之前的维度全部合并为 outer，之后的维度全部合并为 innerTail，则
 *     第 i 个输入的"行"字节数 inputRowBytes[i] = shape[i][axis] * innerTail * dtypeSize
 *     输出中一个 outer 切片（一"行"）的字节数 outputRowBytes = Σ inputRowBytes[i]
 *   第 i 个输入的第 o 行在输出中的起始偏移 = o * outputRowBytes + prefix[i]，
 *   其中 prefix[i] = Σ_{j<i} inputRowBytes[j]。
 *   于是整个算子被拆成 outer * inputNum 个"连续内存块搬运"任务，
 *   全部由 DMA(DataCopy/DataCopyPad) 完成，不做任何数值变换，保证 bit 级精度。
 *
 * 注意：本结构体同时被 op_host(tiling) 与 op_kernel 包含，
 *       不允许出现 host/kernel 专属宏或类型；字段全部为 int64_t，
 *       保证无隐式 padding，sizeof 与 host 写入字节数严格一致。
 */

#ifndef _CONCATD_TILING_DATA_H_
#define _CONCATD_TILING_DATA_H_

/*! ConcatD 支持的最大输入 tensor 个数 */
constexpr int64_t CONCAT_D_MAX_INPUT_NUM = 32;
/*! tiling 结构体版本号，kernel 侧用它做合法性校验 */
constexpr int64_t CONCAT_D_TILING_VERSION = 1;

struct ConcatDTilingData {
    int64_t inputNum;        // 实际输入 tensor 个数 N（动态输入）
    int64_t outer;           // concat 轴之前所有维度的乘积
    int64_t outputRowBytes;  // 输出中每"行"（一个 outer 切片）的字节数
    int64_t tileBytes;       // 单次 DMA 搬运使用的 UB 字节数（32B 对齐）
    int64_t blockDim;        // 期望使用的 AI Core 个数（kernel 侧以 GetBlockNum 为准）
    int64_t tilingVersion;   // 与 CONCAT_D_TILING_VERSION 比对
    int64_t reserved0;       // 预留，保证 8 字节对齐并便于后续扩展
    int64_t reserved1;       // 预留
    int64_t inputRowBytes[CONCAT_D_MAX_INPUT_NUM];  // 每个输入一行的字节数
};

#endif
