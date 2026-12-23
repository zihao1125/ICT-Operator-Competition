#pragma once
#include <cstdint>
#include "platform/platform_infos_def.h"
namespace platform_ascendc {
enum class CoreMemType { L1 = 0, UB = 1, L0_A = 2 };
class PlatformAscendC {
public:
    explicit PlatformAscendC(fe::PlatFormInfos*) {}
    int64_t GetCoreNumAiv() const { return 48; }
    int64_t GetCoreNum() const { return 24; }
    void GetCoreMemSize(const CoreMemType& type, uint64_t& size) const { (void)type; size = 196608U; }
};
} // namespace platform_ascendc
