#pragma once
namespace Ops { namespace Base {
inline int64_t CeilDiv(int64_t a, int64_t b) { return b == 0 ? 0 : (a + b - 1) / b; }
} }
