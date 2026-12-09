#ifndef MLA_PROLOGUE_MXFP8_TP4_CONTRACT_H
#define MLA_PROLOGUE_MXFP8_TP4_CONTRACT_H

#include <cstdint>

// Shared C++11-compatible host/device shape and workspace contract.
namespace dsv4_mla_contract {

constexpr uint32_t kHidden = 4096;
constexpr uint32_t kQLora = 1024;
constexpr uint32_t kHeadDim = 512;
constexpr uint32_t kGlobalQHeads = 64;
constexpr uint32_t kMxGroup = 32;
constexpr uint32_t kCacheRowBytes = 608;
constexpr uint32_t kProductionWorkspaceBytes = 94720;

constexpr bool Supported(uint32_t m, uint32_t tp)
{
    return (m == 4 || m == 8) && (tp == 4 || tp == 8);
}

// Shared by host launch and generic device task strides. This candidate
// reduces only M8TP4; the accepted M4 and TP8 routes keep their launch size.
constexpr uint32_t LaunchBlocks(uint32_t m, uint32_t tp)
{
    return (m == 8 && tp == 4) ? 16u : 28u;
}

constexpr uint32_t FrontQaWorkers(uint32_t m, uint32_t tp)
{
    return LaunchBlocks(m, tp) == 16u ? 8u : 16u;
}

constexpr uint32_t LocalHeads(uint32_t tp)
{
    return kGlobalQHeads / tp;
}

constexpr uint32_t QWidth(uint32_t tp)
{
    return LocalHeads(tp) * kHeadDim;
}

struct WorkspaceLayout {
    uint32_t xq;
    uint32_t xScale;
    uint32_t qa;
    uint32_t kv;
    uint32_t qb;
    uint32_t usedBytes;
    uint32_t allocatedBytes;
};

// The host writes this POD directly into the raw tiling buffer. Device code
// must read the same layout; the CANN host registration class is not this POD.
struct RawTilingData {
    uint32_t contractVersion;
    uint32_t m;
    uint32_t tp;
    uint32_t localHeads;
    uint32_t qWidth;
    uint32_t workspaceBytes;
};
static_assert(sizeof(RawTilingData) == 6u * sizeof(uint32_t), "Raw tiling data must have six packed uint32 fields");

constexpr uint32_t Align512(uint32_t bytes)
{
    return (bytes + 511u) & ~511u;
}

constexpr uint32_t XScaleOffset(uint32_t m)
{
    return m * kHidden;
}

constexpr uint32_t QaOffset(uint32_t m)
{
    return XScaleOffset(m) + m * (kHidden / kMxGroup);
}

constexpr uint32_t KvOffset(uint32_t m)
{
    return QaOffset(m) + m * kQLora * 2u;
}

constexpr uint32_t QbOffset(uint32_t m)
{
    return KvOffset(m) + m * kHeadDim * 2u;
}

constexpr uint32_t UsedWorkspaceBytes(uint32_t m, uint32_t tp)
{
    return QbOffset(m) + m * QWidth(tp) * 2u;
}

constexpr uint32_t MaxProductionWorkspace(uint32_t usedBytes)
{
    return usedBytes > kProductionWorkspaceBytes ? usedBytes : kProductionWorkspaceBytes;
}

constexpr WorkspaceLayout Workspace(uint32_t m, uint32_t tp)
{
    return {0u,
            XScaleOffset(m),
            QaOffset(m),
            KvOffset(m),
            QbOffset(m),
            UsedWorkspaceBytes(m, tp),
            Align512(MaxProductionWorkspace(UsedWorkspaceBytes(m, tp)))};
}

static_assert(Workspace(4, 4).usedBytes == kProductionWorkspaceBytes, "M4/TP4 must preserve the P21a workspace layout");
static_assert(Workspace(4, 4).allocatedBytes == kProductionWorkspaceBytes,
              "M4/TP4 must not grow its production workspace");

} // namespace dsv4_mla_contract

#endif
