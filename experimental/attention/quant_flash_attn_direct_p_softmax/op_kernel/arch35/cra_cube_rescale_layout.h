#pragma once
#ifndef CRA_QROW64_CUBE_RESCALE_ENABLE
#define CRA_QROW64_CUBE_RESCALE_ENABLE 0
#endif
#ifndef CRA_EVERY_TILE_V_ABS_BOUND
#define CRA_EVERY_TILE_V_ABS_BOUND 16
#endif
#ifndef CRA_EVERY_TILE_OVERLAP
#define CRA_EVERY_TILE_OVERLAP 0
#endif
#if CRA_EVERY_TILE_OVERLAP != 0 && CRA_EVERY_TILE_OVERLAP != 1
#error CRA_EVERY_TILE_OVERLAP must be 0 or 1
#endif
#if CRA_EVERY_TILE_V_ABS_BOUND < 1
#error CRA_EVERY_TILE_V_ABS_BOUND must be at least 1
#endif
namespace CraCubeRescale {
constexpr unsigned AlphaUb = 119168U;
constexpr unsigned RunningMaxUb = 120192U;
constexpr unsigned AlphaL1 = 163840U;
constexpr unsigned IdentityL1 = 167936U;
constexpr unsigned IdentityStride = 8192U;
constexpr unsigned ResultL1 = 81920U;
constexpr unsigned ResultBytes = 144U * 64U * 2U;
constexpr unsigned QueryBytes = 8192U;
constexpr unsigned ValueBytes = 18432U;
constexpr unsigned ScratchA = QueryBytes + ValueBytes;
constexpr unsigned ScratchABytes = ResultBytes;
constexpr unsigned ScratchABanks = 2U;
constexpr unsigned ScratchB = 49152U;
constexpr unsigned IdentityUb = 120576U;
constexpr unsigned UbEnd = 182528U;
static_assert(ResultL1 + 2U * ResultBytes <= AlphaL1);
static_assert(AlphaL1 + 2048U <= IdentityL1);
static_assert(IdentityL1 + 2U * IdentityStride <= 20U * 16384U);
static_assert(ScratchA + ScratchABanks * ScratchABytes <= 65536U);
static_assert(ScratchB + IdentityStride <= 65536U);
static_assert(AlphaUb + 1024U <= RunningMaxUb);
static_assert(RunningMaxUb + 128U <= IdentityUb);
static_assert(IdentityUb + IdentityStride <= 131072U);
static_assert(UbEnd <= 248U * 1024U);
} // namespace CraCubeRescale
