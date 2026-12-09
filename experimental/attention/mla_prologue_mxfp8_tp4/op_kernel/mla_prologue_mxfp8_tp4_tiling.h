#ifndef MLA_PROLOGUE_MXFP8_TP4_TILING_H
#define MLA_PROLOGUE_MXFP8_TP4_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MlaPrologueMxfp8Tp4TilingData)
TILING_DATA_FIELD_DEF(uint32_t, contractVersion);
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, tp);
TILING_DATA_FIELD_DEF(uint32_t, localHeads);
TILING_DATA_FIELD_DEF(uint32_t, qWidth);
TILING_DATA_FIELD_DEF(uint32_t, workspaceBytes);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlaPrologueMxfp8Tp4, MlaPrologueMxfp8Tp4TilingData)
} // namespace optiling

#endif
