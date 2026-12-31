# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""host <-> kernel 契约。

两个类各自钉住一份跨语言契约，改动必须与 host 同步：

* :class:`FlashAttnGradTilingData` —— 字段**顺序**即 GM 上的内存布局，
  与 ``op_host/flash_attn_grad_tiling.h`` 的 ``TILING_DATA_FIELD_DEF`` 逐一对应。
* :class:`FlashAttnGradTilingKey` —— 位域编码，与
  ``op_host/plan/flash_attn_grad_tiling_key.cpp`` 对应；``is_valid`` 决定
  最终编出多少份二进制。
"""

from dataclasses import dataclass
from pypto_pro.runtime.tilingkey import TilingKeyField


class Tmpl:
    """tilingkey bit[1:0]，对齐 op_host ``TMPL_*``。

    必须是普通 int 常量：PyPTO 解析 ``template == Tmpl.BN2`` 时
    IntEnum 过不了 ``eq(Expr, Expr)``。
    """

    BN2GS1S2 = 0
    BN2 = 1
    RESERVED_UNUSED = 2
    RESERVED_BN2S2 = 3


@dataclass
class FlashAttnGradTilingData:
    """对齐 op_host/flash_attn_grad_tiling.h 的 TILING_DATA_FIELD_DEF 顺序。

    字段名与顺序必须与 host 侧逐一对应 —— codegen 出的
    FlashAttnGradTilingData_tiling.h 是按这里的声明顺序排布内存的。
    """

    b: int
    s1: int
    s2: int
    n1: int
    n2: int
    d: int
    dv: int
    scaleValue: float
    gSize: int
    viewD0Q: int
    viewD2Q: int
    coefB0Q: int
    viewD0KV: int
    viewD2KV: int
    coefB0KV: int
    coefN0: int
    coefN2: int
    maskMode: int
    winLeft: int
    winRight: int
    sparseType: int
    s1Token: int
    s2Token: int
    totalPerBatchNum: int
    # 保留字段；核上闭式算轮次，当前不读该字段。
    deterMaxRound: int
    # Optional effective lengths; cu_seqlens continues to describe physical storage.
    sequsedQOptional: int
    sequsedKvOptional: int
    # sfmg 前移开关（运行时字段，不占 tilingkey）。判据在
    # op_host/plan/flash_attn_grad_tiling_plan.cpp 的 DecidePreSfmg，对齐
    # fasg DoPreTiling 的 enablePreSfmg。kernel 的写侧(process_presfmg)与
    # 读侧(process_vec1)共用该标志：1=pre 算一次写 ws，0=主循环内联重算。
    enablePreSfmg: int
    # Deterministic schedule payload; family is a separate compile-time key.
    deterSparseKind: int
    deterDenseRound: int
    deterCausalRoundsPerGroup: int
    deterBandMode: int
    deterM: int
    deterN: int
    deterP: int
    deterQ: int
    deterRowOffset: int
    deterColOffset: int
    deterBandPhaseCount: int
    deterBandTailPhaseCount: int
    deterBandK: int
    deterBandB: int
    deterBandG: int
    deterBandGroupsPerChunk: int
    deterBandFullRounds: int
    deterBandTailRounds: int
    deterBandTotalRounds: int
    deterBandPhase0Kind: int
    deterBandPhase0M: int
    deterBandPhase0N: int
    deterBandPhase0RowOffset: int
    deterBandPhase0ColOffset: int
    deterBandPhase0FullRounds: int
    deterBandPhase0TailRounds: int
    deterBandPhase1Kind: int
    deterBandPhase1M: int
    deterBandPhase1N: int
    deterBandPhase1RowOffset: int
    deterBandPhase1ColOffset: int
    deterBandPhase1FullRounds: int
    deterBandPhase1TailRounds: int
    deterBandPhase2Kind: int
    deterBandPhase2M: int
    deterBandPhase2N: int
    deterBandPhase2RowOffset: int
    deterBandPhase2ColOffset: int
    deterBandPhase2FullRounds: int
    deterBandPhase2TailRounds: int
    deterBandPhase3Kind: int
    deterBandPhase3M: int
    deterBandPhase3N: int
    deterBandPhase3RowOffset: int
    deterBandPhase3ColOffset: int
    deterBandPhase3FullRounds: int
    deterBandPhase3TailRounds: int
    deterBandPhase4Kind: int
    deterBandPhase4M: int
    deterBandPhase4N: int
    deterBandPhase4RowOffset: int
    deterBandPhase4ColOffset: int
    deterBandPhase4FullRounds: int
    deterBandPhase4TailRounds: int
    deterBandTailPhase0Kind: int
    deterBandTailPhase0M: int
    deterBandTailPhase0N: int
    deterBandTailPhase0RowOffset: int
    deterBandTailPhase0ColOffset: int
    deterBandTailPhase0FullRounds: int
    deterBandTailPhase0TailRounds: int
    deterBandTailPhase1Kind: int
    deterBandTailPhase1M: int
    deterBandTailPhase1N: int
    deterBandTailPhase1RowOffset: int
    deterBandTailPhase1ColOffset: int
    deterBandTailPhase1FullRounds: int
    deterBandTailPhase1TailRounds: int
    deterBandTailPhase2Kind: int
    deterBandTailPhase2M: int
    deterBandTailPhase2N: int
    deterBandTailPhase2RowOffset: int
    deterBandTailPhase2ColOffset: int
    deterBandTailPhase2FullRounds: int
    deterBandTailPhase2TailRounds: int
    deterBandTailPhase3Kind: int
    deterBandTailPhase3M: int
    deterBandTailPhase3N: int
    deterBandTailPhase3RowOffset: int
    deterBandTailPhase3ColOffset: int
    deterBandTailPhase3FullRounds: int
    deterBandTailPhase3TailRounds: int
    deterBandTailPhase4Kind: int
    deterBandTailPhase4M: int
    deterBandTailPhase4N: int
    deterBandTailPhase4RowOffset: int
    deterBandTailPhase4ColOffset: int
    deterBandTailPhase4FullRounds: int
    deterBandTailPhase4TailRounds: int
    metadataWordCount: int
    deterL2Bytes: int
    deterCausalGroups: int

    # BN2S2 metadata plan identity, same host/device serialized order.
    planBytes: int
    planWorkspaceBytes: int
    planT1: int
    planT2: int
    planDtype: int
    planAicNum: int
    planAivNum: int
    planL2Bytes: int
    planUbBytes: int
    planLibapiBytes: int
    planDeterministicLevel: int
    planMaskPresent: int
    planMaskShapeType: int

    # Internal Philox replay with optional device RNG inputs.
    keepProbUint8: int
    seedTensorOptional: int
    offsetTensorOptional: int
    keepProb: float


class FlashAttnGradTilingKey:
    template = TilingKeyField(
        bits=2,
        values=[Tmpl.BN2GS1S2, Tmpl.BN2, Tmpl.RESERVED_UNUSED, Tmpl.RESERVED_BN2S2],
    )
    layout = TilingKeyField(bits=1, values=[0, 1])
    mask_mode = TilingKeyField(bits=2, values=[0, 3, 4])
    # bit5: schedule swizzle, independent from dropout (bit23 has_drop).
    swizzle = TilingKeyField(bits=1, values=[0, 1])
    d_align = TilingKeyField(bits=3, values=[64, 128, 192, 256, 768])
    dv_align = TilingKeyField(bits=3, values=[64, 128, 192, 256, 768])
    is_bn2_multiblk = TilingKeyField(bits=1, values=[0, 1])
    bn2_need_zero = TilingKeyField(bits=1, values=[0, 1])
    deter = TilingKeyField(bits=1, values=[0, 1])
    sink = TilingKeyField(bits=1, values=[0, 1])
    # Shared host ABI above bit15. Keep the field widths identical to host/key.cpp
    # and arch35/fag_tiling.py even when arch92 only enables a subset.
    pre_sfmg = TilingKeyField(bits=1, values=[0, 1])
    deter_family = TilingKeyField(bits=5, values=list(range(27)))
    nz_out = TilingKeyField(bits=1, values=[0, 1])
    has_drop = TilingKeyField(bits=1, values=[0, 1])  # bit 23, ASC IsDrop
    empty_gs = TilingKeyField(bits=2, values=[0, 1, 2])

    def is_valid(self, key):
        """Only the arch92 GS1S2/BN2 specializations are enabled.

        BSND/BNSD use layout 0; TND uses layout 1 and keeps the same dense grid,
        with per-batch real lengths pruning invalid blocks. d_align 768 is the
        windowed tier covering every 256 < D <= 768; the Host encodes it as
        index 4 (see op_host/plan/flash_attn_grad_tiling_key.cpp).

        BN2(single and multiblk) is non-deterministic only. Dropout is the
        independent compile-time ``has_drop`` bit, never encoded in ``swizzle``.
        """
        (
            template,
            layout,
            mask_mode,
            swizzle,
            d_align,
            dv_align,
            is_bn2_multiblk,
            bn2_need_zero,
            deter,
            sink,
            pre_sfmg,
            deter_family,
            nz_out,
            has_drop,
            empty_gs,
        ) = key
        if pre_sfmg != 0 or deter_family != 0 or nz_out != 0:
            return False
        dvOk = dv_align == d_align or (d_align == 192 and dv_align == 128)
        commonOK = (
            layout in (0, 1)
            and mask_mode in (0, 3, 4)
            and swizzle in (0, 1)
            and d_align in (64, 128, 192, 256, 768)
            and dvOk
            and sink in (0, 1)
            and has_drop in (0, 1)
        )
        if empty_gs != 0:
            # Host empty TND output selector (bits 24..25): only the narrow
            # no-drop, no-sink, mask0 TND GS specialization emits it.
            if not (
                template == Tmpl.BN2GS1S2
                and layout == 1
                and mask_mode == 0
                and swizzle == 0
                and d_align in (64, 128)
                and dv_align == d_align
                and is_bn2_multiblk == 0
                and bn2_need_zero == 0
                and deter == 0
                and sink == 0
                and has_drop == 0
            ):
                return False
        if template == Tmpl.BN2GS1S2:
            # Key-level swizzle is only reachable on non-deterministic routes;
            # deterministic arch92 keeps the legacy closed-form decoder with
            # schedule.swizzle=0.
            return (
                commonOK
                and is_bn2_multiblk == 0
                and bn2_need_zero == 0
                and (deter == 0 or swizzle == 0)
            )
        if template == Tmpl.BN2:
            # arch92 BN2 is non-deterministic only, has no GQA/swizzle key,
            # requires D==Dv, and TND single-block stays in the D<=128 tier.
            if not (
                commonOK
                and empty_gs == 0
                and dv_align == d_align
                and deter == 0
                and swizzle == 0
                and is_bn2_multiblk in (0, 1)
                and bn2_need_zero in (0, 1)
            ):
                return False
            if layout == 1 and d_align > 128:
                return False
            if is_bn2_multiblk == 0:
                return bn2_need_zero == 0 or layout == 1
            return layout == 0 and bn2_need_zero in (0, 1)
        return False
