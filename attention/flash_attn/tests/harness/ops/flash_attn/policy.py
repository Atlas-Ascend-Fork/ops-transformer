# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""flash_attn 的 P 精度契约参数解析（arch35 / arch92 路由口径）。

参考实现的 P 分块口径必须与 kernel 的 ``s2BaseSize`` 一致：
kernel 在 s2BaseSize 个 KV 列内做一次 online softmax，P 只在该块内按 V 的 dtype 落盘，
分母/lse 用未落盘的 fp32 P。

arch35 路由（默认，见 ``op_host/arch35/flash_attn_kernel_config_arch35.h``）：

===============  ============================================================  ===========
模板              条件                                                          s2BaseSize
===============  ============================================================  ===========
DN_Unmerged      vHeadDim<=128, mask∈{0,3}, maxSeqQ>=256                        256
DN               vHeadDim<256, mask==0, 未触发 M 调整                             128
ND               其余（含 vHeadDim>=256 / maxSeq 未知）                          128（触发 M 调整时 256）
===============  ============================================================  ===========

arch92/960DT 路由（见 ``op_host/arch92/fa_adjust_sinner_souter_arch92.h``）：

===============  ============================================================  ===========
模板              条件                                                          s2BaseSize
===============  ============================================================  ===========
DN_Unmerged      (D,DV)∈{(64,64),(72,72),(128,128),(192,128)}, mask∈{0,3}, maxSeqQ>=128  384(DV64)/256
ND               其余                                                          64/256 为 256，其他为 128
===============  ============================================================  ===========
"""

from __future__ import annotations

import os
from typing import Any, Dict

TEMPLATE_ND = "ND"
TEMPLATE_DN = "DN"
TEMPLATE_DN_UNMERGED = "DN_Unmerged"

ARCH_35 = "arch35"
ARCH_92 = "arch92"

_UNBOUNDED_WIN = 2147483647


def resolve_arch(arch: str | None = None) -> str:
    """解析测试所在架构。

    优先级：显式参数 > FLASH_ATTN_ARCH/ASCEND_ARCH 环境变量 > 当前 NPU 型号。
    960DT/960PR 归为 arch92，其余默认 arch35；无法探测设备时按 arch35 保持兼容。
    """
    candidate = arch
    if candidate is None:
        candidate = os.environ.get("FLASH_ATTN_ARCH") or os.environ.get("ASCEND_ARCH")
    if candidate:
        value = str(candidate).strip().lower()
        if value in (ARCH_92, "960", "960dt", "960pr", "ascend960dt", "ascend960pr"):
            return ARCH_92
        if value in (ARCH_35, "950", "950pr", "ascend950pr", "ascend950"):
            return ARCH_35
        raise ValueError(f"unknown flash_attn arch: {candidate!r}")

    try:
        from harness.device_spec import current_device_model

        model = current_device_model(0) or ""
    except Exception:  # noqa: BLE001 - CPU/非 NPU 环境按默认架构
        model = ""
    if "960" in model:
        return ARCH_92
    return ARCH_35


def _one(params: Dict[str, Any], key: str, default=None):
    value = params.get(key, default)
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return value


def _int(params: Dict[str, Any], key: str, default: int = 0) -> int:
    value = _one(params, key, None)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _max_len(params: Dict[str, Any], which: str) -> int:
    """与 harness 传给算子的 max_seqlen 同口径：显式值 > seqused > cu 差分 > S。"""
    explicit = params.get(f"max_seqlen_{which}")
    if explicit is not None:
        return int(explicit)
    used = params.get(f"seqused_{which}")
    if used:
        return max(int(v) for v in used)
    cu = params.get("cu_seqlens_q" if which == "q" else "cu_seqlens_kv")
    if cu:
        return max(int(cu[i + 1]) - int(cu[i]) for i in range(len(cu) - 1))
    return _int(params, "S1" if which == "q" else "S2", -1)


def is_adjust_m_base(params: Dict[str, Any]) -> bool:
    """对应 kernel 的 ``IsAdjustMBaseSizeForTemplateND``。"""
    v_dim = _int(params, "DV", _int(params, "D", 128))
    n1 = _int(params, "N1", 1)
    n2 = _int(params, "N2", n1)
    group = max(n1 // max(n2, 1), 1)
    max_q = _max_len(params, "q")
    max_kv = _max_len(params, "kv")
    mask_mode = _int(params, "mask_mode", 0)
    win_left = _one(params, "win_left", -1)
    win_left = -1 if win_left is None else int(win_left)
    if max_q == -1 or max_kv == -1:
        return False
    if v_dim >= 256:
        return group * max_q < 64
    if max_q <= 64 and max_kv > 128:
        if mask_mode in (0, 3):
            return True
        if mask_mode == 4 and (win_left == -1 or win_left > 128):
            return True
    return False


def _resolve_template_arch35(params: Dict[str, Any]) -> str:
    v_dim = _int(params, "DV", _int(params, "D", 128))
    max_q = _max_len(params, "q")
    max_kv = _max_len(params, "kv")
    mask_mode = _int(params, "mask_mode", 0)
    if v_dim >= 256 or max_q == -1 or max_kv == -1:
        return TEMPLATE_ND
    if v_dim <= 128 and mask_mode in (0, 3) and max_q >= 256:
        return TEMPLATE_DN_UNMERGED
    if mask_mode == 0 and not is_adjust_m_base(params):
        return TEMPLATE_DN
    return TEMPLATE_ND


def _resolve_template_arch92(params: Dict[str, Any]) -> str:
    d_dim = _int(params, "D", 128)
    v_dim = _int(params, "DV", d_dim)
    max_q = _max_len(params, "q")
    mask_mode = _int(params, "mask_mode", 0)
    # arch92 新模板路由：D64、D72、D128、D192-128。
    supported_d = (d_dim, v_dim) in ((64, 64), (72, 72), (128, 128), (192, 128))
    if supported_d and max_q != -1 and max_q >= 128 and mask_mode in (0, 3):
        return TEMPLATE_DN_UNMERGED
    return TEMPLATE_ND


def resolve_template(params: Dict[str, Any], arch: str | None = None) -> str:
    """对应 kernel 的 ``CalcTemplateId``；arch92/arch35 路由不同。"""
    if resolve_arch(arch) == ARCH_92:
        return _resolve_template_arch92(params)
    return _resolve_template_arch35(params)


def resolve_p_block(params: Dict[str, Any], arch: str | None = None) -> int:
    """参考实现 P 落盘 / online 归一化的块大小（= kernel s2BaseSize）。"""
    resolved_arch = resolve_arch(arch)
    if resolved_arch == ARCH_92:
        v_dim = _int(params, "DV", _int(params, "D", 128))
        if _resolve_template_arch92(params) == TEMPLATE_DN_UNMERGED:
            return 384 if v_dim == 64 else 256
        return 256 if v_dim in (64, 256) else 128

    template = _resolve_template_arch35(params)
    if template == TEMPLATE_DN_UNMERGED:
        return 256
    if template == TEMPLATE_DN:
        return 128
    return 256 if is_adjust_m_base(params) else 128


__all__ = [
    "ARCH_35",
    "ARCH_92",
    "TEMPLATE_ND",
    "TEMPLATE_DN",
    "TEMPLATE_DN_UNMERGED",
    "is_adjust_m_base",
    "resolve_arch",
    "resolve_template",
    "resolve_p_block",
]
