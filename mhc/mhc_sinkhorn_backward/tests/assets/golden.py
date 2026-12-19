# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
MhcSinkhornBackward 算子 Golden 实现

算子原型：MhcSinkhornBackward（MhcSinkhorn 的反向算子）
接口：aclnnMhcSinkhornBackward(gradOutput, normOut, sumOut, out)
平台：Ascend 950PR&950DT (arch35)

================================================================================
数学语义（对应 docs/aclnnMhcSinkhornBackward.md 计算公式 与
op_kernel/arch35/mhc_sinkhorn_backward_simd.h 的 CalcColBackward / CalcRowBackward /
CalcSoftmaxBackward）
================================================================================

设 grad_curr 为当前梯度（n×n 矩阵，对 totalLength 个矩阵逐个独立计算），
norm_out[k] 为正向第 k 次归一化保存的方向矩阵，sum_out[k] 为对应缩放系数。
反向按 k 从大到小回溯，与 kernel Process() 的执行顺序一致：

  主循环 iter = num_iters-1 .. 1（每轮先列反向 k=2*iter+1、再行反向 k=2*iter）:
    k = 2*iter+1（列反向, CalcColBackward）:
        dot[c]   = Σ_r  grad_curr[r][c] * norm_out[k][r][c]        # sum over dim=-2
        grad_curr = (grad_curr - dot) / sum_out[k][c]
    k = 2*iter（行反向, CalcRowBackward）:
        dot[r]   = Σ_c  grad_curr[r][c] * norm_out[k][r][c]        # sum over dim=-1
        grad_curr = (grad_curr - dot) / sum_out[k][r]

  收尾处理（主循环结束后，对应 kernel 的 CalcCol(offset=1) + CalcSoftmax，
  即 k=1 / k=0，不计入主循环 iter）:
    k = 1（列反向）:
        dot[c]   = Σ_r  grad_curr[r][c] * norm_out[1][r][c]
        grad_curr = (grad_curr - dot) / sum_out[1][c]
    k = 0（softmax 行反向）:
        dot[r]   = Σ_c  grad_curr[r][c] * norm_out[0][r][c]
        grad_input = (grad_curr - dot) * norm_out[0]               # 乘 norm, 不再除 sum

================================================================================
norm / sum 一维内存布局（与正向 golden 同源，支持任意 T）
================================================================================

op_host/mhc_sinkhorn_backward_tiling.cpp 通过 mhc_sinkhorn_base_tiling.cpp 的
BaseSplitCores 与正向对齐分核（取 forward/backward 较小 tUbFactor）。norm/sum
的排布与正向 golden 完全一致，本 golden 逐式复刻其分核与 scatter 布局
（split_cores/_tile_ranges/_scatter_indices，按 kernel 落盘 offset 读取）：

  - 当 totalLength(=B*S 或 T) ≤ AIV 核数时，每核 1 个 T、核内单循环，退化为：
        norm_flat[(t * 2*num_iters + k) * n * align_n + r * align_n + c]
            = norm_out[k][t][r][c]        # 即 [T][k][r][c]
        sum_flat[(t * 2*num_iters + k) * align_n + idx]
            = sum_out[k][t][idx]          # 奇 k 为列和 [c]、偶 k 为行和 [r]
  - T 超过 AIV 核数后，排布随分核块重排（核 b 内第 l 个 loop、矩阵块大小 h）：
        norm offset = b*(K*tNormCore*nn) + l*(K*tUbFactor*nn)
                      + k*(h*nn) + r*(h*align_n) + mLocal*align_n + c
        sum 奇 k    = b*(K*tNormCore*align_n) + l*(K*tUbFactor*align_n)
                      + k*(h*align_n) + mLocal*align_n + c
        sum 偶 k    = b*(K*tNormCore*align_n) + l*(K*tUbFactor*align_n)
                      + k*(h*align_n) + r*h + mLocal
    其中 nn = n*align_n、K = 2*num_iters、tNormCore/tUbFactor 为核内矩阵数与
    每 loop 矩阵数（尾核/尾 loop 用 tTailCore/tUbTailTail），与 kernel Process
    的 normStartOfset/normLoopStride/k 偏移一致。本 golden 仍按该 offset 读取，
    支持任意 T。
  - align_n 固定为 8（n≤8 按 FP32 32B 块对齐），仅 c < n 的列参与计算
    （kernel 中通过 MASK_4/6/8 屏蔽 padding 列）。
  - 平台参数（AIV 核数/UB 大小）按 full_soc_version 从 platform_config ini
    解析（ini 不可用时回退 950PR_9589 默认，见 resolve_platform_params）。
    不同 950 变体 AIV 数不同（950z=8、950x/y=16、9581-9588=64 等），
    写死会导致跨变体布局错误。

num_iters 无独立属性，由 norm 的 shape 反推（与 op_host tiling 一致）：
    num_iters = norm.numel() / (2 * totalLength * n * align_n)

约束（op_host/mhc_sinkhorn_backward_tiling.cpp CheckShape/CheckDtype）：
    - grad_y 为 3 维 (T,n,n) 或 4 维 (B,S,n,n)，末两维相等
    - n ∈ {4, 6, 8}
    - num_iters ∈ [1, 100]
    - grad_input 形状与 grad_y 完全一致
    - 全部张量 dtype 为 float32
================================================================================
"""

import numpy as np
import torch

__golden__ = {
    "kernel": {"mhc_sinkhorn_backward": "mhc_sinkhorn_backward_golden"},
    "aclnn": {"aclnnMhcSinkhornBackward": "aclnn_mhc_sinkhorn_backward_golden"},
}

# align_n：n 按 FP32 32 字节块对齐后的值，固定为 8（n 仅支持 4/6/8）
ALIGN_N = 8
# n 的合法取值（op_host/mhc_sinkhorn_backward_tiling.cpp）
VALID_N = (4, 6, 8)
# 平台参数来源：CANN 安装的 platform_config ini（与设备侧 tiling 的 PlatformAscendC
# 同源数据，正向 golden 同款）。TTK 运行时把 full_soc_version（如 "Ascend950PR_9589"）
# 写入 golden kwargs，据此解析 AIV 核数与 UB 大小。
# 显式指定非默认型号时要求提供该型号的有效平台配置，缺配置报明确错误（宁可不比对，
# 也不能按默认 64 核去还原小核设备的重排布局）；仅未指定型号或确定为默认型号时
# 才回退 950PR_9589 默认。
AIV_CORE_NUM = 64
UB_SIZE_BYTES = 253952
DEFAULT_SOC = "Ascend950PR_9589"
# 设备侧 BaseSplitCores 预留 scratch 上界（MASK_BUFFER=64 + MAX_BUFFER_BACKWARD=768），
# UB 必须大于该值，否则 tiling 直接失败（mhc_sinkhorn_base_tiling.cpp）
MIN_UB_FOR_SCRATCH = 64 + 768


def _platform_ini_path(full_soc_version):
    """定位 CANN 安装的 platform_config ini（与正向 golden 同源）。

    布局（{arch}-linux 与 home 同级或其下，随安装方式不同）：
      {ASCEND_HOME_PATH}/{arch}-linux/data/platform_config/
      {ASCEND_HOME_PATH}/data/platform_config/
      {ASCEND_HOME_PATH}/../data/platform_config/
    """
    import os

    home = (
        os.environ.get("ASCEND_HOME_PATH") or "/usr/local/Ascend/ascend-toolkit/latest"
    )
    home = home.rstrip("/")
    candidates = []
    for arch_os in ("aarch64-linux", "x86_64-linux", "linux"):
        candidates.append(os.path.join(home, arch_os, "data", "platform_config"))
    candidates.append(os.path.join(home, "data", "platform_config"))
    candidates.append(os.path.join(os.path.dirname(home), "data", "platform_config"))
    for cfg_dir in candidates:
        ini = os.path.join(cfg_dir, "{}.ini".format(full_soc_version))
        if os.path.isfile(ini):
            return ini
    return None


def resolve_platform_params(full_soc_version=None):
    """从 platform_config ini 解析 (aiv_core_num, ub_size)；不可用时回退 950PR_9589 默认。

    Args:
        full_soc_version: TTK kwargs 的设备型号（如 "Ascend950PR_9589"）；None 时用默认
    Returns:
        (aiv_core_num, ub_size, source)：source 为 "ini:<型号>"、"ini:<型号>(ub=default)" 或 "default"
    Raises:
        ValueError: 显式指定非默认型号但找不到其有效平台配置，或核数非正 / UB 过小
    """
    import configparser

    explicit = full_soc_version is not None
    soc = full_soc_version or DEFAULT_SOC
    ini = _platform_ini_path(soc)
    if ini is None:
        # 显式指定非默认型号却找不到配置时，宁可报错也不要用默认核数静默套到别的分核布局
        if explicit and soc != DEFAULT_SOC:
            raise ValueError(
                "platform_config for soc '{}' not found; cannot determine AIV core num / "
                "ub size for this non-default soc (check ASCEND_HOME_PATH or the "
                "full_soc_version value)".format(soc)
            )
        return AIV_CORE_NUM, UB_SIZE_BYTES, "default"

    cfg = configparser.ConfigParser()
    cfg.read(ini)
    try:
        aiv = int(cfg.get("SoCInfo", "vector_core_cnt"))
    except Exception:
        if explicit and soc != DEFAULT_SOC:
            raise ValueError(
                "platform_config '{}' of non-default soc '{}' missing "
                "SoCInfo/vector_core_cnt".format(ini, soc)
            )
        return AIV_CORE_NUM, UB_SIZE_BYTES, "default"
    if aiv <= 0:
        raise ValueError(
            "invalid vector_core_cnt={} for soc '{}' in '{}': must be positive "
            "(split_cores divides by it)".format(aiv, soc, ini)
        )

    ub_source = "ini"
    try:
        ub = int(cfg.get("AICoreSpec", "ub_size"))
    except Exception:
        ub = UB_SIZE_BYTES
        ub_source = "default"
    if ub <= MIN_UB_FOR_SCRATCH:
        raise ValueError(
            "ub_size={} for soc '{}' in '{}' is too small (must be > {}): "
            "BaseSplitCores cannot reserve scratch".format(
                ub, soc, ini, MIN_UB_FOR_SCRATCH
            )
        )
    if ub_source == "ini":
        return aiv, ub, "ini:{}".format(soc)
    return aiv, ub, "ini:{}(ub=default)".format(soc)


def _to_torch(t):
    """numpy.ndarray / torch.Tensor -> torch.Tensor，保留浮点 dtype（自验可用 float64 对拍）"""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return t.detach()
    return torch.from_numpy(np.ascontiguousarray(t))


def _to_numpy(t):
    """torch.Tensor / numpy.ndarray -> numpy.ndarray（float32）"""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _ceil_div(a, b):
    return -(-a // b)


def _ceil_align(a, b):
    return _ceil_div(a, b) * b


def _floor_align(a, b):
    return a // b * b


def _forward_occupy(ub_factor, n, out_flag):
    """复刻 mhc_sinkhorn_base_tiling.cpp ForwardCalOccupySize（单位：字节）。

    forward kernel 实际 UB 足印（队列深度系数已含，scratch 由 split_cores 预留）：
    2*(in+out+sumCol[+sumRow]) + 3*norm_out，其中 norm 队列 3 槽
    （TRIPLE_BUFFER，写回流水深度+1）。
    """
    n_align = _ceil_align(n, ALIGN_N)
    in_que = _ceil_align(ub_factor * n * n, ALIGN_N)
    out_que = _ceil_align(ub_factor * n * n, ALIGN_N)
    norm_out = _ceil_align(n * ub_factor * n_align, ALIGN_N)
    sum_col = _ceil_align(ub_factor * n_align, ALIGN_N)
    sum_row = _ceil_align(ub_factor * n_align, ALIGN_N)
    sum_que = sum_col + sum_row if out_flag else sum_col
    return (2 * (in_que + out_que + sum_que) + 3 * norm_out) * 4


def _backward_occupy(ub_factor, n):
    """复刻 mhc_sinkhorn_base_tiling.cpp BackwardCalOccupySize（单位：字节）。

    各队列均按单 buffer 大小计入（normOutSize = t*n*align_n，sumOutSize = max(...)），
    double buffer 的除法由 BackwardSplitCore 整体 /2 处理——与 UB 占用估算修正
    对齐（旧版 2 倍公式会过度压小大 T 多 loop 场景的 tUbFactor）。
    """
    n_align = _ceil_align(n, ALIGN_N)
    in_que = _ceil_align(ub_factor * n * n, ALIGN_N)
    out_que = _ceil_align(ub_factor * n * n, ALIGN_N)
    norm_out = _ceil_align(ub_factor * n * n_align, ALIGN_N)
    sum_flat = ub_factor * n_align
    sum_pad = n * _ceil_align(ub_factor, ALIGN_N)
    sum_out = _ceil_align(max(sum_flat, sum_pad), ALIGN_N)
    return (in_que + out_que + norm_out + sum_out) * 4


def split_cores(
    total_length, n, out_flag, core_num=AIV_CORE_NUM, ub_size=UB_SIZE_BYTES
):
    """复刻 BaseSplitCores：forward/backward 分别按各自 UB 预算求 tUbFactor，取较小方。

    与 kernel 逐式一致（mhc_sinkhorn_base_tiling.cpp）：
      forward 预算 = ubSize - 64 - 2*256（含 3 槽 norm 的实际足印）；
      backward 预算 = (ubSize - 64 - 768)/2；
      缩水时 FloorAlign(tUbFactor, 8)（backward 的 tVlFactor = FloorDiv(256, 8*4) = 8）。
    返回 dict：tNormCore/usedCoreNum/tTailCore/tUbFactor/tNormCoreLoop/tTailCoreLoop/
    tUbFactorTail/tUbTailTail。
    """
    if core_num is None or ub_size is None:
        core_num = core_num if core_num is not None else AIV_CORE_NUM
        ub_size = ub_size if ub_size is not None else UB_SIZE_BYTES
    t_core = _ceil_div(total_length, core_num)
    used = _ceil_div(total_length, t_core)
    t_tail = total_length - t_core * (used - 1)

    fwd_available = ub_size - 64 - 2 * 256
    fwd_factor = t_core
    if _forward_occupy(fwd_factor, n, out_flag) > fwd_available:
        fwd_factor = fwd_available // _forward_occupy(1, n, out_flag)
        fwd_factor = _floor_align(fwd_factor, 8)
    if fwd_factor == 0:
        fwd_factor = 8

    bwd_available = (ub_size - 64 - 768) // 2
    bwd_factor = t_core
    if _backward_occupy(bwd_factor, n) > bwd_available:
        bwd_factor = bwd_available // _backward_occupy(1, n)
        bwd_factor = _floor_align(bwd_factor, 8)
    if bwd_factor == 0:
        bwd_factor = 8

    # BaseSplitCovers 取 tUbFactor 较小一方的完整 split（两方 tNormCore 族相同）
    factor = fwd_factor if fwd_factor <= bwd_factor else bwd_factor
    t_core_loop = _ceil_div(t_core, factor)
    t_tail_loop = _ceil_div(t_tail, factor)
    return {
        "tNormCore": t_core,
        "usedCoreNum": used,
        "tTailCore": t_tail,
        "tUbFactor": factor,
        "tNormCoreLoop": t_core_loop,
        "tTailCoreLoop": t_tail_loop,
        "tUbFactorTail": t_core - (t_core_loop - 1) * factor,
        "tUbTailTail": t_tail - (t_tail_loop - 1) * factor,
    }


def _tile_ranges(total_length, split):
    """[(core b, 首矩阵, 矩阵数, loop 数, 每 loop 矩阵数列表)]——与 kernel
    Process 的 loop_/tailHandelSize_ 逻辑一致（尾核用 tTailCoreLoop/tUbTailTail）。"""
    out = []
    for b in range(split["usedCoreNum"]):
        is_tail = b == split["usedCoreNum"] - 1
        count = split["tTailCore"] if is_tail else split["tNormCore"]
        first = b * split["tNormCore"]
        loops = split["tTailCoreLoop"] if is_tail else split["tNormCoreLoop"]
        tail = split["tUbTailTail"] if is_tail else split["tUbFactorTail"]
        tiles = [split["tUbFactor"]] * (loops - 1) + [tail]
        out.append((b, first, count, loops, tiles))
    return out


def _scatter_indices(total_length, n, num_iters, split):
    """按分核结果生成 norm/sum 的 scatter 索引（与 kernel 落盘 offset 逐式一致）。

    返回:
      norm_idx: LongTensor (T, K, n, n) —— norm[t, k, r, c] 的 flat 偏移
      sum_odd_idx: LongTensor (T, K, n)，仅奇 k 有效（偶 k 为 -1）
      sum_even_idx: LongTensor (T, K, n)，仅偶 k>=2 有效（其余 -1）
    """
    k_cnt = 2 * num_iters
    nn = n * ALIGN_N
    norm_idx = torch.full((total_length, k_cnt, n, n), -1, dtype=torch.long)
    sum_odd_idx = torch.full((total_length, k_cnt, n), -1, dtype=torch.long)
    sum_even_idx = torch.full((total_length, k_cnt, n), -1, dtype=torch.long)
    kk = torch.arange(k_cnt)
    rr = torch.arange(n)
    cc = torch.arange(n)
    for b, first, count, loops, tiles in _tile_ranges(total_length, split):
        norm_base = b * (k_cnt * split["tNormCore"] * nn)
        sum_base = b * (k_cnt * split["tNormCore"] * ALIGN_N)
        m_cursor = first
        for l, h in enumerate(tiles):
            norm_tile = norm_base + l * (k_cnt * split["tUbFactor"] * nn)
            sum_tile = sum_base + l * (k_cnt * split["tUbFactor"] * ALIGN_N)
            mm = torch.arange(h)
            # norm: offset = tile + k*(h*nn) + r*(h*8) + m*8 + c  -> (k, r, m, c)
            off = (
                norm_tile
                + kk[:, None, None, None] * (h * nn)
                + rr[None, :, None, None] * (h * ALIGN_N)
                + mm[None, None, :, None] * ALIGN_N
                + cc[None, None, None, :]
            )
            idx_view = norm_idx[m_cursor : m_cursor + h].permute(
                1, 2, 0, 3
            )  # (K, n, h, n) 视图
            idx_view.copy_(off)  # copy_ 直接写视图存储（不经 reshape 拷贝）
            # sum 奇 k（k%2==1）：offset = tile + k*(h*8) + m*8 + c -> (k, m, c)
            odd_sel = kk % 2 == 1
            odd_off = (
                sum_tile
                + kk[odd_sel][:, None, None] * (h * ALIGN_N)
                + mm[None, :, None] * ALIGN_N
                + cc[None, None, :]
            )
            odd_view = sum_odd_idx[m_cursor : m_cursor + h].permute(
                1, 0, 2
            )  # (K, h, n) 视图
            odd_view[odd_sel] = odd_off  # 掩码赋值写穿视图
            # sum 偶 k（k>=2）：offset = tile + k*(h*8) + r*h + m -> (k, r, m)；
            # k=0 槽位 kernel 从不写，索引保持 -1
            even_sel = (kk >= 2) & (kk % 2 == 0)
            even_off = (
                sum_tile
                + kk[even_sel][:, None, None] * (h * ALIGN_N)
                + rr[None, :, None] * h
                + mm[None, None, :]
            )
            even_view = sum_even_idx[m_cursor : m_cursor + h].permute(
                1, 2, 0
            )  # (K, n, h) 视图
            even_view[even_sel] = even_off
            m_cursor += h
    return norm_idx, sum_odd_idx, sum_even_idx


def _check_and_parse(grad_y, norm, sum_):
    """校验输入约束并解析 totalLength / n / num_iters（与 op_host tiling 校验一致）"""
    if grad_y.dim() not in (3, 4):
        raise ValueError(
            "grad_y must be 3-dim (T,n,n) or 4-dim (B,S,n,n), got {}-dim".format(
                grad_y.dim()
            )
        )
    n = grad_y.shape[-1]
    if grad_y.shape[-2] != n:
        raise ValueError(
            "last two dims of grad_y must be equal, got {}".format(tuple(grad_y.shape))
        )
    if n not in VALID_N:
        raise ValueError(
            "n (last dim of grad_y) must be one of {}, got {}".format(VALID_N, n)
        )

    total_length = int(grad_y.numel() // (n * n))

    # norm 仅支持 1 维（对齐 op_host tiling CheckShape: NORM_INPUT_DIMNUM == 1）
    if norm.dim() != 1:
        raise ValueError(
            "norm must be 1-dim (2*num_iters*n*align_n*totalLength), got {}-dim".format(
                norm.dim()
            )
        )
    norm_numel = int(norm.numel())
    if norm_numel % 2 != 0:
        raise ValueError("numel of norm must be even, got {}".format(norm_numel))
    denom = 2 * total_length * n * ALIGN_N
    if norm_numel % denom != 0:
        raise ValueError(
            "numel of norm ({}) must be a multiple of 2*totalLength*n*align_n ({})".format(
                norm_numel, denom
            )
        )
    num_iters = norm_numel // denom
    if num_iters < 1 or num_iters > 100:
        raise ValueError("num_iters must be in [1, 100], got {}".format(num_iters))

    # sum 仅支持 1 维（对齐 op_host tiling CheckShape: SUM_INPUT_DIMNUM == 1）
    if sum_.dim() != 1:
        raise ValueError(
            "sum must be 1-dim (2*num_iters*align_n*totalLength), got {}-dim".format(
                sum_.dim()
            )
        )
    sum_numel = int(sum_.numel())
    if sum_numel != 2 * num_iters * total_length * ALIGN_N:
        raise ValueError(
            "numel of sum ({}) must be 2*num_iters*align_n*totalLength ({})".format(
                sum_numel, 2 * num_iters * total_length * ALIGN_N
            )
        )
    return total_length, n, num_iters


def _gather_layout(total_length, n, num_iters, split, norm_flat, sum_flat):
    """按分核 scatter 索引把 kernel 排布的 norm/sum 取成 (T,K,n,n)/(T,K,n)。

    与正向 golden 的 _scatter_indices 同源：T ≤ AIV 核数时退化为
    [T][k][r][c] / [T][k][c]，T 超过核数时按分核块重排读取，支持任意 T。
    """
    norm_idx, sum_odd_idx, sum_even_idx = _scatter_indices(
        total_length, n, num_iters, split
    )
    norm_v = torch.empty(total_length, 2 * num_iters, n, n, dtype=norm_flat.dtype)
    valid = norm_idx >= 0
    norm_v[valid] = norm_flat[norm_idx[valid]]
    sum_v = torch.empty(total_length, 2 * num_iters, n, dtype=sum_flat.dtype)
    odd_mask = sum_odd_idx >= 0
    sum_v[odd_mask] = sum_flat[sum_odd_idx[odd_mask]]
    even_mask = sum_even_idx >= 0
    sum_v[even_mask] = sum_flat[sum_even_idx[even_mask]]
    # k=0 槽位 kernel 从不写、反向也不读（softmax 步只用 norm），置 1 兜底
    sum_v[:, 0, :] = 1
    return norm_v, sum_v


def _sinkhorn_backward_core(grad_y, norm, sum_, core_num=None, ub_size=None):
    """MhcSinkhornBackward 数学核心（torch, float32）。

    Args:
        grad_y: (T, n, n) / (B, S, n, n) 初始梯度
        norm:   1-D, kernel 落盘排布（[T][k][r][c]，任意 T 见模块 docstring）
        sum_:   1-D, kernel 落盘排布（奇 k 列和 [c]、偶 k 行和 [r]）
        core_num/ub_size: 平台参数（None 时用 resolve_platform_params 解析，
            通常由 golden 入口按 kwargs.full_soc_version 从 ini 解析传入）
    Returns:
        grad_input: 与 grad_y 同形状
    """
    total_length, n, num_iters = _check_and_parse(grad_y, norm, sum_)
    if core_num is None or ub_size is None:
        resolved_core, resolved_ub, _src = resolve_platform_params()
        core_num = resolved_core if core_num is None else core_num
        ub_size = resolved_ub if ub_size is None else ub_size
    split = split_cores(total_length, n, 1, core_num=core_num, ub_size=ub_size)
    norm_v, sum_v = _gather_layout(total_length, n, num_iters, split, norm, sum_)
    g = grad_y.reshape(total_length, n, n).clone()

    def _col_backward(cur, k):
        # 列反向: dot[c] = Σ_r g[r][c]*norm[k][r][c]; g ← (g - dot) / sum[k][c]
        dot = (cur * norm_v[:, k]).sum(dim=1, keepdim=True)  # (T,1,n)
        return (cur - dot) / sum_v[:, k].reshape(-1, 1, n)

    def _row_backward(cur, k, use_sum=True):
        # 行反向: dot[r] = Σ_c g[r][c]*norm[k][r][c]
        dot = (cur * norm_v[:, k]).sum(dim=2, keepdim=True)  # (T,n,1)
        if use_sum:
            # g ← (g - dot) / sum[k][r]
            return (cur - dot) / sum_v[:, k].reshape(-1, n, 1)
        # 最后一次迭代(softmax): g ← (g - dot) * norm[0][r][c]
        return (cur - dot) * norm_v[:, k]

    # 主循环 iter = num_iters-1 .. 1，每轮先列反向 k=2*i+1、再行反向 k=2*i（kernel Process）
    for i in range(num_iters - 1, 0, -1):
        g = _col_backward(g, 2 * i + 1)
        g = _row_backward(g, 2 * i)

    # 收尾处理（主循环之后，不计入 iter）：列反向 k=1 + softmax 行反向 k=0（乘 norm 不除 sum）
    g = _col_backward(g, 1)
    g = _row_backward(g, 0, use_sum=False)

    return g.reshape(grad_y.shape)


def mhc_sinkhorn_backward_golden(grad_y, norm, sum_, **kwargs):
    """MhcSinkhornBackward kernel 级标杆函数。

    参数顺序与算子输入一一对应：grad_y, norm, sum；返回 grad_input。
    所有输入/输出均为 numpy.ndarray（float32）。
    """
    core_num, ub_size, _src = resolve_platform_params(kwargs.get("full_soc_version"))
    grad_y_t = _to_torch(grad_y)
    norm_t = _to_torch(norm)
    sum_t = _to_torch(sum_)
    grad_input = _sinkhorn_backward_core(
        grad_y_t, norm_t, sum_t, core_num=core_num, ub_size=ub_size
    )
    return _to_numpy(grad_input)


def aclnn_mhc_sinkhorn_backward_golden(gradOutput, normOut, sumOut, out, **kwargs):
    """MhcSinkhornBackward aclnn 级标杆函数。

    参数名与顺序对应 aclnnMhcSinkhornBackwardGetWorkspaceSize
    （aclnn_mhc_sinkhorn_backward.h）中的 gradOutput/normOut/sumOut/out，
    不含 workspaceSize 与 executor。返回输出梯度 grad_input（torch.Tensor）。
    """
    grad_input_np = mhc_sinkhorn_backward_golden(gradOutput, normOut, sumOut, **kwargs)
    return torch.from_numpy(grad_input_np)


def _naive_reference(grad_y, norm, sum_):
    """朴素逐步实现（纯 Python 标量循环），用于对拍验证向量化核心的正确性。

    与 _sinkhorn_backward_core 相互独立，逐矩阵、逐元素实现同一递推公式；
    norm/sum 同样先按分核 scatter 布局还原为 (T,K,n,n)/(T,K,n)。
    """
    grad_y = _to_numpy(grad_y).astype(np.float64)
    norm = _to_numpy(norm).astype(np.float64)
    sum_ = _to_numpy(sum_).astype(np.float64)
    core_num, ub_size, _src = resolve_platform_params()
    total_length, n, num_iters = _check_and_parse(
        torch.as_tensor(grad_y), torch.as_tensor(norm), torch.as_tensor(sum_)
    )
    split = split_cores(total_length, n, 1, core_num=core_num, ub_size=ub_size)
    norm_v_t, sum_v_t = _gather_layout(
        total_length,
        n,
        num_iters,
        split,
        torch.as_tensor(norm),
        torch.as_tensor(sum_),
    )
    norm_v = norm_v_t.numpy()
    sum_v = sum_v_t.numpy()
    out = np.zeros_like(grad_y).reshape(total_length, n, n)
    for t in range(total_length):
        g = [
            [float(grad_y.reshape(total_length, n, n)[t][r][c]) for c in range(n)]
            for r in range(n)
        ]
        for i in range(num_iters - 1, 0, -1):
            k = 2 * i + 1  # 列反向
            for c in range(n):
                dot = sum(g[r][c] * norm_v[t][k][r][c] for r in range(n))
                for r in range(n):
                    g[r][c] = (g[r][c] - dot) / float(sum_v[t][k][c])
            k = 2 * i  # 行反向
            for r in range(n):
                dot = sum(g[r][c] * norm_v[t][k][r][c] for c in range(n))
                for c in range(n):
                    g[r][c] = (g[r][c] - dot) / float(sum_v[t][k][r])
        k = 1  # 最后一次迭代：列反向
        for c in range(n):
            dot = sum(g[r][c] * norm_v[t][k][r][c] for r in range(n))
            for r in range(n):
                g[r][c] = (g[r][c] - dot) / float(sum_v[t][k][c])
        k = 0  # 最后一次迭代：softmax 行反向（乘 norm）
        for r in range(n):
            dot = sum(g[r][c] * norm_v[t][k][r][c] for c in range(n))
            for c in range(n):
                out[t][r][c] = (g[r][c] - dot) * float(norm_v[t][k][r][c])
    return out.reshape(grad_y.shape)


def _reference_scatter(total_length, n, num_iters, split, norm_v, sum_v):
    """独立按 kernel Process 的 GM 偏移公式把 norm_v/sum_v 写入 flat。

    不复用 _scatter_indices（自验用，两套实现互验）。偏移公式：
      norm: base + k*(h*nn) + r*(h*align_n) + mLocal*align_n + c
      sum 奇 k: base + k*(h*align_n) + mLocal*align_n + c
      sum 偶 k: base + k*(h*align_n) + r*h + mLocal
      base = b*(K*tNormCore*nn) + l*(K*tUbFactor*nn)（sum 用 align_n 替代 nn），
    nn = n*align_n、K = 2*num_iters、h 为当前 (核, loop) 的矩阵数。
    """
    k_cnt = 2 * num_iters
    nn = n * ALIGN_N
    norm_flat = torch.zeros(total_length * k_cnt * n * ALIGN_N, dtype=norm_v.dtype)
    sum_flat = torch.zeros(total_length * k_cnt * ALIGN_N, dtype=sum_v.dtype)
    for b, first, count, loops, tiles in _tile_ranges(total_length, split):
        cursor = first
        for l, h in enumerate(tiles):
            nbase = b * (k_cnt * split["tNormCore"] * nn) + l * (
                k_cnt * split["tUbFactor"] * nn
            )
            sbase = b * (k_cnt * split["tNormCore"] * ALIGN_N) + l * (
                k_cnt * split["tUbFactor"] * ALIGN_N
            )
            for m in range(h):
                t = cursor + m
                for k in range(k_cnt):
                    for r in range(n):
                        for c in range(n):
                            norm_flat[
                                nbase
                                + k * (h * nn)
                                + r * (h * ALIGN_N)
                                + m * ALIGN_N
                                + c
                            ] = norm_v[t, k, r, c]
                    if k % 2 == 1:
                        for c in range(n):
                            sum_flat[sbase + k * (h * ALIGN_N) + m * ALIGN_N + c] = (
                                sum_v[t, k, c]
                            )
                    elif k >= 2:
                        for r in range(n):
                            sum_flat[sbase + k * (h * ALIGN_N) + r * h + m] = sum_v[
                                t, k, r
                            ]
            cursor += h
    return norm_flat, sum_flat


def _layout_crosscheck(total_length, n, num_iters, split):
    """独立布局互验：_reference_scatter 写 flat -> _gather_layout 还原。

    与 _scatter_indices 独立的写入侧保证：即使 _scatter_indices 有系统性偏移错误
    （如偶 k 行和误按列排布），只要写入与读取两端用同一套错误索引就会测不出来，
    而本互验的写入侧用独立公式，能把这种错误暴露出来。k=0 槽位不参与比对。
    """
    k_cnt = 2 * num_iters
    norm_v = torch.randn(total_length, k_cnt, n, n)
    sum_v = torch.randn(total_length, k_cnt, n)
    norm_flat, sum_flat = _reference_scatter(
        total_length, n, num_iters, split, norm_v, sum_v
    )
    norm_b, sum_b = _gather_layout(
        total_length, n, num_iters, split, norm_flat, sum_flat
    )
    n_err = (norm_b - norm_v).abs().max().item()
    s_err = (sum_b[:, 1:, :] - sum_v[:, 1:, :]).abs().max().item()
    return n_err, s_err


if __name__ == "__main__":
    # ---------------------------------------------------------------------------
    # 自验：
    #   1) 遍历 ST CSV 全部用例配置（shape / num_iters 组合）+ 大 T 用例
    #      （T 超过 AIV 核数，验证布局重排支持），float64 下向量化核心与朴素
    #      标量参考实现逐元素对拍（阈值 1e-9）；float32 路径对 float64 结果的
    #      偏差按 ops-precision-standard 的 FLOAT32 max_abs_error_limit(1e-2) 校验；
    #   2) 线性性检查（sinkhorn 反向对 grad_y 为线性映射，float64 下 1e-9）；
    #   3) 布局互验（独立写入侧 vs _gather_layout 还原，任意 T 含核内多 loop / 尾核）；
    #   4) num_iters=1 边界与 n=4/6/8 全覆盖。
    # ---------------------------------------------------------------------------
    torch.manual_seed(0)
    np.random.seed(0)

    # 与 ttk_kernel_mhc_sinkhorn_backward_st.csv 一致
    cases = [
        ("test_mhc_sinkhorn_backward_0001", (4, 4, 4), 2),
        ("test_mhc_sinkhorn_backward_0002", (1, 3, 6, 6), 3),
        ("test_mhc_sinkhorn_backward_0003", (2, 8, 8), 1),
        ("test_mhc_sinkhorn_backward_0004", (2, 2, 4, 4), 4),
        ("test_mhc_sinkhorn_backward_0005", (5, 6, 6), 2),
        ("test_mhc_sinkhorn_backward_0006", (1, 1, 8, 8), 3),
    ]
    # 大 T 自验用例（仅自验，不在 ST CSV 中）
    cases += [
        ("test_large_T_200", (200, 6, 6), 3),
        ("test_large_T_300", (300, 4, 4), 1),
    ]

    all_pass = True
    for name, shape, iters in cases:
        gy32 = torch.empty(shape).uniform_(-10.0, 10.0)
        total_length = int(gy32.numel() // (shape[-1] * shape[-1]))
        n = shape[-1]
        norm32 = torch.empty(2 * iters * total_length * n * ALIGN_N).uniform_(0.0, 1.0)
        sm32 = torch.empty(2 * iters * total_length * ALIGN_N).uniform_(0.5, 2.0)

        # float64 逻辑对拍：向量化 vs 朴素标量
        gy64, norm64, sm64 = gy32.double(), norm32.double(), sm32.double()
        out_vec64 = _sinkhorn_backward_core(gy64, norm64, sm64)
        out_naive64 = torch.from_numpy(
            _naive_reference(gy64.numpy(), norm64.numpy(), sm64.numpy())
        )
        logic_err = (out_vec64 - out_naive64).abs().max().item()

        # float32 输出 vs float64 参考（舍入噪声，上限按 FLOAT32 max_abs_error_limit）
        out_vec32 = _sinkhorn_backward_core(gy32, norm32, sm32)
        noise_err = (out_vec32.double() - out_vec64).abs().max().item()

        # 线性性(float64): F(a*g1 + b*g2) = a*F(g1) + b*F(g2)
        g1 = torch.empty(shape).uniform_(-10.0, 10.0).double()
        g2 = torch.empty(shape).uniform_(-10.0, 10.0).double()
        lin_err = (
            (
                _sinkhorn_backward_core(0.3 * g1 + 1.7 * g2, norm64, sm64)
                - (
                    0.3 * _sinkhorn_backward_core(g1, norm64, sm64)
                    + 1.7 * _sinkhorn_backward_core(g2, norm64, sm64)
                )
            )
            .abs()
            .max()
            .item()
        )

        ok = (
            logic_err < 1e-9
            and lin_err < 1e-9
            and noise_err < 1e-2
            and out_vec32.shape == gy32.shape
        )
        all_pass = all_pass and ok
        print(
            "[{}] shape={} num_iters={} totalLength={} "
            "| logic_err={:.3e} linear_err={:.3e} fp32_noise={:.3e} -> {}".format(
                name,
                tuple(shape),
                iters,
                total_length,
                logic_err,
                lin_err,
                noise_err,
                "PASS" if ok else "FAIL",
            )
        )

    # 布局互验（独立写入侧 vs _gather_layout，任意 T；含核内多 loop / 尾核 / 尾块）
    default_core, default_ub, _src = resolve_platform_params()
    layout_cases = [
        (5, 6, 2, default_core, default_ub),
        # core=8 时 tNormCore=163 > tUbFactor(120)，触发核内第 2 个 UB 块与不同长度尾块，
        # 覆盖 l*tUbFactor 偏移、普通核/尾核各自末项以及第 119→120 矩阵边界
        (1301, 8, 2, 8, UB_SIZE_BYTES),
        (200, 6, 3, default_core, default_ub),
        (300, 4, 1, default_core, default_ub),
    ]
    for t_len, n, iters, cnum, csize in layout_cases:
        split = split_cores(t_len, n, 1, core_num=cnum, ub_size=csize)
        n_err, s_err = _layout_crosscheck(t_len, n, iters, split)
        ok = n_err < 1e-5 and s_err < 1e-5
        all_pass = all_pass and ok
        print(
            "[layout] T={} n={} iters={} core={} usedCores={} loops={} ubFactor={} "
            "| norm_err={:.3e} sum_err={:.3e} -> {}".format(
                t_len,
                n,
                iters,
                cnum,
                split["usedCoreNum"],
                split["tNormCoreLoop"],
                split["tUbFactor"],
                n_err,
                s_err,
                "PASS" if ok else "FAIL",
            )
        )

    # 平台参数严格性自验：显式指定非默认型号但无配置时，必须报错而非静默回退默认核数
    try:
        resolve_platform_params("__nonexistent_soc_for_selftest__")
        strict_ok = False
    except ValueError:
        strict_ok = True
    all_pass = all_pass and strict_ok
    print(
        "[platform] non-default soc missing ini raises -> {}".format(
            "PASS" if strict_ok else "FAIL"
        )
    )

    # aclnn 级入口自验（签名与 aclnnMhcSinkhornBackward 一一对应）
    gy = torch.empty(1, 2, 4, 4).uniform_(-10.0, 10.0)
    norm = torch.empty(2 * 2 * 2 * 4 * ALIGN_N).uniform_(0.0, 1.0)
    sm = torch.empty(2 * 2 * 2 * ALIGN_N).uniform_(0.5, 2.0)
    out_aclnn = aclnn_mhc_sinkhorn_backward_golden(gy, norm, sm, torch.empty_like(gy))
    assert isinstance(out_aclnn, torch.Tensor) and out_aclnn.shape == gy.shape
    print("[aclnn entry] signature ok, out shape = {}".format(tuple(out_aclnn.shape)))

    print("SELF-TEST {}".format("PASSED" if all_pass else "FAILED"))
    raise SystemExit(0 if all_pass else 1)
