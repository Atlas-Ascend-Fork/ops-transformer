# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
MhcSinkhorn 算子 Golden 实现

算子原型：MhcSinkhorn（mHC 架构 H'_res 矩阵的 Sinkhorn 迭代归一化）
接口：aclnnMhcSinkhorn(x, eps, numIters, output, normOut, sumOut)
平台：Ascend 950PR&950DT (arch35)

================================================================================
数学语义（对应 docs/aclnnMhcSinkhorn.md 计算公式 与
op_kernel/arch35/mhc_sinkhorn_arch35.h 的 CalcSoftmax / CalcColNorm / CalcRowNorm）
================================================================================

对输入 x（T 个 n×n 矩阵，3 维 T=x.shape[0]、4 维 T=x.shape[0]*x.shape[1]）逐个独立计算，
迭代 k = 0..K-1（K = 2*num_iters）：

  stage 0（CalcSoftmax）:
      norm[0][r][c]  = softmax(x, dim=-1)                       # GM 落盘不含 eps
      sum[1][c]      = Σ_r (softmax[r][c] + eps) + eps
  stage 1（CalcColNorm<true>，读 norm[0] 侧补 eps）:
      norm[1][r][c]  = (softmax[r][c] + eps) / sum[1][c]        # 列向除
  stage 2j（j >= 1，CalcRowNorm）:
      sum[2j][r]     = Σ_c norm[2j-1][r][c] + eps               # 行和
      norm[2j][r][c] = norm[2j-1][r][c] / sum[2j][r]            # 行向除
      sum[2j+1][c]   = Σ_r norm[2j][r][c] + eps                 # 列和
  stage 2j+1（j >= 1，CalcColNorm<false>）:
      norm[2j+1][r][c] = norm[2j][r][c] / sum[2j+1][c]          # 列向除
  收尾:
      y = norm[K-1]（ScatterOutFromNorm，仅取 c < n 列，n*n 紧凑落盘）

数值口径（padding，与 pre-r1 原实现逐位一致）：
  - sum_out 奇 k 的 padding 列（c >= n）：**0**（kernel 端 `maskRegCalc` 掩码 +eps，
    原 r1 版曾用全掩码写成 eps，已回退对齐原始版本）
  - norm_out 的 padding 列（c >= n）：未定义（寄存器掩码遗留值，不参与 backward 计算）
  - sum_out 偶 k 的 [n*h, 8*h) 槽位：未定义（未初始化 UB 拷出）
  - sum_out k=0 槽位：kernel 从不写

================================================================================
norm / sum 一维内存布局（按 tiling 分核结果计算，支持任意 T）
================================================================================

数据排布由 op_host 的 BaseSplitCores 分核决定（mhc_sinkhorn_base_tiling.cpp，
BaseSplitCores 取 forward/backward 较小 tUbFactor；本 golden 逐式复刻，任意 T 适用）：

  分核（sim 平台 Ascend950PR_9589：64 AIV、ubSize=253952）：
    tNormCore = ceil(T/64)；usedCoreNum = ceil(T/tNormCore)；tTailCore = 尾核矩阵数
    tUbFactor：先取 tNormCore，UB 预算不足时按 occupy 公式缩水并 8 对齐（forward 用
    (ub-320)/2 预算，backward 用 (ub-832)/2，取较小方）；核内 tNormCoreLoop 个 loop，
    每 loop tUbFactor 个矩阵（尾 loop 为 tUbFactorTail / tUbTailTail）

  norm_out flat（offset 公式与 kernel Process 的 normStartOfset/normLoopStride/k 偏移一致）：
      offset = b*(K*tNormCore*nn) + l*(K*tUbFactor*nn) + k*(h*nn)
               + i*(h*8) + mLocal*8 + j
      其中 nn = n*8，h = 该 (核,loop) 的矩阵数，i=行 r、mLocal=核内 loop 内矩阵、j=列 c
  sum_out flat：
      奇 k（列和，[m][c8]）：offset = b*(K*tNormCore*8) + l*(K*tUbFactor*8)
                            + k*(h*8) + mLocal*8 + c
      偶 k（行和，转置 [i][m]）：offset = … + k*(h*8) + i*h + mLocal
      k = 0 槽位存在但 kernel 从不写

  布局模型经 camodel 真实 dump 实证（T=8/16/200 探针 + 功能全集逐元素通过），
  与 kernel Process 的偏移公式逐式一致。

比对策略（pre_compare）：对双方"未定义"区域置 0 掩蔽后比对——
  - norm：掩蔽 c >= n 的 padding 列（offset%8 == c，与分核无关）；
  - sum：掩蔽 k=0 槽位与偶 k 的 [n*h, 8*h) 槽位（需按分核逐 tile 计算）；
  - 奇 k padding（=0）为有定义值，保留比对。

out_flag 语义：
  - kernel/GEIR：attributes 的 out_flag；0 时 norm_out/sum_out 形状为 {1} 且
    kernel 不写任何数据，golden 返回 None 抑制比对；1 时形状为
    [2*num_iters*T*n*8] / [2*num_iters*T*8]。
  - aclnn：无 out_flag 入参，aclnn_mhc_sinkhorn.cpp 由 normOut/sumOut 形状推导
    （同为 {1} 或 nullptr => 0，同为全量 => 1），golden 按同规则推导。

约束（op_host/mhc_sinkhorn_tiling.cpp CheckInputShape/CheckDtype 与
aclnn_mhc_sinkhorn.cpp CheckShape）：
  - x 为 3 维 (T,n,n) 或 4 维 (B,S,n,n)，末两维相等
  - n ∈ {4, 6, 8}；num_iters ∈ [1, 100]；eps 为 float；out_flag ∈ {0, 1}
  - 全部张量 dtype 为 float32
================================================================================
"""

import os

import numpy
import torch

__spec__ = {
    "mhc_sinkhorn": "MhcSinkhornTestSpec",
    "aclnnMhcSinkhorn": "AclnnMhcSinkhornTestSpec",
}

# align_n：n 按 FP32 32 字节块对齐后的值，固定为 8（n 仅支持 4/6/8）
ALIGN_N = 8
# n 的合法取值（op_host/mhc_sinkhorn_tiling.cpp）
VALID_N = (4, 6, 8)
# num_iters 合法范围（op_host tiling / aclnn 校验一致）
MIN_NUM_ITERS = 1
MAX_NUM_ITERS = 100
# 平台参数来源：CANN 安装的 platform_config ini（与设备侧 tiling 的 PlatformAscendC
# 同源数据）。Kernel 可通过 full_soc_version 传入完整型号。ACLNN 的 short_soc_version
# 无法区分不同核数的变体，和 pre_compare 一样从 TTK_FULL_SOC_VERSION 获取完整型号，据此定位
# {ASCEND_HOME_PATH}/{arch}-linux/data/platform_config/{full_soc_version}.ini，
# 解析 [SoCInfo] vector_core_cnt（AIV 数）与 [AICoreSpec] ub_size。
# 不同 950 变体 AIV 数不同（950z=8、950x/y=16、9571-9578=56、9581-9588=64、
# 9591-95A2=72），写死会导致跨变体布局错误。ini 不可用时回退 950PR_9589 默认。
AIV_CORE_NUM = 64
UB_SIZE_BYTES = 253952
DEFAULT_SOC = "Ascend950PR_9589"


def _platform_ini_path(full_soc_version):
    """定位 CANN 安装的 platform_config ini。

    布局（{arch}-linux 与 home 同级或其下，随安装方式不同）：
      {ASCEND_HOME_PATH}/{arch}-linux/data/platform_config/  （推荐布局，如
        /home/developer/Ascend/cann-9.2.0/aarch64-linux/data/platform_config）
      {ASCEND_HOME_PATH}/data/platform_config/
      {ASCEND_HOME_PATH}/../data/platform_config/
    """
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
        full_soc_version: 显式型号优先，未指定时读取 TTK_FULL_SOC_VERSION，离线无型号时用默认
    Returns:
        (aiv_core_num, ub_size, source)：source 为 "ini:<型号>" 或 "default"
    """
    import configparser

    soc = full_soc_version or os.environ.get("TTK_FULL_SOC_VERSION") or DEFAULT_SOC
    ini = _platform_ini_path(soc)
    if ini is None:
        return AIV_CORE_NUM, UB_SIZE_BYTES, "default"
    cfg = configparser.ConfigParser()
    cfg.read(ini)
    try:
        aiv = int(cfg.get("SoCInfo", "vector_core_cnt"))
    except Exception:
        return AIV_CORE_NUM, UB_SIZE_BYTES, "default"
    try:
        ub = int(cfg.get("AICoreSpec", "ub_size"))
    except Exception:
        ub = UB_SIZE_BYTES
    return aiv, ub, "ini:{}".format(soc)


def _to_torch(t):
    """numpy.ndarray / torch.Tensor -> torch.Tensor"""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return t.detach()
    return torch.from_numpy(numpy.ascontiguousarray(t))


def _to_numpy(t):
    """torch.Tensor / numpy.ndarray -> numpy.ndarray（保留 dtype）"""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return numpy.asarray(t)


def _ceil_div(a, b):
    return -(-a // b)


def _ceil_align(a, b):
    return _ceil_div(a, b) * b


def _floor_align(a, b):
    return a // b * b


def _check_and_parse(x, num_iters):
    """校验输入约束并解析 T / n（与 op_host tiling 校验一致）"""
    if x.dim() not in (3, 4):
        raise ValueError(
            "x must be 3-dim (T,n,n) or 4-dim (B,S,n,n), got {}-dim".format(x.dim())
        )
    n = x.shape[-1]
    if x.shape[-2] != n:
        raise ValueError(
            "last two dims of x must be equal, got {}".format(tuple(x.shape))
        )
    if n not in VALID_N:
        raise ValueError(
            "n (last dim of x) must be one of {}, got {}".format(VALID_N, n)
        )
    if num_iters < MIN_NUM_ITERS or num_iters > MAX_NUM_ITERS:
        raise ValueError(
            "num_iters must be in [{}, {}], got {}".format(
                MIN_NUM_ITERS, MAX_NUM_ITERS, num_iters
            )
        )
    total_length = int(x.numel() // (n * n))
    return total_length, int(n)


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


def _math_chain(x, eps, num_iters):
    """MhcSinkhorn 数学链（torch，dtype 跟随输入；对 (T, n, n) 向量化）。

    Returns: (y, norm_k (T,K,n,n), sum_odd (T,K,n) 仅奇 k, sum_even (T,K,n) 仅偶 k>=2)
    """
    total_length, n = _check_and_parse(x, num_iters)
    k_cnt = 2 * num_iters
    if x.dtype == torch.float64:
        eps_val = float(eps)
    else:
        eps_val = numpy.float32(eps).item()

    softmax = torch.softmax(x, dim=-1)  # norm[0]（不含 eps，与 kernel 落盘一致）
    norm_k = torch.zeros(total_length, k_cnt, n, n, dtype=x.dtype)
    sum_odd = torch.zeros(total_length, k_cnt, n, dtype=x.dtype)
    sum_even = torch.zeros(total_length, k_cnt, n, dtype=x.dtype)
    norm_k[:, 0] = softmax

    softmax_eps = softmax + eps_val
    sum_col = softmax_eps.sum(dim=-2, keepdim=True) + eps_val  # (T,1,n)
    sum_odd[:, 1] = sum_col.squeeze(1)
    cur = softmax_eps / sum_col
    norm_k[:, 1] = cur

    for j in range(1, num_iters):
        sum_row = cur.sum(dim=-1, keepdim=True) + eps_val  # (T,n,1)
        sum_even[:, 2 * j] = sum_row.squeeze(-1)
        cur = cur / sum_row
        norm_k[:, 2 * j] = cur
        sum_col = cur.sum(dim=-2, keepdim=True) + eps_val  # (T,1,n)
        sum_odd[:, 2 * j + 1] = sum_col.squeeze(1)
        cur = cur / sum_col
        norm_k[:, 2 * j + 1] = cur

    y = cur
    return y, norm_k, sum_odd, sum_even


def _sinkhorn_forward_core(x, eps, num_iters, out_flag=1, core_num=None, ub_size=None):
    """MhcSinkhorn 数学核心 + 按分核结果 scatter（任意 T）。

    Args:
        x: (T, n, n) 张量；eps: float；num_iters: int；out_flag: 0/1；
        core_num/ub_size: 平台参数（None 时用 950PR_9589 默认，通常由
        golden 入口按 kwargs.full_soc_version 从 platform_config ini 解析传入）
    Returns:
        (y, norm_flat, sum_flat): y 为 (T, n, n)；norm_flat/sum_flat 为按
        kernel 落盘排布的展平数组（未定义区域填 0，pre_compare 掩蔽）。
    """
    total_length, n = _check_and_parse(x, num_iters)
    k_cnt = 2 * num_iters
    split = split_cores(total_length, n, out_flag, core_num=core_num, ub_size=ub_size)
    y, norm_k, sum_odd, sum_even = _math_chain(x, eps, num_iters)

    norm_flat = torch.zeros(total_length * k_cnt * n * ALIGN_N, dtype=x.dtype)
    sum_flat = torch.zeros(total_length * k_cnt * ALIGN_N, dtype=x.dtype)
    norm_idx, sum_odd_idx, sum_even_idx = _scatter_indices(
        total_length, n, num_iters, split
    )
    # norm scatter：norm_flat[norm_idx[t,k,r,c]] = norm_k[t,k,r,c]
    valid = norm_idx >= 0
    norm_flat[norm_idx[valid]] = norm_k[valid]
    # sum 奇 k
    odd_mask = (sum_odd_idx >= 0) & (torch.arange(k_cnt) % 2 == 1)[None, :, None]
    if odd_mask.any():
        sum_flat[sum_odd_idx[odd_mask]] = sum_odd[odd_mask]
    # sum 偶 k（k>=2；偶 k 的 sum_even_idx 仅在 k 为偶时有效，k=0 全 -1）
    even_mask = sum_even_idx >= 0
    if even_mask.any():
        sum_flat[sum_even_idx[even_mask]] = sum_even[even_mask]
    return y, norm_flat, sum_flat


def _undefined_masks(total_length, n, num_iters, out_flag, *, full_soc_version=None):
    """kernel 未定义区域掩码（True=未定义，比对时置 0 掩蔽）。

    norm：padding 列 c>=n（offset%8==c，与分核无关）。
    sum：k=0 槽位（整 tile）与偶 k 的 [n*h, 8*h) 槽位（按分核逐 tile 计算）。
    奇 k padding（=0）为有定义值，不掩蔽。
    """
    k_cnt = 2 * num_iters
    norm_len = total_length * k_cnt * n * ALIGN_N
    norm_mask = (torch.arange(norm_len) % ALIGN_N) >= n
    # sum 的未定义区间依赖每个 tile 的实际矩阵数，必须与生成参考值时使用相同的分核参数。
    aiv_num, ub_size, _ = resolve_platform_params(full_soc_version)
    split = split_cores(total_length, n, out_flag, core_num=aiv_num, ub_size=ub_size)
    sum_len = total_length * k_cnt * ALIGN_N
    sum_mask = torch.zeros(sum_len, dtype=torch.bool)
    kk = torch.arange(k_cnt)
    for b, first, count, loops, tiles in _tile_ranges(total_length, split):
        sum_base = b * (k_cnt * split["tNormCore"] * ALIGN_N)
        for l, h in enumerate(tiles):
            sum_tile = sum_base + l * (k_cnt * split["tUbFactor"] * ALIGN_N)
            for k in range(k_cnt):
                chunk = sum_tile + k * (h * ALIGN_N)
                if k == 0:
                    sum_mask[chunk : chunk + h * ALIGN_N] = True
                elif k % 2 == 0:
                    sum_mask[chunk + n * h : chunk + h * ALIGN_N] = True
    return norm_mask, sum_mask


def _mask_undefined(arr_flat, mask):
    """掩蔽数组（副本）：mask 为 True 的位置置 0"""
    out = arr_flat.clone()
    out[mask] = 0
    return out


def _pre_compare_sinkhorn(
    y, norm_out, sum_out, golden_y, golden_norm, golden_sum, *, full_soc_version=None
):
    """MhcSinkhorn 比对前处理：掩蔽双方未定义区域后比对（kernel/GEIR 为 numpy，
    aclnn 为 torch）。

    未定义区域（kernel 不写或写未初始化数据，见模块 docstring）：
      norm_out 的 c >= n padding 列；sum_out 的 k=0 槽位与偶 k 的 [n, 8) 槽位。
    奇 k 的 padding（=0，与原始实现一致）保留比对。
    out_flag=0 时 golden 的 norm/sum 槽位为 None（比对自动抑制），返回 None。
    槽位类型保持不变（numpy/torch/None），掩蔽副本经框架 pre_compare 返回值路径替换。
    """
    if golden_norm is None or golden_sum is None:
        return None
    y_np = _to_numpy(y)
    total_length = int(y_np.size // (y_np.shape[-1] * y_np.shape[-1]))
    n = int(y_np.shape[-1])
    sum_numel = int(
        numpy.asarray(golden_sum).size
        if not isinstance(golden_sum, torch.Tensor)
        else golden_sum.numel()
    )
    k_cnt = sum_numel // (total_length * ALIGN_N)
    num_iters = k_cnt // 2
    norm_mask, sum_mask = _undefined_masks(
        total_length, n, num_iters, out_flag=1, full_soc_version=full_soc_version
    )
    restored = [y, norm_out, sum_out, golden_y, golden_norm, golden_sum]
    for slot_idx, (out_slot, gold_slot, mask) in enumerate(
        ((norm_out, golden_norm, norm_mask), (sum_out, golden_sum, sum_mask))
    ):
        if out_slot is None:
            continue
        out_masked = _mask_undefined(torch.as_tensor(_to_numpy(out_slot)), mask)
        gold_masked = _mask_undefined(torch.as_tensor(_to_numpy(gold_slot)), mask)
        restored[1 + slot_idx] = _restore_slot(out_slot, out_masked)
        restored[4 + slot_idx] = _restore_slot(gold_slot, gold_masked)
    return restored


def _restore_slot(slot, masked_t):
    """掩蔽张量按原槽位类型还原（torch 保 dtype/device，numpy 原样）"""
    if isinstance(slot, torch.Tensor):
        return (
            masked_t.to(dtype=slot.dtype).numpy()
            if not isinstance(slot, torch.Tensor)
            else masked_t.to(slot.dtype)
        )
    return masked_t.numpy()


class MhcSinkhornTestSpec:
    """MhcSinkhorn kernel/GEIR 流程测试规范（numpy 载体）"""

    def golden(h_res, eps=1e-06, num_iters=20, out_flag=0, **kwargs):
        """MhcSinkhorn kernel 级标杆函数。

        参数：输入 h_res（位置传入）+ 属性 eps/num_iters/out_flag（关键字传入，
        默认值与 mhc_sinkhorn_def.cpp 一致）。返回 [y, norm_out, sum_out]。
        数据排布按 tiling 分核结果计算（任意 T）；out_flag=0 时 norm_out/sum_out
        为 {1} 形状的未写槽位，返回 None 抑制比对。
        """
        x_t = _to_torch(h_res).to(torch.float32)
        ori_shape = x_t.shape
        total_length, n = _check_and_parse(x_t, num_iters)
        if out_flag not in (0, 1):
            raise ValueError("out_flag must be 0 or 1, got {}".format(out_flag))
        aiv_num, ub_size, _src = resolve_platform_params(kwargs.get("full_soc_version"))

        norm_numel = 2 * num_iters * total_length * n * ALIGN_N
        sum_numel = 2 * num_iters * total_length * ALIGN_N
        expect_shapes = {
            1: [tuple(ori_shape), (norm_numel,), (sum_numel,)],
            0: [tuple(ori_shape), (1,), (1,)],
        }
        declared = kwargs.get("output_ori_shapes")
        if declared is not None:
            for got, want in zip(declared, expect_shapes[out_flag]):
                got = None if got is None else tuple(got)
                if got is not None and got != want:
                    raise ValueError(
                        "declared output shape {} != expected {} (eps/num_iters/out_flag layout)".format(
                            got, want
                        )
                    )

        y, norm_flat, sum_flat = _sinkhorn_forward_core(
            x_t.reshape(total_length, n, n),
            eps,
            num_iters,
            out_flag,
            core_num=aiv_num,
            ub_size=ub_size,
        )
        y = y.reshape(ori_shape)
        if out_flag == 0:
            return [y.numpy(), None, None]
        return [y.numpy(), norm_flat.numpy(), sum_flat.numpy()]

    pre_compare = _pre_compare_sinkhorn

    tolerance = {"float32": {"standard": "mix_tolerance"}}


class AclnnMhcSinkhornTestSpec:
    """MhcSinkhorn aclnn 流程测试规范（torch 载体）"""

    def golden(x, eps, numIters, output, normOut, sumOut, **kwargs):
        """MhcSinkhorn aclnn 级标杆函数。

        参数名与顺序对应 aclnnMhcSinkhornGetWorkspaceSize（aclnn_mhc_sinkhorn.h）
        中的 x/eps/numIters/output/normOut/sumOut，不含 workspaceSize 与 executor。
        out_flag 按 aclnn_mhc_sinkhorn.cpp 同规则由 normOut/sumOut 形状推导。
        数据排布按 tiling 分核结果计算（任意 T）。返回 [y, norm_out, sum_out]
        （torch.Tensor）；out_flag=0 时后两槽返回 None 抑制比对。
        """
        x_t = _to_torch(x).to(torch.float32)
        ori_shape = x_t.shape
        total_length, n = _check_and_parse(x_t, numIters)

        norm_empty = normOut is None or int(normOut.numel()) == 1
        sum_empty = sumOut is None or int(sumOut.numel()) == 1
        if norm_empty and sum_empty:
            out_flag = 0
        elif (not norm_empty) and (not sum_empty):
            out_flag = 1
        else:
            raise ValueError(
                "normOut and sumOut must both be valid (shape != {{1}}) or both be empty "
                "(shape {{1}} or nullptr), got normOut numel {}, sumOut numel {}".format(
                    -1 if normOut is None else int(normOut.numel()),
                    -1 if sumOut is None else int(sumOut.numel()),
                )
            )

        if out_flag == 1:
            expect_norm = 2 * numIters * total_length * n * ALIGN_N
            expect_sum = 2 * numIters * total_length * ALIGN_N
            if int(normOut.numel()) != expect_norm:
                raise ValueError(
                    "normOut numel {} != 2*numIters*T*n*8 ({})".format(
                        normOut.numel(), expect_norm
                    )
                )
            if int(sumOut.numel()) != expect_sum:
                raise ValueError(
                    "sumOut numel {} != 2*numIters*T*8 ({})".format(
                        sumOut.numel(), expect_sum
                    )
                )

        aiv_num, ub_size, _ = resolve_platform_params(kwargs.get("full_soc_version"))
        y, norm_flat, sum_flat = _sinkhorn_forward_core(
            x_t.reshape(total_length, n, n),
            eps,
            numIters,
            out_flag,
            core_num=aiv_num,
            ub_size=ub_size,
        )
        y = y.reshape(ori_shape)
        if out_flag == 0:
            return [y, None, None]
        return [y, norm_flat, sum_flat]

    pre_compare = _pre_compare_sinkhorn

    tolerance = {"float32": {"standard": "mix_tolerance"}}
