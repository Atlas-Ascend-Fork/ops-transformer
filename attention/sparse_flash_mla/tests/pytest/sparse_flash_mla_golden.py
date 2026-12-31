#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import math
import numpy as np
import os
import torch
import re
import subprocess
from functools import lru_cache
from pathlib import Path

DATA_RANGE_LEFT = -10
DATA_RANGE_RIGHT = 10

TEMPLATE_MODES = {"SWA": 0, "HCA": 1, "CSA": 2, "ORI_SPARSE": 3, "ORI_CMP_SPARSE": 4}

# 三种运行模式
# 0 不切S2
# 1 切S2
# 2 AMLA

RUN_MODE = 1


def _nonfinite_fill(shape, left, right):
    """Return a deterministic tensor for a non-finite data range.

    The finite path deliberately remains at each call site so existing random
    generation (and its seeded behavior) is unchanged.
    """
    left, right = float(left), float(right)
    if math.isfinite(left) and math.isfinite(right):
        return None
    if math.isnan(left) or math.isnan(right):
        if math.isnan(left) and math.isnan(right):
            value = math.nan
        else:
            raise ValueError(
                f"data range must use [nan, nan] for a constant NaN, got [{left}, {right}]"
            )
    elif left == right:
        value = left
    else:
        raise ValueError(
            f"non-finite data range must be constant, got [{left}, {right}]"
        )
    return torch.full(shape, value, dtype=torch.float32)


def _read_soc_tool(*command):
    try:
        return subprocess.check_output(
            command, stderr=subprocess.DEVNULL, text=True, errors="replace", timeout=3
        )
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=8)
def _soc_from_device(visible_devices):
    device_ids = visible_devices.split(",") if visible_devices is not None else []
    if any(not device_id.isdecimal() for device_id in device_ids):
        return ""

    model = r"(?:ascend[ \t]*)?((?:310|350|910|950|960)[a-z0-9_]*)\b"
    # Use the chip logic ID from info -m and allow columns after the chip name.
    rows = re.findall(
        r"^[ \t]*\d+[ \t]+\d+[ \t]+(\d+)(?:[ \t]+(?:\d+|-))*?[ \t]+" + model,
        _read_soc_tool("npu-smi", "info", "-m"),
        re.IGNORECASE | re.MULTILINE,
    )
    chips = {
        name.lower()
        for device_id, name in rows
        if not device_ids or device_id in device_ids
    }
    if len(chips) > 1:
        return ""
    chip = next(iter(chips), "")
    if chip and chip not in ("910", "950", "960"):
        return "ascend" + chip

    if len(device_ids) <= 1:
        # asys reports one device. Query the selected device when the process has one.
        cann = os.environ.get("ASCEND_HOME_PATH") or os.environ.get(
            "ASCEND_TOOLKIT_HOME"
        )
        asys = Path(cann) / "tools/ascend_system_advisor/asys/asys" if cann else None
        command = str(asys) if asys and asys.is_file() else "asys"
        device_id = device_ids[0] if device_ids else "0"
        match = re.search(
            r"^[ \t|]*Chip Name[ \t]*[|:][ \t]*" + model,
            _read_soc_tool(command, "info", "-r=status", f"-d={device_id}"),
            re.IGNORECASE | re.MULTILINE,
        )
        if match and match[1].lower() not in ("910", "960"):
            return "ascend" + match[1].lower()
    return "ascend950" if chip == "950" else ""


def _soc_from_cann():
    opp_path = os.environ.get("ASCEND_OPP_PATH")
    if not opp_path:
        return ""
    opp = Path(opp_path).resolve()
    install_info = (
        opp.parent / f"{os.uname().machine}-linux" / "ascend_ops_install.info"
    )
    try:
        package_fields = install_info.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
    except OSError:
        package_fields = ()
    package = next(
        (
            line.partition("=")[2].strip().lower()
            for line in package_fields
            if line.partition("=")[0].strip() == "package_name"
        ),
        "",
    )
    for marker, soc in (
        ("cann-950", "ascend950"),
        ("cann-960pr", "ascend960pr"),
        ("cann-960dt", "ascend960dt"),
        ("cann-910b", "ascend910b"),
        ("cann-a3", "ascend910_93"),
        ("cann-910_93", "ascend910_93"),
    ):
        if marker in package:
            return soc
    if os.environ.get("ASCEND_CUSTOM_OPP_PATH"):
        return ""
    config = opp / "built-in/op_impl/ai_core/tbe/kernel/config"
    manifests = config.glob("*/ops_transformer/sparse_flash_mla.json")
    socs = {manifest.parents[1].name for manifest in manifests if manifest.is_file()}
    return next(iter(socs)) if len(socs) == 1 else ""


def _reference_soc(soc_hint=None):
    soc = (
        _soc_from_device(os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
        or _soc_from_cann()
        or os.environ.get("SOC_VERSION")
    )
    soc = (soc or soc_hint or "").strip().lower()
    if soc.startswith(("310", "910", "950", "960")):
        return "ascend" + soc
    return "" if soc == "cpu" else soc


def uses_arch35_reference(soc_hint=None):
    soc = _reference_soc(soc_hint)
    return soc in ("a5", "arch35") or soc.startswith("ascend950")


def _qk_fp32(q, k, *, promote=False):
    """Compute FP32 QK with compensation for near-cancelling dots."""
    scores = torch.matmul(q, k.T)
    if promote and q.size(-1) > 32:
        # In Promote, reduce short dot products with compensation. A long FP32 GEMM
        # can lose several LSE ULPs even when the dot itself is far from zero.
        total = torch.zeros_like(scores)
        correction = torch.zeros_like(scores)
        for q_part, k_part in zip(q.split(32, dim=-1), k.split(32, dim=-1)):
            part = q_part @ k_part.T
            combined = total + part
            correction += torch.where(
                total.abs() >= part.abs(),
                (total - combined) + part,
                (part - combined) + total,
            )
            total = combined
        compensated = total + correction
        scores = torch.where(compensated.isfinite(), compensated, scores)
    # If FP32 roundoff could cover the whole dot, retain the addition residuals.
    magnitude = q.abs() @ k.abs().T
    roundoff = magnitude * (q.shape[-1] * torch.finfo(torch.float32).eps)
    affected = (
        scores.isfinite() & (magnitude > 0) & (scores.abs() <= roundoff)
    ).nonzero()
    for start in range(0, affected.shape[0], 256):
        heads, tokens = affected[start : start + 256].unbind(dim=1)
        terms = q[heads] * k[tokens]
        residual = torch.zeros_like(terms[:, 0])
        while terms.shape[-1] > 1:
            paired = terms.shape[-1] // 2 * 2
            left, right = terms[:, :paired:2], terms[:, 1:paired:2]
            summed = left + right
            correction = torch.where(
                left.abs() >= right.abs(),
                (left - summed) + right,
                (right - summed) + left,
            )
            residual += correction.sum(dim=-1)
            terms = torch.cat((summed, terms[:, paired:]), dim=-1)
        repaired = terms[:, 0] + residual
        scores[heads, tokens] = torch.where(
            repaired.isfinite(), repaired, scores[heads, tokens]
        )
    return scores


def is_empty(obj):
    if isinstance(obj, list):
        return len(obj) == 0
    if isinstance(obj, torch.Tensor):
        return obj.nelement() == 0
    return obj is None


def restore_cmp_kv_length(cmp_kv_length, cmp_ratio, cmp_residual=0, cmp_mask_mode=3):
    """Restore the pre-compression length from CMP-KV inputs, as arch35 does."""
    if cmp_mask_mode == 0 or int(cmp_ratio) == 1:
        cmp_residual = 0
    return int(cmp_kv_length) * int(cmp_ratio) + int(cmp_residual)


# np.random.seed(42)
# torch.manual_seed(42)


class GeneralizedSFA:
    def __init__(
        self,
        layout_q,
        layout_kv,
        q_type,
        ori_kv_type,
        cmp_kv_type,
        B,
        S1,
        S2,
        T1,
        N1,
        N2,
        D,
        K1,
        K,
        block_num1,
        block_num2,
        block_size1,
        block_size2,
        cu_seqlens_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        softmax_scale,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        ori_topk_length,
        cmp_topk_length,
    ):
        self.layout_q = layout_q
        self.layout_kv = layout_kv
        self.q_type = q_type
        self.ori_kv_type = ori_kv_type
        self.cmp_kv_type = cmp_kv_type
        self.B = B
        self.S1 = S1
        self.S2 = S2
        self.T1 = T1
        self.N1 = N1
        self.N2 = N2
        self.D = D
        self.K1 = K1
        self.K = K
        self.block_num1 = block_num1
        self.block_num2 = block_num2
        self.block_size1 = block_size1
        self.block_size2 = block_size2
        self.cu_seqlens_q = cu_seqlens_q
        self.seqused_ori_kv = seqused_ori_kv
        self.seqused_cmp_kv = seqused_cmp_kv
        self.cmp_residual_kv = cmp_residual_kv
        # self.seqused_kv = seqused_kv
        self.softmax_scale = softmax_scale
        self.cmp_ratio = cmp_ratio
        self.ori_mask_mode = ori_mask_mode
        self.cmp_mask_mode = cmp_mask_mode
        self.ori_win_left = ori_win_left
        self.ori_win_right = ori_win_right
        self.ori_topk_length = ori_topk_length
        self.cmp_topk_length = cmp_topk_length

    @staticmethod
    def _get_batch_consistency_reduce_size(ori_s2_size, cmp_s2_size):
        """Return the S2 reduction-block size used by batch-consistency metadata."""
        total_s2_size = ori_s2_size + cmp_s2_size
        # 先向上整除 32，再向上对齐到 128-token 基础块，与 metadata 和 kernel 保持一致。
        raw_reduce_size = (total_s2_size + 31) // 32
        return max(((raw_reduce_size + 127) // 128) * 128, 128)

    @staticmethod
    def _update_s2_tile(
        q_fp32,
        k_tile,
        softmax_scale,
        softmax_dtype,
        score_max,
        sumexp,
        acc_o,
    ):
        """Use one 128-token S2 tile to update the online-softmax state."""
        mm1_res = _qk_fp32(q_fp32, k_tile)
        scale_res = mm1_res * softmax_scale

        score_max_pre = score_max.clone()
        cur_score_max = scale_res.max(dim=-1)[0]
        score_max = torch.max(score_max, cur_score_max)
        score_max_pre = torch.exp(score_max_pre - score_max)

        acc_s = torch.exp(scale_res - score_max.unsqueeze(1))
        sumexp = sumexp * score_max_pre + acc_s.sum(dim=-1)
        acc_s_cast = acc_s.to(dtype=softmax_dtype).to(dtype=torch.float32)
        mm2_res = torch.matmul(acc_s_cast, k_tile)
        acc_o = acc_o * score_max_pre.unsqueeze(1) + mm2_res
        return score_max, sumexp, acc_o

    def _calculate_local_s2_block(
        self,
        q_fp32,
        k_tiles_fp32,
        initial_score_max,
    ):
        """Calculate one NPU reduction block and retain its local softmax state."""
        score_max = initial_score_max.clone()
        sumexp = torch.ones_like(score_max, dtype=torch.float32)
        acc_o = torch.zeros(
            (q_fp32.shape[0], k_tiles_fp32[0].shape[-1]), dtype=torch.float32
        )

        for k_tile in k_tiles_fp32:
            score_max, sumexp, acc_o = self._update_s2_tile(
                q_fp32,
                k_tile,
                self.softmax_scale,
                self.q_type,
                score_max,
                sumexp,
                acc_o,
            )

        return score_max, sumexp, acc_o / sumexp.unsqueeze(1)

    def _calculate_batch_consistency(
        self,
        q_fp32,
        ori_k_fp32,
        cmp_k_fp32,
        sinks,
    ):
        """Follow the NPU S2 split and fixed FD reduction order."""
        ori_s2_size = 0 if ori_k_fp32 is None else ori_k_fp32.shape[0]
        cmp_s2_size = 0 if cmp_k_fp32 is None else cmp_k_fp32.shape[0]
        reduce_size = self._get_batch_consistency_reduce_size(ori_s2_size, cmp_s2_size)

        # ORI、CMP 分别划分规约块，ORI 尾块结束后再开始 CMP 的规约。
        blocks = []
        for k_tensor in (ori_k_fp32, cmp_k_fp32):
            if k_tensor is None or k_tensor.shape[0] == 0:
                continue
            blocks.extend(
                list(block.split(128, dim=0))
                for block in k_tensor.split(reduce_size, dim=0)
            )

        merged_lse = None
        merged_sum = None
        merged_o = None
        for block_id, k_tiles in enumerate(blocks):
            initial_max = (
                sinks.clone()
                if block_id == 0 and sinks is not None
                else torch.full((q_fp32.shape[0],), -torch.inf, dtype=torch.float32)
            )
            local_max, local_sum, local_o = self._calculate_local_s2_block(
                q_fp32, k_tiles, initial_max
            )
            if merged_lse is None:
                merged_lse = local_max
                merged_sum = local_sum
                merged_o = local_o
                continue

            global_max = torch.max(merged_lse, local_max)
            prev_weight = torch.exp(merged_lse - global_max) * merged_sum
            cur_weight = torch.exp(local_max - global_max) * local_sum
            global_sum = prev_weight + cur_weight
            merged_o = (
                merged_o * prev_weight.unsqueeze(1) + local_o * cur_weight.unsqueeze(1)
            ) / global_sum.unsqueeze(1)

            # FD persists the merged state as (LSE, 1, normalized O), then
            # consumes it in the next step of the deterministic left fold.
            merged_lse = global_max + torch.log(global_sum)
            merged_sum = torch.ones_like(global_sum)

        if merged_lse is None:
            raise ValueError("batch-consistency calculation requires non-empty KV")
        return merged_o, merged_lse + torch.log(merged_sum)

    def calculate_by_bnsd(
        self,
        q_bnsd,
        ori_k_bnsd,
        ori_sparse_indices_bnsd,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        sinks,
        template_idx,
        cmp_k_bnsd=None,
        cmp_sparse_indices_bnsd=None,
        seqused_q=None,
        ori_topk_length_bnsd=None,
        cmp_topk_length_bnsd=None,
        return_softmax_lse=False,
        batch_consistency=False,
        *,
        promote=False,
        soc_hint=None,
    ):
        output_dtype = torch.float32 if promote else q_bnsd.dtype
        attn_out = torch.zeros(q_bnsd.shape, dtype=output_dtype)
        softmax_lse = None
        if return_softmax_lse:
            softmax_lse = torch.zeros(
                (
                    q_bnsd.shape[0],
                    ori_k_bnsd.shape[1],
                    q_bnsd.shape[2],
                    q_bnsd.shape[1] // ori_k_bnsd.shape[1],
                ),
                dtype=torch.float32,
            )
        B = q_bnsd.shape[0]
        if seqused_q is not None:
            act_q = seqused_q
        elif self.layout_q in ["TND"]:
            act_q = prefix_sum_to_original(cu_seqlens_q)
        else:
            act_q = [q_bnsd.shape[2]] * B
        G = int(self.N1 / self.N2)
        s2_base_size = 128
        compensate_qk = promote and uses_arch35_reference(soc_hint)

        for i_B in range(B):
            print(f"i_B = {i_B}/{B}")
            cur_act_q = act_q[i_B]
            if seqused_ori_kv != None:
                cur_ori_act_kv = seqused_ori_kv[i_B]
            elif cu_seqlens_ori_kv != None:
                cur_ori_act_kv = cu_seqlens_ori_kv[i_B + 1] - cu_seqlens_ori_kv[i_B]
            else:
                cur_ori_act_kv = ori_k_bnsd.size()[2]
            if seqused_cmp_kv != None:
                cur_cmp_act_kv = seqused_cmp_kv[i_B]
            elif cu_seqlens_cmp_kv != None:
                cur_cmp_act_kv = cu_seqlens_cmp_kv[i_B + 1] - cu_seqlens_cmp_kv[i_B]
            else:
                cur_cmp_act_kv = 0
            cur_cmp_residual = (
                cmp_residual_kv[i_B] if cmp_residual_kv is not None else 0
            )
            restored_cmp_act_kv = (
                restore_cmp_kv_length(
                    cur_cmp_act_kv, self.cmp_ratio, cur_cmp_residual, self.cmp_mask_mode
                )
                if template_idx in (1, 2, 4)
                else 0
            )
            for i_N2 in range(self.N2):
                print(f"    i_N2 = {i_N2}/{self.N2}")
                cur_sinks = sinks[i_N2 * G : (i_N2 + 1) * G]
                cur_sinks_expand = cur_sinks.unsqueeze(1)
                for i_S1 in range(cur_act_q):
                    milestones = [
                        int(cur_act_q * pct / 100) for pct in range(10, 101, 10)
                    ]
                    milestones = list(dict.fromkeys(milestones))
                    if i_S1 in milestones:
                        current_pct = (i_S1 / cur_act_q) * 100
                        print(
                            f"      Progress: {current_pct:.1f}% | Step: {i_S1:>{len(str(cur_act_q))}}/{cur_act_q}"
                        )
                    q_curr = q_bnsd[i_B, i_N2 * G : (i_N2 + 1) * G, i_S1, :]
                    q_curr_fp32 = q_curr.to(dtype=torch.float32)

                    if template_idx == 1 or template_idx == 2 or template_idx == 4:
                        if template_idx == 1:
                            threshold = 0
                            if self.cmp_mask_mode == 3:
                                threshold = math.floor(
                                    (restored_cmp_act_kv - cur_act_q + i_S1 + 1)
                                    / (self.cmp_ratio)
                                )
                            elif self.cmp_mask_mode == 0:
                                threshold = cur_cmp_act_kv
                            threshold = min(threshold, cur_cmp_act_kv)
                            if threshold <= 0:
                                empty_flag = True
                            else:
                                empty_flag = False
                            cur_cmp_k = (
                                cmp_k_bnsd[i_B, i_N2, :threshold, :]
                                if not empty_flag
                                else []
                            )

                        else:
                            cmp_topk_id = cmp_sparse_indices_bnsd[i_B, i_N2, i_S1, :]
                            empty_flag, cur_cmp_k = self.gather_cmp_kv(
                                cmp_k_bnsd,
                                cmp_topk_id,
                                i_B,
                                i_N2,
                                i_S1,
                                restored_cmp_act_kv,
                                cur_act_q,
                                self.cmp_mask_mode,
                                self.K,
                                cmp_topk_length_bnsd,
                                self.cmp_ratio,
                                cur_cmp_act_kv,
                            )
                        if is_empty(cur_cmp_k):
                            cmp_s2_loop_time = 0
                            cur_cmp_k_fp32 = []
                        else:
                            cmp_s2_loop_time = math.ceil(
                                cur_cmp_k.size(0) / s2_base_size
                            )
                            cur_cmp_k_fp32 = cur_cmp_k.to(dtype=torch.float32)
                    else:
                        empty_flag = True
                        cur_cmp_k = []
                        cur_cmp_k_fp32 = []
                        cmp_s2_loop_time = 0

                    if template_idx == 3 or template_idx == 4:
                        # ORI_SPARSE / ORI_CMP_SPARSE: gather ori_kv via ori_sparse_indices
                        ori_topk_id = ori_sparse_indices_bnsd[i_B, i_N2, i_S1, :]
                        empty_flag_ori, cur_ori_k_bnsd = self.gather_ori_kv(
                            ori_k_bnsd,
                            ori_topk_id,
                            i_B,
                            i_N2,
                            i_S1,
                            cur_ori_act_kv,
                            cur_act_q,
                            self.ori_mask_mode,
                            self.K1,
                            ori_topk_length_bnsd,
                        )
                        if is_empty(cur_ori_k_bnsd):
                            ori_s2_loop_time = 0
                        else:
                            ori_s2_loop_time = math.ceil(
                                cur_ori_k_bnsd.size(0) / s2_base_size
                            )
                    else:
                        if self.ori_mask_mode == 4:
                            ori_threshold = cur_ori_act_kv - cur_act_q + i_S1 + 1
                            if self.ori_win_right == -1:
                                ori_win_end = cur_ori_act_kv
                            else:
                                ori_win_end = min(
                                    max(ori_threshold + self.ori_win_right, 0),
                                    cur_ori_act_kv,
                                )
                            if self.ori_win_left == -1:
                                ori_win_start = 0
                            else:
                                ori_win_start = max(
                                    ori_threshold - self.ori_win_left - 1, 0
                                )
                        elif self.ori_mask_mode == 3:
                            ori_threshold = cur_ori_act_kv - cur_act_q + i_S1 + 1
                            ori_win_end = max(ori_threshold, 0)
                            ori_win_start = 0
                        elif self.ori_mask_mode == 0:
                            ori_win_start = 0
                            ori_win_end = cur_ori_act_kv

                        if ori_win_start >= ori_win_end:
                            cur_ori_k_bnsd = []
                            empty_flag_ori = True
                        else:
                            cur_ori_k_bnsd = ori_k_bnsd[
                                i_B, i_N2, ori_win_start:ori_win_end, :
                            ]
                            empty_flag_ori = False

                    if is_empty(cur_ori_k_bnsd) and is_empty(cur_cmp_k):
                        attn_out[i_B, i_N2 * G : (i_N2 + 1) * G, i_S1, :] = torch.zeros(
                            [G, self.D], dtype=torch.float
                        )
                        continue

                    cur_attn_out = attn_out[i_B, i_N2 * G : (i_N2 + 1) * G, i_S1, :]
                    if batch_consistency and not promote:
                        ori_k_for_reduce = (
                            None
                            if is_empty(cur_ori_k_bnsd)
                            else cur_ori_k_bnsd.to(dtype=torch.float32)
                        )
                        cmp_k_for_reduce = (
                            None
                            if is_empty(cur_cmp_k)
                            else cur_cmp_k.to(dtype=torch.float32)
                        )
                        acc_o, final_lse = self._calculate_batch_consistency(
                            q_curr_fp32,
                            ori_k_for_reduce,
                            cmp_k_for_reduce,
                            cur_sinks,
                        )
                        attn_out[i_B, i_N2 * G : (i_N2 + 1) * G, i_S1, :] = acc_o.to(
                            dtype=q_bnsd.dtype
                        )
                        if return_softmax_lse:
                            softmax_lse[i_B, i_N2, i_S1, :] = final_lse
                        continue

                    if promote or RUN_MODE == 0:
                        if empty_flag:
                            k_concat = (
                                cur_ori_k_bnsd
                                if not is_empty(cur_ori_k_bnsd)
                                else cur_cmp_k
                            )
                        else:
                            if is_empty(cur_ori_k_bnsd):
                                k_concat = cur_cmp_k
                            else:
                                k_concat = torch.concat(
                                    [cur_ori_k_bnsd, cur_cmp_k], dim=0
                                )

                        k_concat_fp32 = k_concat.to(dtype=torch.float32)
                        v_concat_fp32 = k_concat_fp32.clone()

                        mm1_res = _qk_fp32(
                            q_curr_fp32, k_concat_fp32, promote=compensate_qk
                        )
                        scale_res = mm1_res * self.softmax_scale
                        softmax_res, x_max, x_sum = self.sinks_softmax(
                            scale_res, cur_sinks_expand
                        )
                        if not promote:
                            softmax_res = softmax_res.to(q_bnsd.dtype).float()
                        row = torch.matmul(softmax_res, v_concat_fp32)
                        attn_out[i_B, i_N2 * G : (i_N2 + 1) * G, i_S1, :] = row
                        if return_softmax_lse:
                            softmax_lse[i_B, i_N2, i_S1, :] = x_max[:, 0] + torch.log(
                                x_sum[:, 0] + 1e-10
                            )
                    elif RUN_MODE == 1:
                        if empty_flag_ori:
                            ori_s2_loop_time = 0
                            total_s2_loop_time = cmp_s2_loop_time
                            row_sum = torch.empty((G), dtype=torch.float32).uniform_(
                                1.0, 1.0
                            )
                            row_max = torch.empty((G, 1), dtype=torch.float32)
                            row_max = cur_sinks
                        else:
                            ori_s2_loop_time = math.ceil(
                                cur_ori_k_bnsd.size(0) / s2_base_size
                            )
                            total_s2_loop_time = ori_s2_loop_time + cmp_s2_loop_time
                            cur_ori_k_bnsd_fp32 = cur_ori_k_bnsd.to(dtype=torch.float32)
                            row_sum = torch.empty((G), dtype=torch.float32).uniform_(
                                1.0, 1.0
                            )
                            row_max = torch.empty((G, 1), dtype=torch.float32)
                            row_max = cur_sinks

                        for i_S2 in range(total_s2_loop_time):
                            if i_S2 < ori_s2_loop_time:  # ori_kv
                                if i_S2 < ori_s2_loop_time - 1:
                                    k_tile = cur_ori_k_bnsd_fp32[
                                        i_S2 * s2_base_size : (i_S2 + 1) * s2_base_size,
                                        :,
                                    ]
                                else:
                                    k_tile = cur_ori_k_bnsd_fp32[
                                        i_S2 * s2_base_size :, :
                                    ]
                            else:  # cmp_kv
                                if i_S2 < total_s2_loop_time - 1:
                                    k_tile = cur_cmp_k_fp32[
                                        (i_S2 - ori_s2_loop_time) * s2_base_size : (
                                            i_S2 - ori_s2_loop_time + 1
                                        )
                                        * s2_base_size,
                                        :,
                                    ]
                                else:
                                    k_tile = cur_cmp_k_fp32[
                                        (i_S2 - ori_s2_loop_time) * s2_base_size :, :
                                    ]
                            v_tile = k_tile.clone()
                            mm1_res = _qk_fp32(q_curr_fp32, k_tile)
                            scale_res = (
                                mm1_res * self.softmax_scale
                            )  # 外层for S1 循环，据实拷入数据，因此不需要mask

                            row_max_old = row_max.clone()
                            row_max_tmp = torch.max(scale_res, dim=1)[0]
                            # row_max_tmp = row_max_tmp.unsqueeze(1)
                            row_max = torch.max(row_max, row_max_tmp)
                            update_mul = torch.exp(row_max_old - row_max)
                            row_max_expand = row_max.unsqueeze(1)
                            update_mul_expand = update_mul.unsqueeze(1)
                            cur_softmax_res = torch.exp(scale_res - row_max_expand)
                            row_sum = update_mul * row_sum + torch.sum(
                                cur_softmax_res, dim=1
                            )
                            cur_softmax_res = cur_softmax_res.to(dtype=q_bnsd.dtype).to(
                                dtype=torch.float
                            )
                            cur_o = torch.matmul(cur_softmax_res, v_tile)
                            cur_attn_out = cur_attn_out * update_mul_expand + cur_o
                        row_sum_expand = row_sum.unsqueeze(1)
                        attn_out[i_B, i_N2 * G : (i_N2 + 1) * G, i_S1, :] = (
                            cur_attn_out / row_sum_expand
                        ).to(dtype=q_bnsd.dtype)
                        if return_softmax_lse:
                            softmax_lse[i_B, i_N2, i_S1, :] = row_max + torch.log(
                                row_sum + 1e-10
                            )
                    elif RUN_MODE == 2:
                        ori_s2_loop_time = math.ceil(
                            cur_ori_k_bnsd.size(0) / s2_base_size
                        )
                        total_s2_loop_time = ori_s2_loop_time + cmp_s2_loop_time

                        cur_ori_k_bnsd_fp32 = cur_ori_k_bnsd.to(dtype=torch.float32)
                        row_sum = torch.empty((G), dtype=torch.float32).uniform_(
                            1.0, 1.0
                        )  # due to sinks
                        row_max = torch.empty((G, 1), dtype=torch.float32)
                        row_max = cur_sinks
                        O_flash = torch.empty(
                            (G, q_bnsd.shape[3]), dtype=torch.float32
                        ).uniform_(2 ** (-80), 2 ** (-80))  # 注意D轴

                        rcof_old = torch.empty((G), dtype=torch.float32).uniform_(
                            1.0, 1.0
                        )

                        for i_S2 in range(total_s2_loop_time):
                            if i_S2 < ori_s2_loop_time:  # ori_kv
                                if i_S2 < ori_s2_loop_time - 1:
                                    k_tile = cur_ori_k_bnsd_fp32[
                                        i_S2 * s2_base_size : (i_S2 + 1) * s2_base_size,
                                        :,
                                    ]
                                else:
                                    k_tile = cur_ori_k_bnsd_fp32[
                                        i_S2 * s2_base_size :, :
                                    ]
                            else:  # cmp_kv
                                if i_S2 < total_s2_loop_time - 1:
                                    k_tile = cur_cmp_k_fp32[
                                        (i_S2 - ori_s2_loop_time) * s2_base_size : (
                                            i_S2 + 1
                                        )
                                        * s2_base_size,
                                        :,
                                    ]
                                else:
                                    k_tile = cur_cmp_k_fp32[
                                        (i_S2 - ori_s2_loop_time) * s2_base_size :, :
                                    ]
                            v_tile = k_tile.clone()

                            mm1_res = _qk_fp32(q_curr_fp32, k_tile)
                            scale_res = (
                                mm1_res * self.softmax_scale
                            )  # 外层for S1 循环，据实拷入数据，因此不需要mask

                            row_max_old = row_max.clone()
                            row_max_tmp = torch.max(scale_res, dim=1)[0]
                            row_max = torch.max(row_max, row_max_tmp)
                            update_mul = torch.exp(row_max_old - row_max)
                            row_max_expand = row_max.unsqueeze(1)
                            log_2 = torch.log(torch.tensor(2.0))

                            if i_S2 == 0:
                                ni = torch.round((-row_max) / log_2)
                                ni_old = ni.clone()
                            else:
                                ni_old = ni.clone()
                                ni = torch.round((-row_max) / log_2)

                            cur_softmax_res = torch.exp(scale_res - row_max_expand)
                            row_sum = update_mul * row_sum + torch.sum(
                                cur_softmax_res, dim=1
                            )
                            tmp_scale = torch.exp(row_max / log_2 + ni) * log_2
                            tmp_scale_16 = tmp_scale.to(dtype=q_bnsd.dtype).to(
                                dtype=torch.float
                            )
                            tmp_scale_16_expand = tmp_scale_16.unsqueeze(1)
                            cur_softmax_res = cur_softmax_res * tmp_scale_16_expand
                            cur_softmax_res = cur_softmax_res.to(dtype=q_bnsd.dtype).to(
                                dtype=torch.float
                            )
                            cur_o = torch.matmul(cur_softmax_res, v_tile)
                            rcof = tmp_scale / tmp_scale_16
                            eps = (rcof_old / rcof - 1) * 1.5

                            if i_S2 != 0:
                                N = (
                                    torch.clamp((ni - ni_old), min=-30).to(
                                        torch.float32
                                    )
                                    + eps
                                    + 1e-6
                                )
                                N_up = (
                                    N * torch.tensor(2 ** (23), dtype=torch.float32)
                                ).to(torch.int32)
                                N_up_expand = N_up.unsqueeze(1)
                                O_int = O_flash.view(torch.int32) + N_up_expand
                                O_fp = O_int.view(torch.float32)
                                O_flash = O_fp + cur_o
                            else:
                                O_flash = O_flash + cur_o
                            rcof_old = rcof
                        row_sum_expand = row_sum.unsqueeze(1)
                        attn_out[i_B, i_N2 * G : (i_N2 + 1) * G, i_S1, :] = (
                            O_flash / row_sum_expand / tmp_scale_16_expand
                        ).to(dtype=q_bnsd.dtype)
                        if return_softmax_lse:
                            softmax_lse[i_B, i_N2, i_S1, :] = row_max + torch.log(
                                row_sum + 1e-10
                            )
                    else:
                        raise ValueError(f"unsupported RUN_MODE:{RUN_MODE}")
        return attn_out, softmax_lse

    def gather_ori_kv(
        self,
        k_tensor,
        topk_id,
        i_B,
        i_N2,
        i_S1,
        cur_ori_act_kv,
        cur_act_q,
        mask_mode,
        K,
        topk_length_bnsd,
        sparse_block_size=1,
    ):
        s2_sparse = list()
        ori_threshold = cur_ori_act_kv - cur_act_q + i_S1 + 1
        left_bound = 0
        right_bound = cur_ori_act_kv
        if mask_mode == 3:
            left_bound = 0
            right_bound = min(max(ori_threshold, 0), cur_ori_act_kv)
        elif mask_mode == 4:
            if self.ori_win_left == -1:
                left_bound = 0
            else:
                left_bound = max(ori_threshold - self.ori_win_left - 1, 0)
            if self.ori_win_right == -1:
                right_bound = cur_ori_act_kv
            else:
                right_bound = min(
                    max(ori_threshold + self.ori_win_right, 0), cur_ori_act_kv
                )
        elif mask_mode == 0:
            pass
        left_bound = min(left_bound, cur_ori_act_kv)

        valid_count = min(K, math.ceil(right_bound / sparse_block_size))
        if topk_length_bnsd is not None:
            valid_count = min(int(topk_length_bnsd[i_B, 0, i_S1, 0]), valid_count)

        # Read the valid prefix once, keeping order, duplicates and the first -1.
        left, right = int(left_bound), int(right_bound)
        ids = topk_id[: max(0, valid_count)].tolist()
        for i_valid in range(valid_count):
            cur_topk_id = ids[i_valid]
            if cur_topk_id == -1:
                break
            begin_idx = cur_topk_id * sparse_block_size
            if left <= begin_idx < right:
                s2_sparse.extend(
                    range(begin_idx, min(begin_idx + sparse_block_size, right))
                )

        empty_flag = False
        if len(s2_sparse) == 0:
            cur_ori_k = torch.tensor([])
            empty_flag = True
        else:
            cur_ori_k = k_tensor[i_B, i_N2, s2_sparse, :]
        return empty_flag, cur_ori_k

    def gather_cmp_kv(
        self,
        k_tensor,
        topk_id,
        i_B,
        i_N2,
        i_S1,
        restored_cmp_act_kv,
        cur_act_q,
        mask_mode,
        K,
        topk_length_bnsd,
        cmp_ratio,
        cur_cmp_act_kv=None,
        sparse_block_size=1,
    ):
        s2_sparse = list()
        if cur_cmp_act_kv is None:
            cur_cmp_act_kv = math.floor(restored_cmp_act_kv / cmp_ratio)
        # Actual lengths arrive as scalar tensors; read this integer once so
        # the per-index bounds check does not launch a tensor comparison.
        cur_cmp_act_kv = int(cur_cmp_act_kv)
        threshold = 0
        if mask_mode == 3:
            threshold = math.floor(
                (restored_cmp_act_kv - cur_act_q + i_S1 + 1) / cmp_ratio
            )
        elif mask_mode == 0:
            threshold = cur_cmp_act_kv
        threshold = min(threshold, cur_cmp_act_kv)

        valid_count = min(K, math.ceil(threshold / sparse_block_size))
        if topk_length_bnsd != None:
            valid_count = min(topk_length_bnsd[i_B, 0, i_S1, 0], valid_count)

        # Read integer indices once; preserve order and the first -1 terminator.
        topk_values = topk_id.tolist()
        for i_valid in range(valid_count):
            cur_topk_id = topk_values[i_valid]

            if cur_topk_id == -1:
                break
            begin_idx = cur_topk_id * sparse_block_size
            end_idx = (
                begin_idx + sparse_block_size
                if begin_idx + sparse_block_size <= cur_cmp_act_kv
                else cur_cmp_act_kv
            )
            if begin_idx >= threshold:
                continue
            if end_idx <= threshold:
                s2_sparse.extend(np.arange(begin_idx, end_idx))
            else:
                s2_sparse.extend(np.arange(begin_idx, threshold))

        empty_flag = False
        if len(s2_sparse) == 0:
            cur_cmp_k = []
            empty_flag = True
        else:
            cur_cmp_k = k_tensor[i_B, i_N2, s2_sparse, :]
        return empty_flag, cur_cmp_k

    def sinks_softmax(self, x, sinks):  # [G, S2] [G, 1]
        x = x.to(dtype=torch.float)
        x_concat = torch.cat([x, sinks], dim=1)
        x_max = x_concat.max(dim=-1, keepdims=True)[0]
        x_sub = x - x_max
        y = torch.exp(x_sub)
        x_sum = y.sum(dim=-1, keepdims=True) + torch.exp(sinks - x_max)
        ans = y / x_sum
        return ans, x_max, x_sum

    def trans_shape_to_bnsd(self, tensor, shape, layout, act_seq=None, seqused=None):
        if layout in ["BSND"]:
            B = shape[0]
            S = shape[1]
            N = shape[2]
            D = shape[3]
            tensor = tensor.permute(0, 2, 1, 3)
            return tensor, [B, N, S, D]
        elif layout in ["TND"]:
            T = shape[0]
            N = shape[1]
            D = shape[2]
            B = len(act_seq) - 1  # TND act_q is cumulative
            max_s1 = get_max_adjacent_diff(act_seq)
            act_seq_per_batch = prefix_sum_to_original(act_seq)
            seqused_per_batch = (
                seqused if seqused is not None else act_seq_per_batch
            )  # padding
            new_tensor = torch.zeros((B, N, max_s1, D), dtype=tensor.dtype)
            # t_start = 0
            for b_index in range(B):
                t_start = int(act_seq[b_index])
                cur_act_seq = int(act_seq_per_batch[b_index])
                cur_seqused = int(seqused_per_batch[b_index])
                # t_end = t_start + cur_act_seq
                if cur_act_seq == 0:
                    continue
                for n_index in range(N):
                    new_tensor[b_index, n_index, 0:cur_seqused, :] = tensor[
                        t_start : t_start + cur_seqused, n_index, :
                    ]
                # t_start += cur_act_seq
            return new_tensor, [B, N, max_s1, D]
        else:
            return tensor, shape

    def trans_topk_length_shape_to_bnsd(
        self, tensor, shape, layout, cu_seqlens_q=None, seqused_q=None
    ):
        if layout in ["BSND"]:
            B = shape[0]
            S = shape[1]
            tensor = tensor.reshape(B, 1, S, 1)
            return tensor, [B, 1, S, 1]
        elif layout in ["TND"]:
            T = shape[0]
            B = len(cu_seqlens_q) - 1
            max_s1 = get_max_adjacent_diff(cu_seqlens_q)
            seqused_per_batch = (
                seqused_q
                if seqused_q is not None
                else prefix_sum_to_original(cu_seqlens_q)
            )
            new_tensor = torch.zeros((B, 1, max_s1, 1), dtype=tensor.dtype)
            for b_index in range(B):
                t_start = int(cu_seqlens_q[b_index])
                cur_seqused = int(seqused_per_batch[b_index])
                if cur_seqused == 0:
                    continue
                new_tensor[b_index, 0, 0:cur_seqused, :] = tensor[
                    t_start : t_start + cur_seqused, :
                ]
            return new_tensor, [B, 1, max_s1, 1]

    def trans_bnsd_to_target_layout(self, tensor, layout, act_seq=None):
        if layout in ["BSND"]:
            output = tensor.permute(0, 2, 1, 3).contiguous()
            return output
        elif layout in ["TND"]:
            T = act_seq[-1]
            B = tensor.shape[0]
            N = tensor.shape[1]
            D = tensor.shape[3]
            output = torch.zeros((T, N, D), dtype=torch.float)
            t_start = 0
            act_seq_per_batch = prefix_sum_to_original(act_seq)
            for b_index in range(B):
                cur_act_seq = act_seq_per_batch[b_index]
                t_end = t_start + cur_act_seq
                if cur_act_seq == 0:
                    continue
                for n_index in range(N):
                    output[t_start:t_end, n_index, :] = tensor[
                        b_index, n_index, :cur_act_seq, :
                    ]
                t_start += cur_act_seq
            return output
        else:
            return tensor

    def lse_trans_bnsd_to_target_layout(self, tensor, layout, act_seq=None):
        if layout in ["BSND"]:  # B N S G
            return tensor
        elif layout in ["TND"]:  # B N2 S1 G  --> T1 N2 G --> N2 T1 G
            T = act_seq[-1]
            B = tensor.shape[0]
            N2 = tensor.shape[1]
            G = tensor.shape[3]
            output = torch.zeros((N2, T, G), dtype=torch.float)
            t_start = 0
            act_seq_per_batch = prefix_sum_to_original(
                act_seq
            )  # prefix_sum_to_original 还原成每个batch的真实长度
            for b_index in range(B):
                cur_act_seq = act_seq_per_batch[b_index]
                t_end = t_start + cur_act_seq
                if cur_act_seq == 0:
                    continue
                for n_index in range(N2):
                    output[n_index, t_start:t_end, :] = tensor[
                        b_index, n_index, :cur_act_seq, :
                    ]
                    # output[t_start:t_end, n_index, :] = tensor[b_index, n_index, :cur_act_seq, :]
                t_start += cur_act_seq
            return output
        else:
            return tensor

    def forward(
        self,
        q,
        ori_k,
        ori_sparse_indices,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_residual_kv,
        sinks,
        template_idx,
        cmp_k=None,
        cmp_sparse_indices=None,
        seqused_q=None,
        ori_topk_length=None,
        cmp_topk_length=None,
        return_softmax_lse=False,
        batch_consistency=False,
        *,
        promote=False,
        soc_hint=None,
    ):
        q_bnsd, q_bnsd_shape = self.trans_shape_to_bnsd(
            q, q.shape, self.layout_q, cu_seqlens_q, seqused_q
        )
        ori_k_bnsd, ori_k_bnsd_shape = self.trans_shape_to_bnsd(
            ori_k, ori_k.shape, self.layout_kv, cu_seqlens_ori_kv, seqused_ori_kv
        )
        if template_idx == 1 or template_idx == 2 or template_idx == 4:
            cmp_k_bnsd, cmp_k_bnsd_shape = self.trans_shape_to_bnsd(
                cmp_k, cmp_k.shape, self.layout_kv, cu_seqlens_cmp_kv, seqused_cmp_kv
            )
        else:
            cmp_k_bnsd = None
            cmp_k_bnsd_shape = None

        cmp_sparse_indices_bnsd = None
        if template_idx == 2 or template_idx == 4:
            cmp_sparse_indices_bnsd, cmp_sparse_indices_bnsd_shape = (
                self.trans_shape_to_bnsd(
                    cmp_sparse_indices,
                    cmp_sparse_indices.shape,
                    self.layout_q,
                    cu_seqlens_q,
                    seqused_q,
                )
            )

        ori_sparse_indices_bnsd = None
        if template_idx == 3 or template_idx == 4:
            ori_sparse_indices_bnsd, ori_sparse_indices_bnsd_shape = (
                self.trans_shape_to_bnsd(
                    ori_sparse_indices,
                    ori_sparse_indices.shape,
                    self.layout_q,
                    cu_seqlens_q,
                    seqused_q,
                )
            )
        ori_topk_length_bnsd = None
        if (template_idx == 3 or template_idx == 4) and ori_topk_length is not None:
            ori_topk_length_bnsd, _ = self.trans_topk_length_shape_to_bnsd(
                ori_topk_length, ori_topk_length.shape, self.layout_q, cu_seqlens_q
            )

        cmp_topk_length_bnsd = None
        if (template_idx == 2 or template_idx == 4) and cmp_topk_length is not None:
            cmp_topk_length_bnsd, _ = self.trans_topk_length_shape_to_bnsd(
                cmp_topk_length, cmp_topk_length.shape, self.layout_q, cu_seqlens_q
            )

        attn_out, softmax_lse = self.calculate_by_bnsd(
            q_bnsd,
            ori_k_bnsd,
            ori_sparse_indices_bnsd,
            cu_seqlens_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
            seqused_ori_kv,
            seqused_cmp_kv,
            cmp_residual_kv,
            sinks,
            template_idx,
            cmp_k_bnsd,
            cmp_sparse_indices_bnsd,
            seqused_q,
            ori_topk_length_bnsd,
            cmp_topk_length_bnsd,
            return_softmax_lse,
            batch_consistency,
            promote=promote,
            soc_hint=soc_hint,
        )
        attn_out = self.trans_bnsd_to_target_layout(
            attn_out, self.layout_q, cu_seqlens_q
        )
        if return_softmax_lse:
            softmax_lse = self.lse_trans_bnsd_to_target_layout(
                softmax_lse, self.layout_q, cu_seqlens_q
            )
        return attn_out, softmax_lse


def prefix_sum_to_original(cu_seqlens_q):
    """
    从前缀和张量反向计算出原始的非前缀和张量（替代原列表逻辑）

    Args:
        cu_seqlens_q (torch.Tensor): 形状为 [B+1] 的一维前缀和张量（元素为数字类型，如int/float）

    Returns:
        torch.Tensor: 原始的非前缀和张量，形状为 [B]（与原列表长度一致）

    Raises:
        TypeError: 输入非tensor/非一维tensor
        ValueError: tensor长度<2（无法计算差值）
    """
    # 1. 基础类型校验：必须是torch.Tensor
    if not isinstance(cu_seqlens_q, torch.Tensor):
        raise TypeError(f"Input must be a torch.Tensor, got {type(cu_seqlens_q)}")

    # 2. 维度校验：必须是一维tensor（原列表对应一维）
    if cu_seqlens_q.ndim != 1:
        raise TypeError(
            f"Input must be a 1D tensor, got ndim={cu_seqlens_q.ndim}, shape={cu_seqlens_q.shape}"
        )

    if len(cu_seqlens_q) == 1 and cu_seqlens_q[0] == 0:
        return cu_seqlens_q[:0]
    if len(cu_seqlens_q) < 2:
        raise ValueError(
            f"The prefix-sum tensor must have at least 2 elements, got {len(cu_seqlens_q)}"
        )

    # 4. 核心逻辑：计算相邻元素差值（用tensor向量化运算替代循环，效率更高）
    # 原理：original_val[i] = cu_seqlens_q[i+1] - cu_seqlens_q[i]
    # 切片实现：cu_seqlens_q[1:] 取第2个到最后一个元素，cu_seqlens_q[:-1] 取第1个到倒数第2个元素
    original_tensor = cu_seqlens_q[1:] - cu_seqlens_q[:-1]

    return original_tensor


def get_max_adjacent_diff(cu_seqlens_q):
    """
    计算前缀和列表中相邻元素（后-前）的最大差值

    Args:
        cu_seqlens_q (list): 长度为 B+1 的前缀和列表

    Returns:
        float/int: 相邻元素的最大差值；若列表长度<2，返回 0
    """
    # 边界检查：列表长度不足2时无相邻元素
    if len(cu_seqlens_q) < 2:
        return 0

    # 初始化最大差值为第一个相邻对的差值
    max_diff = cu_seqlens_q[1] - cu_seqlens_q[0]

    # 遍历所有相邻元素对（从第2对开始）
    for i in range(1, len(cu_seqlens_q) - 1):
        current_diff = cu_seqlens_q[i + 1] - cu_seqlens_q[i]
        # 更新最大差值
        if current_diff > max_diff:
            max_diff = current_diff

    return max_diff


def gen_sparse_indices_bsnd(
    cmp_ratio,
    B,
    S1,
    S2,
    N2,
    K,
    cu_seqlens_q,
    seqused_q,
    seqused_ori_kv,
    seqused_cmp_kv,
    cmp_residual_kv,
    mask_mode,
    sparse_indices_mode,
    kv_topk_mode,
    topk_length_override=None,
    ori_win_left=-1,
    ori_win_right=-1,
):
    if mask_mode != 0:
        kv_topk_mode = "no"  # mask_mode != 0时，kv_topk_mode只能为no
    if sparse_indices_mode == None:  # 不传默认取full, 兼容老用例
        sparse_indices_mode = "full"
    if sparse_indices_mode not in ["full", "random"]:
        raise ValueError(
            f"sparse_indices_mode only support full/random, which is {sparse_indices_mode}"
        )
    if kv_topk_mode not in ["fullK", "random", "no"]:
        raise ValueError(
            f"kv_topk_mode only support no/fullK/random, which is {kv_topk_mode}"
        )

    # 生成sparse_indices
    sparse_indices = torch.full((B, S1, N2, K), fill_value=-1, dtype=torch.int32)
    if topk_length_override is not None:
        topk_length = topk_length_override
    elif kv_topk_mode != "no":
        topk_length = torch.zeros((B, S1, N2), dtype=torch.int32)
    else:
        topk_length = None

    for i_B in range(B):
        # CMP and ORI have independent causal bases.  For CMP, arch35
        # reconstructs the pre-compression length solely from CMP inputs.
        is_cmp_kv = seqused_cmp_kv is not None
        if is_cmp_kv:
            cur_cmp_act_kv = int(seqused_cmp_kv[i_B])
            cur_cmp_residual = (
                cmp_residual_kv[i_B] if cmp_residual_kv is not None else 0
            )
            cur_act_kv = restore_cmp_kv_length(
                cur_cmp_act_kv, cmp_ratio, cur_cmp_residual, mask_mode
            )
        else:
            cur_cmp_act_kv = None
            cur_act_kv = int(seqused_ori_kv[i_B]) if seqused_ori_kv is not None else S2
        if seqused_q is not None:
            cur_act_q = seqused_q[i_B]
        else:
            cur_act_q = cu_seqlens_q[i_B + 1] - cu_seqlens_q[i_B]

        for i_N2 in range(N2):
            for i_S1 in range(cur_act_q):
                cur_valid_left = 0
                if mask_mode == 3:
                    cur_valid_s2_max = math.floor(
                        (cur_act_kv - cur_act_q + i_S1 + 1) / cmp_ratio
                    )
                elif mask_mode == 0:
                    cur_valid_s2_max = (
                        cur_cmp_act_kv
                        if is_cmp_kv
                        else math.floor(cur_act_kv / cmp_ratio)
                    )
                elif mask_mode == 4:
                    ori_threshold = cur_act_kv - cur_act_q + i_S1 + 1
                    if ori_win_left == -1:
                        left_bound = 0
                    else:
                        left_bound = max(ori_threshold - ori_win_left - 1, 0)
                    if ori_win_right == -1:
                        right_bound = cur_act_kv
                    else:
                        right_bound = min(
                            max(ori_threshold + ori_win_right, 0), cur_act_kv
                        )
                    left_bound = min(left_bound, cur_act_kv)
                    cur_valid_left = max(0, left_bound)
                    cur_valid_s2_max = max(0, right_bound - cur_valid_left)
                else:
                    raise ValueError(
                        f"mask_mode only support 0/3/4, which is {mask_mode}"
                    )
                cur_valid_s2_max = max(0, cur_valid_s2_max)
                if (
                    sparse_indices_mode == "random"
                ):  # sparse_indices random模式, 长度随机值生成
                    if cur_valid_s2_max > 1:
                        cur_valid_s2_max_update = torch.randint(
                            1, cur_valid_s2_max, (1, 1)
                        )[0]
                    else:
                        cur_valid_s2_max_update = cur_valid_s2_max
                else:
                    cur_valid_s2_max_update = cur_valid_s2_max

                valid_blocks_max = max(0, cur_valid_s2_max_update)
                block_indices = torch.randperm(valid_blocks_max).to(torch.int32)
                valid_blocks_topk = min(valid_blocks_max, K)
                sparse_indices[i_B, i_S1, i_N2, :valid_blocks_topk] = (
                    block_indices[0:valid_blocks_topk] + cur_valid_left
                )

                if topk_length is not None and topk_length_override is None:
                    if kv_topk_mode == "fullK":
                        topk_length[i_B, i_S1, i_N2] = min(cur_valid_s2_max_update, K)
                    elif kv_topk_mode == "random":
                        # torch.randint范围 [1, K + 1)左开右闭
                        topk_length[i_B, i_S1, i_N2] = min(
                            torch.randint(1, K + 1, (1, 1))[0], cur_valid_s2_max_update
                        )
    return sparse_indices, topk_length


def gen_sparse_indices_tnd(
    cmp_ratio,
    B,
    T1,
    N2,
    K,
    cu_seqlens_q,
    seqused_q,
    cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv,
    seqused_ori_kv,
    seqused_cmp_kv,
    cmp_residual_kv,
    mask_mode,
    sparse_indices_mode,
    kv_topk_mode,
    topk_length_override=None,
    ori_win_left=-1,
    ori_win_right=-1,
):
    if mask_mode != 0:
        kv_topk_mode = "no"  # mask_mode != 0时，kv_topk_mode只能为no
    if sparse_indices_mode == None:
        sparse_indices_mode = "full"
    if sparse_indices_mode not in ["full", "random"]:
        raise ValueError(
            f"sparse_indices_mode only support full/random, which is {sparse_indices_mode}"
        )
    if kv_topk_mode not in ["full", "fullK", "random", "no"]:
        raise ValueError(
            f"kv_topk_mode only support no/full/random, which is {kv_topk_mode}"
        )

    # 有效索引在叠加了causal后有效tokens中选取，不足sparse_block_count，尾部填充-1
    sparse_indices = torch.full((T1, N2, K), fill_value=-1, dtype=torch.int32)
    if topk_length_override is not None:
        topk_length = topk_length_override
    elif kv_topk_mode != "no":
        topk_length = torch.zeros((T1, N2), dtype=torch.int32)
    else:
        topk_length = None

    for i_B in range(B):
        if seqused_q is not None:
            cur_act_q = seqused_q[i_B]
        else:
            cur_act_q = cu_seqlens_q[i_B + 1] - cu_seqlens_q[i_B]
        s1_prefix = cu_seqlens_q[i_B]
        is_cmp_kv = seqused_cmp_kv is not None or cu_seqlens_cmp_kv is not None
        if is_cmp_kv:
            cur_cmp_act_kv = (
                int(seqused_cmp_kv[i_B])
                if seqused_cmp_kv is not None
                else int(cu_seqlens_cmp_kv[i_B + 1] - cu_seqlens_cmp_kv[i_B])
            )
            cur_cmp_residual = (
                cmp_residual_kv[i_B] if cmp_residual_kv is not None else 0
            )
            cur_act_kv = restore_cmp_kv_length(
                cur_cmp_act_kv, cmp_ratio, cur_cmp_residual, mask_mode
            )
        elif seqused_ori_kv != None:
            cur_cmp_act_kv = None
            cur_act_kv = seqused_ori_kv[i_B]
        else:
            cur_cmp_act_kv = None
            cur_act_kv = cu_seqlens_ori_kv[i_B + 1] - cu_seqlens_ori_kv[i_B]

        for i_N2 in range(N2):
            for i_S1 in range(cur_act_q):
                cur_valid_left = 0
                if mask_mode == 3:
                    cur_valid_s2_max = math.floor(
                        (cur_act_kv - cur_act_q + i_S1 + 1) / cmp_ratio
                    )
                elif mask_mode == 0:
                    cur_valid_s2_max = (
                        cur_cmp_act_kv
                        if is_cmp_kv
                        else math.floor(cur_act_kv / cmp_ratio)
                    )
                elif mask_mode == 4:
                    ori_threshold = cur_act_kv - cur_act_q + i_S1 + 1
                    if ori_win_left == -1:
                        left_bound = 0
                    else:
                        left_bound = max(ori_threshold - ori_win_left - 1, 0)
                    if ori_win_right == -1:
                        right_bound = cur_act_kv
                    else:
                        right_bound = min(
                            max(ori_threshold + ori_win_right, 0), cur_act_kv
                        )
                    left_bound = min(left_bound, cur_act_kv)
                    cur_valid_left = max(0, left_bound)
                    cur_valid_s2_max = max(0, right_bound - cur_valid_left)
                else:
                    raise ValueError(
                        f"mask_mode only support 0/3/4, which is {mask_mode}"
                    )
                cur_valid_s2_max = max(0, cur_valid_s2_max)

                if (
                    sparse_indices_mode == "random"
                ):  # sparse_indices random模式, 长度随机值生成
                    if cur_valid_s2_max > 1:
                        cur_valid_s2_max_update = torch.randint(
                            1, cur_valid_s2_max, (1, 1)
                        )[0]
                    else:
                        cur_valid_s2_max_update = cur_valid_s2_max
                else:
                    cur_valid_s2_max_update = cur_valid_s2_max
                valid_blocks_max = max(0, cur_valid_s2_max_update)
                block_indices = torch.randperm(valid_blocks_max).to(torch.int32)
                valid_blocks_topk = min(valid_blocks_max, K)
                sparse_indices[s1_prefix + i_S1, i_N2, :valid_blocks_topk] = (
                    block_indices[0:valid_blocks_topk] + cur_valid_left
                )

                if topk_length is not None and topk_length_override is None:
                    if kv_topk_mode == "fullK":
                        topk_length[s1_prefix + i_S1] = min(cur_valid_s2_max_update, K)
                    elif kv_topk_mode == "random":
                        # torch.randint范围 [1, K + 1)左开右闭
                        topk_length[s1_prefix + i_S1] = min(
                            torch.randint(1, K + 1, (1, 1))[0], cur_valid_s2_max_update
                        )
    return sparse_indices, topk_length


def convert_sparse_indices_to_pa_offsets(
    sparse_indices, block_table, block_size, layout_q, cu_seqlens_q
):
    """Convert logical sparse indices to physical PA token offsets for mode 2."""
    if sparse_indices is None or block_table is None:
        return sparse_indices

    physical_offsets = sparse_indices.clone()
    for batch_idx in range(block_table.shape[0]):
        if layout_q == "BSND":
            logical_slice = sparse_indices[batch_idx]
            physical_slice = physical_offsets[batch_idx]
        elif layout_q == "TND":
            q_start = int(cu_seqlens_q[batch_idx])
            q_end = int(cu_seqlens_q[batch_idx + 1])
            logical_slice = sparse_indices[q_start:q_end]
            physical_slice = physical_offsets[q_start:q_end]
        else:
            raise ValueError(f"unsupported layout_q for sparse indices: {layout_q}")

        valid_mask = logical_slice >= 0
        if not valid_mask.any().item():
            continue
        logical_values = logical_slice[valid_mask].to(torch.int64)
        logical_block_ids = torch.div(logical_values, block_size, rounding_mode="floor")
        in_block_offsets = logical_values % block_size
        physical_block_ids = block_table[
            batch_idx, logical_block_ids.to(torch.long)
        ].to(torch.int64)
        if (physical_block_ids < 0).any().item():
            raise ValueError("sparse index maps to an invalid PA block table entry")
        physical_slice[valid_mask] = (
            physical_block_ids * block_size + in_block_offsets
        ).to(physical_offsets.dtype)

    return physical_offsets


def gen_ori_kv(
    layout_q,
    layout_kv,
    ori_kv_type,
    B,
    S1,
    S2,
    T1,
    T2,
    N2,
    D,
    K1,
    block_num1,
    block_size1,
    cu_seqlens_q,
    seqused_q,
    cu_seqlens_ori_kv,
    seqused_ori_kv,
    seqused_cmp_kv,
    cmp_residual_kv,
    ori_mask_mode,
    ori_sparse_indices_mode,
    ori_kv_topk_mode,
    template_idx,
    data_range_left=DATA_RANGE_LEFT,
    data_range_right=DATA_RANGE_RIGHT,
    ori_topk_length_override=None,
    ori_win_left=-1,
    ori_win_right=-1,
):
    if layout_kv == "PA_BBND":
        ori_max_s2 = max(seqused_ori_kv, default=0)
        ori_max_block_num_per_batch = max(
            1 if block_num1 else 0, math.ceil(ori_max_s2 / block_size1)
        )

        ori_k_bnsd = _nonfinite_fill(
            (B, N2, ori_max_s2, D), data_range_left, data_range_right
        )
        if ori_k_bnsd is None:
            ori_k_bnsd = (
                torch.rand((B, N2, ori_max_s2, D))
                * (data_range_right - data_range_left)
                + data_range_left
            )
        ori_k_bnsd = ori_k_bnsd.to(ori_kv_type)
        ori_block_num_per_batch = []
        ori_block_num_sum = 0

        for cur_ori_act_kv in seqused_ori_kv:
            cur_ori_kv_block_num = math.ceil(cur_ori_act_kv / block_size1)
            ori_block_num_per_batch.append(cur_ori_kv_block_num)
            ori_block_num_sum += cur_ori_kv_block_num

        if block_num1 < ori_block_num_sum:
            raise ValueError(
                f"ori_kv actual_block_num < needed_block_num, which is {block_num1} < {ori_block_num_sum}"
            )

        ori_block_id_list = np.arange(block_num1)
        ori_block_id_list = np.random.permutation(ori_block_id_list).astype(np.int32)
        cur_block_id = 0
        ori_block_table = np.full(
            (B, ori_max_block_num_per_batch), fill_value=-1, dtype=np.int32
        )
        batch_idx = 0
        for cur_block_id_threshold in ori_block_num_per_batch:
            for i_block_id in range(cur_block_id_threshold):
                ori_block_table[batch_idx][i_block_id] = ori_block_id_list[cur_block_id]
                cur_block_id += 1
            batch_idx += 1

        # [B, S, N, D] expand to [B, ori_max_block_num_per_batch * block_size1, N, D]
        ori_k_expand = torch.zeros(
            (B, N2, ori_max_block_num_per_batch * block_size1, D), dtype=ori_kv_type
        )
        ori_k_expand[:, :, :ori_max_s2, :] = ori_k_bnsd
        ori_k_in_pa_shape = torch.zeros(
            (block_num1, block_size1, N2, D), dtype=ori_kv_type
        )

        for i_B in range(B):
            for i_block, cur_block_id in enumerate(ori_block_table[i_B]):
                block_start_pos = i_block * block_size1
                if cur_block_id == -1:
                    continue
                else:
                    for i_N2 in range(N2):
                        ori_k_in_pa_shape[cur_block_id, :, i_N2, :] = ori_k_expand[
                            i_B,
                            i_N2,
                            block_start_pos : block_start_pos + block_size1,
                            :,
                        ]

        ori_block_table = torch.tensor(ori_block_table).to(torch.int32)
        ori_k = ori_k_bnsd
    elif layout_kv == "TND":
        ori_block_table = None
        ori_max_s2 = get_max_adjacent_diff(cu_seqlens_ori_kv)
        ori_k_tnd = _nonfinite_fill((T2, N2, D), data_range_left, data_range_right)
        if ori_k_tnd is None:
            ori_k_tnd = (
                torch.rand((T2, N2, D)) * (data_range_right - data_range_left)
                + data_range_left
            )
        ori_k_tnd = ori_k_tnd.to(ori_kv_type)
        ori_k_in_pa_shape = ori_k_tnd
        ori_k = ori_k_tnd
    elif layout_kv == "BSND":
        ori_block_table = None
        ori_max_s2 = S2
        ori_k_bnsd = _nonfinite_fill(
            (B, ori_max_s2, N2, D), data_range_left, data_range_right
        )
        if ori_k_bnsd is None:
            ori_k_bnsd = (
                torch.rand((B, ori_max_s2, N2, D))
                * (data_range_right - data_range_left)
                + data_range_left
            )
        ori_k_bnsd = ori_k_bnsd.to(ori_kv_type)
        ori_k_in_pa_shape = ori_k_bnsd
        ori_k = ori_k_bnsd

    ori_sparse_indices = None
    ori_topk_length = None

    # ORI_SPARSE or ORI_CMP_SPARSE mode: generate ori_sparse_indices
    if template_idx == 3 or template_idx == 4:
        if K1 is None:
            raise ValueError("K1 must be provided for ORI_SPARSE/ORI_CMP_SPARSE mode")
        if layout_q == "BSND":
            ori_sparse_indices, ori_topk_length = gen_sparse_indices_bsnd(
                1,
                B,
                S1,
                S2,
                N2,
                K1,
                cu_seqlens_q,
                seqused_q,
                seqused_ori_kv,
                None,
                None,
                ori_mask_mode,
                ori_sparse_indices_mode,
                ori_kv_topk_mode,
                topk_length_override=ori_topk_length_override,
                ori_win_left=ori_win_left,
                ori_win_right=ori_win_right,
            )
        elif layout_q == "TND":
            ori_sparse_indices, ori_topk_length = gen_sparse_indices_tnd(
                1,
                B,
                T1,
                N2,
                K1,
                cu_seqlens_q,
                seqused_q,
                cu_seqlens_ori_kv,
                None,
                seqused_ori_kv,
                None,
                None,
                ori_mask_mode,
                ori_sparse_indices_mode,
                ori_kv_topk_mode,
                topk_length_override=ori_topk_length_override,
                ori_win_left=ori_win_left,
                ori_win_right=ori_win_right,
            )

    return (
        ori_k_in_pa_shape,
        ori_block_table,
        ori_k,
        ori_sparse_indices,
        ori_topk_length,
    )


def gen_cmp_kv(
    layout_q,
    layout_kv,
    cmp_kv_type,
    B,
    S1,
    S2,
    T1,
    T2,
    T3,
    N2,
    D,
    K,
    block_num2,
    block_size2,
    cu_seqlens_q,
    seqused_q,
    cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv,
    seqused_ori_kv,
    seqused_cmp_kv,
    cmp_residual_kv,
    cmp_ratio,
    cmp_mask_mode,
    cmp_sparse_indices_mode,
    cmp_kv_topk_mode,
    template_idx,
    data_range_left=DATA_RANGE_LEFT,
    data_range_right=DATA_RANGE_RIGHT,
    cmp_topk_length_override=None,
):
    if cmp_ratio is None:
        raise ValueError("cmp_ratio can't be None")
    if cmp_ratio < 1 or cmp_ratio > 128:
        raise ValueError(f"cmp_ratio should be in range [1, 128], but got {cmp_ratio}")

    if layout_kv == "PA_BBND":
        cmp_max_s2 = max((int(length) for length in seqused_cmp_kv), default=0)
        cmp_max_block_num_per_batch = max(
            1 if block_num2 else 0, math.ceil(cmp_max_s2 / block_size2)
        )

        cmp_k = _nonfinite_fill(
            (B, N2, cmp_max_s2, D), data_range_left, data_range_right
        )
        if cmp_k is None:
            cmp_k = (
                torch.rand((B, N2, cmp_max_s2, D))
                * (data_range_right - data_range_left)
                + data_range_left
            )
        cmp_k = cmp_k.to(cmp_kv_type)
        cmp_block_num_per_batch = []
        cmp_block_num_sum = 0
        for cur_cmp_act_kv in seqused_cmp_kv:
            cur_cmp_act_kv = int(cur_cmp_act_kv)
            cur_cmp_kv_block_num = math.ceil(cur_cmp_act_kv / block_size2)
            cmp_block_num_per_batch.append(cur_cmp_kv_block_num)
            cmp_block_num_sum += cur_cmp_kv_block_num
        if block_num2 < cmp_block_num_sum:
            raise ValueError(
                f"cmp_kv actual_block_num < needed_block_num, which is {block_num2} < {cmp_block_num_sum}"
            )

        cmp_block_id_list = np.arange(block_num2)
        cmp_block_id_list = np.random.permutation(cmp_block_id_list).astype(np.int32)
        cur_block_id = 0
        cmp_block_table = np.full(
            (B, cmp_max_block_num_per_batch), fill_value=-1, dtype=np.int32
        )
        batch_idx = 0
        for cur_block_id_threshold in cmp_block_num_per_batch:
            for i_block_id in range(cur_block_id_threshold):
                cmp_block_table[batch_idx][i_block_id] = cmp_block_id_list[cur_block_id]
                cur_block_id += 1
            batch_idx += 1

        cmp_k_expand = torch.zeros(
            (B, N2, cmp_max_block_num_per_batch * block_size2, D), dtype=cmp_kv_type
        )
        cmp_k_expand[:, :, :cmp_max_s2, :] = cmp_k
        cmp_k_in_pa_shape = torch.zeros(
            (block_num2, block_size2, N2, D), dtype=cmp_kv_type
        )
        for i_B in range(B):
            for i_block, cur_block_id in enumerate(cmp_block_table[i_B]):
                block_start_pos = i_block * block_size2
                if cur_block_id == -1:
                    continue
                else:
                    for i_N2 in range(N2):
                        cmp_k_in_pa_shape[cur_block_id, :, i_N2, :] = cmp_k_expand[
                            i_B,
                            i_N2,
                            block_start_pos : block_start_pos + block_size2,
                            :,
                        ]

        cmp_block_table = torch.tensor(cmp_block_table).to(torch.int32)
    elif layout_kv == "TND":
        T3 = int(T3)
        cmp_block_table = None
        cmp_k = _nonfinite_fill((T3, N2, D), data_range_left, data_range_right)
        if cmp_k is None:
            cmp_k = (
                torch.rand((T3, N2, D)) * (data_range_right - data_range_left)
                + data_range_left
            )
        cmp_k = cmp_k.to(cmp_kv_type)
        cmp_k_in_pa_shape = cmp_k
    elif layout_kv == "BSND":
        cmp_block_table = None
        # Keep the legacy full-capacity default, while allowing an independently
        # supplied CMP actual length to exceed ORI-derived capacity.
        cmp_max_s2 = max((int(length) for length in seqused_cmp_kv), default=0)
        cmp_k = _nonfinite_fill(
            (B, cmp_max_s2, N2, D), data_range_left, data_range_right
        )
        if cmp_k is None:
            cmp_k = (
                torch.rand((B, cmp_max_s2, N2, D))
                * (data_range_right - data_range_left)
                + data_range_left
            )
        cmp_k = cmp_k.to(cmp_kv_type)
        cmp_k_in_pa_shape = cmp_k

    # generate cmp_sparse_indices
    cmp_sparse_indices = None
    cmp_topk_length = None

    if template_idx == 2 or template_idx == 4:
        if layout_q == "BSND":
            cmp_sparse_indices, cmp_topk_length = gen_sparse_indices_bsnd(
                cmp_ratio,
                B,
                S1,
                S2,
                N2,
                K,
                None,
                seqused_q,
                seqused_ori_kv,
                seqused_cmp_kv,
                cmp_residual_kv,
                cmp_mask_mode,
                cmp_sparse_indices_mode,
                cmp_kv_topk_mode,
                topk_length_override=cmp_topk_length_override,
            )
        elif layout_q == "TND":
            cmp_sparse_indices, cmp_topk_length = gen_sparse_indices_tnd(
                cmp_ratio,
                B,
                T1,
                N2,
                K,
                cu_seqlens_q,
                seqused_q,
                cu_seqlens_ori_kv,
                cu_seqlens_cmp_kv,
                seqused_ori_kv,
                seqused_cmp_kv,
                cmp_residual_kv,
                cmp_mask_mode,
                cmp_sparse_indices_mode,
                cmp_kv_topk_mode,
                topk_length_override=cmp_topk_length_override,
            )

    return (
        cmp_k_in_pa_shape,
        cmp_sparse_indices,
        cmp_block_table,
        cmp_k,
        cmp_topk_length,
    )


def resolve_compressed_actual_lengths(
    seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv, cmp_ratio, cmp_mask_mode=3
):
    """Resolve compressed actual lengths exactly as SMLA input generation does."""
    if seqused_ori_kv is None or cmp_ratio is None:
        return seqused_cmp_kv, cmp_residual_kv
    if cmp_ratio < 1:
        raise ValueError(f"cmp_ratio should be in range [1, 128], but got {cmp_ratio}")
    if seqused_cmp_kv is None:
        if torch.is_tensor(seqused_ori_kv):
            seqused_cmp_kv = seqused_ori_kv // cmp_ratio
        else:
            seqused_cmp_kv = [value // cmp_ratio for value in seqused_ori_kv]
    if cmp_mask_mode == 0 or int(cmp_ratio) == 1:
        return seqused_cmp_kv, None
    if cmp_residual_kv is None:
        if torch.is_tensor(seqused_ori_kv):
            cmp_residual_kv = seqused_ori_kv % cmp_ratio
        else:
            cmp_residual_kv = [value % cmp_ratio for value in seqused_ori_kv]
    return seqused_cmp_kv, cmp_residual_kv


def resolve_query_actual_lengths(layout_q, batch_size, sequence_length, seqused_q):
    """Resolve the query actual lengths exactly as SMLA input generation does."""
    if layout_q == "BSND" and seqused_q is None:
        return [int(sequence_length)] * int(batch_size)
    return seqused_q


def gen_data(params, prepare_device_storage=True, generate_golden=True):
    # 从字典中提取参数
    layout_q = params.get("layout_q")
    layout_kv = params.get("layout_kv")
    q_type = params.get("q_type")
    ori_kv_type = params.get("ori_kv_type")
    cmp_kv_type = params.get("cmp_kv_type")
    B = params.get("B")
    S1 = params.get("S1")
    T1 = params.get("T1")
    T2 = params.get("T2")
    T3 = params.get("T3")
    N1 = params.get("N1")
    N2 = params.get("N2")
    D = params.get("D")
    K1 = params.get("K1")
    K = params.get("K")
    block_num1 = params.get("block_num1")
    block_num2 = params.get("block_num2")
    block_size1 = params.get("block_size1")
    block_size2 = params.get("block_size2")
    cu_seqlens_q = params.get("cu_seqlens_q")
    cu_seqlens_ori_kv = params.get("cu_seqlens_ori_kv")
    cu_seqlens_cmp_kv = params.get("cu_seqlens_cmp_kv")
    seqused_ori_kv = params.get("seqused_ori_kv")
    seqused_cmp_kv = params.get("seqused_cmp_kv")
    cmp_residual_kv = params.get("cmp_residual_kv")
    softmax_scale = params.get("softmax_scale")
    cmp_ratio = params.get("cmp_ratio")
    ori_mask_mode = params.get("ori_mask_mode")
    cmp_mask_mode = params.get("cmp_mask_mode")
    ori_win_left = params.get("ori_win_left")
    ori_win_right = params.get("ori_win_right")
    case_name = params.get("testcase_name")
    S2 = params.get("S2")
    q_datarange = params.get("q_datarange")
    ori_kv_datarange = params.get("ori_kv_datarange")
    cmp_kv_datarange = params.get("cmp_kv_datarange")
    seqused_q = params.get("seqused_q")
    ori_kv_topk_mode = params.get("ori_kv_topk_mode")
    cmp_kv_topk_mode = params.get("cmp_kv_topk_mode")
    ori_sparse_indices_mode = params.get("ori_sparse_indices_mode")
    cmp_sparse_indices_mode = params.get("cmp_sparse_indices_mode")
    return_softmax_lse = params.get("return_softmax_lse")
    topk_value_mode = int(params.get("topk_value_mode", 1))
    batch_consistency = params.get("batch_consistency", False)
    template_mode = params.get("template_mode")

    # 路由到各算子的逻辑。必须先于Tensor转换和压缩长度推导执行，
    # 否则SWA会从共享参数中生成无效的cmp_kv相关Tensor。
    template_idx = 0
    if template_mode in TEMPLATE_MODES:
        template_run_mode = template_mode
        template_idx = TEMPLATE_MODES[template_mode]
        if template_mode == "SWA":
            cmp_ratio = None
            K1 = None
            K = None
        elif template_mode == "HCA":
            cmp_ratio = int(cmp_ratio) if cmp_ratio is not None else 1
            K1 = None
            K = None
        elif template_mode == "CSA":
            cmp_ratio = int(cmp_ratio) if cmp_ratio is not None else 1
            K = int(K) if K is not None else None
        elif template_mode == "ORI_SPARSE":
            cmp_ratio = 1
            K1 = int(K1) if K1 is not None else None
            K = None
        elif template_mode == "ORI_CMP_SPARSE":
            cmp_ratio = int(cmp_ratio) if cmp_ratio is not None else 1
            K1 = int(K1) if K1 is not None else None
            K = int(K) if K is not None else None
    else:
        if K is None or K == ["None"]:
            if cmp_ratio is None:
                template_idx = 0  # SWA
                template_run_mode = "SWA"
            else:
                template_idx = 1  # HCA
                template_run_mode = "HCA"
                cmp_ratio = int(cmp_ratio)
        else:
            template_idx = 2  # CSA
            template_run_mode = "CSA"
            cmp_ratio = 1 if cmp_ratio is None else int(cmp_ratio)
            K = int(K)

    # 支持外部指定topk_length
    ori_topk_length_override = params.get("ori_topk_length", None)
    cmp_topk_length_override = params.get("cmp_topk_length", None)

    if template_idx == 0:
        # SWA only consumes ori_kv. Do not materialize or retain any compressed-KV
        # tensor/shape metadata, even when it was supplied by a shared case source.
        cmp_mask_mode = 0
        cmp_kv_type = None
        T3 = None
        block_num2 = None
        block_size2 = None
        cu_seqlens_cmp_kv = None
        seqused_cmp_kv = None
        cmp_residual_kv = None
        cmp_topk_length_override = None
    if (
        isinstance(ori_topk_length_override, list)
        and len(ori_topk_length_override) == 1
        and ori_topk_length_override[0] is None
    ):
        ori_topk_length_override = None
    if (
        isinstance(cmp_topk_length_override, list)
        and len(cmp_topk_length_override) == 1
        and cmp_topk_length_override[0] is None
    ):
        cmp_topk_length_override = None
    if ori_topk_length_override is not None and not isinstance(
        ori_topk_length_override, torch.Tensor
    ):
        if layout_q == "BSND":
            ori_topk_length_override = torch.tensor(
                ori_topk_length_override, dtype=torch.int32
            ).reshape(B, S1, N2)
        else:
            ori_topk_length_override = torch.tensor(
                ori_topk_length_override, dtype=torch.int32
            ).reshape(T1, N2)
    if cmp_topk_length_override is not None and not isinstance(
        cmp_topk_length_override, torch.Tensor
    ):
        if layout_q == "BSND":
            cmp_topk_length_override = torch.tensor(
                cmp_topk_length_override, dtype=torch.int32
            ).reshape(B, S1, N2)
        else:
            cmp_topk_length_override = torch.tensor(
                cmp_topk_length_override, dtype=torch.int32
            ).reshape(T1, N2)

    B = int(B)
    S1 = int(S1)
    S2 = int(S2)
    N1 = int(N1)
    N2 = int(N2)
    D = int(D)
    seqused_q = resolve_query_actual_lengths(layout_q, B, S1, seqused_q)

    if layout_q == "TND" and T1 == None:
        raise ValueError("T1 must be provided when layout_kv is TND")
    if layout_kv == "TND" and T2 == None:
        raise ValueError("T2 must be provided when layout_kv is TND")
    if layout_kv == "BSND" and S2 == None:
        raise ValueError("S2 must be provided when layout_kv is BSND")

    if cu_seqlens_q is not None:
        cu_seqlens_q = torch.tensor(cu_seqlens_q).to(torch.int32)
    if cu_seqlens_ori_kv is not None:
        cu_seqlens_ori_kv = torch.tensor(cu_seqlens_ori_kv).to(torch.int32)
    if cu_seqlens_cmp_kv is not None:
        cu_seqlens_cmp_kv = torch.tensor(cu_seqlens_cmp_kv).to(torch.int32)
    if seqused_ori_kv is not None:
        seqused_ori_kv = torch.tensor(seqused_ori_kv).to(torch.int32)
    if seqused_cmp_kv is not None:
        seqused_cmp_kv = torch.tensor(seqused_cmp_kv).to(torch.int32)
    if cmp_residual_kv is not None:
        cmp_residual_kv = torch.tensor(cmp_residual_kv).to(torch.int32)
    if seqused_q is not None:
        seqused_q = torch.tensor(seqused_q).to(torch.int32)

    if layout_kv == "PA_BBND" and len(seqused_ori_kv) != B:
        raise ValueError(
            f"len(seqused_ori_kv) != B, which is {len(seqused_ori_kv)} != {B}"
        )
    elif layout_kv == "TND":
        if len(cu_seqlens_ori_kv) != B + 1:
            raise ValueError(
                f"len(cu_seqlens_ori_kv) != B, which is {len(cu_seqlens_ori_kv)} != {B + 1}"
            )
        if cu_seqlens_ori_kv[-1] != T2:
            raise ValueError(
                f"cu_seqlens_ori_kv[-1] != T2, which is {cu_seqlens_ori_kv[-1]} != {T2}"
            )
    else:
        pass

    # 获取最长 q
    if layout_q == "TND":
        seq_lens = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
        max_seqlen_q = torch.max(seq_lens).item() if B else 0
    else:
        max_seqlen_q = S1

    # generate q
    if layout_q == "BSND":
        S1, B = int(S1), int(B)
        q = _nonfinite_fill((B, S1, N1, D), q_datarange[0], q_datarange[1])
        if q is None:
            q = (
                torch.rand((B, S1, N1, D)) * (q_datarange[1] - q_datarange[0])
                + q_datarange[0]
            )
        q = q.to(q_type)
        if seqused_q is None:
            act_q = B * [S1]
            seqused_q = torch.tensor(B * [S1]).to(torch.int32)
        else:
            act_q = seqused_q
            seqused_q = torch.tensor(seqused_q).to(torch.int32)
    elif layout_q == "TND":
        T1, B = int(T1), int(B)
        q = _nonfinite_fill((T1, N1, D), q_datarange[0], q_datarange[1])
        if q is None:
            q = (
                torch.rand((T1, N1, D)) * (q_datarange[1] - q_datarange[0])
                + q_datarange[0]
            )
        q = q.to(q_type)
        if len(cu_seqlens_q) != (B + 1):
            raise ValueError(
                f"len(cu_seqlens_q) != B + 1, which is {len(cu_seqlens_q)} != {B + 1}"
            )
        else:
            act_q = prefix_sum_to_original(cu_seqlens_q)
            max_s1 = get_max_adjacent_diff(cu_seqlens_q)
    else:
        raise ValueError(f"layout_q is not support {layout_q}")

    # generate ori_kv/cmp_kv (only support PA_BBND)
    if layout_kv in ["PA_BBND", "TND", "BSND"]:
        pass
    else:
        raise ValueError(f"layout_kv is not support {layout_kv}")

    if template_idx in (1, 2, 4):
        seqused_cmp_kv, cmp_residual_kv = resolve_compressed_actual_lengths(
            seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv, cmp_ratio, cmp_mask_mode
        )
    print("template_run_mode: ", template_run_mode)
    if layout_kv == "PA_BBND":
        block_size1, block_num1 = int(block_size1), int(block_num1)
        if template_idx != 0 and template_idx != 3:
            block_size2, block_num2 = int(block_size2), int(block_num2)

    ori_k_in_pa_shape, ori_block_table, ori_k, ori_sparse_indices, ori_topk_length = (
        gen_ori_kv(
            layout_q,
            layout_kv,
            ori_kv_type,
            B,
            S1,
            S2,
            T1,
            T2,
            N2,
            D,
            K1,
            block_num1,
            block_size1,
            cu_seqlens_q,
            seqused_q,
            cu_seqlens_ori_kv,
            seqused_ori_kv,
            seqused_cmp_kv,
            cmp_residual_kv,
            ori_mask_mode,
            ori_sparse_indices_mode,
            ori_kv_topk_mode,
            template_idx,
            ori_kv_datarange[0],
            ori_kv_datarange[1],
            ori_topk_length_override=ori_topk_length_override,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
        )
    )

    if template_idx == 1 or template_idx == 2 or template_idx == 4:
        (
            cmp_k_in_pa_shape,
            cmp_sparse_indices,
            cmp_block_table,
            cmp_k,
            cmp_topk_length,
        ) = gen_cmp_kv(
            layout_q,
            layout_kv,
            cmp_kv_type,
            B,
            S1,
            S2,
            T1,
            T2,
            T3,
            N2,
            D,
            K,
            block_num2,
            block_size2,
            cu_seqlens_q,
            seqused_q,
            cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv,
            seqused_ori_kv,
            seqused_cmp_kv,
            cmp_residual_kv,
            cmp_ratio,
            cmp_mask_mode,
            cmp_sparse_indices_mode,
            cmp_kv_topk_mode,
            template_idx,
            cmp_kv_datarange[0],
            cmp_kv_datarange[1],
            cmp_topk_length_override=cmp_topk_length_override,
        )
    else:
        cmp_k_in_pa_shape = None
        cmp_sparse_indices = None
        cmp_block_table = None
        cmp_k = None
        cmp_topk_length = None

    # CPU Golden always consumes logical token indices. Only the sparse-index
    # tensors passed to a PA kernel use physical token offsets in mode 2.
    ori_sparse_indices_for_op = ori_sparse_indices
    cmp_sparse_indices_for_op = cmp_sparse_indices
    if topk_value_mode == 2 and layout_kv == "PA_BBND":
        ori_sparse_indices_for_op = convert_sparse_indices_to_pa_offsets(
            ori_sparse_indices,
            ori_block_table,
            block_size1,
            layout_q,
            cu_seqlens_q,
        )
        cmp_sparse_indices_for_op = convert_sparse_indices_to_pa_offsets(
            cmp_sparse_indices,
            cmp_block_table,
            block_size2,
            layout_q,
            cu_seqlens_q,
        )

    sinks = _nonfinite_fill((N1,), q_datarange[0], q_datarange[1])
    if sinks is None:
        sinks = (
            torch.rand((N1,)) * (q_datarange[1] - q_datarange[0]) / 10
            + q_datarange[0] / 10
        )
    else:
        sinks = sinks / 10
    sinks = sinks.to(torch.float)

    # Pytest materializes the A5 PA stride on device. TTK supplies the same
    # storage/stride through its CSV allocation and only needs logical CPU data.
    properties = torch.npu.get_device_properties() if prepare_device_storage else None
    if (
        properties is not None
        and "Ascend950" in properties.name
        and layout_kv == "PA_BBND"
    ):
        key_stride = 10  # 0轴非连续增加stride
        blocksize_with_stride = block_size1 + key_stride  # 整个非连续的长度
        blockFusion1 = torch.zeros(
            (block_num1, blocksize_with_stride * N2 * D), dtype=ori_kv_type
        )
        ori_key_flat = ori_k_in_pa_shape.view(block_num1, block_size1 * N2 * D)
        blockFusion1[:, : block_size1 * N2 * D] = ori_key_flat
        blockFusion1 = blockFusion1.npu()
        ori_k_in_pa_shape = blockFusion1[:, : block_size1 * N2 * D].view(
            block_num1, block_size1, N2, D
        )

        if template_idx != 0 and template_idx != 3:
            blocksize_with_stride = block_size2 + key_stride
            blockFusion2 = torch.zeros(
                (block_num2, blocksize_with_stride * N2 * D), dtype=cmp_kv_type
            )
            cmp_key_flat = cmp_k_in_pa_shape.view(block_num2, block_size2 * N2 * D)
            blockFusion2[:, : block_size2 * N2 * D] = cmp_key_flat
            blockFusion2 = blockFusion2.npu()
            cmp_k_in_pa_shape = blockFusion2[:, : block_size2 * N2 * D].view(
                block_num2, block_size2, N2, D
            )

    golden_state = {
        "layout_q": layout_q,
        "layout_kv": layout_kv,
        "q_type": q_type,
        "ori_kv_type": ori_kv_type,
        "cmp_kv_type": cmp_kv_type,
        "B": B,
        "S1": S1,
        "S2": S2,
        "T1": T1,
        "N1": N1,
        "N2": N2,
        "D": D,
        "K1": K1,
        "K": K,
        "block_num1": block_num1,
        "block_num2": block_num2,
        "block_size1": block_size1,
        "block_size2": block_size2,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_ori_kv": cu_seqlens_ori_kv,
        "cu_seqlens_cmp_kv": cu_seqlens_cmp_kv,
        "seqused_q": seqused_q,
        "seqused_ori_kv": seqused_ori_kv,
        "seqused_cmp_kv": seqused_cmp_kv,
        "cmp_residual_kv": cmp_residual_kv,
        "softmax_scale": softmax_scale,
        "cmp_ratio": cmp_ratio,
        "ori_mask_mode": ori_mask_mode,
        "cmp_mask_mode": cmp_mask_mode,
        "ori_win_left": ori_win_left,
        "ori_win_right": ori_win_right,
        "ori_topk_length": ori_topk_length,
        "cmp_topk_length": cmp_topk_length,
        "q": q,
        "ori_k": ori_k,
        "cmp_k": cmp_k,
        "ori_sparse_indices": ori_sparse_indices,
        "cmp_sparse_indices": cmp_sparse_indices,
        "topk_value_mode": topk_value_mode,
        "sinks": sinks,
        "template_idx": template_idx,
        "return_softmax_lse": return_softmax_lse,
        "batch_consistency": batch_consistency,
    }
    if generate_golden:
        generate_cpu_golden({"golden_state": golden_state})
        cpu_result = golden_state["cpu_output"]
        softmax_lse = golden_state["softmax_lse"]
    else:
        cpu_result = None
        softmax_lse = None

    max_seqlen_ori_kv = 0
    if seqused_ori_kv is not None:
        max_seqlen_ori_kv = seqused_ori_kv.max().item() if B else 0
    elif cu_seqlens_ori_kv is not None:
        max_seqlen_ori_kv = get_max_adjacent_diff(cu_seqlens_ori_kv)

    max_seqlen_cmp_kv = 0
    if seqused_cmp_kv is not None:
        max_seqlen_cmp_kv = seqused_cmp_kv.max().item() if B else 0
    elif cu_seqlens_cmp_kv is not None:
        max_seqlen_cmp_kv = get_max_adjacent_diff(cu_seqlens_cmp_kv)

    # ORI_SPARSE/ORI_CMP_SPARSE: seqused (actualLength) not passed to op, determined by sparse_indices and topkLength
    # cu_seqlens still passed for TND kv layout (needed for data addressing in kernel)
    # no_actual_length = template_run_mode in ("ORI_SPARSE", "ORI_CMP_SPARSE")
    # seqused_ori_kv = None if no_actual_length else seqused_ori_kv
    # seqused_cmp_kv = None if no_actual_length else seqused_cmp_kv
    cu_seqlens_ori_kv = cu_seqlens_ori_kv if layout_kv == "TND" else None
    cu_seqlens_cmp_kv = cu_seqlens_cmp_kv if layout_kv == "TND" else None
    input_data = {
        # 命名用变量
        "B": B,
        "S1": S1,
        "S2": S2,
        "T1": T1,
        "T2": T2,
        "T3": T3,
        "N1": N1,
        "N2": N2,
        "K1": K1,
        "K": K,
        "layout_q": layout_q,
        "layout_kv": layout_kv,
        "template_run_mode": template_run_mode,
        "case_name": case_name,
        # 固定参数
        "params": params,
        # 输入张量
        "metadata_input": {
            "N1": N1,
            "N2": N2,
            "D": D,
            "num_heads_q": N1,
            "num_heads_kv": N2,
            "head_dim": D,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_ori_kv": cu_seqlens_ori_kv,
            "cu_seqlens_cmp_kv": cu_seqlens_cmp_kv,
            "seqused_q": seqused_q,
            "seqused_ori_kv": seqused_ori_kv,
            "seqused_cmp_kv": seqused_cmp_kv,
            "cmp_residual_kv": cmp_residual_kv,
            "ori_topk_length": ori_topk_length if ori_topk_length is not None else None,
            "cmp_topk_length": cmp_topk_length if cmp_topk_length is not None else None,
            "B": B,
            "batch_size": B,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_ori_kv": max_seqlen_ori_kv,
            "max_seqlen_cmp_kv": max_seqlen_cmp_kv,
            "K1": K1,
            "K": K,
            "ori_topk": K1 if ori_sparse_indices is not None else 0,
            "cmp_topk": K if cmp_sparse_indices is not None else 0,
            "cmp_ratio": cmp_ratio,
            "ori_mask_mode": ori_mask_mode,
            "cmp_mask_mode": cmp_mask_mode,
            "ori_win_left": ori_win_left,
            "ori_win_right": ori_win_right,
            "layout_q": layout_q,
            "layout_kv": layout_kv,
            "has_ori_kv": (ori_k if layout_kv == "TND" else ori_k_in_pa_shape)
            is not None,
            "has_cmp_kv": cmp_k_in_pa_shape is not None,
        },
        "input": {
            "q": q,
            "ori_kv": ori_k if layout_kv == "TND" else ori_k_in_pa_shape,
            "cmp_kv": cmp_k_in_pa_shape,
            "ori_sparse_indices": ori_sparse_indices_for_op,
            "cmp_sparse_indices": cmp_sparse_indices_for_op,
            "ori_block_table": ori_block_table,
            "cmp_block_table": cmp_block_table,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_ori_kv": cu_seqlens_ori_kv,
            "cu_seqlens_cmp_kv": cu_seqlens_cmp_kv,
            "seqused_q": seqused_q,
            "seqused_ori_kv": seqused_ori_kv,
            "seqused_cmp_kv": seqused_cmp_kv,
            "cmp_residual_kv": cmp_residual_kv,
            "sinks": sinks,
            "softmax_scale": softmax_scale,
            "ori_mask_mode": ori_mask_mode,
            "cmp_mask_mode": cmp_mask_mode,
            "ori_win_left": ori_win_left,
            "ori_win_right": ori_win_right,
            "layout_q": layout_q,
            "layout_kv": layout_kv,
            "topk_value_mode": topk_value_mode,
        },
        "golden_state": golden_state,
        "cpu_output": cpu_result,
        "softmax_lse": softmax_lse,
    }
    return input_data


def _reference_lengths(tensor, capacity, name):
    if tensor is None:
        return capacity
    values = torch.as_tensor(tensor).tolist()
    if len(values) != len(capacity) or any(
        not isinstance(value, int) or not 0 <= value <= bound
        for value, bound in zip(values, capacity)
    ):
        raise ValueError(f"{name} must fit the physical sequence lengths")
    return values


def _sequence_capacity(tensor, layout, prefix, batch=None):
    if layout == "BSND":
        if tensor.ndim != 4 or (batch is not None and tensor.shape[0] != batch):
            raise ValueError("BSND tensor must have shape (B, S, N, D)")
        return [tensor.shape[1]] * tensor.shape[0]
    if layout != "TND" or tensor.ndim != 3 or prefix is None:
        raise ValueError(f"{layout} tensor requires TND shape and cumulative lengths")
    offsets = torch.as_tensor(prefix).tolist()
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != tensor.shape[0]
        or (batch is not None and len(offsets) != batch + 1)
        or not all(isinstance(value, int) for value in offsets)
    ):
        raise ValueError("cumulative lengths must span the TND tensor")
    lengths = [offsets[i] - offsets[i - 1] for i in range(1, len(offsets))]
    if any(length < 0 for length in lengths):
        raise ValueError("cumulative lengths must be nondecreasing")
    return lengths


def _physical_to_logical(indices, table, block_size, state, topk):
    """Translate used PA offsets back to the logical index used by the pytest model."""
    result = indices.clone()
    for batch, row in enumerate(table):
        used = state["seqused_q"][batch]
        if state["layout_q"] == "BSND":
            index = (batch, slice(used))
        else:
            start = int(state["cu_seqlens_q"][batch])
            index = slice(start, start + used)
        positions = result[index]
        active = (positions >= 0) & ((positions == -1).cumsum(dim=-1) == 0)
        if topk is not None:
            active &= torch.arange(positions.shape[-1]) < topk[index].unsqueeze(-1)
        blocks = positions[active].long() // block_size
        if not blocks.numel():
            continue
        if not row.numel():
            raise ValueError("PA offsets require a nonempty batch block table")
        sorted_pages, logical_pages = row.sort()
        mapped = torch.searchsorted(sorted_pages, blocks)
        safe = mapped.clamp(max=row.numel() - 1)
        if (sorted_pages[safe] != blocks).any():
            raise ValueError("PA offset refers to a page outside the batch block table")
        ambiguous = (safe + 1 < row.numel()) & (
            sorted_pages[(safe + 1).clamp(max=row.numel() - 1)] == blocks
        )
        if ambiguous.any():
            raise ValueError("PA offset maps to multiple logical pages")
        positions[active] = (
            logical_pages[safe] * block_size + positions[active] % block_size
        ).to(positions.dtype)
    return result


def _paged_bnsd(cache, pages, lengths):
    block_size = cache.shape[1]
    logical = torch.zeros(
        (len(lengths), max(lengths), cache.shape[-2], cache.shape[-1]),
        dtype=cache.dtype,
    )
    for batch, length in enumerate(lengths):
        count = (length + block_size - 1) // block_size
        if count == 0:
            continue
        physical = pages[batch, :count].long()
        valid = (physical >= 0) & (physical < cache.shape[0])
        if valid.all():
            values = cache.index_select(0, physical)
        else:
            # Sparse rows can leave holes in the page table. Flag reads of those holes
            # via the NaN check without rejecting unreferenced pages.
            values = logical.new_full(
                (count, block_size, cache.shape[-2], cache.shape[-1]), torch.nan
            )
            if valid.any():
                values[valid] = cache.index_select(0, physical[valid])
        logical[batch, :length] = values.flatten(0, 1)[:length]
    return logical.permute(0, 2, 1, 3)


def _restore_cache(cache, side, state, inputs, *, allow_missing_length=False):
    """Read physical pages when necessary and preserve BSND/TND inputs."""
    if cache is None:
        return None, None, None, None
    layout = state["layout_kv"]
    prefix = inputs.get(f"cu_seqlens_{side}_kv")
    if prefix is not None:
        prefix = torch.as_tensor(prefix)
    used = inputs.get(f"seqused_{side}_kv")
    indices = inputs.get(f"{side}_sparse_indices")
    table = inputs.get(f"{side}_block_table")
    batch = state["B"]
    if layout == "PA_BBND":
        if (
            cache.ndim != 4
            or table is None
            or table.ndim != 2
            or table.shape[0] != batch
        ):
            raise ValueError(f"paged {side} KV requires its batch block table")
        block_size = cache.shape[1]
        capacity = [table.shape[1] * block_size] * batch
        if used is None and allow_missing_length:
            last_page = torch.where(table >= 0, torch.arange(1, table.shape[1] + 1), 0)
            lengths = [
                int(row.max()) * block_size if row.numel() else 0 for row in last_page
            ]
        else:
            lengths = _reference_lengths(used, capacity, f"seqused_{side}_kv")
        if used is None and not allow_missing_length:
            raise ValueError(f"paged {side} KV requires seqused_{side}_kv")
        cache = _paged_bnsd(cache, table, lengths)
        if indices is not None and inputs.get("topk_value_mode", 1) == 2:
            indices = _physical_to_logical(
                indices,
                table,
                block_size,
                state,
                inputs.get(f"{side}_topk_length"),
            )
    else:
        capacity = _sequence_capacity(cache, layout, prefix, batch)
        lengths = _reference_lengths(used, capacity, f"seqused_{side}_kv")
    return cache, lengths, indices, prefix


def _reference_state(q, inputs):
    """Populate the geometry and per-query fields used by the existing pytest golden."""
    layout_q = inputs.get("layout_q", "BSND")
    prefix = inputs.get("cu_seqlens_q")
    if prefix is not None:
        prefix = torch.as_tensor(prefix)
    capacity = _sequence_capacity(q, layout_q, prefix)
    state = {
        "q": q,
        "q_type": q.dtype,
        "layout_q": layout_q,
        "layout_kv": inputs.get("layout_kv", "BSND"),
        "B": len(capacity),
        "S1": max(capacity),
        "T1": q.shape[0] if layout_q == "TND" else None,
        "N1": q.shape[-2],
        "D": q.shape[-1],
        "cu_seqlens_q": prefix,
        "seqused_q": _reference_lengths(inputs.get("seqused_q"), capacity, "seqused_q"),
        "batch_consistency": inputs.get(
            "batch_consistency",
            all(
                inputs.get(name) is not None
                for name in ("batch_axis", "batch_slice_info", "batch_seed")
            ),
        ),
        "softmax_scale": inputs.get("softmax_scale", 1.0),
        "cmp_ratio": inputs.get("cmp_ratio", 1),
        "ori_mask_mode": inputs.get("ori_mask_mode", 0),
        "cmp_mask_mode": inputs.get("cmp_mask_mode", 0),
        "ori_win_left": inputs.get("ori_win_left", -1),
        "ori_win_right": inputs.get("ori_win_right", 0),
        "return_softmax_lse": inputs.get("return_softmax_lse", False),
    }
    for name in ("sinks", "cmp_residual_kv", "ori_topk_length", "cmp_topk_length"):
        value = inputs.get(name)
        state[name] = torch.as_tensor(value) if value is not None else None
    if state["softmax_scale"] is None:
        raise ValueError("MLA CPU reference requires softmax_scale")
    if state["sinks"] is not None:
        state["sinks"] = state["sinks"].float()
    return state


def _state_from_inputs(inputs):
    """Map final operator inputs to the existing CPU model's arguments."""
    q = inputs["q"]
    state = _reference_state(q, inputs)
    for side, topk_key in (("ori", "K1"), ("cmp", "K")):
        cache, lengths, indices, prefix = _restore_cache(
            inputs.get(f"{side}_kv"),
            side,
            state,
            inputs,
            allow_missing_length=(
                inputs.get(f"{side}_sparse_indices") is not None
                and state[f"{side}_mask_mode"] == 0
            ),
        )
        state[f"{side}_k"] = cache
        state[f"seqused_{side}_kv"] = lengths
        state[f"{side}_sparse_indices"] = indices
        state[f"{side}_kv_type"] = cache.dtype if cache is not None else None
        state[f"cu_seqlens_{side}_kv"] = prefix
        state[topk_key] = indices.shape[-1] if indices is not None else None

    ori, cmp = state["ori_k"], state["cmp_k"]
    if ori is None:
        raise ValueError("MLA reference requires ori_kv")
    if state["layout_kv"] == "PA_BBND":
        state["layout_kv"] = "BNSD"
    heads_axis = 1 if state["layout_kv"] == "BNSD" else -2
    state.update(N2=ori.shape[heads_axis], S2=max(state["seqused_ori_kv"]))
    if not state["N2"] or state["N1"] % state["N2"]:
        raise ValueError("query heads must be a multiple of KV heads")
    if cmp is not None and cmp.shape[heads_axis] != state["N2"]:
        raise ValueError("ORI and CMP KV head counts must match")
    for key in ("block_num1", "block_num2", "block_size1", "block_size2"):
        state[key] = None

    if state["ori_sparse_indices"] is not None:
        mode = (
            "ORI_CMP_SPARSE"
            if state["cmp_sparse_indices"] is not None
            else "ORI_SPARSE"
        )
    elif cmp is None:
        mode = "SWA"
    else:
        mode = "HCA" if state["cmp_sparse_indices"] is None else "CSA"
    state["template_idx"] = TEMPLATE_MODES[mode]
    if state["sinks"] is None:
        state["sinks"] = q.new_full((state["N1"],), -torch.inf, dtype=torch.float32)
    return state


def generate_cpu_golden(input_data, *, promote=False, soc_hint=None):
    """Calculate CPU Golden from prepared state or the final operator inputs."""
    state = input_data.get("golden_state")
    values = input_data.get("input") or state
    q = values["q"]
    kv = [values.get(name) for name in ("ori_kv", "cmp_kv", "ori_k", "cmp_k")]
    if not q.numel() or (
        any(v is not None for v in kv)
        and not any(v is not None and v.numel() for v in kv)
    ):
        shape = (q.shape[0], 1, *q.shape[1:-1]) if q.ndim == 4 else (1, *q.shape[:-1])
        out = torch.zeros(q.shape, dtype=torch.float32 if promote else q.dtype)
        enabled = values.get(
            "return_softmax_lse", (state or {}).get("return_softmax_lse")
        )
        lse = torch.zeros(shape, dtype=torch.float32) if enabled else None
        input_data.update(cpu_output=out, softmax_lse=lse)
        if state is not None:
            state.update(cpu_output=out, softmax_lse=lse)
        return out, lse
    if state is None:
        state = _state_from_inputs(input_data["input"])
    test_smla = GeneralizedSFA(
        state["layout_q"],
        state["layout_kv"],
        state["q_type"],
        state["ori_kv_type"],
        state["cmp_kv_type"],
        state["B"],
        state["S1"],
        state["S2"],
        state["T1"],
        state["N1"],
        state["N2"],
        state["D"],
        state["K1"],
        state["K"],
        state["block_num1"],
        state["block_num2"],
        state["block_size1"],
        state["block_size2"],
        state["cu_seqlens_q"],
        state["seqused_ori_kv"],
        state["seqused_cmp_kv"],
        state["cmp_residual_kv"],
        state["softmax_scale"],
        state["cmp_ratio"],
        state["ori_mask_mode"],
        state["cmp_mask_mode"],
        state["ori_win_left"],
        state["ori_win_right"],
        state["ori_topk_length"],
        state["cmp_topk_length"],
    )
    cpu_output, softmax_lse = test_smla.forward(
        state["q"],
        state["ori_k"],
        state["ori_sparse_indices"],
        state["cu_seqlens_q"],
        state["cu_seqlens_ori_kv"],
        state["cu_seqlens_cmp_kv"],
        state["seqused_ori_kv"],
        state["seqused_cmp_kv"],
        state["cmp_residual_kv"],
        state["sinks"],
        state["template_idx"],
        state["cmp_k"],
        state["cmp_sparse_indices"],
        state["seqused_q"],
        state["ori_topk_length"],
        state["cmp_topk_length"],
        state["return_softmax_lse"],
        state.get("batch_consistency", False),
        promote=promote,
        soc_hint=soc_hint,
    )
    state["cpu_output"] = cpu_output
    state["softmax_lse"] = softmax_lse
    input_data["cpu_output"] = cpu_output
    input_data["softmax_lse"] = softmax_lse
    return cpu_output, softmax_lse


def save_test_case(input_data, output_dir):
    """
    保存单条测试用例到文件
    """
    print("Saving .pt files...")
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    case_name = f"{input_data['template_run_mode']}_layoutQ_{input_data['layout_q']}_layoutKV_{input_data['layout_kv']}_B_{input_data['B']}_S1_{input_data['S1']}_S2_{input_data['S2']}_T1_{input_data['T1']}_N1_{input_data['N1']}_N2_{input_data['N2']}_{input_data['case_name']}"

    # 生成文件名
    input_filename = f"smla_case_{case_name}.pt"
    input_filepath = os.path.join(output_dir, input_filename)

    # 保存数据
    torch.save(input_data, input_filepath)
    print(f"Saved test case to: {input_filepath}")
    return input_filepath
