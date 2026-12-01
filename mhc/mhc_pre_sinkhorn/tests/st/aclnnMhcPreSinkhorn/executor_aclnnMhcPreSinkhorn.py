#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""合并版 mhc_pre_sinkhorn 正向 ATK 执行器 (V1/V2 同一执行器).

基于 premix 定稿版 exec_premix_fwd.py 的标杆口径移植, 适配合并后正式算子:
  - MhcPreSinkhorn.yaml      -> aclnnMhcPreSinkhorn     (V1: 9参 = 4张量+5attr)
  - MhcPreSinkhornV2*.yaml   -> aclnnMhcPreSinkhornV2   (V2: 11参 = 5张量+6attr,
                                 preMix 可选 + enableHf32 attr)

标杆口径 (premix 定稿版移植 + HF32 建模, 2026-11-12 修订):
  - 双标杆: phi fp64 上采样路走 fp64 精确计算 (dtype 隐式分发, 恒不截断);
    fp32 声明路 = to_hf32 RZ 截断操作数后 F.linear (SetHF32Mode(1)+SetHF32TransMode(1)
    口径), 且随 enableHf32 分派: hf32=true/V1(恒HF32) 建模截断, hf32=false 不截断
    (纯 fp32). 依据: premix 实验算子 A2 kernel 未开 HF32 而合并版缺省恢复 (对齐
    老 V1), 纯 fp32 标杆下 hf32=true 用例比值中位 74 必然全灭 (批0 实证)
  - rsqrt 用 Sqrt+Div 两步 (对齐 kernel, 非 fused rsqrt)
  - sumOut: slot0=softmax 行和 raw, slot1=首轮列和 raw (170fe550 Part2 重写后
    padding 泄漏已消除), iter>=1 落盘 raw+eps; normOut 偶数槽真实值/奇数槽零
    (kernel 仅写偶数槽, NPU 侧 after_call 同口径掩码)
  - hasPreMix 时 y 的 mix 权重用 pre_mix 替换 pre (二选一)
  - needGrad=false: hPre 仅 hasPreMix 时为真实值, 其余零占位

相对源版的适配:
  - TND 3D 归一化: x=[T,N,C] 等价 [1,T,N,C] 补 B 维计算, 输出还原 [T,...]
    (源 golden 的 y=sum(...,dim=2) 对 3D 求和轴错误, 源版从未跑过 3D)
  - golden 按 kwargs 名分发: V1 用例无 preMix/enableHf32 键 -> preMix=None;
    enableHf32 仅作为 V2 attr 透传 NPU, 不参与 golden 数学
  - NPU 侧 V1/V2 两个注册类 (原 premix 类退役): V1 声明序与 9参 C API 天然
    对齐不插参; V2 preMix 缺省时在第 5 位插 NULL TensorPtr
    (aclnn 收 nullptr -> kernel hasPreMix=0)
  - 源文件调试期的实验开关 (PM_GATE_RATIO/PM_ABS_*/PM_KERNEL_SIM/PM_NPU_SMALLOP/
    PM_DUMP_SEQ/PM_DBG_NAN/PM_PROBE_X) 均不移植, 默认行为与源版一致 (全关)
"""

import warnings

import torch
import torch.nn.functional as F

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr


@register("function_aclnn_mhc_pre_sinkhorn")
class MhcPreSinkhornGoldenApi(BaseApi):
    """合并版 V1/V2 共用 CPU golden (源 premix 定稿版 PremixApi).

    参数表 = aclnn C API 真实参数: kw["needGrad"] / kw.get("preMix") /
    kw.get("enableHf32", True) (V1 用例缺后两键 -> preMix=None, golden 数学
    不受 enableHf32 影响, 与源版口径一致)。
    """

    def __init__(self, task_result: TaskResult):
        super().__init__(task_result)

    @staticmethod
    def to_hf32(t: torch.Tensor) -> torch.Tensor:
        # Model the Cube Matmul HF32 mode used by the HcPre kernel (SetHF32Mode(1) + SetHF32TransMode(1)):
        # before the multiply, each fp32 operand in L0A/L0B is rounded to HF32 (1 sign + 8 exp + 10 mantissa).
        # SetHF32TransMode(1) selects round-toward-zero, which is exactly clearing the low 13 mantissa bits of
        # the fp32 bit pattern (23 -> 10). Accumulation stays fp32, so only the inputs are truncated here.
        # (x is bf16-valued -> 7 mantissa bits -> already representable in HF32, so this is a no-op for x; it
        #  matters for the fp32 hc_fn weight.)
        hf32_mantissa_bits = 10
        drop = 23 - hf32_mantissa_bits
        bits = t.contiguous().view(torch.int32)
        return (bits & (~((1 << drop) - 1))).view(torch.float32)

    def softmax_func(self, x, axis=None):
        x_max, _ = x.max(axis=axis, keepdims=True)
        x_sub = x - x_max
        y = torch.exp(x_sub)
        x_sum = y.sum(axis=axis, keepdims=True)
        ans = y / x_sum
        return ans, x_max, x_sum

    def _hc_split_sinkhorn_torch_full(
        self,
        mixes: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        eps: float,
        need_backward: bool,
    ):
        pre, post, comb = mixes.split([hc_mult, hc_mult, hc_mult * hc_mult], dim=-1)
        comb = comb.unflatten(-1, (hc_mult, hc_mult))

        pre = (
            F.sigmoid(pre * hc_scale[0] + hc_base[:hc_mult].unsqueeze(0).unsqueeze(0))
            + eps
        )
        post = 2 * F.sigmoid(
            post * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult].unsqueeze(0).unsqueeze(0)
        )
        comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].view(
            hc_mult, hc_mult
        ).unsqueeze(0).unsqueeze(0)

        comb, _, row_sum = self.softmax_func(comb, -1)
        comb = comb + eps
        sum_out_list = []
        norm_out_list = []
        # 口径对齐 kernel: sum_out[0] = softmax 行和 raw(未加 eps)
        sum_out_list.append(row_sum.squeeze(-1))
        norm_out_list.append(comb)
        col_sum = comb.sum(-2, keepdim=True)
        # slot1 = 首轮列和 raw(未加 eps): 170fe550 Part2 重写后 padding 泄漏已消除
        sum_out_list.append(col_sum.squeeze(-2))
        comb = comb / (col_sum + eps)
        # 性能优化不在需要填充数据 (奇数槽 kernel 不写, 落零与 NPU 掩码口径一致)
        zero_sum = torch.zeros_like(comb)
        norm_out_list.append(zero_sum)
        for x in range(sinkhorn_iters - 1):
            row_sum = comb.sum(-1, keepdim=True)
            row_sum = row_sum + eps
            sum_out_list.append(row_sum.squeeze(-1))
            comb = comb / row_sum
            norm_out_list.append(comb)
            col_sum = comb.sum(-2, keepdim=True)
            col_sum = col_sum + eps
            sum_out_list.append(col_sum.squeeze(-2))
            comb = comb / col_sum
            zero_sum = torch.zeros_like(comb)
            norm_out_list.append(zero_sum)
        sum_out = torch.stack(sum_out_list, dim=0)
        norm_out = torch.stack(norm_out_list, dim=0)
        return pre, post, comb, sum_out, norm_out

    def _hc_pre_full(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        hc_mult: int,
        hc_sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
        need_backward: bool,
        pre_mix: torch.Tensor = None,
        hf32_sim: bool = False,
    ):
        shape, dtype = x.size(), x.dtype
        if x.dim() == 4:
            x_flat = x.flatten(2)
        elif x.dim() == 3:
            x_flat = x.flatten(1)
        else:
            raise ValueError(f"x must be 3D or 4D, got {x.dim()}D")

        # 口径对齐 kernel (m_k_split): Sqrt + Div 两步, 非 fused rsqrt
        rsqrt = 1.0 / torch.sqrt(x_flat.square().mean(-1, keepdim=True) + norm_eps)
        inv_rms = rsqrt.unsqueeze(-1)

        # 标杆路 HF32 建模: 随 enableHf32 分派 (V1 用例无该键 -> hf32_sim 由 __call__ 缺省 True);
        # 真值路 (phi fp64 上采样) 恒不截断; x 为 bf16 值时截断是 no-op, 实际作用于 fp32 的 hc_fn
        if hf32_sim:
            x_flat = self.to_hf32(x_flat)
            hc_fn = self.to_hf32(hc_fn)

        mixes = F.linear(x_flat, hc_fn)
        hc_before_norm = mixes
        mixes = mixes * rsqrt

        pre, post, comb, sum_out, norm_out = self._hc_split_sinkhorn_torch_full(
            mixes, hc_scale, hc_base, hc_mult, hc_sinkhorn_iters, hc_eps, need_backward
        )

        # kernel 语义 (m_split_core.h): hasPreMix 时 y 的 mix 权重用 pre_mix 替换 pre (二选一)
        mix_weight = pre_mix if pre_mix is not None else pre
        y = torch.sum(mix_weight.unsqueeze(-1) * x.view(shape), dim=2)
        inv_rms = inv_rms.flatten(start_dim=2)
        comb = comb.flatten(start_dim=2)

        return y, post, comb, pre, hc_before_norm, inv_rms, sum_out, norm_out

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["x"]
        phi = input_data.kwargs["phi"]
        alpha = input_data.kwargs["alpha"]
        bias = input_data.kwargs["bias"]

        hc_mult = input_data.kwargs["hcMult"]
        num_iters = input_data.kwargs["numIters"]
        hc_eps = input_data.kwargs["hcEps"]
        norm_eps = input_data.kwargs["normEps"]
        need_backward = input_data.kwargs["needGrad"]
        # 可选输入 preMix: yaml 未声明 -> kwargs 缺该键; 或 shape=[]/numel()==0
        # (生成器编码的"无") -> 一律按 None 处理 -> kernel hasPreMix=0
        pre_mix = input_data.kwargs.get("preMix")
        if pre_mix is not None and pre_mix.dim() == 0:
            pre_mix = None

        # TND 3D 归一化 (源版未覆盖): x=[T,N,C] 等价 [1,T,N,C] (仅视图,零拷贝),
        # 输出还原 [T,...]; 修复源 golden y=sum(...,dim=2) 的 3D 求和轴错误
        is_tnd = x.dim() == 3
        if is_tnd:
            x = x.unsqueeze(0)
            if pre_mix is not None:
                pre_mix = pre_mix.unsqueeze(0)
        has_pre_mix = pre_mix is not None

        # CPU 标杆: 纯 fp32 F.linear (定稿口径); phi fp64 上采样路自然走 fp64
        # 精确计算 (dtype 隐式分发, 无显式分支)
        try:
            ##----双标杆使用
            x_torch = x.to(phi.dtype)
            phi_torch = phi
            alpha_torch = alpha
            bias_torch = bias
            pre_mix_torch = pre_mix.to(phi.dtype) if pre_mix is not None else None

            if torch.any(torch.isinf(x_torch)) or torch.any(torch.isnan(x_torch)):
                warnings.warn("Input x contains inf or nan values.", RuntimeWarning)

            # 标杆路 HF32 建模开关: 非真值路(phi 未上采样到 fp64) 且 enableHf32=true;
            # enableHf32 为 V2 attr, V1 用例无该键 -> 缺省 True (V1 内核恒 HF32, 口径一致)
            enable_hf32 = bool(input_data.kwargs.get("enableHf32", True))
            hf32_sim = (phi.dtype != torch.float64) and enable_hf32

            (hin, hPost, hRes, hPre, hcBeforeNorm, invRms, sumOut, normOut) = (
                self._hc_pre_full(
                    x_torch,
                    phi_torch,
                    alpha_torch,
                    bias_torch,
                    hc_mult,
                    num_iters,
                    norm_eps,
                    hc_eps,
                    need_backward,
                    pre_mix_torch,
                    hf32_sim,
                )
            )

            # pyaclnn 按 CPU golden 返回的 dtype 分配 NPU 输出描述符;
            # hin NPU 侧跟随 x dtype(bf16/fp16), 必须 cast 回去, 否则
            # EZ1001: Tensor hin not implemented for DT_FLOAT
            hin = hin.to(x.dtype)
        except Exception as _golden_exc:  # noqa: BLE001
            print("GOLDEN_FALLBACK_EXC", repr(_golden_exc), flush=True)
            import traceback as _tb

            _tb.print_exc()
            (bs, seq_len, n, c) = x.shape
            hin = torch.zeros(bs, seq_len, c).to(x.dtype)
            hPost = torch.zeros(bs, seq_len, n).to(torch.float32)
            hRes = torch.zeros(bs, seq_len, n * n).to(torch.float32)
            hPre = torch.zeros(bs, seq_len, n).to(torch.float32)
            hcBeforeNorm = torch.zeros(bs, seq_len, n * n + 2 * n).to(torch.float32)
            invRms = torch.zeros(bs, seq_len, 1).to(torch.float32)
            sumOut = torch.zeros(2 * num_iters, bs, seq_len, n).to(torch.float32)
            normOut = torch.zeros(2 * num_iters, bs, seq_len, n, n).to(torch.float32)

        # TND 还原 (sumOut/normOut 补入的 B 维在 dim=1)
        if is_tnd:
            hin = hin.squeeze(0)
            hPost = hPost.squeeze(0)
            hRes = hRes.squeeze(0)
            hPre = hPre.squeeze(0)
            hcBeforeNorm = hcBeforeNorm.squeeze(0)
            invRms = invRms.squeeze(0)
            sumOut = sumOut.squeeze(1)
            normOut = normOut.squeeze(1)

        if need_backward:
            return hin, hPost, hRes, hPre, hcBeforeNorm, invRms, sumOut, normOut
        # needGrad=false: pyaclnn 侧恒 8 输出; hPre 仅 hasPreMix 时为真实值
        # (needHPre = needBackward || hasPreMix), 其余零占位
        zero = torch.tensor([0]).to(torch.float32).contiguous()
        hPre = hPre if has_pre_mix else zero
        return hin, hPost, hRes, hPre, zero, zero, zero, zero


# =====================================================================
# NPU pyaclnn 执行器 (V1/V2 公共后处理 + V2 可选输入 NULL 插参)
# =====================================================================


class AclnnMhcPreSinkhornApiCommon(AclnnBaseApi):
    """公共部分 (源 AclnnMhcPreSinkhornPremixApi):
    needGrad/preMix 旗标 + after_call 后处理 (normOut 偶数槽掩码 /
    noGrad 零占位)。V1/V2 输出同为 8 个。"""

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        self.Backward_flag = input_data.kwargs["needGrad"]
        # 可选输入 preMix: yaml 未声明 (生成器 _remove_input_by_name) 时 kwargs 缺该键
        pre_mix_in = input_data.kwargs.get("preMix")
        self.PreMix_flag = pre_mix_in is not None and pre_mix_in.dim() > 0
        return input_args, output_packages

    def after_call(self, output_packages):
        if self.Backward_flag:
            # needGrad=true: 8 输出, normOut 偶数槽为真实值、奇数槽 kernel 未清零, 掩码对齐
            norm_out_tensor = self.acl_tensor_to_torch(output_packages[7])
            zero_norm = torch.zeros_like(norm_out_tensor).to(torch.float32)
            zero_norm[::2, :, :, :] = norm_out_tensor[::2, :, :, :]
            zero_norm = zero_norm.contiguous()
            selected = output_packages[:7]
            return [self.acl_tensor_to_torch(el).cpu() for el in selected] + [zero_norm]
        else:
            # needGrad=false: 8 输出; hPre 仅 hasPreMix 时 kernel 写真实值 (needHPre),
            # 无 preMix 时 hPre 不写, 零占位; 后 4 项 (hcBeforeNorm/invRms/sumOut/normOut) 零占位
            zero = torch.tensor([0]).to(torch.float32).contiguous()
            selected = output_packages[:3]
            result = [self.acl_tensor_to_torch(el).cpu() for el in selected]
            if self.PreMix_flag:
                result.append(self.acl_tensor_to_torch(output_packages[3]).cpu())
                result += [zero] * 4
            else:
                result += [zero] * 5
            return result


@register("AclnnBaseApi_aclnn_mhc_pre_sinkhorn")
class AclnnMhcPreSinkhornV1Api(AclnnMhcPreSinkhornApiCommon):
    """NPU V1: aclnnMhcPreSinkhorn (9参 = 4张量 + 5attr, 8输出).
    YAML 声明序与 V1 C API 参数位置天然对齐, 不插参
    (V1 C API 无 preMix/enableHf32 参数位, 插入会位次错位);
    V1 L2 层恒传 premix=nullptr / enableHf32=true."""

    pass


@register("AclnnBaseApi_aclnn_mhc_pre_sinkhorn_v2")
class AclnnMhcPreSinkhornV2Api(AclnnMhcPreSinkhornApiCommon):
    """NPU V2: aclnnMhcPreSinkhornV2 (11参 = 5张量 + 6attr, 8输出).
    preMix 缺失场景 (生成器 _remove_input_by_name) 在第 5 位 (bias 之后) 插入
    NULL 的 aclTensor 指针: aclnn 实现侧 c10::optional<aclTensor*> 收到 nullptr
    -> nullopt, kernel tiling 侧 GetOptionalInputShape(4) == nullptr -> hasPreMix=0
    (源 premix 类同款逻辑); enableHf32 为 YAML bool attr, 框架按声明序原生传递."""

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        if not self.PreMix_flag:
            pre_mix_in = input_data.kwargs.get("preMix")
            if pre_mix_in is not None:
                # yaml 声明了 preMix 但 shape=[] (生成器编码的"无"): 槽位已存在 0 维张量, 原位置替换为 NULL
                input_args[4] = TensorPtr()
            else:
                # yaml 未声明 preMix (noPremix 场景): 槽位缺失, 第 5 位插入 NULL 占位
                input_args.insert(4, TensorPtr())
        return input_args, output_packages
