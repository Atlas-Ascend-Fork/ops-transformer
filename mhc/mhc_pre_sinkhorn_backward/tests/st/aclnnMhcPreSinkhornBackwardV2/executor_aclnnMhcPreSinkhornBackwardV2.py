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
import os

import torch
import torch_npu
import torch.nn.functional as F

import numpy as np
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr
import copy

torch.use_deterministic_algorithms(True)


def pm_save_tensors(tag, kwargs, outputs=None):
    """调试用: 保存执行器输入/输出, 路径 = $PM_SAVE_INPUT.{tag}.pt (环境变量控制)"""
    path = os.environ.get("PM_SAVE_INPUT")
    if not path:
        return
    try:
        data = {
            k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in (kwargs or {}).items()
        }
        if outputs is not None:
            data["__outputs__"] = [
                o.detach().cpu().clone() if isinstance(o, torch.Tensor) else o
                for o in outputs
            ]
        out_path = f"{path}.{tag}.pt"
        torch.save(data, out_path)
        print(f"[PM_SAVE] saved {tag} -> {out_path}")
    except Exception as e:
        print(f"[PM_SAVE] save {tag} failed: {e}")


def custreducesum(x, dim):
    # v2: torch.sum pairwise reduction, O(K*M) vs the old python-loop O(K^2*M).
    # Same semantics (sum over dim, keepdim); summation order differs from the
    # sequential loop by fp32 rounding only (pairwise is MORE accurate).
    # return x.sum(dim=dim, keepdim=True)
    cs = x.shape
    ifhighper = x.dtype == torch.float64

    csL = list(cs)
    csL[len(cs) + dim] = 1

    out = torch.zeros(csL, dtype=x.dtype, device=x.device)
    for i in range(x.shape[dim]):
        ss = i
        # if ifhighper:
        #     ss = x.shape[dim] - i - 1

        out += x.select(dim, ss).unsqueeze(dim)

    return out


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


def sinkhorn_backward(grad_output, sum_out, norm_out, num_iters=20, eps=1e-6):
    """
    Sinkhorn变换反向传播 (e9-4 修复口径: 前向为加法 eps)
    """
    grad_curr = grad_output

    for i in range(num_iters - 1, 0, -1):
        idx = i * 2 + 1
        # D2: iter>=1 的 sum_out 存储值已含 +eps（前向 Adds 后 CopyOut），直接使用
        grad_curr = (
            grad_curr / sum_out[idx].unsqueeze(-2)
            - custreducesum(grad_curr * norm_out[2 * i], -2)
            / sum_out[idx].unsqueeze(-2) ** 2
        )
        idx = i * 2

        grad_curr = grad_curr / sum_out[idx].unsqueeze(-1) - (
            grad_curr * (norm_out[idx]) / sum_out[idx].unsqueeze(-1)
        ).sum(dim=-1, keepdim=True)

    # step1（i=0）保持 +eps：sum_out[1] 为 raw 落盘，+eps 还原前向真实除数
    grad_curr = (
        grad_curr / (sum_out[1] + eps).unsqueeze(-2)
        - custreducesum(grad_curr * norm_out[0], -2)
        / (sum_out[1] + eps).unsqueeze(-2) ** 2
    )
    # D3: softmax 乘数还原 p = norm_out[0] − eps（step1 的 Σ(g·norm) 项仍用 p+eps 本值）
    p = norm_out[0] - eps
    dot_prod = (grad_curr * p).sum(dim=-1, keepdim=True)

    grad_input = (grad_curr - dot_prod) * p
    return grad_input


def RMSNormGrad(x, rsqrt, grad_rsqrt):
    _, _, NC = x.shape
    grad_x = (-(rsqrt**3)) * grad_rsqrt / float(NC) * x.flatten(2)
    return grad_x.view(x.shape)


def SigmoidGrad(x, grad_output):
    x_sigmoid = 1 / (1 + (-x).exp())
    return x_sigmoid * (1 - x_sigmoid) * grad_output


def _recalc_forward_overwrite(kwargs):
    x = kwargs.get("x").detach().cpu().to(torch.float32)
    phi = kwargs.get("phi").detach().cpu().to(torch.float32)
    alpha = kwargs.get("alpha").detach().cpu().to(torch.float32)
    bias = kwargs.get("bias").detach().cpu().to(torch.float32)
    # alpha/bias 必须 fp32: benchmark 节点会被上采样为 fp64, _hc_split_sinkhorn_torch_full
    # 里 comb*hc_scale 发生 dtype 提升 -> golden 侧链路跑 fp64 / NPU 侧跑 fp32,
    # 两侧 sum_out/norm_out 又会有 1e-6 级差异(fp64 值是 fp32 的精确上采样, 降回无损)
    sum_out = kwargs.get("sum_out")
    iters = sum_out.shape[0] // 2
    kwargs["hc_eps"] = 1e-6
    hc_eps = 1e-6
    _inst = object.__new__(
        FunctionMhcPreSinkhornBackwardApi
    )  # 裸实例: 仅用于方法分发, 无框架状态
    (_y, _hPost, _hRes, hPre, hcBeforeNorm, invRms, sumOut, normOut) = (
        _inst._hc_pre_full(x, phi, alpha, bias, 4, iters, hc_eps, hc_eps, True)
    )
    kwargs["h_pre"].copy_(hPre)
    kwargs["hc_before_norm"].copy_(hcBeforeNorm)
    kwargs["inv_rms"].copy_(invRms)
    kwargs["sum_out"].copy_(sumOut)
    kwargs["norm_out"].copy_(normOut)


# =====================================================================
# Backward: CPU golden (双标杆 cpu benchmark 节点)
# =====================================================================
@register("function_aclnn_mhc_pre_sinkhorn_backward")
class FunctionMhcPreSinkhornBackwardApi(BaseApi):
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

        # 维度自适应基址广播: 4D模式 mixes=[B,S,F] 需 [1,1,*] 基址; TND模式 mixes=[T,F]
        # 为2D, 原 unsqueeze(0).unsqueeze(0) 的 [1,1,*] 会把 [T,*] 广播成 [1,T,*] 多出leading维
        nd = mixes.dim() - 1
        base_shape = (1,) * nd
        pre = (
            F.sigmoid(
                pre * hc_scale[0] + hc_base[:hc_mult].view(base_shape + (hc_mult,))
            )
            + eps
        )
        post = 2 * F.sigmoid(
            post * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult].view(base_shape + (hc_mult,))
        )
        comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].view(
            base_shape + (hc_mult, hc_mult)
        )

        comb1, _, row_sum = self.softmax_func(comb, -1)

        comb = comb1 + eps

        sum_out_list = []
        norm_out_list = []
        sum_out_list.append(row_sum.squeeze(-1))
        norm_out_list.append(comb)
        col_sum = comb.sum(-2, keepdim=True)
        sum_out_list.append(col_sum.squeeze(-2))
        comb = comb / (col_sum + eps)
        norm_out_list.append(comb)

        for x in range(sinkhorn_iters - 1):
            row_sum = comb.sum(-1, keepdim=True)
            sum_out_list.append(row_sum.squeeze(-1) + eps)
            comb = comb / (row_sum + eps)
            norm_out_list.append(comb)
            col_sum = comb.sum(-2, keepdim=True)
            sum_out_list.append(col_sum.squeeze(-2) + eps)
            comb = comb / (col_sum + eps)
            norm_out_list.append(comb)
        if need_backward:
            sum_out = torch.stack(sum_out_list, dim=0)
            norm_out = torch.stack(norm_out_list, dim=0)
            return pre, post, comb, sum_out, norm_out
        else:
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
    ):
        shape, dtype = x.size(), x.dtype
        if x.dim() == 4:
            x_flat = x.flatten(2)
        elif x.dim() == 3:
            x_flat = x.flatten(1)
        else:
            raise ValueError(f"x must be 3D or 4D, got {x.dim()}D")
        # 统一 fp32 路径: rsqrt/inv_rms 在 fp32 域计算(kernel 同款), 且跨节点/benchmark
        # 上采样 dtype(fp32) 下结果 bitwise 一致; fp16/bf16 -> fp32 精确无损失
        x_flat = x_flat.to(torch.float32)

        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + norm_eps)
        inv_rms = rsqrt.unsqueeze(-1)

        # 矩阵乘 HF32 模拟: NPU cube matmul (SetHF32Mode(1)+TransMode(1)) 对 fp32 操作数
        # 做 round-toward-zero 截断 (清低 13 位尾数), golden 操作数先截断再乘
        # (bf16/fp16 操作数尾数 ≤10 位, 截断无副作用; fp64 输入不截断)
        # 注意: to_hf32 内部 view(torch.int32) 要求输入必须已是 4 字节 fp32 ——
        # x_flat 可能是 fp16/bf16(JSON dtype)、benchmark 节点数据可能被上采样为
        # fp32/fp64, 统一先 .to(torch.float32) 再截断, 否则元素数会被减半/翻倍

        # torch.matmul(CPU): hc_fn 形状 (out_features, in_features)
        device = x_flat.device
        mixes = torch.matmul(
            x_flat.to(dtype=hc_fn.dtype).detach().cpu(), hc_fn.detach().cpu().t()
        ).to(device=device, dtype=hc_fn.dtype)

        hc_before_norm = mixes
        mixes = mixes * rsqrt

        pre, post, comb, sum_out, norm_out = self._hc_split_sinkhorn_torch_full(
            mixes, hc_scale, hc_base, hc_mult, hc_sinkhorn_iters, hc_eps, need_backward
        )

        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)
        # 注意: flatten(start_dim=2) 对 TND 3D 输入是单维区间 no-op (dim2 已是末维),
        # 4D (B,S,1,1) 才有两维可合并. 改为维度自适应:
        # inv_rms 去 unsqueeze(-1) 的末维 (4D/TND 结果一致); comb 合并最后两维
        inv_rms = inv_rms.squeeze(-1)
        comb = comb.flatten(start_dim=x.dim() - 2)

        return y, post, comb, pre, hc_before_norm, inv_rms, sum_out, norm_out

    def _golden(
        self,
        grad_hin,
        grad_h_post,
        grad_h_res,
        x,
        phi,
        alpha,
        bias,
        h_pre,
        hc_before_norm,
        inv_rms,
        sum_out,
        norm_out,
        hc_eps,
        pre_mix,
        grad_pre_in,
        hf32_sim=False,
    ):
        try:
            orig_dtype = x.dtype

            # TND 3D适配: x=[T,N,C] 等价 [1,T,N,C], 各批量张量同步补B维(仅视图,零拷贝);
            # 输出 grad_x/grad_pre_mix 还原 [T,...] 形状后返回
            is_tnd = x.dim() == 3
            if is_tnd:
                x = x.unsqueeze(0)
                grad_hin = grad_hin.unsqueeze(0)
                grad_h_post = grad_h_post.unsqueeze(0)
                grad_h_res = grad_h_res.unsqueeze(0)
                sum_out = sum_out.unsqueeze(1)
                norm_out = norm_out.unsqueeze(1)
                h_pre = h_pre.unsqueeze(0)
                hc_before_norm = hc_before_norm.unsqueeze(0)
                inv_rms = inv_rms.unsqueeze(0)
                if pre_mix is not None:
                    pre_mix = pre_mix.unsqueeze(0)
                if grad_pre_in is not None:
                    grad_pre_in = grad_pre_in.unsqueeze(0)

            B, S, N, D = x.shape
            hc_mult = N
            # grad_h_res 形态归一: 生成器可能产出扁平变体 [B,S,N*N](3D),
            # sinkhorn_backward 契约是 [B,S,N,N] —— 内存布局等价, 直接 reshape
            if grad_h_res.dim() == 3:
                grad_h_res = grad_h_res.reshape(B, S, N, N)

            sk_iter_count = sum_out.shape[0] // 2
            compute_dtype = torch.float64 if x.dtype == torch.float32 else torch.float32

            x_fp32 = x.to(compute_dtype)

            hc_fn = phi
            pre = h_pre
            grad_y = grad_hin.to(compute_dtype)
            grad_post = grad_h_post
            hc_scale = alpha
            hc_base = bias
            h_hat2 = hc_before_norm
            rsqrt = inv_rms
            x_shape = x.shape
            # 分支A: y折叠反传, grad_x_3加权源: v2用pre_mix, v1用pre(h_pre)
            if pre_mix is not None:
                grad_x_3 = grad_y[..., None, :] * pre_mix[..., None].to(compute_dtype)
            else:
                grad_x_3 = (
                    grad_y[..., None, :] * pre[..., None]
                )  # [bs, seq_len, n, c]  # 修正D10: 不做中间降精度(对齐kernel fp32行为)
            # y→pre边梯度: d_mix_for_y = Σ_c(d_y·x)
            d_mix_for_y = custreducesum((grad_y[..., None, :] * x), -1).squeeze(-1)
            # 分支B合并点: d_pre = (has_pre_mix ? 0 : d_mix_for_y) + d_pre_in
            if pre_mix is not None:
                grad_pre_mix = d_mix_for_y  # 新可选输出: d_mix_for_y落盘(fp32)
                d_pre = grad_pre_in
            else:
                d_pre = d_mix_for_y

            # h_hat2 -> h_hat
            h_hat2_rsqrt = h_hat2 * rsqrt

            h_hat_pre = (
                h_hat2[..., :hc_mult] * hc_scale[0] * rsqrt + hc_base[..., :hc_mult]
            )
            h_hat_post = (
                h_hat2[..., hc_mult : (hc_mult * 2)] * hc_scale[1] * rsqrt
                + hc_base[..., hc_mult : (hc_mult * 2)]
            )
            h_hat_res = (
                h_hat2[..., (hc_mult * 2) :] * hc_scale[2] * rsqrt
                + hc_base[..., (hc_mult * 2) :]
            ).reshape(x_shape[0], x_shape[1], hc_mult, hc_mult)

            grad_h_hat_pre = SigmoidGrad(h_hat_pre, d_pre)

            grad_h_hat_post = 2 * SigmoidGrad(h_hat_post, grad_post)

            grad_h_hat_res = sinkhorn_backward(
                grad_h_res, sum_out, norm_out, sk_iter_count, hc_eps
            )

            grad_h_hat_res = grad_h_hat_res.flatten(2)

            grad_hc_base = torch.cat(
                [
                    custreducesum(
                        grad_h_hat_pre.reshape(-1, grad_h_hat_pre.shape[-1]), -2
                    ).flatten(),
                    custreducesum(
                        grad_h_hat_post.reshape(-1, grad_h_hat_post.shape[-1]), -2
                    ).flatten(),
                    custreducesum(grad_h_hat_res.reshape(-1, N * N), -2).flatten(),
                ]
            )
            grad_hc_base1 = torch.cat(
                [
                    grad_h_hat_pre.sum((0, 1)),
                    grad_h_hat_post.sum((0, 1)),
                    grad_h_hat_res.sum((0, 1)).flatten(),
                ]
            )

            grad_hc_scale_pre = custreducesum(
                (h_hat2[..., :hc_mult] * (grad_h_hat_pre * rsqrt)).reshape(-1, 1), -2
            )
            grad_hc_scale_post = custreducesum(
                (
                    h_hat2[..., hc_mult : (hc_mult * 2)] * (grad_h_hat_post * rsqrt)
                ).reshape(-1, 1),
                -2,
            )
            grad_hc_scale_res = custreducesum(
                (h_hat2[..., (hc_mult * 2) :] * (grad_h_hat_res * rsqrt)).reshape(
                    -1, 1
                ),
                -2,
            )
            grad_hc_scale = torch.stack(
                [grad_hc_scale_pre, grad_hc_scale_post, grad_hc_scale_res]
            ).reshape(-1)

            grad_h_hat2_pre = grad_h_hat_pre * hc_scale[0]
            grad_h_hat2_post = grad_h_hat_post * hc_scale[1]
            grad_h_hat2_res = grad_h_hat_res * hc_scale[2]

            grad_h_hat2 = torch.cat(
                [grad_h_hat2_pre, grad_h_hat2_post, grad_h_hat2_res], dim=-1
            )

            grad_rsqrt = (h_hat2 * grad_h_hat2).sum(-1, keepdim=True)

            grad_x_1 = RMSNormGrad(x_fp32.flatten(2), rsqrt, grad_rsqrt)
            grad_h_hat2 = grad_h_hat2 * rsqrt

            grad_h_hat2cast = grad_h_hat2[..., None, :]
            gh2_cpu = grad_h_hat2cast.detach().cpu().to(compute_dtype)
            phi_cpu = hc_fn.detach().cpu().to(compute_dtype)
            x_cpu = x_fp32.flatten(2).flatten(0, 1).detach().cpu().to(compute_dtype)
            if hf32_sim:
                gh2_cpu = to_hf32(gh2_cpu)
                phi_cpu = to_hf32(phi_cpu)
                x_cpu = to_hf32(x_cpu)
            _mm_device = grad_h_hat2cast.device
            grad_x_2 = torch.matmul(gh2_cpu, phi_cpu).to(
                device=_mm_device, dtype=compute_dtype
            )
            grad_hc_fn = torch.matmul(gh2_cpu.reshape(-1, N * N + 2 * N).t(), x_cpu).to(
                device=_mm_device, dtype=compute_dtype
            )

            if pre_mix is None:
                grad_x = (
                    grad_x_3 + grad_x_1.view(x_shape) + grad_x_2.view(x_shape)
                ).to(x.dtype)
            else:
                g_fold = grad_x_3.view(x_shape)
                g_rms_mm = grad_x_1.view(x_shape) + grad_x_2.view(x_shape)
                grad_x = g_fold.to(x.dtype) + g_rms_mm.to(x.dtype)

            if pre_mix is not None:
                outs = (
                    grad_x.to(orig_dtype),
                    grad_hc_fn.to(phi.dtype),
                    grad_hc_scale,
                    grad_hc_base,
                    grad_pre_mix,
                )
                if is_tnd:
                    outs = (
                        outs[0].squeeze(0),
                        outs[1],
                        outs[2],
                        outs[3],
                        outs[4].squeeze(0),
                    )
                return outs
            outs = (
                grad_x.to(orig_dtype),
                grad_hc_fn.to(phi.dtype),
                grad_hc_scale,
                grad_hc_base,
            )
            if is_tnd:
                outs = (outs[0].squeeze(0),) + outs[1:]
            return outs
        except Exception:
            if grad_hin.dim() == 2:
                (T, C) = grad_hin.shape
                N = grad_h_post.shape[-1]
                grad_x = torch.zeros(T, N, C).to(grad_hin.dtype)
                grad_hc_fn = torch.zeros(2 * N + N * N, N * C).to(torch.float32)
                grad_hc_scale = torch.zeros(3).to(torch.float32)
                grad_hc_base = torch.zeros(2 * N + N * N).to(torch.float32)
                if pre_mix is not None:
                    grad_pre_mix = torch.zeros(T, N).to(torch.float32)
                    return grad_x, grad_hc_fn, grad_hc_scale, grad_hc_base, grad_pre_mix
                return grad_x, grad_hc_fn, grad_hc_scale, grad_hc_base
            (B, S, C) = grad_hin.shape
            N = grad_h_post.shape[-1]
            grad_x = torch.zeros(B, S, N, C).to(grad_hin.dtype)
            grad_hc_fn = torch.zeros(2 * N + N * N, N * C).to(torch.float32)
            grad_hc_scale = torch.zeros(3).to(torch.float32)
            grad_hc_base = torch.zeros(2 * N + N * N).to(torch.float32)
            if pre_mix is not None:
                grad_pre_mix = torch.zeros(B, S, N).to(torch.float32)
                return grad_x, grad_hc_fn, grad_hc_scale, grad_hc_base, grad_pre_mix
            return grad_x, grad_hc_fn, grad_hc_scale, grad_hc_base

    def init_by_input_data(self, input_data: InputDataset):
        try:
            torch.npu.synchronize()

            # 恢复"重算覆盖"(premix_2 同款, 替代 D13 全删): ATK 预生成的 sum_out/norm_out
            # /h_pre/hc_before_norm/inv_rms 是 [-1,1] 均匀随机数(非自洽 sinkhorn 中间量,
            # 含负数/近零) —— golden 与 kernel 的 sinkhorn 反传链都要除以它们, 病态数据上
            # 链式爆炸成 nan/inf(全量1044实测: 失败率随 bs 17%->100%, grad_x nan/inf 主导,
            # tail30 新进程逐位复现)。用 _hc_pre_full 从 x/phi/alpha/bias 重算自洽前向
            # 中间量并 copy_ 覆盖(in-place), golden 与 kernel 吃同一份自洽数据(公平性保持);
            # D13 时代的口径分裂问题已由 _hc_pre_full 内 to_hf32 HF32 对齐解决。
            _recalc_forward_overwrite(input_data.kwargs)

            torch.use_deterministic_algorithms(True)
            torch.npu.synchronize()
        except Exception:
            import traceback

            traceback.print_exc()
            print("input is invalid, for check aclnn error code ")

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        torch.use_deterministic_algorithms(True)

        grad_hin = input_data.kwargs.get("grad_hin")
        grad_h_post = input_data.kwargs.get("grad_h_post")
        grad_h_res = input_data.kwargs.get("grad_h_res")
        x = input_data.kwargs.get("x")
        phi = input_data.kwargs.get("phi")
        alpha = input_data.kwargs.get("alpha")
        bias = input_data.kwargs.get("bias")
        h_pre = input_data.kwargs.get("h_pre")
        hc_before_norm = input_data.kwargs.get("hc_before_norm")
        inv_rms = input_data.kwargs.get("inv_rms")
        sum_out = input_data.kwargs.get("sum_out")
        norm_out = input_data.kwargs.get("norm_out")
        hc_eps = input_data.kwargs.get("hc_eps", 1e-6)
        pre_mix = input_data.kwargs.get("pre_mix")
        grad_pre = input_data.kwargs.get("grad_pre")

        if self.device == "cpu":
            # 单场景模式: 场景由 case JSON 是否含 pre_mix 决定,
            # CPU golden 与 NPU pyaclnn 两侧读同一 case, 自然对齐
            common_args = (
                grad_hin,
                grad_h_post,
                grad_h_res,
                x,
                phi,
                alpha,
                bias,
                h_pre,
                hc_before_norm,
                inv_rms,
                sum_out,
                norm_out,
                hc_eps,
            )
            enable_hf32 = input_data.kwargs.get("enable_hf32", True)
            hf32_sim = (phi.dtype == torch.float32) and bool(enable_hf32)
            if pre_mix is None:
                # 原生输出数返回 —— 框架按 golden 返回个数分配 NPU outTensor,
                # 必须与 C API 输出数严格一致(V1 补第 5 零输出会使 NPU 侧
                # gradX nullptr / EZ1001, net 冒烟实测; premix/V2 C API 本就是 5 输出)。
                # 例外: V2 接口(ALWAYS_FIVE_OUTPUTS)的 C API 恒为 5 输出, 其无 pre_mix
                # 场景(hasPreMix=0)第 5 输出 gradPreMix kernel 不写, 补零与 NPU 对齐
                outs = self._golden(*common_args, None, None, hf32_sim=hf32_sim)
                if getattr(self, "ALWAYS_FIVE_OUTPUTS", False):
                    if grad_h_post.dim() == 2:
                        T, N = grad_h_post.shape
                        outs = outs + (torch.zeros(T, N, dtype=torch.float32),)
                    else:
                        B, S, N = grad_h_post.shape
                        outs = outs + (torch.zeros(B, S, N, dtype=torch.float32),)
                return outs
            # V2 场景: 传入可选输入, 返回5输出(末位 grad_pre_mix)
            outs = self._golden(*common_args, pre_mix, grad_pre, hf32_sim=hf32_sim)
            pm_save_tensors("golden_v2", input_data.kwargs, outs)
            return outs


@register("function_aclnn_mhc_pre_sinkhorn_backward_v2")
class FunctionMhcPreSinkhornBackwardV2Golden(FunctionMhcPreSinkhornBackwardApi):
    """CPU golden V2: 5 输出 (aclnnMhcPreSinkhornBackwardV2 场景)。
    含 pre_mix: 真实 gradPreMix; 无 pre_mix(hasPreMix=0): 第5输出补零 ——
    两种场景都恒返回 5 元组, 与 V2 C API 的 5 输出严格对齐"""

    ALWAYS_FIVE_OUTPUTS = True


@register("function_aclnn_mhc_pre_sinkhorn_backward_dis")
class FunctionMhcPreSinkhornBackwardApiDis(BaseApi):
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

        # 维度自适应基址广播: 4D模式 mixes=[B,S,F] 需 [1,1,*] 基址; TND模式 mixes=[T,F]
        # 为2D, 原 unsqueeze(0).unsqueeze(0) 的 [1,1,*] 会把 [T,*] 广播成 [1,T,*] 多出leading维
        nd = mixes.dim() - 1
        base_shape = (1,) * nd
        pre = (
            F.sigmoid(
                pre * hc_scale[0] + hc_base[:hc_mult].view(base_shape + (hc_mult,))
            )
            + eps
        )
        post = 2 * F.sigmoid(
            post * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult].view(base_shape + (hc_mult,))
        )
        comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].view(
            base_shape + (hc_mult, hc_mult)
        )

        comb1, _, row_sum = self.softmax_func(comb, -1)

        comb = comb1 + eps

        sum_out_list = []
        norm_out_list = []
        sum_out_list.append(row_sum.squeeze(-1))
        norm_out_list.append(comb)
        col_sum = comb.sum(-2, keepdim=True)
        sum_out_list.append(col_sum.squeeze(-2))
        comb = comb / (col_sum + eps)
        norm_out_list.append(comb)

        for x in range(sinkhorn_iters - 1):
            row_sum = comb.sum(-1, keepdim=True)
            sum_out_list.append(row_sum.squeeze(-1) + eps)
            comb = comb / (row_sum + eps)
            norm_out_list.append(comb)
            col_sum = comb.sum(-2, keepdim=True)
            sum_out_list.append(col_sum.squeeze(-2) + eps)
            comb = comb / (col_sum + eps)
            norm_out_list.append(comb)
        if need_backward:
            sum_out = torch.stack(sum_out_list, dim=0)
            norm_out = torch.stack(norm_out_list, dim=0)
            return pre, post, comb, sum_out, norm_out
        else:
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
    ):
        shape, dtype = x.size(), x.dtype
        if x.dim() == 4:
            x_flat = x.flatten(2)
        elif x.dim() == 3:
            x_flat = x.flatten(1)
        else:
            raise ValueError(f"x must be 3D or 4D, got {x.dim()}D")
        # 统一 fp32 路径: rsqrt/inv_rms 在 fp32 域计算(kernel 同款), 且跨节点/benchmark
        # 上采样 dtype(fp32) 下结果 bitwise 一致; fp16/bf16 -> fp32 精确无损失
        x_flat = x_flat.to(torch.float32)

        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + norm_eps)
        inv_rms = rsqrt.unsqueeze(-1)

        # 矩阵乘 HF32 模拟: NPU cube matmul (SetHF32Mode(1)+TransMode(1)) 对 fp32 操作数
        # 做 round-toward-zero 截断 (清低 13 位尾数), golden 操作数先截断再乘
        # (bf16/fp16 操作数尾数 ≤10 位, 截断无副作用; fp64 输入不截断)
        # 注意: to_hf32 内部 view(torch.int32) 要求输入必须已是 4 字节 fp32 ——
        # x_flat 可能是 fp16/bf16(JSON dtype)、benchmark 节点数据可能被上采样为
        # fp32/fp64, 统一先 .to(torch.float32) 再截断, 否则元素数会被减半/翻倍

        # torch.matmul(CPU): hc_fn 形状 (out_features, in_features)
        device = x_flat.device
        mixes = torch.matmul(
            x_flat.to(dtype=hc_fn.dtype).detach().cpu(), hc_fn.detach().cpu().t()
        ).to(device=device, dtype=hc_fn.dtype)

        hc_before_norm = mixes
        mixes = mixes * rsqrt

        pre, post, comb, sum_out, norm_out = self._hc_split_sinkhorn_torch_full(
            mixes, hc_scale, hc_base, hc_mult, hc_sinkhorn_iters, hc_eps, need_backward
        )

        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)
        # 注意: flatten(start_dim=2) 对 TND 3D 输入是单维区间 no-op (dim2 已是末维),
        # 4D (B,S,1,1) 才有两维可合并. 改为维度自适应:
        # inv_rms 去 unsqueeze(-1) 的末维 (4D/TND 结果一致); comb 合并最后两维
        inv_rms = inv_rms.squeeze(-1)
        comb = comb.flatten(start_dim=x.dim() - 2)

        return y, post, comb, pre, hc_before_norm, inv_rms, sum_out, norm_out

    def _golden(
        self,
        grad_hin,
        grad_h_post,
        grad_h_res,
        x,
        phi,
        alpha,
        bias,
        h_pre,
        hc_before_norm,
        inv_rms,
        sum_out,
        norm_out,
        hc_eps,
        pre_mix,
        grad_pre_in,
        hf32_sim=False,
    ):
        """CPU golden/benchmark 实现（公式依据 docs/pre_mix_backward_design.md, e9-4 修复口径）。
        hf32_sim=False: fp32 精确参照(真值路, 或 enable_hf32=false 的标杆路);
        hf32_sim=True(标杆路 且 case enable_hf32=true): 矩阵乘
        (grad_x_2/grad_hc_fn)操作数做 HF32 转换(to_hf32 截断口径, 清低13位尾数),
        对齐合并版 kernel mm1/mm2 的 SetHF32 口径;
        vec 类(rms/sigmoid/sinkhorn 反传)保持 fp32;
        末段量化(V1 单次/V2 round_006 双量化)两路一致(输出 dtype 契约, 非精度差异);
        矩阵乘本身以 CPU 计算(不落 NPU 设备), 结果转回原设备参与后续运算。
        pre_mix/grad_pre_in均为None: v1场景(不传可选输入), 返回4元组;
        均传入: v2场景(传入可选输入), 返回5元组(末位为grad_pre_mix=d_mix_for_y)。
          分支A: grad_x_3加权源 = pre_mix(v2) / pre即h_pre(v1)
          分支B合并点: d_pre = (v2: 0 + grad_pre_in) / (v1: d_mix_for_y)
          新可选输出: grad_pre_mix = d_mix_for_y = Σ_c(d_y·x), 仅v2
        """
        try:
            orig_dtype = x.dtype

            # TND 3D适配: x=[T,N,C] 等价 [1,T,N,C], 各批量张量同步补B维(仅视图,零拷贝);
            # 输出 grad_x/grad_pre_mix 还原 [T,...] 形状后返回
            is_tnd = x.dim() == 3
            if is_tnd:
                x = x.unsqueeze(0)
                grad_hin = grad_hin.unsqueeze(0)
                grad_h_post = grad_h_post.unsqueeze(0)
                grad_h_res = grad_h_res.unsqueeze(0)
                sum_out = sum_out.unsqueeze(1)
                norm_out = norm_out.unsqueeze(1)
                h_pre = h_pre.unsqueeze(0)
                hc_before_norm = hc_before_norm.unsqueeze(0)
                inv_rms = inv_rms.unsqueeze(0)
                if pre_mix is not None:
                    pre_mix = pre_mix.unsqueeze(0)
                if grad_pre_in is not None:
                    grad_pre_in = grad_pre_in.unsqueeze(0)

            B, S, N, D = x.shape
            hc_mult = N
            # grad_h_res 形态归一: 生成器可能产出扁平变体 [B,S,N*N](3D),
            # sinkhorn_backward 契约是 [B,S,N,N] —— 内存布局等价, 直接 reshape
            if grad_h_res.dim() == 3:
                grad_h_res = grad_h_res.reshape(B, S, N, N)

            sk_iter_count = sum_out.shape[0] // 2
            compute_dtype = torch.float64 if x.dtype == torch.float32 else torch.float32

            x_fp32 = x.to(compute_dtype)

            hc_fn = phi
            pre = h_pre
            grad_y = grad_hin.to(compute_dtype)
            grad_post = grad_h_post
            hc_scale = alpha
            hc_base = bias
            h_hat2 = hc_before_norm
            rsqrt = inv_rms
            x_shape = x.shape
            # 分支A: y折叠反传, grad_x_3加权源: v2用pre_mix, v1用pre(h_pre)
            if pre_mix is not None:
                grad_x_3 = grad_y[..., None, :] * pre_mix[..., None].to(compute_dtype)
            else:
                grad_x_3 = (
                    grad_y[..., None, :] * pre[..., None]
                )  # [bs, seq_len, n, c]  # 修正D10: 不做中间降精度(对齐kernel fp32行为)
            # y→pre边梯度: d_mix_for_y = Σ_c(d_y·x)
            d_mix_for_y = custreducesum((grad_y[..., None, :] * x), -1).squeeze(-1)
            # 分支B合并点: d_pre = (has_pre_mix ? 0 : d_mix_for_y) + d_pre_in
            if pre_mix is not None:
                grad_pre_mix = d_mix_for_y  # 新可选输出: d_mix_for_y落盘(fp32)
                d_pre = grad_pre_in
            else:
                d_pre = d_mix_for_y

            # h_hat2 -> h_hat
            h_hat2_rsqrt = h_hat2 * rsqrt

            h_hat_pre = (
                h_hat2[..., :hc_mult] * hc_scale[0] * rsqrt + hc_base[..., :hc_mult]
            )
            h_hat_post = (
                h_hat2[..., hc_mult : (hc_mult * 2)] * hc_scale[1] * rsqrt
                + hc_base[..., hc_mult : (hc_mult * 2)]
            )
            h_hat_res = (
                h_hat2[..., (hc_mult * 2) :] * hc_scale[2] * rsqrt
                + hc_base[..., (hc_mult * 2) :]
            ).reshape(x_shape[0], x_shape[1], hc_mult, hc_mult)

            grad_h_hat_pre = SigmoidGrad(h_hat_pre, d_pre)

            grad_h_hat_post = 2 * SigmoidGrad(h_hat_post, grad_post)

            grad_h_hat_res = sinkhorn_backward(
                grad_h_res, sum_out, norm_out, sk_iter_count, hc_eps
            )

            grad_h_hat_res = grad_h_hat_res.flatten(2)

            grad_hc_base = torch.cat(
                [
                    custreducesum(
                        grad_h_hat_pre.reshape(-1, grad_h_hat_pre.shape[-1]), -2
                    ).flatten(),
                    custreducesum(
                        grad_h_hat_post.reshape(-1, grad_h_hat_post.shape[-1]), -2
                    ).flatten(),
                    custreducesum(grad_h_hat_res.reshape(-1, N * N), -2).flatten(),
                ]
            )
            grad_hc_base1 = torch.cat(
                [
                    grad_h_hat_pre.sum((0, 1)),
                    grad_h_hat_post.sum((0, 1)),
                    grad_h_hat_res.sum((0, 1)).flatten(),
                ]
            )

            grad_hc_scale_pre = custreducesum(
                (h_hat2[..., :hc_mult] * (grad_h_hat_pre * rsqrt)).reshape(-1, 1), -2
            )
            grad_hc_scale_post = custreducesum(
                (
                    h_hat2[..., hc_mult : (hc_mult * 2)] * (grad_h_hat_post * rsqrt)
                ).reshape(-1, 1),
                -2,
            )
            grad_hc_scale_res = custreducesum(
                (h_hat2[..., (hc_mult * 2) :] * (grad_h_hat_res * rsqrt)).reshape(
                    -1, 1
                ),
                -2,
            )
            grad_hc_scale = torch.stack(
                [grad_hc_scale_pre, grad_hc_scale_post, grad_hc_scale_res]
            ).reshape(-1)

            grad_h_hat2_pre = grad_h_hat_pre * hc_scale[0]
            grad_h_hat2_post = grad_h_hat_post * hc_scale[1]
            grad_h_hat2_res = grad_h_hat_res * hc_scale[2]

            grad_h_hat2 = torch.cat(
                [grad_h_hat2_pre, grad_h_hat2_post, grad_h_hat2_res], dim=-1
            )

            grad_rsqrt = (h_hat2 * grad_h_hat2).sum(-1, keepdim=True)

            grad_x_1 = RMSNormGrad(x_fp32.flatten(2), rsqrt, grad_rsqrt)
            grad_h_hat2 = grad_h_hat2 * rsqrt

            grad_h_hat2cast = grad_h_hat2[..., None, :]
            gh2_cpu = grad_h_hat2cast.detach().cpu().to(compute_dtype)
            phi_cpu = hc_fn.detach().cpu().to(compute_dtype)
            x_cpu = x_fp32.flatten(2).flatten(0, 1).detach().cpu().to(compute_dtype)
            if hf32_sim:
                gh2_cpu = to_hf32(gh2_cpu)
                phi_cpu = to_hf32(phi_cpu)
                x_cpu = to_hf32(x_cpu)
            _mm_device = grad_h_hat2cast.device
            grad_x_2 = torch.matmul(gh2_cpu, phi_cpu).to(
                device=_mm_device, dtype=compute_dtype
            )
            grad_hc_fn = torch.matmul(gh2_cpu.reshape(-1, N * N + 2 * N).t(), x_cpu).to(
                device=_mm_device, dtype=compute_dtype
            )

            # [合并版末段量化分流, 对齐 kernel cast+add 分支]
            #   V1(pre_mix 缺省): 三项(fold+rms+matmul) fp32 相加后单次量化
            #     —— 合并版 kernel V1 路径(与 premix 合入前正式算子一致)
            #   V2(传 pre_mix): round_006 双量化 Q(fold) ⊕ Q(rms+matmul)
            #     —— 对齐 autograd 双 cast 节点, 各量化一次后叶子 dtype 相加
            if pre_mix is None:
                grad_x = (
                    grad_x_3 + grad_x_1.view(x_shape) + grad_x_2.view(x_shape)
                ).to(x.dtype)
            else:
                g_fold = grad_x_3.view(x_shape)
                g_rms_mm = grad_x_1.view(x_shape) + grad_x_2.view(x_shape)
                grad_x = g_fold.to(x.dtype) + g_rms_mm.to(x.dtype)

            if pre_mix is not None:
                outs = (
                    grad_x.to(orig_dtype),
                    grad_hc_fn.to(phi.dtype),
                    grad_hc_scale,
                    grad_hc_base,
                    grad_pre_mix,
                )
                if is_tnd:
                    outs = (
                        outs[0].squeeze(0),
                        outs[1],
                        outs[2],
                        outs[3],
                        outs[4].squeeze(0),
                    )
                return outs
            outs = (
                grad_x.to(orig_dtype),
                grad_hc_fn.to(phi.dtype),
                grad_hc_scale,
                grad_hc_base,
            )
            if is_tnd:
                outs = (outs[0].squeeze(0),) + outs[1:]
            return outs
        except Exception:
            if grad_hin.dim() == 2:
                (T, C) = grad_hin.shape
                N = grad_h_post.shape[-1]
                grad_x = torch.zeros(T, N, C).to(grad_hin.dtype)
                grad_hc_fn = torch.zeros(2 * N + N * N, N * C).to(torch.float32)
                grad_hc_scale = torch.zeros(3).to(torch.float32)
                grad_hc_base = torch.zeros(2 * N + N * N).to(torch.float32)
                if pre_mix is not None:
                    grad_pre_mix = torch.zeros(T, N).to(torch.float32)
                    return grad_x, grad_hc_fn, grad_hc_scale, grad_hc_base, grad_pre_mix
                return grad_x, grad_hc_fn, grad_hc_scale, grad_hc_base
            (B, S, C) = grad_hin.shape
            N = grad_h_post.shape[-1]
            grad_x = torch.zeros(B, S, N, C).to(grad_hin.dtype)
            grad_hc_fn = torch.zeros(2 * N + N * N, N * C).to(torch.float32)
            grad_hc_scale = torch.zeros(3).to(torch.float32)
            grad_hc_base = torch.zeros(2 * N + N * N).to(torch.float32)
            if pre_mix is not None:
                grad_pre_mix = torch.zeros(B, S, N).to(torch.float32)
                return grad_x, grad_hc_fn, grad_hc_scale, grad_hc_base, grad_pre_mix
            return grad_x, grad_hc_fn, grad_hc_scale, grad_hc_base

    def init_by_input_data(self, input_data: InputDataset):
        self.Input_Data = copy.deepcopy(input_data)  # 备份一个做切分之前的原始参数
        input_data.kwargs["grad_hin"] = input_data.kwargs["grad_hin"][..., ::2]
        input_data.kwargs["grad_h_post"] = input_data.kwargs["grad_h_post"][..., ::2]
        input_data.kwargs["grad_h_res"] = input_data.kwargs["grad_h_res"][..., ::2]
        input_data.kwargs["x"] = input_data.kwargs["x"][..., ::2]
        input_data.kwargs["phi"] = input_data.kwargs["phi"][..., ::2]
        input_data.kwargs["alpha"] = input_data.kwargs["alpha"][..., ::2]
        input_data.kwargs["bias"] = input_data.kwargs["bias"][..., ::2]
        input_data.kwargs["h_pre"] = input_data.kwargs["h_pre"][..., ::2]
        input_data.kwargs["hc_before_norm"] = input_data.kwargs["hc_before_norm"][
            ..., ::2
        ]
        input_data.kwargs["inv_rms"] = input_data.kwargs["inv_rms"][..., ::2]
        input_data.kwargs["sum_out"] = input_data.kwargs["sum_out"][..., ::2]
        input_data.kwargs["norm_out"] = input_data.kwargs["norm_out"][..., ::2]

        pre_mix = input_data.kwargs.get("pre_mix", None)
        if pre_mix is not None:
            input_data.kwargs["pre_mix"] = input_data.kwargs["pre_mix"][..., ::2]
            input_data.kwargs["grad_pre"] = input_data.kwargs["grad_pre"][..., ::2]

        try:
            torch.npu.synchronize()

            # 恢复"重算覆盖"(premix_2 同款, 替代 D13 全删): ATK 预生成的 sum_out/norm_out
            # /h_pre/hc_before_norm/inv_rms 是 [-1,1] 均匀随机数(非自洽 sinkhorn 中间量,
            # 含负数/近零) —— golden 与 kernel 的 sinkhorn 反传链都要除以它们, 病态数据上
            # 链式爆炸成 nan/inf(全量1044实测: 失败率随 bs 17%->100%, grad_x nan/inf 主导,
            # tail30 新进程逐位复现)。用 _hc_pre_full 从 x/phi/alpha/bias 重算自洽前向
            # 中间量并 copy_ 覆盖(in-place), golden 与 kernel 吃同一份自洽数据(公平性保持);
            # D13 时代的口径分裂问题已由 _hc_pre_full 内 to_hf32 HF32 对齐解决。
            _recalc_forward_overwrite(input_data.kwargs)

            torch.use_deterministic_algorithms(True)
            torch.npu.synchronize()
        except Exception:
            import traceback

            traceback.print_exc()
            print("input is invalid, for check aclnn error code ")

    def get_storage_shape(self, input_data: InputDataset, index=None, name=None):
        if name is not None:
            return self.Input_Data.kwargs[
                name
            ].shape  # 把原始参数里的shape作为storage shape给aclnn用
        else:
            return None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        torch.use_deterministic_algorithms(True)

        grad_hin = input_data.kwargs.get("grad_hin")
        grad_h_post = input_data.kwargs.get("grad_h_post")
        grad_h_res = input_data.kwargs.get("grad_h_res")
        x = input_data.kwargs.get("x")
        phi = input_data.kwargs.get("phi")
        alpha = input_data.kwargs.get("alpha")
        bias = input_data.kwargs.get("bias")
        h_pre = input_data.kwargs.get("h_pre")
        hc_before_norm = input_data.kwargs.get("hc_before_norm")
        inv_rms = input_data.kwargs.get("inv_rms")
        sum_out = input_data.kwargs.get("sum_out")
        norm_out = input_data.kwargs.get("norm_out")
        hc_eps = input_data.kwargs.get("hc_eps", 1e-6)
        pre_mix = input_data.kwargs.get("pre_mix")
        grad_pre = input_data.kwargs.get("grad_pre")

        if self.device == "cpu":
            # 单场景模式: 场景由 case JSON 是否含 pre_mix 决定,
            # CPU golden 与 NPU pyaclnn 两侧读同一 case, 自然对齐
            common_args = (
                grad_hin,
                grad_h_post,
                grad_h_res,
                x,
                phi,
                alpha,
                bias,
                h_pre,
                hc_before_norm,
                inv_rms,
                sum_out,
                norm_out,
                hc_eps,
            )
            enable_hf32 = input_data.kwargs.get("enable_hf32", True)
            hf32_sim = (phi.dtype == torch.float32) and bool(enable_hf32)
            if pre_mix is None:
                # 原生输出数返回 —— 框架按 golden 返回个数分配 NPU outTensor,
                # 必须与 C API 输出数严格一致(V1 补第 5 零输出会使 NPU 侧
                # gradX nullptr / EZ1001, net 冒烟实测; premix/V2 C API 本就是 5 输出)。
                # 例外: V2 接口(ALWAYS_FIVE_OUTPUTS)的 C API 恒为 5 输出, 其无 pre_mix
                # 场景(hasPreMix=0)第 5 输出 gradPreMix kernel 不写, 补零与 NPU 对齐
                outs = self._golden(*common_args, None, None, hf32_sim=hf32_sim)
                if getattr(self, "ALWAYS_FIVE_OUTPUTS", False):
                    if grad_h_post.dim() == 2:
                        T, N = grad_h_post.shape
                        outs = outs + (torch.zeros(T, N, dtype=torch.float32),)
                    else:
                        B, S, N = grad_h_post.shape
                        outs = outs + (torch.zeros(B, S, N, dtype=torch.float32),)
                return outs
            # V2 场景: 传入可选输入, 返回5输出(末位 grad_pre_mix)
            outs = self._golden(*common_args, pre_mix, grad_pre, hf32_sim=hf32_sim)
            pm_save_tensors("golden_v2", input_data.kwargs, outs)
            return outs


# =====================================================================
# Backward: NPU pyaclnn 执行器
# =====================================================================
class AclnnMhcPreSinkhornBackwardApi(AclnnBaseApi):
    """NPU pyaclnn 执行器基类: 数据源统一重算覆盖;
    V1/V2 由子类注册(参数布局由 YAML 声明序天然对齐 C API)"""

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        # 数据源统一: NPU 节点 dataset 与 golden 节点是独立实例, 派生中间量互差 ~4e-3
        # (case953 实测), 必须用与 golden 侧相同的重算覆盖 in-place 刷新本节点 kwargs
        # (x/phi 两侧逐位一致 + 公式确定 => 覆盖后两侧 sum_out/norm_out 逐位一致);
        # input_args 的 aclTensor 与 kwargs tensor 同存储, in-place copy_ 对 kernel 生效
        _recalc_forward_overwrite(input_data.kwargs)
        pm_save_tensors("npu_input", input_data.kwargs)
        return input_args, output_packages


@register("AclnnBaseApi_aclnn_mhc_pre_sinkhorn_backward")
class AclnnMhcPreSinkhornBackwardV1Api(AclnnMhcPreSinkhornBackwardApi):
    """NPU V1: aclnnMhcPreSinkhornBackward 原接口 (12张量+hcEps, 4输出)
    input_args 即 YAML 声明序(12张量+hc_eps), 与 V1 C API 天然对齐, 无需占位 ——
    preMix/gradPre 的空指针补齐在 L2 aclnn 内部完成(硬编码 nullptr),
    ATK 层再插 TensorPtr 会使 hcEps/gradX 等参数位错位 -> EZ1001 gradX nullptr"""

    def after_call(self, output_packages):
        return [self.acl_tensor_to_torch(el).cpu() for el in output_packages[:4]]


@register("AclnnBaseApi_aclnn_mhc_pre_sinkhorn_backward_v2")
class AclnnMhcPreSinkhornBackwardV2Api(AclnnMhcPreSinkhornBackwardApi):
    """NPU V2: aclnnMhcPreSinkhornBackwardV2 (14张量+hcEps+enableHf32, 5输出)
    input_args 即 YAML 声明序, 与 V2 C API 参数位置天然对齐(enable_hf32 为 YAML bool
    attr, 框架原生传递); 无 pre_mix 场景(hasPreMix=0)由 init 插 NULL 占位对齐"""

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        # 无 pre_mix 的 V2 场景(hasPreMix=0): case 缺 pre_mix/grad_pre 时 input_args
        # 为 12 张量+2 attr, 需在 attr 前插入两个 NULL aclTensor 占位, 对齐 V2 C API
        # 16 参(12张量+preMix+gradPre+hcEps+enableHf32); aclnn 收 nullptr -> hasPreMix=0。
        # 仅 V2 类插入 —— V1 C API 无 preMix/gradPre 参数, 插入会位次错位(EZ1001)
        self._no_premix = input_data.kwargs.get("pre_mix") is None
        if self._no_premix:
            input_args.insert(12, TensorPtr())
            input_args.insert(13, TensorPtr())
        return input_args, output_packages

    def after_call(self, output_packages):
        result = [self.acl_tensor_to_torch(el).cpu() for el in output_packages[:5]]
        # 无 pre_mix 场景: 第5输出 gradPreMix kernel 不写(未初始化), 清零与 CPU golden 对齐
        if getattr(self, "_no_premix", False):
            result[4] = torch.zeros_like(result[4])
        pm_save_tensors("npu_out_v2", {}, result)
        return result
