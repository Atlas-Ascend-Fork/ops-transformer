# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK fixture hooks and independent references for the public GDNG API.

The API entry preserves production arguments, return values and exceptions.
Expected rejections remain real TTK errors and are audited from their records.
"""

import importlib.util
import logging

import numpy as np
import torch

if __package__:
    from . import flash_gdn_grad_ttk as ttk
    from . import flash_gdn_grad_ttk_golden as reference
else:
    import flash_gdn_grad_ttk as ttk
    import flash_gdn_grad_ttk_golden as reference

__spec__ = {"flash_gdn_grad_ttk.npu": "FlashGdnGradTestSpec"}


def _load_graph_operator():
    """只在图外准备 NPU 算子时加载安装包，避免 CPU 参考实现依赖 NPU。"""
    importlib.import_module("cann_ops_transformer")
    return ttk._load_operator()


def _reference_inputs(args, kwargs):
    """Map the public API to existing references without importing NPU kernels."""
    data = ttk._arguments(args, kwargs)
    module_spec = importlib.util.spec_from_file_location(
        "_gdng_reference_check", ttk._OPERATOR_ROOT / "op_dsl/flash_gdn_grad_check.py"
    )
    check = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(check)
    words = data["metadata"].detach().cpu().tolist()
    check.validate_metadata_words(words)
    batch = words[check.HEADER_BATCH]
    storage = words[check.HEADER_STORAGE_LENGTH]
    cu, used = data["cu_seqlens"], data["seqused"]
    if cu is None and data["layout"] == "TND":
        cu = torch.tensor([0, storage], dtype=torch.int32)
    if used is None and data["layout"] != "TND":
        used = torch.full((batch,), storage, dtype=torch.int32)
    return dict(
        q=data["q"],
        k=data["k"],
        v=data["v"],
        g=data["g"],
        beta=data["beta"],
        do=data["do"],
        dht=data["dht"],
        h0=data["initial_state"],
        a_log=data["A_log"],
        dt_bias=data["dt_bias"],
        layout=data["layout"],
        cu_seqlens=cu,
        seqused=used,
        scale=data["scale"],
        use_qk_l2norm_in_kernel=data["use_qk_l2norm_in_kernel"],
        use_gate_in_kernel=data["use_gate_in_kernel"],
        use_beta_sigmoid_in_kernel=data["use_beta_sigmoid_in_kernel"],
        allow_neg_eigval=data["allow_neg_eigval"],
        disable_recompute=data["disable_recompute"],
        q_rstd=data["q_rstd"],
        k_rstd=data["k_rstd"],
        inputs_normalized=True,
    )


def golden(*args, **kwargs):
    return reference.golden(**_reference_inputs(args, kwargs))


def _log_output_comparison(name, output, expected_golden):
    """Read-only diagnostic table; the verdict stays with native TTK."""
    if output is None or expected_golden is None:
        logging.info("[%s] output/golden missing", name)
        return
    actual, expected = np.asarray(output), np.asarray(expected_golden)
    if actual.shape != expected.shape:
        logging.info(
            "[%s] shape mismatch: %s vs %s", name, actual.shape, expected.shape
        )
        return
    if actual.size == 0:
        logging.info("[%s] empty output", name)
        return
    flat_actual = actual.reshape(-1).astype(np.float64)
    flat_expected = expected.reshape(-1).astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        errors = np.where(
            flat_actual == flat_expected, 0.0, np.abs(flat_actual - flat_expected)
        )
    finite = errors[np.isfinite(errors)]
    max_abs = float(finite.max()) if finite.size else float("nan")
    worst = np.argsort(np.nan_to_num(errors, nan=np.inf))[-5:][::-1]
    lines = [
        f"[{name}] elements={actual.size} max_finite_abs_diff={max_abs:.6e} "
        f"nonfinite_npu={int(np.count_nonzero(~np.isfinite(flat_actual)))} "
        f"nonfinite_golden={int(np.count_nonzero(~np.isfinite(flat_expected)))}",
        f"{'Index':>12} {'GoldenOut':>18} {'NpuOut':>18} {'AbsDiff':>18}",
    ]
    for index in worst:
        lines.append(
            f"{int(index):12d} {flat_expected[index]:18.9e} "
            f"{flat_actual[index]:18.9e} {errors[index]:18.9e}"
        )
    logging.info("\n%s", "\n".join(lines))


class FlashGdnGradAclGraph(torch.nn.Module):
    """TTK 框架图入口：图外准备调度，图内调用公开 Torch 算子完成计算。

    metadata 和序列长度保存在模块上，遵循 KDA 的框架图接入方式；
    它们不能被 npugraph_ex 当作普通数据输入克隆后丢失 Host 调度记录。
    数据同时传给构造和 forward；构造阶段通过同一 Torch 入口预热，
    不持有或固定数据输入，避免 Eager DSL 与 Torch 分派使用不同的编译缓存。
    """

    def __init__(
        self,
        q,
        k,
        v,
        g,
        beta,
        do,
        Akk,
        metadata,
        *,
        dht=None,
        Aqk=None,
        initial_state=None,
        chunk_states=None,
        w=None,
        u=None,
        v_new=None,
        g_cumsum=None,
        q_rstd=None,
        k_rstd=None,
        beta_sigmoid=None,
        A_log=None,
        dt_bias=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        seqused=None,
        scale=None,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        disable_recompute=False,
        strategy="auto",
        layout="TND",
    ):
        super().__init__()
        operator, build_metadata = _load_graph_operator()
        if cu_seqlens_cpu is not None:
            raise ValueError(
                "Parameter cu_seqlens_cpu must be None for the DSL implementation"
            )
        info = operator._metadata.metadata_host_info(metadata)
        batch = info.header[operator._metadata.HEADER_BATCH]
        if layout == "TND" and cu_seqlens is None:
            cu_seqlens = torch.tensor(
                [0, q.shape[0]],
                dtype=torch.int32,
                device=q.device,
            )
        head_axis = 2 if layout == "BSND" else 1
        length_axis = 0 if layout == "TND" else 1 if layout == "BSND" else 2
        prepared = build_metadata(
            batch,
            q.shape[head_axis],
            v.shape[head_axis],
            q.shape[length_axis],
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            layout=layout,
        )
        # 只重建同值原生快照；错误 metadata 不能被图模式准备悄悄替换。
        operator._check.validate_explicit_metadata_tensor(metadata, prepared, q.device)
        operator._check.validate_metadata_match(
            info,
            operator._metadata.metadata_host_info(prepared),
        )
        self.metadata = prepared
        self.cu_seqlens = cu_seqlens
        self.seqused = seqused
        self.attrs = dict(
            scale=scale,
            layout=layout,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            disable_recompute=disable_recompute,
        )
        # npugraph_ex 可能直接进入捕获，必须图外预热同一个注册算子；
        # TTK 的 DSL Eager 入口可能是另一模块实例，不能依赖它的编译缓存。
        with torch.no_grad():
            self.forward(
                q,
                k,
                v,
                g,
                beta,
                do,
                Akk,
                dht=dht,
                Aqk=Aqk,
                initial_state=initial_state,
                chunk_states=chunk_states,
                w=w,
                u=u,
                v_new=v_new,
                g_cumsum=g_cumsum,
                q_rstd=q_rstd,
                k_rstd=k_rstd,
                beta_sigmoid=beta_sigmoid,
                A_log=A_log,
                dt_bias=dt_bias,
            )

    @staticmethod
    def _graph_data(value):
        # 当前 npugraph_ex 的 foreach_copy 在空 Tensor 与非空 Tensor 混合时
        # 可能触发设备访存异常。空输入没有数值，只从描述重建，避免进入复制列表；
        # 保留 shape/dtype/device/stride，使原算子的入参校验和输出语义保持一致。
        if value is not None and value.numel() == 0:
            return torch.empty_strided(
                value.shape,
                value.stride(),
                dtype=value.dtype,
                device=value.device,
                requires_grad=value.requires_grad,
            )
        return value

    def forward(
        self,
        q,
        k,
        v,
        g,
        beta,
        do,
        Akk,
        *,
        dht=None,
        Aqk=None,
        initial_state=None,
        chunk_states=None,
        w=None,
        u=None,
        v_new=None,
        g_cumsum=None,
        q_rstd=None,
        k_rstd=None,
        beta_sigmoid=None,
        A_log=None,
        dt_bias=None,
    ):
        return torch.ops.cann_ops_transformer.flash_gdn_grad(
            self._graph_data(q),
            self._graph_data(k),
            self._graph_data(v),
            self._graph_data(g),
            self._graph_data(beta),
            self._graph_data(do),
            self._graph_data(Akk),
            self.metadata,
            dht=self._graph_data(dht),
            Aqk=self._graph_data(Aqk),
            initial_state=self._graph_data(initial_state),
            chunk_states=self._graph_data(chunk_states),
            w=self._graph_data(w),
            u=self._graph_data(u),
            v_new=self._graph_data(v_new),
            g_cumsum=self._graph_data(g_cumsum),
            q_rstd=self._graph_data(q_rstd),
            k_rstd=self._graph_data(k_rstd),
            beta_sigmoid=self._graph_data(beta_sigmoid),
            A_log=self._graph_data(A_log),
            dt_bias=self._graph_data(dt_bias),
            cu_seqlens=self.cu_seqlens,
            seqused=self.seqused,
            **self.attrs,
        )


class FlashGdnGradTestSpec:
    """Fixture and L2 rules; the API itself retains real production errors."""

    tolerance = {
        "bfloat16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
    }
    # 默认用 CPU 模拟分块反向，显式配置后使用设备端实现。
    third_party = {"torch": "flash_gdn_grad_ttk_fla.third_party"}
    customize_inputs = staticmethod(ttk._prepare_inputs)
    npu_preprocess = staticmethod(ttk._npu_preprocess)
    torch_graph = FlashGdnGradAclGraph
    golden = staticmethod(golden)

    def pre_compare(*outputs_and_goldens):
        total = len(outputs_and_goldens) // 2
        for index in range(total):
            _log_output_comparison(
                f"output[{index}]",
                outputs_and_goldens[index],
                outputs_and_goldens[total + index],
            )
