# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""GDNG Torch 接口测试。

CPU 用 FakeTensor 和 Meta 检查接口及图结构。另有 7 项需在 NPU 上执行：
1 项走完整 Torch 调用链，6 项覆盖三种布局的保存和重算模式，
检查图重放及更新输入后的结果是否与 Eager 一致。
"""

import importlib
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

try:
    import torch_npu
except (ImportError, RuntimeError):
    torch_npu = None


@pytest.fixture(scope="module")
def extension():
    return importlib.import_module(
        os.environ.get("GDN_TORCH_PACKAGE", "cann_ops_transformer")
    )


@pytest.fixture(scope="module")
def adapter(extension):
    return importlib.import_module(extension.flash_gdn_grad.__module__)


@pytest.fixture(scope="module")
def ttk_spec():
    """按需加载 TTK 的真实图入口，普通 Torch UT 不依赖 TTK。"""
    path = str(Path(__file__).resolve().parents[1] / "assets/impl")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("flash_gdn_grad_ttk_spec")


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["TND", "BNSD", "BSND"])
@pytest.mark.parametrize(
    "fused_gate,has_bias,gate_dtype",
    [
        (True, True, torch.bfloat16),
        (True, False, torch.bfloat16),
        (True, True, torch.float32),
        (True, False, torch.float32),
        (False, False, torch.float32),
    ],
)
@pytest.mark.parametrize(
    "fused_beta,beta_dtype",
    [(False, torch.float32), (True, torch.bfloat16), (True, torch.float32)],
)
def test_fake_backward_contract(
    extension,
    layout,
    fused_gate,
    has_bias,
    gate_dtype,
    fused_beta,
    beta_dtype,
    state_dtype,
):
    q_shape = {"TND": (65, 2, 128), "BNSD": (2, 2, 65, 128), "BSND": (2, 65, 2, 128)}[
        layout
    ]
    v_shape = {"TND": (65, 4, 128), "BNSD": (2, 4, 65, 128), "BSND": (2, 65, 4, 128)}[
        layout
    ]
    scalar_shape = (65, 4) if layout == "TND" else (2, 65, 4)
    matrix_shape = (4, 65, 64) if layout == "TND" else (2, 4, 65, 64)
    with FakeTensorMode():
        q = torch.empty(q_shape, dtype=torch.bfloat16)
        k = torch.empty_like(q)
        v = torch.empty(v_shape, dtype=torch.bfloat16)
        g = torch.empty(scalar_shape, dtype=gate_dtype)
        beta = torch.empty(scalar_shape, dtype=beta_dtype)
        do = torch.empty(
            v_shape if layout == "TND" else (2, 65, 4, 128), dtype=torch.bfloat16
        )
        state = torch.empty((2, 4, 128, 128), dtype=state_dtype)
        matrices = torch.empty(matrix_shape, dtype=torch.bfloat16)
        metadata = torch.empty((1760,), dtype=torch.int32)
        a_log = torch.empty((4,), dtype=torch.float32) if fused_gate else None
        bias = torch.empty((4,), dtype=torch.float32) if has_bias else None
        attrs = dict(
            A_log=a_log,
            dt_bias=bias,
            use_gate_in_kernel=fused_gate,
            layout=layout,
            use_beta_sigmoid_in_kernel=fused_beta,
            beta_sigmoid=(
                torch.empty(matrix_shape[:-1], dtype=torch.float32)
                if fused_beta
                else None
            ),
        )
        # S != Hv 时明确拒绝旧 BNSD do；dv 仍保持 v 的布局。
        if layout == "BNSD":
            with pytest.raises(
                (ValueError, RuntimeError), match="Input do must have shape.*BSND"
            ):
                extension.flash_gdn_grad(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    do.transpose(1, 2),
                    Akk=matrices,
                    metadata=metadata,
                    **attrs,
                )
        out = extension.flash_gdn_grad(
            q,
            k,
            v,
            g,
            beta,
            do,
            Akk=matrices,
            metadata=metadata,
            **attrs,
        )
        assert out[0].shape == q.shape and out[0].dtype == q.dtype
        assert out[1].shape == k.shape and out[1].dtype == k.dtype
        assert out[2].shape == v.shape and out[2].dtype == v.dtype
        assert out[3] is None
        assert out[4].shape == g.shape and out[4].dtype == g.dtype
        assert out[5].shape == beta.shape and out[5].dtype == beta.dtype
        assert (out[6] is not None) == fused_gate
        assert (out[7] is not None) == (fused_gate and has_bias)
        if fused_gate:
            assert out[6].shape == (4,) and out[6].dtype == torch.float32
            assert out[6].is_contiguous()
            if has_bias:
                assert out[7].shape == (4,) and out[7].is_contiguous()

        with_state = extension.flash_gdn_grad(
            q,
            k,
            v,
            g,
            beta,
            do,
            Akk=matrices,
            metadata=metadata,
            dht=state,
            initial_state=state,
            **attrs,
        )
        assert (
            with_state[3].shape == state.shape and with_state[3].dtype == torch.float32
        )
        # Meta 与真实 Host 共用状态约束；不能靠内部 FP32 提升接受混合 dtype。
        different = torch.float32 if state_dtype == torch.bfloat16 else torch.bfloat16
        with pytest.raises((ValueError, RuntimeError), match="same dtype"):
            extension.flash_gdn_grad(
                q,
                k,
                v,
                g,
                beta,
                do,
                Akk=matrices,
                metadata=metadata,
                dht=state.to(different),
                initial_state=state,
                **attrs,
            )
        with pytest.raises(
            (ValueError, RuntimeError),
            match="When use_qk_l2norm_in_kernel=False, omit q_rstd",
        ):
            extension.flash_gdn_grad(
                q,
                k,
                v,
                g,
                beta,
                do,
                Akk=matrices,
                metadata=metadata,
                q_rstd=torch.empty((1,), dtype=torch.int32),
                **attrs,
            )
        with pytest.raises(TypeError, match="metadata"):
            extension.flash_gdn_grad(q, k, v, g, beta, do, Akk=matrices, **attrs)
        with pytest.raises(TypeError, match="Akk"):
            extension.flash_gdn_grad(q, k, v, g, beta, do, metadata=metadata, **attrs)
        with pytest.raises((ValueError, RuntimeError), match="metadata"):
            extension.flash_gdn_grad(q, k, v, g, beta, do, matrices, None, **attrs)
        with pytest.raises((ValueError, RuntimeError), match="Akk"):
            extension.flash_gdn_grad(q, k, v, g, beta, do, None, metadata, **attrs)
        with pytest.raises(ValueError, match="Recompute mode"):
            extension.flash_gdn_grad(
                q,
                k,
                v,
                g,
                beta,
                do,
                Akk=matrices,
                metadata=metadata,
                Aqk=matrices,
                **attrs,
            )


@pytest.mark.parametrize(
    "dk,dv,axis", [(64, 128, "Dk"), (128, 64, "Dv"), (129, 128, "Dk"), (128, 129, "Dv")]
)
def test_fake_rejects_non_128(extension, dk, dv, axis):
    with FakeTensorMode():
        q = torch.empty(65, 1, dk, dtype=torch.bfloat16)
        v = torch.empty(65, 2, dv, dtype=torch.bfloat16)
        g = torch.empty(65, 2, dtype=torch.float32)
        matrix = torch.empty(2, 65, 64, dtype=torch.bfloat16)
        metadata = torch.empty(1760, dtype=torch.int32)
        with pytest.raises((ValueError, RuntimeError), match=f"{axis} must be 128"):
            extension.flash_gdn_grad(q, q, v, g, g, v, matrix, metadata)


def test_metadata_fake_without_lengths(extension):
    with FakeTensorMode():
        metadata = extension.flash_gdn_grad_metadata(2, 2, 4, 65, layout="BNSD")
        assert metadata.shape == (1760,)
        assert metadata.dtype == torch.int32


def test_metadata_meta_dispatch(extension):
    lengths = torch.empty((3,), dtype=torch.int32, device="meta")
    metadata = extension.flash_gdn_grad_metadata(2, 2, 4, 65, cu_seqlens=lengths)
    assert metadata.device.type == "meta"
    assert metadata.shape == (1760,)


def _npu_ready():
    if torch_npu is None:
        return False
    try:
        return torch.npu.is_available()
    except (AttributeError, RuntimeError):
        return False


def test_schema_and_dispatch_registered(extension):
    """Both schemas are registered, and Meta plus PrivateUse1 kernels exist."""
    grad = torch.ops.cann_ops_transformer.flash_gdn_grad.default
    meta = torch.ops.cann_ops_transformer.flash_gdn_grad_metadata.default
    assert grad is not None and meta is not None
    args = {arg.name: arg for arg in grad._schema.arguments}
    for name in ("Akk", "metadata"):
        assert not args[name].kwarg_only and not args[name].has_default_value()
        assert str(args[name].type) == "Tensor"
    for name in ("dht", "Aqk"):
        assert args[name].kwarg_only and args[name].has_default_value()
        assert args[name].default_value is None
        assert str(args[name].type) == "Optional[Tensor]"
    for name in (
        "cann_ops_transformer::flash_gdn_grad",
        "cann_ops_transformer::flash_gdn_grad_metadata",
    ):
        table = torch._C._dispatch_dump_table(name)
        assert "Meta" in table, f"Operator {name} has no Meta kernel"
    # The backward dispatches on PrivateUse1; the metadata op falls back to a catch-all.
    assert "PrivateUse1" in torch._C._dispatch_dump_table(
        "cann_ops_transformer::flash_gdn_grad"
    )


@pytest.mark.skipif(
    not _npu_ready(), reason="需要 NPU 验证 Torch 接口到反向 kernel 的完整调用"
)
def test_installed_package_end_to_end(extension):
    """End-to-end call through the installed package: metadata, dispatch, launcher, kernel."""
    device = "npu:0"
    length, n_qk, n_v, dim = 8, 1, 2, 128
    cu_seqlens = torch.tensor([0, length], dtype=torch.int32, device=device)
    metadata = extension.flash_gdn_grad_metadata(
        1,
        n_qk,
        n_v,
        length,
        cu_seqlens=cu_seqlens,
        headdim_qk=dim,
        headdim_v=dim,
        layout="TND",
    )
    assert metadata.dtype == torch.int32
    assert metadata.shape == (1760,)
    assert metadata.device.type == "npu"

    q = torch.randn(length, n_qk, dim, dtype=torch.bfloat16, device=device) * 0.1
    k = torch.randn_like(q)
    v = torch.randn(length, n_v, dim, dtype=torch.bfloat16, device=device) * 0.1
    g = torch.randn(length, n_v, dtype=torch.bfloat16, device=device) * 0.1
    beta = torch.rand(length, n_v, dtype=torch.float32, device=device)
    do = torch.randn_like(v) * 0.1
    dht = torch.zeros(1, n_v, dim, dim, dtype=torch.float32, device=device)
    initial_state = torch.zeros(1, n_v, dim, dim, dtype=torch.float32, device=device)
    Akk = torch.zeros(n_v, length, 64, dtype=torch.bfloat16, device=device)
    A_log = torch.full((n_v,), -3.0, dtype=torch.float32, device=device)
    dt_bias = torch.zeros(n_v, dtype=torch.float32, device=device)

    outputs = extension.flash_gdn_grad(
        q,
        k,
        v,
        g,
        beta,
        do,
        Akk=Akk,
        metadata=metadata,
        dht=dht,
        initial_state=initial_state,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        disable_recompute=False,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=False,
        layout="TND",
    )
    dq, dk, dv, dh0, dg, dbeta, da, dbias = outputs
    assert tuple(dq.shape) == (length, n_qk, dim)
    assert tuple(dk.shape) == (length, n_qk, dim)
    assert tuple(dv.shape) == (length, n_v, dim)
    assert tuple(dh0.shape) == (1, n_v, dim, dim)
    assert tuple(dg.shape) == (length, n_v) and dg.dtype == torch.bfloat16
    assert tuple(dbeta.shape) == (length, n_v) and dbeta.dtype == torch.float32
    assert da.shape == (n_v,) and da.dtype == torch.float32
    assert dbias.shape == (n_v,) and dbias.dtype == torch.float32
    for name, tensor in zip(
        ("dq", "dk", "dv", "dh0", "dg", "dbeta", "dA", "dBias"), outputs
    ):
        assert tensor is not None, f"Missing output {name}"
        assert torch.isfinite(tensor.float()).all(), f"Non-finite values in {name}"

    without_gate_or_state = extension.flash_gdn_grad(
        q,
        k,
        v,
        g.float(),
        beta.float().sigmoid(),
        do,
        Akk=Akk,
        metadata=metadata,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
    )
    assert without_gate_or_state[3] is None
    assert without_gate_or_state[6] is None
    assert without_gate_or_state[7] is None


@pytest.mark.parametrize("state_bf16", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_state_source_abi(adapter, state_bf16, recompute):
    """保存直接读 BF16 缓存，重算使用 FP32 缓存，dht 由调用方指定精度。"""
    operator = adapter._kernel_module("flash_gdn_grad")
    request = (
        operator._recompute_dynamic_compile_request
        if recompute
        else operator.backward_dynamic_compile_request
    )
    specs, _ = request(beta_fp32=True, staged=True, state_bf16=state_bf16)
    expected = operator.dtypes.bfloat16 if state_bf16 else operator.dtypes.float32
    if recompute:
        dht_source, state_source, initial, u = specs[-4:]
        assert (
            initial.dtype == operator.dtypes.float32
            and u.dtype == operator.dtypes.bfloat16
        )
        assert state_source.dtype == expected
    else:
        dht_source, state_source = specs[-1], specs[4]
        assert state_source.dtype == operator.dtypes.bfloat16
    assert specs[4].dtype == operator.dtypes.bfloat16
    persistent, _ = request(beta_fp32=True, staged=False, state_bf16=state_bf16)
    assert persistent[4].dtype == (
        operator.dtypes.float32 if recompute else operator.dtypes.bfloat16
    )
    assert dht_source.dtype == expected
    assert tuple(dht_source.shape[-2:]) == tuple(state_source.shape[-2:]) == (128, 128)
    assert specs[6].dtype == operator.dtypes.float32
    launcher = operator._RecomputeBackward if recompute else operator.FlashGDNGrad
    names = tuple(inspect.signature(launcher.run.fn).parameters)[1:]
    assert specs[names.index("stage_two_gm_dh0")].dtype == operator.dtypes.float32
    variants = list(operator._backward_variants())
    assert {variant[-1] for variant in variants} == {False, True}
    assert {variant[:-1] for variant in variants if variant[-1]} == {
        variant[:-1] for variant in variants if not variant[-1]
    }


def _small_graph_inputs(layout, saved, device, length=8):
    heads, dim = 2, 128
    qshape = {
        "TND": (length, 1, dim),
        "BSND": (1, length, 1, dim),
        "BNSD": (1, 1, length, dim),
    }[layout]
    vshape = {
        "TND": (length, heads, dim),
        "BSND": (1, length, heads, dim),
        "BNSD": (1, heads, length, dim),
    }[layout]
    prefix = (heads, length) if layout == "TND" else (1, heads, length)
    scalar_shape = (length, heads) if layout == "TND" else (1, length, heads)
    q = torch.zeros(qshape, dtype=torch.bfloat16, device=device)
    v = torch.randn(vshape, dtype=torch.bfloat16, device=device) * 0.1
    matrix = (
        torch.eye(64, dtype=torch.bfloat16, device=device)[:length]
        .expand(*prefix, 64)
        .clone()
    )
    data = dict(
        q=q,
        k=q.clone(),
        v=v,
        g=torch.full(scalar_shape, -0.01, device=device),
        beta=torch.full(scalar_shape, 0.5, device=device),
        do=torch.randn_like(v if layout != "BNSD" else v.transpose(1, 2)),
        Akk=matrix,
        metadata=torch.empty(1760, dtype=torch.int32, device=device),
        initial_state=torch.ones(1, heads, dim, dim, device=device),
        dht=torch.full((1, heads, dim, dim), 0.1, device=device),
        layout=layout,
        disable_recompute=saved,
        cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device=device)
        if layout == "TND"
        else None,
    )
    if saved:
        zero = torch.zeros((*prefix, dim), dtype=torch.bfloat16, device=device)
        values = (
            v.transpose(0, 1)
            if layout == "TND"
            else v.transpose(1, 2)
            if layout == "BSND"
            else v
        )
        chunks = (length + 63) // 64
        states = torch.zeros(
            (1 + chunks, heads, dim, dim)
            if layout == "TND"
            else (1, chunks, heads, dim, dim),
            dtype=torch.bfloat16,
            device=device,
        )
        if chunks:
            if layout == "TND":
                states[0] = 1
            else:
                states[:, 0] = 1
        data.update(
            Aqk=torch.zeros_like(matrix),
            chunk_states=states,
            w=zero,
            u=values * 0.5,
            v_new=values * 0.5,
            g_cumsum=(-0.01 * torch.arange(1, length + 1, device=device))
            .expand(prefix)
            .contiguous(),
        )
    return data


def _graph_arguments(cls, data):
    """与 TTK _split_params 的具名 forward 分流规则一致。"""
    init = {
        k: v for k, v in data.items() if k in inspect.signature(cls.__init__).parameters
    }
    forward = {
        k: v for k, v in data.items() if k in inspect.signature(cls.forward).parameters
    }
    return init, forward


@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("length", [0, 8])
def test_ttk_graph_contains_only_registered_op(
    adapter, ttk_spec, monkeypatch, layout, saved, length
):
    """CPU/Meta 校验完整 FX 图只有注册算子，不含 Host 流管理或图断开。"""
    cls = ttk_spec.FlashGdnGradAclGraph
    module = ttk_spec.ttk
    # 即使用 Meta 张量，Dynamo 检测到加速器后也会查询当前设备流。
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    data = _small_graph_inputs(layout, saved, "meta", length)
    check = adapter._kernel_module("flash_gdn_grad_check")
    header = [0] * check.HEADER_WORDS
    header[check.HEADER_BATCH] = 1
    header[check.HEADER_VALUE_HEADS] = 2
    header[check.HEADER_STORAGE_LENGTH] = length
    header[check.HEADER_CHUNK_COUNT] = 1
    header[check.HEADER_FLAGS] = 3 if layout == "TND" else 0
    info = SimpleNamespace(header=tuple(header))
    build = Mock(return_value=data["metadata"])
    fake = SimpleNamespace(
        _metadata=SimpleNamespace(
            HEADER_BATCH=check.HEADER_BATCH,
            HEADER_FLAGS=check.HEADER_FLAGS,
            metadata_host_info=lambda t: info,
        ),
        _check=check,
    )
    monkeypatch.setattr(module, "_load_operator", lambda: (fake, build))
    init, forward = _graph_arguments(cls, data)
    model = cls(**init)
    graphs = []

    def backend(gm, inputs):
        # 空输入只能提供描述守卫，不能再进入框架的批量复制列表。
        assert all(not isinstance(t, torch.Tensor) or t.numel() > 0 for t in inputs)
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    actual = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)(
        **forward
    )
    assert len(graphs) == 1 and len(actual) == 8
    calls = [n for n in graphs[0].graph.nodes if n.op == "call_function"]
    assert (
        sum("cann_ops_transformer.flash_gdn_grad" in str(n.target) for n in calls) == 1
    )
    assert all("stream" not in str(n.target) for n in calls)
    build.assert_called_once()
    assert model.metadata is data["metadata"]
    assert "metadata" not in forward and "cu_seqlens" not in forward
    assert actual[0].shape == data["q"].shape and actual[2].shape == data["v"].shape
    torch._dynamo.reset()


@pytest.mark.parametrize("bad_kind", ["dtype", "shape", "stride"])
def test_ttk_graph_rejects_invalid_metadata(adapter, ttk_spec, monkeypatch, bad_kind):
    """图外准备不能把非法输入 metadata 替换成合法快照后放行。"""
    cls = ttk_spec.FlashGdnGradAclGraph
    data = _small_graph_inputs("TND", False, "meta")
    prepared = data["metadata"]
    if bad_kind == "dtype":
        data["metadata"] = prepared.to(torch.float32)
    elif bad_kind == "shape":
        data["metadata"] = torch.empty(1761, dtype=torch.int32, device="meta")
    else:
        data["metadata"] = torch.empty(3520, dtype=torch.int32, device="meta")[::2]
    check = adapter._kernel_module("flash_gdn_grad_check")
    header = [0] * check.HEADER_WORDS
    header[check.HEADER_BATCH] = 1
    header[check.HEADER_VALUE_HEADS] = 2
    header[check.HEADER_STORAGE_LENGTH] = 8
    header[check.HEADER_CHUNK_COUNT] = 1
    header[check.HEADER_FLAGS] = 3
    info = SimpleNamespace(header=tuple(header))
    fake = SimpleNamespace(
        _metadata=SimpleNamespace(
            HEADER_BATCH=check.HEADER_BATCH,
            HEADER_FLAGS=check.HEADER_FLAGS,
            metadata_host_info=lambda t: info,
        ),
        _check=check,
    )
    module = ttk_spec.ttk
    monkeypatch.setattr(
        module, "_load_operator", lambda: (fake, Mock(return_value=prepared))
    )
    init, _ = _graph_arguments(cls, data)
    expected = {
        "dtype": "Input metadata must be int32, got torch.float32",
        "shape": "Input metadata must have shape (1760,), got (1761,)",
        "stride": "Input metadata must be contiguous, got stride (2,)",
    }
    with pytest.raises(ValueError) as error:
        cls(**init)
    assert str(error.value) == expected[bad_kind]


@pytest.mark.skipif(
    not _npu_ready(), reason="需要 NPU 验证图重放及更新输入后的结果与 Eager 一致"
)
@pytest.mark.parametrize("layout", ["TND", "BSND", "BNSD"])
@pytest.mark.parametrize("saved", [False, True])
def test_npugraph_ex_backward(extension, adapter, ttk_spec, layout, saved):
    """框架入口真机回归：完整图、重放和更新输入，与 Eager 逐输出比较。"""
    cls = ttk_spec.FlashGdnGradAclGraph
    data = _small_graph_inputs(layout, saved, "npu:0")
    # 提供有效输入快照；图构造仍会核对并生成它持有的原生 metadata。
    data["metadata"] = extension.flash_gdn_grad_metadata(
        1, 1, 2, 8, cu_seqlens=data["cu_seqlens"], layout=layout
    )
    native = adapter._kernel_module("flash_gdn_grad")
    if layout == "TND":
        native._clear_backward_program_cache()
        native._clear_recompute_program_cache()
    init, forward = _graph_arguments(cls, data)
    model = cls(**init)
    assert native._BACKWARD_PROGRAMS if saved else native._RECOMPUTE_PROGRAMS
    with torch.no_grad():
        expected = tuple(None if t is None else t.clone() for t in model(**forward))
        torch.npu.synchronize()
        compiled = torch.compile(
            model, backend="npugraph_ex", fullgraph=True, dynamic=False
        )
        actual = compiled(**forward)
        torch.npu.synchronize()

        def compare():
            for a, b in zip(actual, expected):
                if b is None:
                    assert a is None
                else:
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

        compare()
        for _ in range(10):
            actual = compiled(**forward)
        torch.npu.synchronize()
        compare()
        forward["do"].mul_(0.5)
        expected = tuple(None if t is None else t.clone() for t in model(**forward))
        actual = compiled(**forward)
        torch.npu.synchronize()
        compare()
    del compiled, model
    torch._dynamo.reset()
