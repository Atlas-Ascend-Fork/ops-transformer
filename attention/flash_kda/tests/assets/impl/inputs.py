# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unified KDA input generation and invalid-input fixtures for arch35/arch92."""

import json
import math
import re

import torch

from .arch_config import arch_profile, architecture, get_ttk_switches

INPUT_DISTRIBUTIONS = ("uniform", "normal")
BACKWARD_METADATA_WORDS = 1760


def expect_error(kwargs):
    """Return True when the CSV marks the testcase as an expected-error case."""
    value = kwargs.get("expect_error", False)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _expect_error_bounds(input_ranges, slot_index):
    if not isinstance(input_ranges, (tuple, list)) or len(input_ranges) <= slot_index:
        return None
    bounds = input_ranges[slot_index]
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        return None
    low, high = bounds
    if low is None and high is None:
        return None
    if low is not None and high is not None and low > high:
        low, high = high, low
    return low, high


def _values_within_bounds(values, bounds):
    if bounds is None:
        return True
    low, high = bounds
    for item in values:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            return False
        if low is not None and item < low:
            return False
        if high is not None and item > high:
            return False
    return True


def _apply_expect_error_length_values(cu_seqlens, seqused, kwargs):
    """Apply explicit CSV length values to matching 1D length tensors for expect_error cases.

    Preserves malformed shapes, ranks, dtypes, non-contiguity, None slots, and
    range-injected length errors (when ``input_ranges`` excludes ``*_value``).
    """
    input_ranges = kwargs.get("input_ranges")
    for slot_index, tensor, key in (
        (9, cu_seqlens, "cu_seqlens_value"),
        (10, seqused, "seqused_value"),
    ):
        values = kwargs.get(key)
        if not isinstance(values, (tuple, list)) or not isinstance(
            tensor, torch.Tensor
        ):
            continue
        if tensor.ndim != 1 or tensor.numel() != len(values):
            continue
        bounds = _expect_error_bounds(input_ranges, slot_index)
        if not _values_within_bounds(values, bounds):
            continue
        filled = torch.tensor(values, dtype=tensor.dtype, device=tensor.device)
        if tensor.is_inference() and not torch.is_inference_mode_enabled():
            with torch.inference_mode(True):
                tensor.copy_(filled)
        else:
            tensor.copy_(filled)


def _resolve_seed(attributes):
    switches = get_ttk_switches()
    cli_seed = getattr(switches, "random_seed", None) if switches is not None else None
    if cli_seed is not None:
        return int(cli_seed)
    return int(attributes.get("seed", 101))


def _resolve_input_dist(attributes):
    switches = get_ttk_switches()
    cli_dist = (
        getattr(switches, "input_distribution", None) if switches is not None else None
    )
    raw = cli_dist if cli_dist is not None else attributes.get("input_dist", "uniform")
    dist = str(raw).strip().lower()
    if dist not in INPUT_DISTRIBUTIONS:
        raise ValueError(
            f"FlashKDA: unsupported input_dist {raw!r}; expected one of {INPUT_DISTRIBUTIONS}"
        )
    return dist


def _capacity(config, cores):
    batch, length, heads = (config[k] for k in ("batch_size", "seqlens", "nheads_v"))
    chunks = (length + 63) // 64
    entries = chunks + batch - 1 if config["layout"] == "TND" else batch * chunks
    return max(12 + (15 + 4 * cores) * entries, 11 + cores + 6 * batch * heads + batch)


def fwd_capacity(config, arch=None):
    """Forward-only native metadata capacity for the active architecture."""
    return _capacity(config, arch_profile(arch)[2])


def capacity(config, arch=None):
    """Public metadata capacity for the active architecture (includes backward suffix when enable_grad=True)."""
    extra = (
        BACKWARD_METADATA_WORDS
        if config.get("enable_grad", not config["inference"])
        else 0
    )
    return fwd_capacity(config, arch=arch) + extra


def transport_capacity(config):
    """CSV transport reserves the 64-core upper bound on both architectures."""
    extra = (
        BACKWARD_METADATA_WORDS
        if config.get("enable_grad", not config["inference"])
        else 0
    )
    return _capacity(config, 64) + extra


def is_placeholder_metadata(value):
    """Return True when metadata is absent or an unpopulated zero placeholder."""
    if value is None:
        return True
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.int32
        or value.ndim != 1
    ):
        return False
    if value.numel() == 0 or getattr(value, "is_meta", False):
        return True
    return not bool(torch.any(value != 0).item())


def validate_metadata(value, arch=None):
    """Validate metadata header against the active architecture ABI when populated."""
    if is_placeholder_metadata(value):
        return
    if value.dtype != torch.int32 or value.ndim != 1 or value.numel() < 11:
        raise ValueError("metadata must be an INT32 ABI header")
    selected = arch or architecture(metadata=value)
    expected = arch_profile(selected)[:2]
    if tuple(value[:2].tolist()) != expected:
        raise ValueError(f"{selected} metadata ABI mismatch")


INPUT_NAMES = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "metadata",
    "initial_state",
    "A_log",
    "dt_bias",
    "cu_seqlens",
    "seqused",
)
OPERATOR_DEFAULTS = {
    "use_qk_l2norm_in_kernel": True,
    "use_gate_in_kernel": True,
    "use_beta_sigmoid_in_kernel": True,
    "allow_neg_eigval": False,
    "disable_recompute": False,
    "output_final_state": False,
    "return_intermediate_states": False,
    "scale": 128 ** (-0.5),
    "lower_bound": None,
    "cu_seqlens_cpu": None,
}


def _resolve_int_attr(attributes, name, default):
    raw = attributes.get(name)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(f"{name} must be an int, got {type(raw).__name__}")
    return raw


def _lengths_from_cu_seqlens(cu_seqlens_value):
    cu = [int(x) for x in cu_seqlens_value]
    if len(cu) < 2 or cu[0] != 0 or any(b < a for a, b in zip(cu, cu[1:])):
        raise ValueError(f"invalid cu_seqlens_value: {cu_seqlens_value!r}")
    return [b - a for a, b in zip(cu, cu[1:])]


def _derive_tnd_batch(state, cu_seqlens, attributes):
    if state is not None:
        return int(state.shape[0])
    if cu_seqlens is not None:
        return int(cu_seqlens.shape[0]) - 1
    cu_val = attributes.get("cu_seqlens_value")
    if cu_val is not None:
        return len(cu_val) - 1
    valid_lengths = attributes.get("valid_lengths")
    if valid_lengths is not None:
        return len(valid_lengths)
    raise ValueError(
        "cannot derive TND batch_size when initial_state and cu_seqlens are None"
    )


def configuration(inputs, attributes):
    """Use TTK's supplied tensors/attributes; never reopen a CSV or inspect its ID."""
    q, _, v, g, beta, _, state = inputs[:7]
    cu_seqlens = inputs[9] if len(inputs) > 9 else None
    dt_bias = inputs[8] if len(inputs) > 8 else None
    layout = attributes.get("layout", "TND")
    packed = layout == "TND"
    if attributes.get("batch_size") is not None:
        batch = _resolve_int_attr(attributes, "batch_size", None)
    else:
        batch = (
            _derive_tnd_batch(state, cu_seqlens, attributes)
            if packed
            else int(q.shape[0])
        )
    length = _resolve_int_attr(
        attributes,
        "seqlens",
        int(q.shape[0] if packed else q.shape[2 if layout == "BNSD" else 1]),
    )
    head_axis = 1 if layout in ("BNSD", "TND") else 2
    nheads_qk = _resolve_int_attr(attributes, "nheads_qk", int(q.shape[head_axis]))
    nheads_v = _resolve_int_attr(attributes, "nheads_v", int(v.shape[head_axis]))
    headdim_qk = _resolve_int_attr(attributes, "headdim_qk", int(q.shape[-1]))
    headdim_v = _resolve_int_attr(attributes, "headdim_v", int(v.shape[-1]))
    test = json.loads(attributes.get("test_config", "{}"))
    kind = test.get("kind", "accuracy")
    omitted = set(filter(None, attributes.get("omitted_attributes", "").split(",")))
    operator = {
        key: attributes.get(key, default)
        for key, default in OPERATOR_DEFAULTS.items()
        if key not in omitted
    }
    raw_cu = attributes.get("cu_seqlens_value")
    raw_seqused = attributes.get("seqused_value")
    raw_valid = attributes.get("valid_lengths")
    # 以实际输入槽判断 None，不能把“未指定生成值”误当作省略张量。
    seqused_none = not packed and inputs[10] is None
    if seqused_none:
        if raw_seqused is not None:
            raise ValueError("seqused=None conflicts with seqused_value")
        valid_lengths = [length] * batch if raw_valid is None else list(raw_valid)
        if valid_lengths != [length] * batch:
            raise ValueError("seqused=None requires full storage lengths for BNSD/BSND")
    elif packed:
        # 显式给出接口参数 cu_seqlens_value 时直接生效，自造字段 valid_lengths 失效。
        if raw_cu is not None:
            valid_lengths = _lengths_from_cu_seqlens(raw_cu)
        elif raw_valid is not None:
            valid_lengths = list(raw_valid)
        else:
            valid_lengths = [length] * batch
    else:
        # 显式给出接口参数 seqused_value 时直接生效，自造字段 valid_lengths 失效。
        if raw_seqused is not None:
            valid_lengths = [int(x) for x in raw_seqused]
        elif raw_cu is not None:
            valid_lengths = _lengths_from_cu_seqlens(raw_cu)
        elif raw_valid is not None:
            valid_lengths = list(raw_valid)
        else:
            valid_lengths = [length] * batch
    inference = bool(attributes.get("inference", False))
    raw_enable_grad = attributes.get("enable_grad")
    enable_grad = (not inference) if raw_enable_grad is None else raw_enable_grad
    c = dict(
        id=attributes.get("testcase_name", ""),
        layout=layout,
        omit_layout="layout" in omitted,
        omit_seqused="seqused" in omitted,
        seqused_none=seqused_none,
        batch_size=batch,
        nheads_qk=nheads_qk,
        nheads_v=nheads_v,
        seqlens=length,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        g_dtype=str(g.dtype).removeprefix("torch."),
        beta_dtype=str(beta.dtype).removeprefix("torch."),
        kwargs=operator,
        inference=inference,
        enable_grad=enable_grad,
        no_grad=attributes.get("no_grad", False),
        requires_grad=any(
            getattr(t, "requires_grad", False) for t in (*inputs[:5], *inputs[6:9])
        ),
        initial_state_mode=attributes.get("initial_state_mode", "none"),
        dt_bias_mode=attributes.get("dt_bias_mode", "none"),
        dt_bias_flat=(
            dt_bias.dim() == 1
            if dt_bias is not None
            else bool(attributes.get("dt_bias_flat", False))
        ),
        seed=_resolve_seed(attributes),
        distribution=attributes.get("distribution", 1.0),
        input_dist=_resolve_input_dist(attributes),
        cu_seqlens_value=raw_cu,
        seqused_value=raw_seqused,
        valid_lengths=valid_lengths,
        test=test,
        suite=(
            "whitebox"
            if kind
            in (
                "sizes",
                "capacity",
                "length_contents",
                "producer_result",
                "runtime_error",
                "buffer",
                "out_stride",
            )
            else kind
        ),
        pending=test.get("pending"),
        ignored=test.get("ignored", {}),
    )
    for key in ("raw_g", "tail"):
        if attributes.get(key) is not None:
            c[key] = attributes[key]
    return c


def effective(c):
    return dict(OPERATOR_DEFAULTS, **c["kwargs"])


def chunk_states_enabled(c):
    # Golden runs under no_grad, so use the caller's input and mode flags.
    f = effective(c)
    if not c["inference"] and not c.get("no_grad") and c.get("requires_grad"):
        return f["disable_recompute"]
    return f["return_intermediate_states"]


def to_layout(x, layout, lengths):
    if layout == "TND":
        return torch.cat(
            [x[b, :, :n].transpose(0, 1) for b, n in enumerate(lengths)], 0
        ).contiguous()
    if layout == "BSND":
        return x.transpose(1, 2).contiguous()
    return x.contiguous()


def sequences(x, c, *, norm=False):
    """Slice only lengths recorded in the test recipe; never read device length tensors."""
    if c["layout"] == "TND":
        pos = 0
        for n in c["valid_lengths"]:
            yield x[pos : pos + n].transpose(0, 1).unsqueeze(0)
            pos += n
    else:
        y = x if norm or c["layout"] == "BNSD" else x.transpose(1, 2)
        for b, n in enumerate(c["valid_lengths"]):
            yield y[b : b + 1, :, :n]


def materialize_optional_inputs(inputs, c, *, arch=None):
    """Fill None optional tensor slots with canonical zero/default CPU tensors."""
    out = list(inputs)
    b, nv = c["batch_size"], c["nheads_v"]
    dqk = c.get("headdim_qk", 128)
    dv = c.get("headdim_v", 128)
    lengths = c["valid_lengths"]
    if out[5] is None:
        out[5] = _offline_metadata(c, arch=arch)
    if out[6] is None:
        out[6] = torch.zeros((b, nv, dqk, dv), dtype=torch.float32)
    if out[7] is None:
        out[7] = torch.linspace(-0.25, 0.25, nv, dtype=torch.float32)
    if out[8] is None:
        bias = torch.zeros((nv, dv), dtype=torch.float32)
        out[8] = bias.reshape(-1) if c.get("dt_bias_flat", False) else bias
    if out[9] is None:
        cu = c["cu_seqlens_value"] or [0] + list(
            torch.tensor(lengths).cumsum(0).tolist()
        )
        out[9] = torch.tensor(cu, dtype=torch.int32)
    if out[10] is None and not c.get("seqused_none", False):
        used = c["seqused_value"] or lengths
        out[10] = torch.tensor(used, dtype=torch.int32)
    return out


def _offline_metadata(c, arch=None):
    words = encode_metadata(*metadata_baseline(c, arch_profile(arch)[2], arch=arch))
    size = max(capacity(c, arch=arch), len(words))
    md = torch.zeros(size, dtype=torch.int32)
    md[: len(words)] = torch.tensor(words, dtype=torch.int32)
    return md


def make(c, input_ranges=(), *, include_metadata=True, arch=None):
    ranges = dict(zip(INPUT_NAMES, input_ranges or ()))
    b, nq, nv = c["batch_size"], c["nheads_qk"], c["nheads_v"]
    lengths = c["valid_lengths"]
    s = max(lengths) if c["layout"] == "TND" else c["seqlens"]
    gen = torch.Generator().manual_seed(c["seed"])
    input_dist = str(c.get("input_dist", "uniform")).strip().lower()
    if input_dist not in INPUT_DISTRIBUTIONS:
        raise ValueError(
            f"FlashKDA: unsupported input_dist {input_dist!r}; expected one of {INPUT_DISTRIBUTIONS}"
        )

    def _has_nonfinite_range(name):
        bounds = ranges.get(name)
        if bounds is None or None in bounds:
            return False
        return any(not math.isfinite(float(v)) for v in bounds)

    def _draw_special_or_const(shape, low, high):
        low_f, high_f = float(low), float(high)
        if math.isnan(low_f) or math.isnan(high_f):
            return torch.full(shape, float("nan"), dtype=torch.float32)
        if not math.isfinite(low_f) or not math.isfinite(high_f):
            val = low_f if not math.isfinite(low_f) else high_f
            return torch.full(shape, val, dtype=torch.float32)
        if low_f == high_f:
            return torch.full(shape, low_f, dtype=torch.float32)
        return None

    def _draw_normal(shape, low, high):
        special = _draw_special_or_const(shape, low, high)
        if special is not None:
            return special
        low_f, high_f = float(low), float(high)
        if low_f > high_f:
            low_f, high_f = high_f, low_f
        mean = (low_f + high_f) / 2.0
        sigma = (high_f - mean) / 3.0
        return (
            torch.empty(shape, dtype=torch.float32)
            .normal_(mean, sigma, generator=gen)
            .clamp_(low_f, high_f)
        )

    def sample(name, shape, default):
        bounds = ranges.get(name)
        if bounds is not None and None not in bounds:
            special = _draw_special_or_const(shape, *bounds)
            if special is not None:
                return special
            if input_dist == "normal":
                return _draw_normal(shape, *bounds)
            low_f, high_f = float(bounds[0]), float(bounds[1])
            if low_f > high_f:
                low_f, high_f = high_f, low_f
            return torch.empty(shape, dtype=torch.float32).uniform_(
                low_f, high_f, generator=gen
            )
        return default(shape)

    def rand(shape):
        if input_dist == "normal":
            scale = abs(float(c["distribution"]))
            return _draw_normal(shape, -scale, scale)
        return (torch.rand(shape, generator=gen) * 2 - 1) * c["distribution"]

    def small_rand(shape):
        if input_dist == "normal":
            return _draw_normal(shape, -0.1, 0.1)
        return torch.rand(shape, generator=gen) * 0.2 - 0.1

    dqk = c.get("headdim_qk", 128)
    dv = c.get("headdim_v", 128)
    q, k = [sample(name, (b, nq, s, dqk), rand).bfloat16() for name in ("q", "k")]
    v = sample("v", (b, nv, s, dv), rand).bfloat16()
    g = sample("g", (b, nv, s, dv), rand).to(getattr(torch, c["g_dtype"]))
    beta = sample("beta", (b, nv, s), rand).to(getattr(torch, c["beta_dtype"]))
    state_shape = (b, nv, dqk, dv)
    state = (
        sample("initial_state", state_shape, small_rand)
        if c["initial_state_mode"] == "random"
        else torch.zeros(state_shape)
    )
    a = sample("A_log", (nv,), lambda shape: torch.linspace(-0.25, 0.25, shape[0]))
    if c["dt_bias_mode"] == "normal":
        # Reproduce the same bias independently of other input RNG consumption.
        bias_gen = torch.Generator(device="cpu").manual_seed(c["seed"])
        bias = torch.randn(nv, dv, generator=bias_gen, dtype=torch.float32)
    else:
        bias = (
            sample("dt_bias", (nv, dv), small_rand)
            if c["dt_bias_mode"] == "random"
            else torch.zeros(nv, dv)
        )
    f = effective(c)
    if "raw_g" in c:
        g.fill_(c["raw_g"])
    if not f["use_qk_l2norm_in_kernel"]:
        if not _has_nonfinite_range("q"):
            q = (
                q.float() / torch.sqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)
            ).bfloat16()
        if not _has_nonfinite_range("k"):
            k = (
                k.float() / torch.sqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
            ).bfloat16()
    if not f["use_gate_in_kernel"] and not _has_nonfinite_range("g"):
        logits = g.float() + bias[None, :, None, :]
        decay = a.exp()[None, :, None, None]
        bound = f["lower_bound"]
        gate = (
            -decay * torch.nn.functional.softplus(logits)
            if bound is None
            else bound * torch.sigmoid(decay * logits)
        )
        g = gate.to(g.dtype)
    if not f["use_beta_sigmoid_in_kernel"] and not _has_nonfinite_range("beta"):
        beta = beta.float().sigmoid().to(beta.dtype)
    if "tail" in c:
        value = float(c["tail"])
        for x in (q, k, v, g, beta):
            x[0, :, lengths[0] :] = value
    values = [to_layout(x, c["layout"], lengths) for x in (q, k, v)]
    gate_layout = "TND" if c["layout"] == "TND" else "BSND"
    values += [to_layout(x, gate_layout, lengths) for x in (g, beta)]
    cu = c["cu_seqlens_value"]
    used = c["seqused_value"]
    # 兼容旧定长用例的前缀和配置，实际调用只传 seqused。
    if c["layout"] != "TND" and used is None and cu is not None:
        used = [end - start for start, end in zip(cu, cu[1:])]
    if cu is None:
        cu = [0]
        for length in lengths:
            cu.append(cu[-1] + length)
    if used is None:
        used = lengths
    # CSV 保留两个张量槽，调用适配层按布局将禁用的参数置为 None。
    inputs = values + [
        None,
        state,
        a,
        # 按 CSV 的实际输入形状提供偏置，内部 gate 预处理仍使用二维视图。
        bias.reshape(-1) if c.get("dt_bias_flat", False) else bias,
        torch.tensor(cu, dtype=torch.int32),
        # 保留真实 None，避免参考计算和输入导出凭空补出 seqused 张量。
        None if c.get("seqused_none", False) else torch.tensor(used, dtype=torch.int32),
    ]
    if include_metadata:
        inputs[5] = _offline_metadata(c, arch=arch)
    return inputs


def _copy_generated_inputs(inputs, values):
    for name, target, value in zip(INPUT_NAMES, inputs, values):
        if target is None or value is None:
            continue
        if name == "metadata":
            value = transport_metadata(value, target)
        if target.shape != value.shape or target.dtype != value.dtype:
            raise ValueError(
                f"{name}: CSV {target.shape}/{target.dtype} differs from input generator {value.shape}/{value.dtype}"
            )
        if target.is_inference() and not torch.is_inference_mode_enabled():
            with torch.inference_mode(True):
                target.copy_(value)
        else:
            target.copy_(value)


def customize_inputs(
    q=None,
    k=None,
    v=None,
    g=None,
    beta=None,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    **kwargs,
):
    if expect_error(kwargs):
        _apply_expect_error_length_values(cu_seqlens, seqused, kwargs)
        return None
    if cu_seqlens_cpu is not None:
        kwargs = dict(kwargs, cu_seqlens_cpu=cu_seqlens_cpu)
    inputs = [
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        seqused,
    ]
    c = configuration(inputs, kwargs)
    values = make(
        c,
        kwargs.get("input_ranges"),
        include_metadata=metadata is not None,
    )
    _copy_generated_inputs(inputs, values)
    return tuple(inputs)


def extract_op_inputs_and_config(
    q,
    k,
    v,
    g,
    beta,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=128 ** (-0.5),
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
    extra_kwargs=None,
    resolve_arch=True,
):
    """Unpack direct ``torch.ops.cann_ops_transformer.flash_kda`` hook arguments."""
    from .npu_preprocess import build_hook_attributes

    arch = architecture(metadata=metadata) if resolve_arch else None
    inputs = [
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        seqused,
    ]
    attrs = build_hook_attributes(
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        lower_bound=lower_bound,
        layout=layout,
        cu_seqlens_cpu=cu_seqlens_cpu,
        extra_kwargs=extra_kwargs or {},
    )
    config = configuration(inputs, attrs)
    return arch, attrs, inputs, config


def customize_op_inputs(
    q=None,
    k=None,
    v=None,
    g=None,
    beta=None,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=128 ** (-0.5),
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
    **kwargs,
):
    """Populate FlashKDA CPU inputs in-place; metadata is deferred to ``npu_preprocess``."""
    from .npu_preprocess import reset_mode

    reset_mode()
    if expect_error(kwargs):
        _apply_expect_error_length_values(cu_seqlens, seqused, kwargs)
        return None
    _, attrs, inputs, config = extract_op_inputs_and_config(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        cu_seqlens_cpu,
        seqused,
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        lower_bound=lower_bound,
        layout=layout,
        extra_kwargs=kwargs,
        resolve_arch=False,
    )
    values = make(config, attrs.get("input_ranges"), include_metadata=False)
    _copy_generated_inputs(inputs, values)
    return None


def noncontiguous(x):
    backing = torch.empty((*x.shape, 2), dtype=x.dtype, device=x.device)
    view = backing[..., 0]
    view.copy_(x)
    if view.is_contiguous():
        raise AssertionError("noncontiguous fixture construction failed")
    return view


def mutate(kw, c):
    test = c["test"]
    recipe = test["mutation"]
    op, name, value = recipe
    reasons = {
        "value": [
            "must",
            "expected",
            "required",
            "invalid",
            "requires",
            "bool",
            "Tensor",
            "finite",
            "支持",
            "类型",
            "区间",
        ],
        "missing": ["required", "missing", "None", "缺少"],
        "rank": ["rank", "dimension", "维"],
        "dtype": ["dtype", "type", "BF16", "类型"],
        "axis": ["shape", "dimension", "head", "维", "形状"],
        "shape": ["shape", "rank", "header", "short", "size", "维", "形状"],
        "noncontiguous": ["contiguous", "stride", "连续"],
        "all_cpu": ["device", "NPU", "设备", "CPU", "backend", "PrivateUse1"],
        "empty": ["positive", "head", "size", "length", "正", "尺寸"],
        "gqa": ["head", "GQA", "divis", "头"],
        "unsqueeze": ["rank", "dimension", "维"],
    }
    if "mutation_base" in test:
        key, shape, dtype = test["mutation_base"]
        if key != "metadata" and (
            kw.get(key) is None or key in ("A_log", "dt_bias", "seqused")
        ):
            kw[key] = torch.zeros(
                shape, dtype=getattr(torch, dtype), device=kw["q"].device
            )
    if op == "missing":
        if value == "omit":
            kw.pop(name, None)
        else:
            kw[name] = None
    elif op == "value":
        kw[name] = (
            float(value)
            if name == "lower_bound" and value in ("NaN", "+Inf", "-Inf")
            else value
        )
    elif op == "rank":
        kw[name] = kw[name].unsqueeze(0) if value > 0 else kw[name][0]
    elif op == "unsqueeze":
        kw[name] = kw[name].unsqueeze(value)
    elif op == "dtype":
        kw[name] = kw[name].to(getattr(torch, value))
    elif op in ("axis", "shape"):
        shape = list(kw[name].shape)
        if op == "axis":
            shape[value[0]] = value[1]
        else:
            shape = value
        kw[name] = torch.zeros(shape, dtype=kw[name].dtype, device=kw[name].device)
        if test.get("resize_dependents"):
            gate = kw["v"].transpose(1, 2) if c["layout"] == "BNSD" else kw["v"]
            kw["g"] = torch.zeros_like(
                gate, dtype=torch.float32, memory_format=torch.contiguous_format
            )
            kw["beta"] = torch.zeros(
                gate.shape[:-1], dtype=torch.float32, device=kw["v"].device
            )
    elif op == "noncontiguous":
        kw[name] = noncontiguous(kw[name])
    elif op == "all_cpu":
        kw = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
    elif op in ("empty", "gqa"):
        b, nq, nv, s = c["batch_size"], c["nheads_qk"], c["nheads_v"], c["seqlens"]
        if op == "gqa":
            nq, nv = value
        elif name == "b":
            b = 0
        elif name == "nq":
            nq = 0
        elif name == "nv":
            nv = 0
        else:
            s = 0
        for key, heads in [("q", nq), ("k", nq), ("v", nv), ("g", nv), ("beta", nv)]:
            shape = (
                (s, heads, 128)
                if c["layout"] == "TND"
                else (
                    (b, heads, s, 128)
                    if c["layout"] == "BNSD" and key in ("q", "k", "v")
                    else (b, s, heads, 128)
                )
            )
            if key == "beta":
                shape = shape[:-1]
            kw[key] = torch.zeros(shape, dtype=kw[key].dtype, device=kw[key].device)
        kw["initial_state"] = torch.zeros((b, nv, 128, 128), device=kw["q"].device)
    else:
        raise AssertionError(f"unimplemented mutation {recipe}")
    objects = [re.escape(str(name))]
    if op in ("empty", "gqa"):
        objects = ["batch", "head", "Nqk", "Nv", "length", "size", "storage", "GQA"]
    if op == "all_cpu":
        objects = ["device", "NPU", "CPU", "PrivateUse1"]
    objects = test.get("error_objects", objects)
    return kw, objects, test.get("error_patterns", reasons[op])


# ABI 4 field layout. Fixtures are independent of the DUT metadata decoder.
HEADER_FIELDS = (
    "magic",
    "abi",
    "status",
    "cores",
    "rounds",
    "batch",
    "heads",
    "has_cu",
    "slots",
    "template",
    "reserved",
)


def rebuild_record(record, heads, core_slots=None):
    slots = core_slots if core_slots is not None else arch_profile()[2]
    for stage in (1, 2):
        increments = record["count"] if stage == 1 else record["splits"]
        prefix = [0]
        for count in increments:
            prefix.append(prefix[-1] + count * heads)
        record[f"p{stage}"] = prefix
        record[f"r{stage}"] = [0, prefix[-1]] + [0] * (2 * slots - 2)


def metadata_baseline(c, cores, arch=None):
    prof = arch_profile(arch)
    lengths = c["valid_lengths"]
    packed = c["layout"] == "TND"
    chunks = [(n + 63) // 64 for n in lengths]
    starts = [sum(lengths[:b]) if packed else 0 for b in range(len(lengths))]
    multi_round = c["test"].get("schedule") == "multi_round"
    records = []
    for chunk in range(max(chunks) if multi_round else 1):
        batches = [b for b, count in enumerate(chunks) if count > chunk]
        r = dict(
            batch=batches,
            physical=[0 if packed else b for b in batches],
            token=[starts[b] for b in batches],
            length=[lengths[b] for b in batches],
            group=1 if multi_round else max(chunks),
            chunk=[chunk] * len(batches),
            count=[1 if multi_round else chunks[b] for b in batches],
            splits=[1] * len(batches),
        )
        rebuild_record(r, c["nheads_v"], core_slots=prof[2])
        records.append(r)
    header = [
        prof[0],
        prof[1],
        0,
        cores,
        len(records),
        c["batch_size"],
        c["nheads_v"],
        int(packed or not c.get("seqused_none", False)),
        861,
        1,
        0,
    ]
    return header, records


def encode_metadata(header, records):
    header = header[:]
    header[HEADER_FIELDS.index("rounds")] = len(records)
    data = []
    offsets = [len(header) + len(records) + 1]
    for index, record in enumerate(records):
        row = [record.get("index", index), len(record["batch"])]
        for key in ("batch", "physical", "token", "length"):
            row += record[key]
        row += [record["group"]]
        for key in ("chunk", "count", "p1", "r1", "splits", "p2", "r2"):
            row += record[key]
        data += row
        offsets.append(offsets[-1] + len(row))
    return header + offsets + data


def mutate_metadata(c, cores, arch=None):
    header, records = metadata_baseline(c, cores, arch=arch)
    test = c["test"]
    change = test["change"]
    record = records[test.get("round", 0)]
    if change == "header":
        value = cores + 1 if test["value"] == "cores+1" else test["value"]
        header[HEADER_FIELDS.index(test["field"])] = value
        if test.get("rebuild"):
            for r in records:
                rebuild_record(r, value)
    elif change == "record":
        if test.get("entry") is None:
            record[test["field"]] = test["value"]
        else:
            record[test["field"]][test["entry"]] = test["value"]
        if test.get("rebuild"):
            rebuild_record(record, c["nheads_v"])
    elif change == "prefix":
        prefix = record[f"p{test['stage']}"]
        error = test["error"]
        if error == "start":
            prefix[0] = 1
        elif error == "decreasing":
            prefix[1] = -1
        elif error == "increment":
            prefix[1] += 1
        elif error == "total":
            prefix[-1] += 1
            record[f"r{test['stage']}"][1] = prefix[-1]
        else:
            raise ValueError(f"unknown prefix mutation: {error}")
    elif change == "core_range":
        ranges = record[f"r{test['stage']}"]
        total = record[f"p{test['stage']}"][-1]
        error = test["error"]
        if error == "gap":
            ranges[0] = 1
        elif error == "overflow":
            ranges[1] = total + 1
        elif error == "overlap":
            if cores < 2:
                raise RuntimeError(
                    "NOT_APPLICABLE: overlapping ranges require at least two cores"
                )
            ranges[2:4] = [0, 1]
        elif error == "inactive":
            if cores >= arch_profile(arch)[2]:
                raise RuntimeError(
                    "NOT_APPLICABLE: no inactive core slot on this device"
                )
            ranges[2 * cores : 2 * cores + 2] = [0, 1]
        else:
            raise ValueError(f"unknown core range mutation: {error}")
    elif change == "drop_last_round":
        records.pop()
    elif change != "words":
        raise ValueError(f"unknown metadata mutation: {change}")
    words = encode_metadata(header, records)
    for index, value in test.get("edits", []):
        words[index] = {
            "size": len(words),
            "size+1": len(words) + 1,
            "size-1": len(words) - 1,
        }.get(value, value)
    if test.get("truncate") is not None:
        words = words[: test["truncate"]]
    return words


def transport_metadata(value, target):
    """共用 CSV 可预留更大的 metadata 容量；只补零，不截断本架构数据。"""
    if value.shape == target.shape:
        return value
    if (
        value.dtype != torch.int32
        or target.dtype != torch.int32
        or value.ndim != 1
        or target.ndim != 1
        or target.numel() < value.numel()
    ):
        raise ValueError("metadata transport must be a sufficiently large INT32 vector")
    result = value.new_zeros(target.shape)
    result[: value.numel()].copy_(value)
    return result
