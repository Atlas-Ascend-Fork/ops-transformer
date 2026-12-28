# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unified FlashGDN input generation, configuration, and invalid-input fixtures."""

import json
import math
import re
import sys

import torch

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
    "scale": None,
    "output_final_state": False,
    "return_intermediate_states": False,
    "use_qk_l2norm_in_kernel": False,
    "use_gate_in_kernel": False,
    "use_beta_sigmoid_in_kernel": False,
    "allow_neg_eigval": False,
    "disable_recompute": True,
    "cu_seqlens_cpu": None,
    "layout": "TND",
}
INPUT_DISTRIBUTIONS = ("default", "uniform", "normal")
HEADER_WORDS = 10
HEADER_MAGIC = 0
HEADER_TEMPLATE = 8
MAGIC = 0x47444E53  # GDNS


def get_ttk_switches():
    get_storage = None
    for module_name in (
        "ttk.switches",
        "ttk.utilities.container_utils",
        "ttk.utilities",
    ):
        mod = sys.modules.get(module_name)
        if mod is not None and hasattr(mod, "get_global_storage"):
            get_storage = mod.get_global_storage
            break
    if get_storage is None:
        try:
            from ttk.utilities import get_global_storage as get_storage
        except ImportError:
            return None
    return get_storage()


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
    raw = cli_dist if cli_dist is not None else attributes.get("input_dist", "default")
    dist = str(raw).strip().lower()
    if dist not in INPUT_DISTRIBUTIONS:
        raise ValueError(
            f"FlashGDN: unsupported input_dist {raw!r}; expected one of {INPUT_DISTRIBUTIONS}"
        )
    return dist


def metadata_capacity(c):
    """FlashGDN arch35 CSV metadata capacity upper bound (versionless 10-word header)."""
    batch, length, heads = c["batch_size"], c["seqlens"], c["nheads_v"]
    if batch <= 0 or length <= 0 or not 1 <= heads <= 96:
        raise ValueError("metadata capacity requires B/S>0 and 1<=Hv<=96")
    chunks = (length + 63) // 64
    entries = chunks + batch - 1 if c["layout"] == "TND" else batch * chunks
    # Reserve both stages' range pairs and the persistent list heads for 36 cores.
    max_cores = 36
    return max(
        11 + (15 + 4 * max_cores) * entries, 10 + max_cores + 6 * batch * heads + batch
    )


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


def validate_metadata(value):
    """Validate metadata header magic when populated."""
    if is_placeholder_metadata(value):
        return
    if value.dtype != torch.int32 or value.ndim != 1 or value.numel() < HEADER_WORDS:
        raise ValueError("metadata must be an INT32 schedule header (>=10 words)")
    if int(value[HEADER_MAGIC].item()) != MAGIC:
        raise ValueError("FlashGDN metadata magic mismatch")


def _resolve_int_attr(attributes, name, default):
    raw = attributes.get(name)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(f"{name} must be an int, got {type(raw).__name__}")
    return raw


def _lengths_from_cu_seqlens(cu_seqlens_value):
    cu = [int(x) for x in cu_seqlens_value]
    if len(cu) < 2 or cu[0] != 0 or any(b <= a for a, b in zip(cu, cu[1:])):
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


def effective(c_or_attrs):
    """Return effective operator keyword flags with defaults applied."""
    if (
        isinstance(c_or_attrs, dict)
        and "kwargs" in c_or_attrs
        and "layout" in c_or_attrs
    ):
        result = dict(OPERATOR_DEFAULTS, **c_or_attrs["kwargs"])
        result["layout"] = c_or_attrs["layout"]
        return result
    omitted = set(
        filter(None, str(c_or_attrs.get("omitted_attributes", "")).split(","))
    )
    return {
        key: default if key in omitted else c_or_attrs.get(key, default)
        for key, default in OPERATOR_DEFAULTS.items()
    }


def chunk_states_enabled(c):
    """Predict the chunk slot from the caller context, not metadata.enable_grad."""
    f = effective(c)
    training = not c["inference"] and not c["no_grad"] and c["requires_grad"]
    return f["disable_recompute"] if training else f["return_intermediate_states"]


def configuration(inputs, attributes):
    """Derive case configuration strictly from TTK tensors & attributes (never reopen CSVs)."""
    q, _, v, g, beta = inputs[:5]
    state = inputs[6] if len(inputs) > 6 else None
    dt_bias = inputs[8] if len(inputs) > 8 else None
    cu_seqlens = inputs[9] if len(inputs) > 9 else None
    seqused = inputs[10] if len(inputs) > 10 else None

    omitted = set(
        filter(None, str(attributes.get("omitted_attributes", "")).split(","))
    )
    layout = attributes.get("layout", "TND")
    if layout not in ("TND", "BSND", "BNSD"):
        raise ValueError(f"layout must be TND, BSND, or BNSD, got {layout!r}")
    packed = layout == "TND"

    if attributes.get("batch_size") is not None:
        batch = _resolve_int_attr(attributes, "batch_size", None)
    else:
        batch = (
            _derive_tnd_batch(state, cu_seqlens, attributes)
            if packed
            else int(q.shape[0])
        )
    storage = _resolve_int_attr(
        attributes,
        "seqlens",
        int(q.shape[0] if packed else q.shape[2 if layout == "BNSD" else 1]),
    )
    head_axis = 1 if layout in ("BNSD", "TND") else 2
    nheads_qk = _resolve_int_attr(attributes, "nheads_qk", int(q.shape[head_axis]))
    nheads_v = _resolve_int_attr(attributes, "nheads_v", int(v.shape[head_axis]))
    headdim_qk = _resolve_int_attr(attributes, "headdim_qk", int(q.shape[-1]))
    headdim_v = _resolve_int_attr(attributes, "headdim_v", int(v.shape[-1]))

    raw_cu = attributes.get("cu_seqlens_value")
    raw_seqused = attributes.get("seqused_value")
    raw_valid = attributes.get("valid_lengths")

    if packed and raw_seqused is not None:
        raise ValueError("seqused_value must be None for TND")
    if not packed and raw_cu is not None:
        raise ValueError("cu_seqlens_value must be None for BNSD/BSND")

    # Actual tensor slot controls seqused=None; never fabricate seqused when CSV omits it.
    seqused_none = not packed and len(inputs) > 10 and seqused is None
    if seqused_none:
        if raw_seqused is not None:
            raise ValueError("seqused=None conflicts with seqused_value")
        valid_lengths = (
            [storage] * batch if raw_valid is None else [int(x) for x in raw_valid]
        )
        if valid_lengths != [storage] * batch:
            raise ValueError(
                "seqused=None requires full sequence lengths for BNSD/BSND"
            )
    elif packed:
        # Real API parameter cu_seqlens_value takes precedence over synthetic valid_lengths.
        if raw_cu is not None:
            valid_lengths = _lengths_from_cu_seqlens(raw_cu)
        elif raw_valid is not None:
            valid_lengths = [int(x) for x in raw_valid]
        else:
            valid_lengths = [storage] * batch
    else:
        # Real API parameter seqused_value takes precedence over synthetic valid_lengths.
        if raw_seqused is not None:
            valid_lengths = [int(x) for x in raw_seqused]
        elif raw_valid is not None:
            valid_lengths = [int(x) for x in raw_valid]
        else:
            valid_lengths = [storage] * batch

    if not valid_lengths or any(n <= 0 or n > storage for n in valid_lengths):
        raise ValueError("valid_lengths must contain positive lengths within storage")
    if len(valid_lengths) != batch:
        raise ValueError(
            f"valid_lengths count ({len(valid_lengths)}) must equal batch_size ({batch})"
        )
    if packed and sum(valid_lengths) != storage:
        raise ValueError(
            f"TND valid_lengths sum ({sum(valid_lengths)}) must equal seqlens ({storage})"
        )

    cu = [0]
    for n in valid_lengths:
        cu.append(cu[-1] + n)

    test = json.loads(attributes.get("test_config") or "{}")
    kind = test.get("kind", "accuracy")
    operator = {
        key: attributes.get(key, default)
        for key, default in OPERATOR_DEFAULTS.items()
        if key not in omitted and key != "layout"
    }

    inference = bool(attributes.get("inference", True))
    raw_enable_grad = attributes.get("enable_grad")
    enable_grad = False if raw_enable_grad is None else bool(raw_enable_grad)
    raw_no_grad = attributes.get("no_grad")
    no_grad = True if raw_no_grad is None else bool(raw_no_grad)

    if "initial_state_mode" in attributes:
        initial_state_mode = attributes["initial_state_mode"]
    else:
        initial_state_mode = "random" if state is not None else "none"
    if initial_state_mode not in ("none", "omit", "zero", "random"):
        raise ValueError("initial_state_mode must be none, omit, zero, or random")
    has_initial_state = state is not None and initial_state_mode not in ("none", "omit")
    initial_state_dtype = (
        str(state.dtype).removeprefix("torch.") if state is not None else "float32"
    )

    if "dt_bias_mode" in attributes:
        dt_bias_mode = attributes["dt_bias_mode"]
    else:
        dt_bias_mode = "random" if dt_bias is not None else "none"
    if dt_bias_mode not in ("none", "zero", "random", "normal"):
        raise ValueError("dt_bias_mode must be none, zero, random, or normal")

    return dict(
        id=attributes.get("testcase_name", ""),
        layout=layout,
        omit_layout="layout" in omitted,
        omit_seqused="seqused" in omitted,
        seqused_none=seqused_none,
        batch_size=batch,
        nheads_qk=nheads_qk,
        nheads_v=nheads_v,
        seqlens=storage,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        g_dtype=str(g.dtype).removeprefix("torch."),
        beta_dtype=str(beta.dtype).removeprefix("torch."),
        initial_state_dtype=initial_state_dtype,
        has_initial_state=has_initial_state,
        has_cu=packed,
        has_used=(not packed) and (not seqused_none),
        kwargs=operator,
        inference=inference,
        enable_grad=enable_grad,
        no_grad=no_grad,
        requires_grad=any(
            getattr(x, "requires_grad", False) for x in (*inputs[:5], *inputs[6:9])
        ),
        initial_state_mode=initial_state_mode,
        dt_bias_mode=dt_bias_mode,
        seed=_resolve_seed(attributes),
        distribution=float(attributes.get("distribution", 1.0)),
        input_dist=_resolve_input_dist(attributes),
        cu_seqlens_value=raw_cu,
        seqused_value=raw_seqused,
        valid_lengths=valid_lengths,
        cu=cu,
        test=test,
        suite=kind,
    )


def to_layout(value, c, *, scalar=False):
    """Convert dense ``[B, S, H, (D)]`` tensor to target layout."""
    if c["layout"] == "TND":
        return torch.cat(
            [value[b, :n] for b, n in enumerate(c["valid_lengths"])], dim=0
        ).contiguous()
    if c["layout"] == "BNSD" and not scalar:
        return value.transpose(1, 2).contiguous()
    return value.contiguous()


def sequences(value, c, *, scalar=False):
    """Slice active sequences according to ``valid_lengths`` without device readback."""
    if c["layout"] == "TND":
        pos = 0
        for n in c["valid_lengths"]:
            yield value[pos : pos + n]
            pos += n
    else:
        y = value.transpose(1, 2) if (c["layout"] == "BNSD" and not scalar) else value
        for b, n in enumerate(c["valid_lengths"]):
            yield y[b, :n]


def materialize_optional_inputs(inputs, c):
    """Fill absent optional tensor slots with canonical CPU defaults for reference math."""
    out = list(inputs)
    while len(out) < len(INPUT_NAMES):
        out.append(None)
    b, hv = c["batch_size"], c["nheads_v"]
    dqk, dv = c["headdim_qk"], c["headdim_v"]
    if out[6] is None:
        out[6] = torch.zeros(
            (b, hv, dv, dqk), dtype=getattr(torch, c["initial_state_dtype"])
        )
    if out[7] is None:
        out[7] = torch.linspace(-1.2, -0.7, hv, dtype=torch.float32)
    if out[8] is None:
        out[8] = torch.zeros((hv,), dtype=torch.float32)
    if out[9] is None:
        out[9] = torch.tensor(c["cu"], dtype=torch.int32)
    if out[10] is None and not c["seqused_none"]:
        out[10] = torch.tensor(c["valid_lengths"], dtype=torch.int32)
    return out


def make(c, input_ranges=(), *, include_metadata=False):
    """Generate deterministic CPU input tensors from recipe ``c`` and ``input_ranges``."""
    ranges = dict(zip(INPUT_NAMES, input_ranges or ()))
    b, hq, hv = c["batch_size"], c["nheads_qk"], c["nheads_v"]
    dqk, dv = c["headdim_qk"], c["headdim_v"]
    lengths = c["valid_lengths"]
    s = max(lengths) if c["layout"] == "TND" else c["seqlens"]
    gen = torch.Generator().manual_seed(c["seed"])
    input_dist = c["input_dist"]
    amplitude = c["distribution"]
    cfg = c["test"]
    f = effective(c)

    def _valid_bounds(name):
        bounds = ranges.get(name)
        if bounds is None or len(bounds) != 2 or None in bounds:
            return None
        return float(bounds[0]), float(bounds[1])

    def _has_nonfinite_range(name):
        bounds = _valid_bounds(name)
        if bounds is None:
            return False
        return any(not math.isfinite(v) for v in bounds)

    def _draw_special_or_const(shape, low, high):
        if math.isnan(low) or math.isnan(high):
            return torch.full(shape, float("nan"), dtype=torch.float32)
        if not math.isfinite(low) or not math.isfinite(high):
            val = low if not math.isfinite(low) else high
            return torch.full(shape, val, dtype=torch.float32)
        if low == high:
            return torch.full(shape, low, dtype=torch.float32)
        return None

    def _draw_normal(shape, low, high):
        special = _draw_special_or_const(shape, low, high)
        if special is not None:
            return special
        if low > high:
            low, high = high, low
        mean = (low + high) / 2.0
        sigma = (high - mean) / 3.0
        return (
            torch.empty(shape, dtype=torch.float32)
            .normal_(mean, sigma, generator=gen)
            .clamp_(low, high)
        )

    def _draw_uniform(shape, low, high):
        special = _draw_special_or_const(shape, low, high)
        if special is not None:
            return special
        if low > high:
            low, high = high, low
        return torch.empty(shape, dtype=torch.float32).uniform_(
            low, high, generator=gen
        )

    def sample(name, shape, default_fn):
        bounds = _valid_bounds(name)
        if bounds is not None:
            if input_dist == "normal":
                return _draw_normal(shape, *bounds)
            return _draw_uniform(shape, *bounds)
        return default_fn(shape)

    def default_rand(shape, scale=1.0):
        if input_dist == "uniform":
            bound = abs(amplitude * scale)
            return _draw_uniform(shape, -bound, bound)
        return torch.randn(shape, generator=gen) * (amplitude * scale)

    zero_inputs = set(cfg.get("zero_inputs") or ())
    q = sample("q", (b, s, hq, dqk), lambda sh: default_rand(sh, 0.08))
    k = sample("k", (b, s, hq, dqk), lambda sh: default_rand(sh, 0.08))
    if "q" in zero_inputs:
        q.zero_()
    if "k" in zero_inputs:
        k.zero_()
    if not f["use_qk_l2norm_in_kernel"]:
        if not _has_nonfinite_range("q"):
            q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        if not _has_nonfinite_range("k"):
            k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)

    v = sample("v", (b, s, hv, dv), lambda sh: default_rand(sh, 1.0))
    if "v" in zero_inputs:
        v.zero_()

    g = sample("g", (b, s, hv), lambda sh: default_rand(sh, 1.0))
    beta = sample("beta", (b, s, hv), lambda sh: default_rand(sh, 1.0))
    if cfg.get("g_shift") is not None:
        g = g + float(cfg["g_shift"])
    if cfg.get("beta_shift") is not None:
        beta = beta + float(cfg["beta_shift"])

    a_log = sample(
        "A_log",
        (hv,),
        lambda sh: torch.linspace(-1.2, -0.7, sh[0], dtype=torch.float32),
    )
    bias_mode = c["dt_bias_mode"]
    if bias_mode == "normal":
        # Reproduce the same bias independently of other input RNG consumption.
        bias_gen = torch.Generator(device="cpu").manual_seed(c["seed"])
        bias = torch.randn((hv,), generator=bias_gen, dtype=torch.float32)
    elif bias_mode == "random":
        bias = sample("dt_bias", (hv,), lambda sh: default_rand(sh, 0.1))
    else:
        bias = torch.zeros((hv,), dtype=torch.float32)

    if not f["use_gate_in_kernel"] and not _has_nonfinite_range("g"):
        g_bounds = _valid_bounds("g")
        # Keep explicit negative log-decay ranges directly (e.g., redline g in [-1, 0]);
        # otherwise map unconstrained logits into valid negative log-decay.
        if g_bounds is None or max(g_bounds) > 0.0:
            g = -a_log.exp() * torch.nn.functional.softplus(g + bias)

    if not f["use_beta_sigmoid_in_kernel"] and not _has_nonfinite_range("beta"):
        b_bounds = _valid_bounds("beta")
        # Keep explicit effective beta ranges in [0, 2] directly (e.g., redline beta in [0, 1]).
        if b_bounds is None or min(b_bounds) < 0.0 or max(b_bounds) > 2.0:
            beta = beta.sigmoid()

    state_scale = float(cfg.get("state_scale", 0.02))
    state_shape = (b, hv, dv, dqk)
    if c["initial_state_mode"] == "random":
        state = sample(
            "initial_state", state_shape, lambda sh: default_rand(sh, state_scale)
        )
    else:
        state = torch.zeros(state_shape, dtype=torch.float32)

    if cfg.get("tail_fill") is not None and c["layout"] != "TND":
        tail_val = float(cfg["tail_fill"])
        for bi, n in enumerate(lengths):
            if n < s:
                for arr in (q, k, v, g, beta):
                    arr[bi, n:] = tail_val

    g_dtype = getattr(torch, c["g_dtype"])
    beta_dtype = getattr(torch, c["beta_dtype"])
    state_dtype = getattr(torch, c["initial_state_dtype"])

    values = [
        to_layout(q, c).to(torch.bfloat16),
        to_layout(k, c).to(torch.bfloat16),
        to_layout(v, c).to(torch.bfloat16),
        to_layout(g, c, scalar=True).to(g_dtype),
        to_layout(beta, c, scalar=True).to(beta_dtype),
        torch.zeros(metadata_capacity(c), dtype=torch.int32)
        if include_metadata
        else None,
        state.to(state_dtype),
        a_log.to(torch.float32) if f["use_gate_in_kernel"] else None,
        bias.to(torch.float32)
        if (f["use_gate_in_kernel"] and c["dt_bias_mode"] != "none")
        else None,
        torch.tensor(c["cu"], dtype=torch.int32),
        None if c["seqused_none"] else torch.tensor(lengths, dtype=torch.int32),
    ]
    return values


def _copy_generated_inputs(inputs, values):
    for name, target, value in zip(INPUT_NAMES, inputs, values):
        if target is None or value is None:
            continue
        if target.shape != value.shape or target.dtype != value.dtype:
            raise ValueError(
                f"{name}: CSV {tuple(target.shape)}/{target.dtype} differs from "
                f"input generator {tuple(value.shape)}/{value.dtype}"
            )
        if target.is_inference() and not torch.is_inference_mode_enabled():
            with torch.inference_mode(True):
                target.copy_(value.to(target.device))
        else:
            target.copy_(value.to(target.device))


def build_hook_attributes(
    *,
    scale,
    output_final_state,
    return_intermediate_states,
    use_qk_l2norm_in_kernel,
    use_gate_in_kernel,
    use_beta_sigmoid_in_kernel,
    allow_neg_eigval,
    disable_recompute,
    layout,
    cu_seqlens_cpu,
    extra_kwargs,
):
    attrs = dict(extra_kwargs or {})
    attrs.update(
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        layout=layout,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    return attrs


def normalize_length_args(cu_seqlens_cpu, seqused):
    """Support both 11-arg (no positional cu_seqlens_cpu) and 12-arg TTK call signatures."""
    if seqused is None and isinstance(cu_seqlens_cpu, torch.Tensor):
        return None, cu_seqlens_cpu
    return cu_seqlens_cpu, seqused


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
    scale=None,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    layout="TND",
    extra_kwargs=None,
):
    """Unpack direct ``torch.ops.cann_ops_transformer.flash_gdn`` hook arguments."""
    cu_seqlens_cpu, seqused = normalize_length_args(cu_seqlens_cpu, seqused)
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
        layout=layout,
        cu_seqlens_cpu=cu_seqlens_cpu,
        extra_kwargs=extra_kwargs,
    )
    config = configuration(inputs, attrs)
    return attrs, inputs, config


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
    scale=None,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    layout="TND",
    **kwargs,
):
    """Populate FlashGDN CPU inputs in-place; metadata is deferred to ``npu_preprocess``."""
    from .npu_preprocess import reset_mode

    reset_mode()
    cu_seqlens_cpu, seqused = normalize_length_args(cu_seqlens_cpu, seqused)
    if expect_error(kwargs):
        _apply_expect_error_length_values(cu_seqlens, seqused, kwargs)
        return None
    attrs, inputs, config = extract_op_inputs_and_config(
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
        layout=layout,
        extra_kwargs=kwargs,
    )
    values = make(config, attrs.get("input_ranges"), include_metadata=False)
    _copy_generated_inputs(inputs, values)
    return None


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
    """Populate ``spec.flash_gdn`` adapter inputs in-place."""
    cu_seqlens_cpu, seqused = normalize_length_args(cu_seqlens_cpu, seqused)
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


def noncontiguous(x):
    backing = torch.empty((*x.shape, 2), dtype=x.dtype, device=x.device)
    view = backing[..., 0]
    view.copy_(x)
    if view.is_contiguous():
        raise AssertionError("noncontiguous fixture construction failed")
    return view


def mutate(kw, c):
    """Apply negative-test mutation recipe to a valid FlashGDN kwargs dict."""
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
            "unsupported",
            "not implemented",
            "unknown",
            "argument",
        ],
        "missing": ["required", "missing", "None"],
        "rank": ["rank", "dimension"],
        "dtype": ["dtype", "type"],
        "axis": ["shape", "dimension", "head"],
        "shape": ["shape", "rank", "header", "short", "size"],
        "noncontiguous": ["contiguous", "stride"],
        "all_cpu": ["device", "NPU", "CPU", "backend", "PrivateUse1"],
        "empty": ["positive", "head", "size", "length"],
        "gqa": ["head", "GQA", "multiple", "Nv"],
        "requires_grad": ["not implemented", "backward", "flash_gdn"],
    }
    if op == "missing":
        if value == "omit":
            kw.pop(name, None)
        else:
            kw[name] = None
    elif op == "value":
        if value in ("NaN", "+Inf", "-Inf"):
            kw[name] = float(value)
        else:
            kw[name] = value
    elif op == "rank":
        kw[name] = kw[name].unsqueeze(0) if value > 0 else kw[name][0]
    elif op == "dtype":
        kw[name] = kw[name].to(getattr(torch, value))
    elif op in ("axis", "shape"):
        shape = list(kw[name].shape)
        if op == "axis":
            shape[value[0]] = value[1]
        else:
            shape = value
        kw[name] = torch.zeros(shape, dtype=kw[name].dtype, device=kw[name].device)
    elif op == "noncontiguous":
        kw[name] = noncontiguous(kw[name])
    elif op == "all_cpu":
        kw = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
    elif op == "requires_grad":
        kw[name] = kw[name].detach().clone().requires_grad_(True)
    elif op in ("empty", "gqa"):
        b, hq, hv, s = c["batch_size"], c["nheads_qk"], c["nheads_v"], c["seqlens"]
        if op == "gqa":
            hq, hv = value
        elif name == "b":
            b = 0
        elif name == "nq":
            hq = 0
        elif name == "nv":
            hv = 0
        else:
            s = 0
        for key, heads in (("q", hq), ("k", hq), ("v", hv), ("g", hv), ("beta", hv)):
            if key in ("g", "beta"):
                shape = (s, heads) if c["layout"] == "TND" else (b, s, heads)
            elif c["layout"] == "TND":
                shape = (s, heads, 128)
            elif c["layout"] == "BNSD":
                shape = (b, heads, s, 128)
            else:
                shape = (b, s, heads, 128)
            kw[key] = torch.zeros(shape, dtype=kw[key].dtype, device=kw["q"].device)
        if kw.get("initial_state") is not None:
            kw["initial_state"] = torch.zeros(
                (b, hv, 128, 128),
                dtype=kw["initial_state"].dtype,
                device=kw["q"].device,
            )
        if (
            c["layout"] == "TND"
            and kw.get("cu_seqlens") is not None
            and b != c["batch_size"]
        ):
            kw["cu_seqlens"] = torch.zeros(
                (b + 1,), dtype=kw["cu_seqlens"].dtype, device=kw["q"].device
            )
    else:
        raise AssertionError(f"unimplemented mutation {recipe}")

    objects = [re.escape(str(name))]
    if op in ("empty", "gqa"):
        objects = ["batch", "head", "Nqk", "Nv", "length", "size", "storage", "GQA"]
    elif op == "all_cpu":
        objects = ["device", "NPU", "CPU", "PrivateUse1"]
    elif op == "requires_grad":
        objects = ["flash_gdn", "backward", "not implemented"]
    objects = test.get("error_objects", objects)
    return kw, objects, test.get("error_patterns", reasons[op])
