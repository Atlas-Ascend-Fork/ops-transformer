"""Public fixed-owner training forward and symmetric-buffer APIs."""

import torch

from .common.config import FixedOwnerConfig
from .runtime import (
    DEFAULT_ACTIVATION_CLAMP,
    DEFAULT_PRECISION,
    EP_SIZE,
    W8_PRECISION,
    W16_PRECISION,
    MegaMoETrainingSymmetricBuffer,
    create_symmetric_buffer,
    normalize_activation_clamp,
    validate_precision,
)
from .torch_graph import allocate_outputs, forward_graph


def get_symm_buffer_for_mega_moe_train(
    group,
    num_experts,
    num_max_tokens_per_rank,
    num_topk,
    hidden,
    intermediate_hidden,
    num_shared_experts=0,
    *,
    aic_cores=None,
    precision=DEFAULT_PRECISION,
):
    """Collectively allocate a reusable EP8 buffer, defaulting to W16A16."""
    from cannbotdsl import get_platform_info

    validate_precision(precision)
    if type(num_experts) is not int or num_experts % EP_SIZE:
        raise ValueError("num_experts must be divisible by eight")
    if (
        group is None
        or not torch.distributed.is_initialized()
        or torch.distributed.get_world_size(group) != EP_SIZE
    ):
        raise ValueError("an initialized EP8 process group is required")
    device = torch.device("npu", torch.npu.current_device())
    stream = torch.npu.current_stream(device)
    platform = get_platform_info(stream=stream)
    cores = int(platform.cube_core_num) if aic_cores is None else aic_cores
    if (
        not platform.available
        or type(cores) is not int
        or not 0 < cores <= platform.cube_core_num
        or 2 * cores > platform.vector_core_num
    ):
        raise ValueError(
            "the stream must have the requested AIC count and two AIVs per AIC"
        )
    config = FixedOwnerConfig(
        num_max_tokens_per_rank,
        hidden,
        intermediate_hidden,
        num_experts // EP_SIZE,
        ranks=EP_SIZE,
        topk=num_topk,
        shared_experts=num_shared_experts,
        cores=cores,
    )
    return create_symmetric_buffer(group, device, config, stream, precision=precision)


def _weight_pair(weight, experts, k, n, device):
    if (
        not isinstance(weight, tuple)
        or len(weight) != 2
        or not all(isinstance(x, torch.Tensor) for x in weight)
    ):
        raise ValueError(
            "each weight must be an (E4M3FN payload, E8M0 scale) tensor pair"
        )
    data, scales = weight
    fp8, e8m0 = torch.float8_e4m3fn, getattr(torch, "float8_e8m0fnu", torch.uint8)
    if data.shape not in (
        (experts, n, k),
        (experts, k // 32, n, 32),
    ) or data.dtype not in (torch.uint8, fp8):
        raise ValueError(
            "expected ND weights [E,N,K] or packed NZ weights [E,K/32,N,32] in E4M3FN or uint8"
        )
    if scales.shape != (experts, n, k // 64, 2) or scales.dtype not in (
        torch.uint8,
        e8m0,
    ):
        raise ValueError("expected contiguous E8M0 scale [E,N,K/64,2]")
    if any(t.device != device or not t.is_contiguous() for t in weight):
        raise ValueError("packed weights and scales must be contiguous on x's NPU")
    return data.view(torch.uint8), scales.view(torch.uint8)


def _bf16_weight(weight, experts, k, n, device):
    if not isinstance(weight, tuple) or len(weight) != 2 or weight[1] is not None:
        raise ValueError("W16A16 requires a (BF16 Tensor, None) weight pair")
    weight, _ = weight
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.bfloat16
        or weight.shape not in ((experts, n, k), (experts, k // 16, n, 16))
        or weight.device != device
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous BF16 ND [E,N,K] or packed NZ [E,K/16,N,16] on x's NPU"
        )
    return (weight,)


def _weight_format(w1, w2, branch):
    if w1[0].ndim != w2[0].ndim:
        raise ValueError(f"{branch} W1 and W2 must use the same weight format")
    return "nd" if w1[0].ndim == 3 else "nz"


def mega_moe_forward(
    x,
    topk_ids,
    topk_weights,
    w1,
    w2,
    *,
    sym_buffer,
    shared_weight1=None,
    shared_weight2=None,
    weight_quant_mode=W16_PRECISION,
    shared_weight_quant_mode=W16_PRECISION,
    activation_clamp=DEFAULT_ACTIVATION_CLAMP,
    recompute_l1=False,
    recompute_shared_l1=None,
    deterministic=True,
    precision=None,
):
    """Run mode1 with BF16 x and fixed expert ownership.

    All ranks use the same positive S and call in the same order. The K route
    IDs of each token are distinct and in [0, num_experts). They bind directly
    to rank-major expert weights. Zero alpha is a valid routed weight.
    Order each buffer's calls with stream dependencies when switching streams.

    With routed recompute disabled, return the original BF16 A/B as a pair
    of [receive_capacity_rows, I] tensors. The valid prefix is ordered by
    local expert, source rank, token, then Top-K slot. The shared pair has
    shape [Es, S, I]. Each call owns its reserve tensors.

    Routed and enabled shared weight modes each default to "w16a16" and
    must agree with each other and the buffer precision. W16A16 takes
    (BF16 Tensor, None) pairs and W8A8 requires "mxfp8_perblock" with
    weight/scale pairs. Each branch uses ND [E,N,K] or packed NZ, with
    16 BF16 or 32 FP8 elements per K block. The provider validates dense
    storage metadata for both tensor shapes before submitting the kernel.
    """

    if not isinstance(sym_buffer, MegaMoETrainingSymmetricBuffer):
        raise TypeError(
            "sym_buffer must be created by get_symm_buffer_for_mega_moe_train"
        )
    if precision is not None:
        validate_precision(precision)
        if precision != sym_buffer.precision:
            raise ValueError("precision differs from the symmetric buffer")
    c = sym_buffer.capacity
    if deterministic is not True:
        raise ValueError("mode1 requires deterministic reduction")
    activation_clamp = normalize_activation_clamp(activation_clamp)
    if type(recompute_l1) is not bool:
        raise ValueError("recompute_l1 must be a bool")
    if recompute_shared_l1 is None:
        recompute_shared_l1 = recompute_l1
    elif type(recompute_shared_l1) is not bool:
        raise ValueError("recompute_shared_l1 must be a bool or None")
    routed_mode = W16_PRECISION if weight_quant_mode is None else weight_quant_mode
    if not isinstance(routed_mode, str) or routed_mode not in (
        W16_PRECISION,
        "mxfp8_perblock",
    ):
        raise ValueError("weight_quant_mode must be w16a16 or mxfp8_perblock")
    if c.shared_experts:
        shared_mode = (
            W16_PRECISION
            if shared_weight_quant_mode is None
            else shared_weight_quant_mode
        )
        if not isinstance(shared_mode, str) or shared_mode != routed_mode:
            raise ValueError("mixed routed and shared weight modes are not supported")
    forward_precision, validate_weight = (
        (W16_PRECISION, _bf16_weight)
        if routed_mode == W16_PRECISION
        else (W8_PRECISION, _weight_pair)
    )
    if forward_precision != sym_buffer.precision:
        raise ValueError("weight mode precision differs from the symmetric buffer")
    if (
        not isinstance(x, torch.Tensor)
        or x.device != sym_buffer.device
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError(
            "x must be a contiguous BF16 matrix on the symmetric buffer's NPU"
        )
    tokens, h = x.shape
    if h != c.hidden or not 1 <= tokens <= c.max_tokens:
        raise ValueError("x shape differs from the symmetric buffer capacity")
    for routes, dtype in ((topk_ids, torch.int32), (topk_weights, torch.float32)):
        if (
            not isinstance(routes, torch.Tensor)
            or routes.device != x.device
            or routes.dtype != dtype
            or routes.shape != (tokens, c.topk)
            or not routes.is_contiguous()
        ):
            raise ValueError(
                "route IDs and alpha must be contiguous int32 and FP32 [S,K] on x's NPU"
            )
    i, e = c.intermediate, c.local_experts
    routed1 = validate_weight(w1, e, h, 2 * i, x.device)
    routed2 = validate_weight(w2, e, i, h, x.device)
    routed_format = _weight_format(routed1, routed2, "routed")
    shared = ()
    shared_format = None
    if c.shared_experts:
        shared1 = validate_weight(shared_weight1, c.shared_experts, h, 2 * i, x.device)
        shared2 = validate_weight(shared_weight2, c.shared_experts, i, h, x.device)
        shared_format = _weight_format(shared1, shared2, "shared")
        shared = (*shared1, *shared2)
    elif shared_weight1 is not None or shared_weight2 is not None:
        raise ValueError(
            "shared weights require a buffer configured with shared experts"
        )
    save_routed = not recompute_l1
    save_shared = bool(c.shared_experts) and not recompute_shared_l1
    if torch.compiler.is_compiling():
        y, a, b, sa, sb = forward_graph(
            x,
            topk_ids,
            topk_weights,
            routed1,
            routed2,
            shared,
            sym_buffer.workspace,
            sym_buffer._graph_handle,
            c.receive_capacity_rows,
            i,
            c.shared_experts,
            save_routed,
            save_shared,
            routed_format,
            shared_format,
            activation_clamp,
        )
        return (
            y,
            None,
            (a, b) if save_routed else None,
            (sa, sb) if save_shared else None,
        )
    y, a, b, sa, sb = allocate_outputs(
        x, c.receive_capacity_rows, i, c.shared_experts, save_routed, save_shared
    )
    routed_ab = (a, b) if save_routed else None
    shared_ab = (sa, sb) if save_shared else None
    sym_buffer.launch(
        x,
        topk_ids,
        topk_weights,
        routed1,
        routed2,
        y,
        shared,
        routed_weight_format=routed_format,
        shared_weight_format=shared_format,
        activation_clamp=activation_clamp,
        routed_reserve=routed_ab,
        shared_reserve=shared_ab,
    )
    return y, None, routed_ab, shared_ab
