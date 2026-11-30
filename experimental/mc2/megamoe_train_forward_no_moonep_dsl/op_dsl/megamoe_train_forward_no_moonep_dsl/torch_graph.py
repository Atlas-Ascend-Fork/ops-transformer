"""FX boundary for the fixed-owner training forward launch."""

from hashlib import sha256

import torch

from .runtime import _GRAPH_BUFFERS


def allocate_outputs(
    x, receive_capacity, intermediate, shared_experts, save_routed, save_shared
):
    routed_shape = (receive_capacity, intermediate)
    shared_shape = (shared_experts, x.shape[0], intermediate)
    a = x.new_empty(routed_shape) if save_routed else None
    b = x.new_empty(routed_shape) if save_routed else None
    sa = x.new_empty(shared_shape) if save_shared else None
    sb = x.new_empty(shared_shape) if save_shared else None
    return torch.empty_like(x), a, b, sa, sb


def _graph_outputs(
    x, receive_capacity, intermediate, shared_experts, save_routed, save_shared
):
    # In a mutable Torch schema auto-functionalization requires plain Tensor outputs.
    outputs = allocate_outputs(
        x, receive_capacity, intermediate, shared_experts, save_routed, save_shared
    )
    return tuple(t if t is not None else x.new_empty((0,)) for t in outputs)


def _forward_npu(
    x,
    ids,
    alpha,
    w1,
    w2,
    shared,
    workspace,
    handle,
    receive_capacity,
    intermediate,
    shared_experts,
    save_routed,
    save_shared,
    routed_format,
    shared_format,
    clamp,
):
    buffer = _GRAPH_BUFFERS.get(handle)
    if buffer is None:
        raise RuntimeError("The MegaMoE graph's symmetric buffer is no longer live")
    c = buffer.capacity
    if (receive_capacity, intermediate, shared_experts) != (
        c.receive_capacity_rows,
        c.intermediate,
        c.shared_experts,
    ):
        raise RuntimeError("MegaMoE graph metadata differs from its symmetric buffer")
    outputs = _graph_outputs(
        x, receive_capacity, intermediate, shared_experts, save_routed, save_shared
    )
    y, a, b, sa, sb = outputs
    buffer.launch(
        x,
        ids,
        alpha,
        w1,
        w2,
        y,
        shared,
        routed_reserve=(a, b) if save_routed else None,
        shared_reserve=(sa, sb) if save_shared else None,
        routed_weight_format=routed_format,
        shared_weight_format=shared_format,
        activation_clamp=clamp,
        graph_workspace=workspace,
    )
    return outputs


def _forward_fake(
    x,
    ids,
    alpha,
    w1,
    w2,
    shared,
    workspace,
    handle,
    receive_capacity,
    intermediate,
    shared_experts,
    save_routed,
    save_shared,
    routed_format,
    shared_format,
    clamp,
):
    return _graph_outputs(
        x, receive_capacity, intermediate, shared_experts, save_routed, save_shared
    )


# The source package and a vendored wheel can coexist with independent buffer registries.
_NAMESPACE = (
    "cannbot_dsl_megamoe_train_" + sha256(__package__.encode()).hexdigest()[:16]
)
_LIBRARY = torch.library.Library(_NAMESPACE, "FRAGMENT")
# Workspace mutation also orders launches that communicate through this buffer's peer window.
_LIBRARY.define(
    "forward(Tensor x, Tensor ids, Tensor alpha, Tensor[] w1, Tensor[] w2, Tensor[] shared, "
    "Tensor(a!) workspace, int handle, int receive_capacity, int intermediate, int shared_experts, "
    "bool save_routed, bool save_shared, str routed_format, str? shared_format, float? clamp) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor)"
)
_LIBRARY.impl("forward", _forward_npu, "PrivateUse1")
torch.library.register_fake(f"{_NAMESPACE}::forward", _forward_fake)
forward_graph = getattr(torch.ops, _NAMESPACE).forward.default
