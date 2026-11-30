"""Native ABI and caller-owned UBMEM state for fixed-owner mode1."""

import json
import math
import platform
import struct
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from hashlib import file_digest, sha256
from inspect import getfile
from itertools import count
from pathlib import Path
from weakref import WeakValueDictionary

from .common import completion, config as config_module
from .common.compiler import compile_isolated, training_compile_scope
from .common.config import FixedOwnerConfig, local_unpermute_enabled
from .w16a16.layout import W16Layout
from .w8a8.layout import FixedOwnerLayout


EP_SIZE = 8
W8_PRECISION = FixedOwnerLayout.precision
W16_PRECISION = W16Layout.precision
DEFAULT_PRECISION = W16_PRECISION
PRECISIONS = (W8_PRECISION, W16_PRECISION)
DEFAULT_ACTIVATION_CLAMP = 10.0
# Halfway between the largest finite FP32 and 2**128.
FP32_OVERFLOW_MIDPOINT = float.fromhex("0x1.ffffffp127")
_WINDOW_INSTANCES = {}
_GRAPH_HANDLES = count()
_GRAPH_BUFFERS = WeakValueDictionary()


def validate_precision(precision):
    if not isinstance(precision, str) or precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")


def create_layout(config, precision):
    validate_precision(precision)
    return (FixedOwnerLayout if precision == W8_PRECISION else W16Layout)(config)


def normalize_activation_clamp(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value < FP32_OVERFLOW_MIDPOINT:
        raise ValueError(
            "activation_clamp must be None or a finite nonnegative FP32 number"
        )
    # Large Python ints can lose a tie-breaking bit if first cast to float.
    if type(value) is int and value > 2**53:
        spacing = 1 << (value.bit_length() - 24)
        units = value // spacing
        remainder = value % spacing
        if remainder > spacing // 2 or (remainder == spacing // 2 and units % 2):
            units += 1
        return float(units * spacing)
    # Python scalar arithmetic also works inside full-graph capture.
    exponent = math.frexp(value)[1]
    spacing = 2.0 ** max(exponent - 24, -149)
    return round(value / spacing) * spacing


@dataclass(frozen=True)
class ProgramOptions:
    routed_weight_format: str
    shared_weight_format: str | None
    activation_clamp: float | None

    @property
    def weight_formats(self):
        return {
            "routed": self.routed_weight_format,
            "shared": self.shared_weight_format,
        }


def program_options(
    layout,
    routed_weight_format=None,
    shared_weight_format=None,
    activation_clamp=DEFAULT_ACTIVATION_CLAMP,
):
    default_format = "nz" if layout.precision == W8_PRECISION else "nd"
    allowed = ("nd", "nz")
    routed = default_format if routed_weight_format is None else routed_weight_format
    shared = None
    if layout.config.shared_experts:
        shared = (
            default_format if shared_weight_format is None else shared_weight_format
        )
        if not isinstance(shared, str) or shared not in allowed:
            raise ValueError(f"shared_weight_format must be one of {allowed}")
    if not isinstance(routed, str) or routed not in allowed:
        raise ValueError(f"routed_weight_format must be one of {allowed}")
    return ProgramOptions(routed, shared, normalize_activation_clamp(activation_clamp))


def _packed_weight_specs(dsl, experts, k, n, weight_format):
    payload_shape = (
        (experts, n, k) if weight_format == "nd" else (experts, k // 32, n, 32)
    )
    return (
        dsl.TensorSpec(payload_shape, dsl.dtypes.uint8),
        dsl.TensorSpec((experts, n, k // 64, 2), dsl.dtypes.uint8),
    )


def _bf16_weight_specs(dsl, experts, k, n, weight_format):
    payload_shape = (
        (experts, n, k) if weight_format == "nd" else (experts, k // 16, n, 16)
    )
    return (dsl.TensorSpec(payload_shape, dsl.dtypes.bfloat16),)


def _program_key(config, save_routed, save_shared, options):
    if type(save_routed) is not bool or type(save_shared) is not bool:
        raise ValueError("A/B reserve flags must be bools")
    if save_shared and not config.shared_experts:
        raise ValueError("shared A/B reserve requires shared experts")
    return config.tokens, save_routed, save_shared, options


def _fixed_compile_scope(
    c, layout, source_dir, save_routed, save_shared, kernel, options
):
    local_unpermute = local_unpermute_enabled(c)

    def adapt_completion(source):
        if not c.shared_experts:
            return source, 0
        if local_unpermute:
            cube = source.split("if ASCEND_IS_AIC {", 1)[1].split(
                "if ASCEND_IS_AIV {", 1
            )[0]
            if "__asc_aicore::asc_atomic_add(" in cube:
                raise RuntimeError(
                    "local Unpermute must use per-core retirement stores"
                )
            return source, 0
        offset = layout.regions["workspace.shared_output_ready"].offset
        return completion.native_shared_completion(source, offset, kernel)

    # The DSL hashes its own input before the native completion adapter runs.
    cache_inputs = (
        [
            sha256(Path(path).read_bytes()).hexdigest()
            for path in (
                __file__,
                completion.__file__,
                getfile(type(layout)),
                config_module.__file__,
            )
        ],
        asdict(c),
        {name: asdict(region) for name, region in layout.regions.items()},
        layout.peer_bytes,
        layout.local_bytes,
        local_unpermute,
        save_routed,
        save_shared,
        asdict(options),
    )
    cache_digest = sha256(json.dumps(cache_inputs, sort_keys=True).encode()).hexdigest()

    return training_compile_scope(
        kernel=kernel,
        atomic_adapter=adapt_completion,
        adapter_cache_tag=f"fixed-completion:{cache_digest}",
        default_source_dir=source_dir,
    )


def build_program(
    config,
    layout=None,
    *,
    source_dir=None,
    save_routed=False,
    save_shared=False,
    routed_weight_format=None,
    shared_weight_format=None,
    activation_clamp=DEFAULT_ACTIVATION_CLAMP,
):
    """Build the callable used by both the AOT and the public tensor entry."""
    import os

    layout = FixedOwnerLayout(config) if layout is None else layout
    if layout.config != config:
        raise ValueError("native layout must match the compiled configuration")
    options = program_options(
        layout, routed_weight_format, shared_weight_format, activation_clamp
    )
    _program_key(config, save_routed, save_shared, options)
    if os.environ.get("CANNBOTDSL_PIPE_STAGE") in ("transform", "translate"):
        # These SDK inspection modes return a stub and never invoke Bisheng.
        return _compile_program(
            config, layout, source_dir, save_routed, save_shared, options, adapt=False
        )
    return compile_isolated(
        config, layout.precision, source_dir, save_routed, save_shared, options
    )


def _compile_program(
    c, layout, source_dir, save_routed, save_shared, options, *, adapt
):
    from contextlib import nullcontext

    import cannbotdsl as dsl

    from .schedule.factory import make_fixed_owner_forward

    d, spec = dsl.dtypes, dsl.TensorSpec
    if layout.precision == W8_PRECISION:
        weight_specs, weights_per_projection = _packed_weight_specs, 2
        kernel = "FixedOwnerForward"
    else:
        weight_specs, weights_per_projection = _bf16_weight_specs, 1
        kernel = "W16Forward"
    scope = (
        _fixed_compile_scope(
            c, layout, source_dir, save_routed, save_shared, kernel, options
        )
        if adapt
        else nullcontext()
    )

    shared = (None,) * (2 * weights_per_projection)
    if c.shared_experts:
        shared = (
            *weight_specs(
                dsl,
                c.shared_experts,
                c.hidden,
                2 * c.intermediate,
                options.shared_weight_format,
            ),
            *weight_specs(
                dsl,
                c.shared_experts,
                c.intermediate,
                c.hidden,
                options.shared_weight_format,
            ),
        )
    routed_ab = (
        spec((c.receive_capacity_rows, c.intermediate), d.bfloat16)
        if save_routed
        else None
    )
    shared_ab = (
        spec((c.shared_experts, c.tokens, c.intermediate), d.bfloat16)
        if save_shared
        else None
    )

    with scope:
        return dsl.compile(
            make_fixed_owner_forward(layout, activation_clamp=options.activation_clamp),
            spec((c.tokens, c.hidden), d.bfloat16),
            spec((c.tokens, c.topk), d.int32),
            spec((c.tokens, c.topk), d.float32),
            *weight_specs(
                dsl,
                c.local_experts,
                c.hidden,
                2 * c.intermediate,
                options.routed_weight_format,
            ),
            *weight_specs(
                dsl,
                c.local_experts,
                c.intermediate,
                c.hidden,
                options.routed_weight_format,
            ),
            spec((c.ranks,), d.int64),
            d.int64,
            spec((layout.local_bytes,), d.uint8),
            spec((c.tokens, c.hidden), d.bfloat16),
            *shared,
            routed_ab,
            routed_ab,
            shared_ab,
            shared_ab,
        )


@dataclass(eq=False)
class MegaMoETrainingSymmetricBuffer:
    group: object
    device: object
    capacity: FixedOwnerConfig
    layout: FixedOwnerLayout | W16Layout
    context: object
    peer_bases: object
    rank: int
    workspace: object
    installed_provider_path: (
        Callable[[FixedOwnerConfig, str, bool, bool], Path] | None
    ) = field(default=None, repr=False)
    _programs: dict = field(default_factory=dict, init=False, repr=False)
    _layouts: dict = field(default_factory=dict, init=False, repr=False)
    _graph_handle: int = field(init=False, repr=False)

    def __post_init__(self):
        self._graph_handle = next(_GRAPH_HANDLES)
        _GRAPH_BUFFERS[self._graph_handle] = self

    @property
    def precision(self):
        return self.layout.precision

    def layout_for(self, tokens):
        if tokens not in self._layouts:
            layout = create_layout(
                replace(self.capacity, tokens=tokens), self.precision
            )
            if (
                layout.peer_bytes != self.layout.peer_bytes
                or layout.local_bytes > self.layout.local_bytes
            ):
                raise ValueError("live layout exceeds the initialized symmetric buffer")
            self._layouts[tokens] = layout
        return self._layouts[tokens]

    def bind_program(
        self,
        tokens,
        program,
        *,
        save_routed=False,
        save_shared=False,
        routed_weight_format=None,
        shared_weight_format=None,
        activation_clamp=DEFAULT_ACTIVATION_CLAMP,
    ):
        """Install a saved provider and verify its paired compile.json before replay."""
        layout = self.layout_for(tokens)
        options = program_options(
            layout, routed_weight_format, shared_weight_format, activation_clamp
        )
        key = _program_key(layout.config, save_routed, save_shared, options)
        self._validate_program(
            Path(program.so_path), layout, save_routed, save_shared, options
        )
        self._programs[key] = program

    def _validate_program(
        self, binary, layout, save_routed, save_shared, options, *, installed=False
    ):
        manifest = json.loads(binary.with_name("compile.json").read_text())
        # Older manifests omitted the precision field for W8A8.
        if manifest.get("precision", W8_PRECISION) != self.precision:
            raise ValueError("AOT precision differs from the symmetric buffer")
        if (
            manifest["config"] != asdict(layout.config)
            or manifest["peer_bytes"] != layout.peer_bytes
            or manifest["local_bytes"] != layout.local_bytes
        ):
            raise ValueError(
                "AOT configuration or buffer layout differs from this invocation"
            )
        reserve_mode = manifest.get(
            "activation_reserves", {"routed": False, "shared": False}
        )
        if (
            not isinstance(reserve_mode, dict)
            or reserve_mode.get("routed") is not save_routed
            or reserve_mode.get("shared") is not save_shared
        ):
            raise ValueError("AOT A/B reserve mode differs from this invocation")
        defaults = program_options(layout)
        if (
            manifest.get("weight_formats", defaults.weight_formats)
            != options.weight_formats
        ):
            raise ValueError("AOT weight formats differ from this invocation")
        if (
            normalize_activation_clamp(
                manifest.get("activation_clamp", DEFAULT_ACTIVATION_CLAMP)
            )
            != options.activation_clamp
        ):
            raise ValueError("AOT activation_clamp differs from this invocation")
        with binary.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
                raise ValueError("AOT binary differs from its layout manifest")
        if installed:
            if (
                manifest["host_arch"] != platform.machine()
                or manifest["target"] != "dav-3510"
                or manifest["soc"] != "ascend950"
            ):
                raise ValueError(
                    "Native provider host architecture or Ascend target is incompatible"
                )
            with binary.with_suffix(".meta.json").open("rb") as stream:
                if (
                    file_digest(stream, "sha256").hexdigest()
                    != manifest["metadata_sha256"]
                ):
                    raise ValueError(
                        "Native provider metadata differs from its layout manifest"
                    )

    def program_for(
        self,
        tokens,
        *,
        save_routed=False,
        save_shared=False,
        routed_weight_format=None,
        shared_weight_format=None,
        activation_clamp=DEFAULT_ACTIVATION_CLAMP,
    ):
        """Resolve and cache the provider for these tokens and reserve outputs."""
        layout = self.layout_for(tokens)
        options = program_options(
            layout, routed_weight_format, shared_weight_format, activation_clamp
        )
        key = _program_key(layout.config, save_routed, save_shared, options)
        program = self._programs.get(key)
        if program is None:
            if self.installed_provider_path is None:
                program = build_program(
                    layout.config,
                    layout,
                    save_routed=save_routed,
                    save_shared=save_shared,
                    **asdict(options),
                )
            else:
                path = self.installed_provider_path(
                    layout.config, self.precision, save_routed, save_shared
                )
                self._validate_program(
                    path, layout, save_routed, save_shared, options, installed=True
                )
                from cannbotdsl import load

                program = load(str(path))
            self._programs[key] = program
        return program

    def launch(
        self,
        x,
        ids,
        alpha,
        w1,
        w2,
        y,
        shared,
        *,
        routed_reserve=None,
        shared_reserve=None,
        routed_weight_format=None,
        shared_weight_format=None,
        activation_clamp=DEFAULT_ACTIVATION_CLAMP,
        graph_workspace=None,
    ):
        tokens = x.shape[0]
        save_routed, save_shared = (
            routed_reserve is not None,
            shared_reserve is not None,
        )
        layout = self.layout_for(tokens)
        if graph_workspace is None:
            program = self.program_for(
                tokens,
                save_routed=save_routed,
                save_shared=save_shared,
                routed_weight_format=routed_weight_format,
                shared_weight_format=shared_weight_format,
                activation_clamp=activation_clamp,
            )
            workspace = self.workspace
        else:
            workspace = graph_workspace
            if (
                workspace.device != self.workspace.device
                or workspace.dtype != self.workspace.dtype
                or workspace.shape != self.workspace.shape
                or not workspace.is_contiguous()
                or workspace.data_ptr() != self.workspace.data_ptr()
            ):
                raise RuntimeError(
                    "MegaMoE graph must use the original symmetric buffer workspace"
                )
            options = program_options(
                layout, routed_weight_format, shared_weight_format, activation_clamp
            )
            program = self._programs.get(
                _program_key(layout.config, save_routed, save_shared, options)
            )
            if program is None or getattr(program, "closed", False):
                raise RuntimeError(
                    "Prewarm MegaMoE with sym_buffer.program_for() before torch.compile capture"
                )
        program(
            x,
            ids,
            alpha,
            *w1,
            *w2,
            self.peer_bases,
            self.rank,
            workspace[: layout.local_bytes],
            y,
            *shared,
            *(routed_reserve or ()),
            *(shared_reserve or ()),
        )


def create_symmetric_buffer(
    group, device, config, stream, *, precision=DEFAULT_PRECISION
):
    import torch
    from cannbotdsl.ops.distributed.context import (
        CommContext,
        CommEngine,
        get_comm_context,
    )

    layout = create_layout(config, precision)
    rank = torch.distributed.get_rank(group)
    comm_name = group._get_backend(device).get_hccl_comm_name(rank)
    instance = next(_WINDOW_INSTANCES.setdefault(comm_name, count()))
    context = get_comm_context(
        CommContext,
        comm_name,
        op_name=f"megamoe_train_mode1_ubmem_{instance:x}",
        comm_engine=CommEngine(
            protocol=CommEngine.Protocol.UBMEM,
            buffer_source=CommEngine.BufferSource.SELF_REGISTERED,
            buffer_size=layout.peer_bytes,
        ),
    )
    schema = CommContext.__cannbotdsl_datastruct_schema__
    offsets = {field.name: field.offset for field in schema.fields}
    raw = context.cpu().numpy().tobytes()
    context_rank = struct.unpack_from("=i", raw, offsets["rankId"])[0]
    context_size = struct.unpack_from("=i", raw, offsets["rankSize"])[0]
    if (context_rank, context_size) != (rank, config.ranks):
        raise RuntimeError("registered UBMEM context differs from the process group")
    addresses = struct.unpack_from(f"={config.ranks}q", raw, offsets["commBufferAddrs"])
    if any(address <= 0 or address % 512 for address in addresses):
        raise RuntimeError("UBMEM provider returned an invalid window address")
    peers = torch.tensor(addresses, dtype=torch.int64, device=device)
    workspace = torch.empty(layout.local_bytes, dtype=torch.uint8, device=device)
    workspace[: layout.initial_state_bytes].zero_()
    stream.synchronize()
    torch.distributed.barrier(group=group)
    return MegaMoETrainingSymmetricBuffer(
        group, device, config, layout, context, peers, rank, workspace
    )
