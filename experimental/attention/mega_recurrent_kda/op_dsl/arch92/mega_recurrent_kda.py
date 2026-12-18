# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA 的 Host 调度选型、编译、下发与 Native 导出。"""

from __future__ import annotations

import math

import cannbotdsl
import torch
from cannbotdsl import dtypes, TensorSpec
from cannbotdsl.aot import compile_cache, export

if __package__:
    from .mega_recurrent_kda_common import (
        architecture,
        BATCH_TILE,
        BETA_TILE,
        conv_strides,
        conv_view,
        D,
        HIDDEN_SIZE,
        INPUT_PROJECTION_K_PANEL,
        physical_span,
        PROJECTION_ROW_GROUP,
        S8_SEQUENCE_LENGTH,
        TILE,
        TP16_HEADS,
        TP4_HEADS,
        TP8_HEADS,
        _INPUT_PANEL_BLOCK_SCHEDULE,
        _TILED_SCHEDULES,
    )
    from .mega_recurrent_kda_kernel import FusedSequence, MAX_PACKED_SEQUENCE
    from .mega_recurrent_kda_kernel_s8 import (
        _BETA_GRID_TILES,
        _BETA_GRID_VARIANT,
        _S8_HEADS,
    )
    from .mega_recurrent_kda_validation import InputValidation, KDAExecutionGuard
else:
    from mega_recurrent_kda_common import (
        architecture,
        BATCH_TILE,
        BETA_TILE,
        conv_strides,
        conv_view,
        D,
        HIDDEN_SIZE,
        INPUT_PROJECTION_K_PANEL,
        physical_span,
        PROJECTION_ROW_GROUP,
        S8_SEQUENCE_LENGTH,
        TILE,
        TP16_HEADS,
        TP4_HEADS,
        TP8_HEADS,
        _INPUT_PANEL_BLOCK_SCHEDULE,
        _TILED_SCHEDULES,
    )
    from mega_recurrent_kda_kernel import FusedSequence, MAX_PACKED_SEQUENCE
    from mega_recurrent_kda_kernel_s8 import (
        _BETA_GRID_TILES,
        _BETA_GRID_VARIANT,
        _S8_HEADS,
    )
    from mega_recurrent_kda_validation import InputValidation, KDAExecutionGuard


SUPPORTED_HEAD_COUNTS = (TP16_HEADS, TP8_HEADS, TP4_HEADS)
_INPUT_PANEL_SCHEDULE = "sequence_group_conv"
_INPUT_K_PANEL = INPUT_PROJECTION_K_PANEL
_INPUT_K_PANEL_256 = 2 * TILE
_SHORT_SEQUENCE = S8_SEQUENCE_LENGTH // 2
_PANEL_LENGTHS = (_SHORT_SEQUENCE, S8_SEQUENCE_LENGTH, MAX_PACKED_SEQUENCE)

# Direct QKV does not use the raw workspace. Give the two promoted group
# widths separate scalar contracts so the Native exporter can keep both.
_GROUP_RAW_SLOT = {2: (dtypes.int32, 0), 4: (dtypes.float32, 0.0)}
_FA_WORKSPACE_PLACEHOLDERS = {
    **{
        name: (s.fa_slot, 0.0 if s.fa_slot == dtypes.float32 else 0)
        for name, s in _TILED_SCHEDULES.items()
    },
    _BETA_GRID_VARIANT: (dtypes.int64, 0),
}
_SMALL_DECODE_TILES = (BATCH_TILE, BATCH_TILE * 2, BATCH_TILE * 4, TILE)
_SEQUENCE_GRID_TILES = (*_SMALL_DECODE_TILES[:-1], None)
_AIC64_CORE_COUNT = 64


def _projection_slots(variant, panel_k, qkv_conv):
    # Keep distinct Native contracts via the unused Fa and direct output slots.
    if panel_k > TILE:
        if variant == _INPUT_PANEL_BLOCK_SCHEDULE:
            if panel_k == _INPUT_K_PANEL_256:
                if qkv_conv:
                    return (dtypes.int64, 0), dtypes.int64
                return (dtypes.float32, 0.0), dtypes.float32
            return (dtypes.float32, 0.0), dtypes.int64
        if variant == _INPUT_PANEL_SCHEDULE:
            return (dtypes.float32, 0.0), dtypes.float32
        if variant == _BETA_GRID_VARIANT:
            return _FA_WORKSPACE_PLACEHOLDERS[variant], dtypes.float32
    output = (
        _TILED_SCHEDULES[variant].output_slot
        if variant in _TILED_SCHEDULES
        else dtypes.int64
    )
    return _FA_WORKSPACE_PLACEHOLDERS[variant], output


def specification(
    heads,
    stride,
    cu_dtype,
    qkv_conv=False,
    row_tile=None,
    variant=_INPUT_PANEL_BLOCK_SCHEDULE,
    public_wave=False,
    wave_tiles=1,
    packed_conv=False,
    panel_k=TILE,
):
    # Small S8 inputs use one static row tile for all projections.
    balanced = variant == _BETA_GRID_VARIANT
    if balanced:
        t = r = row_tile
        b = row_tile // S8_SEQUENCE_LENGTH
    elif public_wave:
        # The overlapped producer/consumer requires at least two padded row tiles.
        # These bounds also give its Native export a distinct call contract.
        t = cannbotdsl.Dim("tokens", min=TILE + 1)
        r = cannbotdsl.Dim("rows", min=2 * TILE, multiple_of=TILE)
        b = cannbotdsl.Dim("batch", min=1)
    else:
        t = cannbotdsl.Dim("tokens", min=1)
        r = (
            row_tile
            if row_tile is not None
            else cannbotdsl.Dim("rows", min=TILE, multiple_of=TILE)
        )
        b = cannbotdsl.Dim("batch", min=1)
    bf, fp = dtypes.bfloat16, dtypes.float32

    def nd(shape, dtype=bf):
        return TensorSpec(shape, dtype)

    def nz(shape):
        return TensorSpec(shape, bf, storage_format="nz")

    def span(name, dtype=bf):
        return nd((cannbotdsl.Dim(name, min=1),), dtype)

    p = heads * D
    bw = ((heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE
    fa_slot, direct_slot = _projection_slots(variant, panel_k, qkv_conv)
    fa_fp_spec = fa_slot[0]
    input_flat = stride == conv_strides(heads)[0]
    if input_flat:
        flat_wc_spec = nd((4, 3 * p))
    else:
        flat_wc_spec = dtypes.int32 if balanced else dtypes.int64
    output_slot = direct_slot
    return (
        nd((t, HIDDEN_SIZE)),
        nd((t, HIDDEN_SIZE)),
        nd((r, HIDDEN_SIZE)),
        nz((3 * p, HIDDEN_SIZE)),
        nz((D, HIDDEN_SIZE)),
        nz((p, D)),
        nz((heads, HIDDEN_SIZE)),
        nz((p, HIDDEN_SIZE)),
        nd((D,), fp),
        nz((HIDDEN_SIZE, p)),
        TensorSpec((3, heads, 4, D), bf, stride=stride),
        flat_wc_spec,
        span("conv"),
        span("checkpoint", fp),
        nd((b,), dtypes.int32),
        nd((b,), dtypes.int32),
        # Uniform BSH binds state_indices as the prefix.
        # Sharing the batch dimension also distinguishes packed and unpacked Native entries.
        nd(
            (
                b
                if packed_conv or (input_flat and balanced)
                else cannbotdsl.Dim("prefix_count", min=1),
            ),
            cu_dtype,
        ),
        nd((heads,), fp),
        nd((heads, D), fp),
        span("u", fp),
        span("k", dtypes.float16),
        span("decay", fp),
        # Use an unused scalar in the legacy raw-workspace argument position.
        _raw_slot(public_wave, wave_tiles)[0] if qkv_conv else nd((r, 3 * p), fp),
        fa_fp_spec,
        nd((r, D)),
        nd((r, p)),
        nd((r, bw)),
        nd((r, p)),
        nd((r, 3 * p)),
        nd((r, p)),
        output_slot,
        *([dtypes.int64] * 7),
        *([fp] * 3),
        dtypes.int64,
    )


def _compile_sequence(
    heads,
    stride,
    cu_dtype,
    qkv_conv=False,
    row_tile=None,
    variant=_INPUT_PANEL_BLOCK_SCHEDULE,
    panel_k=TILE,
    public_wave=False,
    wave_tiles=1,
    packed_conv=False,
):
    # OpKit factory arguments must be scalars. Zero denotes a dynamic row count.
    return _compile_variant(
        heads,
        conv_strides(heads).index(stride),
        cu_dtype,
        qkv_conv,
        row_tile or 0,
        variant,
        panel_k,
        public_wave,
        wave_tiles,
        packed_conv,
    )


@compile_cache
def _compile_variant(
    heads,
    layout,
    cu_dtype,
    qkv_conv,
    row_tile,
    variant,
    panel_k,
    public_wave,
    wave_tiles,
    packed_conv,
):
    stride = conv_strides(heads)[layout]
    row_tile = row_tile or None
    return cannbotdsl.compile(
        FusedSequence(
            heads,
            1,
            qkv_conv=qkv_conv,
            row_tile=row_tile,
            variant=variant,
            flat_conv=stride == conv_strides(heads)[0],
            panel_k=panel_k,
            wave=public_wave,
            wave_tiles=wave_tiles,
            packed_conv=packed_conv,
        ).run,
        *specification(
            heads,
            stride,
            cu_dtype,
            qkv_conv=qkv_conv,
            row_tile=row_tile,
            variant=variant,
            public_wave=public_wave,
            wave_tiles=wave_tiles,
            packed_conv=packed_conv,
            panel_k=panel_k,
        ),
    )


def _direct_exports(heads, stride, row_counts):
    # The first and last legal batches for each row count cover both partial
    # and full tiles, including the threshold for two complete wave groups.
    schedules = set()
    for length in range(1, TILE + 1):
        if TILE % length:
            continue
        for count in row_counts:
            for tokens in ((count - 1) * TILE + length, count * TILE):
                shape = (tokens // length, length, HIDDEN_SIZE)
                for cores in architecture().mega_quotas:
                    schedule = _default_projection_schedule(tokens, heads, cores)
                    packed, span, panel = _tile_options(
                        shape, heads, cores, stride, schedule, TILE, True
                    )
                    schedules.add((schedule, packed, span, panel))
    return sorted(schedules)


def export_sequence(heads):
    flat, per_head, shared = conv_strides(heads)
    # Beyond this bound the projection and wave schedules have saturated.
    row_counts = range(2, max(PROJECTION_ROW_GROUP, _AIC64_CORE_COUNT) + 1)
    for stride in (flat, per_head, shared):
        # Uniform sequences use int32 state_indices as their prefix placeholder.
        for schedule, packed, span, panel in _direct_exports(heads, stride, row_counts):
            _compile_sequence(
                heads,
                stride,
                dtypes.int32,
                qkv_conv=True,
                variant=schedule,
                panel_k=panel,
                packed_conv=packed,
                public_wave=bool(span),
                wave_tiles=span or 1,
            )
        # TH and unpaired streams can use any positive quota.
        for schedule in _TILED_SCHEDULES:
            tiles = (
                _SEQUENCE_GRID_TILES if schedule == "sequence_block_conv" else (None,)
            )
            for dtype in (dtypes.int32, dtypes.int64):
                for tile in tiles:
                    _compile_sequence(
                        heads, stride, dtype, row_tile=tile, variant=schedule
                    )
        if heads in _S8_HEADS and stride in (flat, per_head):
            for tile in _BETA_GRID_TILES:
                _compile_sequence(
                    heads,
                    stride,
                    dtypes.int32,
                    row_tile=tile,
                    variant=_BETA_GRID_VARIANT,
                )

    # Wider panels for single-tile BSH inputs require flat weights.
    for schedule, tiles in (
        (_INPUT_PANEL_BLOCK_SCHEDULE, _SMALL_DECODE_TILES),
        (_BETA_GRID_VARIANT, _BETA_GRID_TILES),
    ):
        for tile in tiles:
            panel = _single_input_panel(heads, tile)
            if panel:
                row_tile = (
                    None
                    if tile == TILE and schedule == _INPUT_PANEL_BLOCK_SCHEDULE
                    else tile
                )
                _compile_sequence(
                    heads,
                    flat,
                    dtypes.int32,
                    row_tile=row_tile,
                    variant=schedule,
                    panel_k=panel,
                )


def _sequence_grid_row_tile(hidden):
    tokens = hidden.shape[0] if hidden.ndim == 2 else hidden.shape[0] * hidden.shape[1]
    for row_tile in _SEQUENCE_GRID_TILES[:-1]:
        if tokens <= row_tile:
            return row_tile
    return None


def _sequence_schedule(hidden, stride, heads, cores):
    tokens = hidden.shape[0] if hidden.ndim == 2 else hidden.shape[0] * hidden.shape[1]
    schedule = _default_projection_schedule(tokens, heads, cores)
    tile = _sequence_grid_row_tile(hidden)
    if (
        hidden.ndim != 3
        or heads not in _S8_HEADS
        or cores not in architecture().mega_quotas
    ):
        return schedule, False, tile
    flat, per_head, shared = conv_strides(heads)
    length = hidden.shape[1]
    small = (
        length == S8_SEQUENCE_LENGTH
        and stride in (flat, per_head)
        and tokens in _BETA_GRID_TILES
    )
    direct = tokens > TILE and length > 0 and TILE % length == 0
    if stride not in (flat, per_head, shared) or not (small or direct):
        return schedule, False, tile
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(hidden.device))
    if (info.cube_core_num, info.vector_core_num) != (cores, cores):
        return schedule, False, tile
    if small:
        return _BETA_GRID_VARIANT, False, tokens
    return schedule, direct, tile


def _default_projection_schedule(tokens, heads, cores):
    rows = (tokens + TILE - 1) // TILE
    qkv_columns = 3 * heads * D // TILE
    gate_columns = heads * D // TILE
    # Narrow projections share input only if paired QKV tasks still fill the launch.
    if (
        rows > 1
        and 2 * (qkv_columns + gate_columns) <= cores
        and rows * (qkv_columns // 2) >= cores
    ):
        return "sequence_pair_conv"
    if rows >= PROJECTION_ROW_GROUP:
        return "sequence_group_conv"
    return "sequence_block_conv"


def _raw_slot(public_wave, width):
    if public_wave and width > 1:
        return _GROUP_RAW_SLOT[width]
    return dtypes.int64, 0


def _wave_width(batch, length, heads, cores):
    # One recurrent work item per (sequence, head). The smallest whole-tile
    # group whose task count divides evenly across the available workers.
    tasks_per_tile = (TILE // length) * heads
    width = cores // math.gcd(cores, tasks_per_tile)
    if width > 1 and batch * length < 2 * width * TILE:
        return 0
    return width


def _public_wave_span(batch, length, heads, cores, stride):
    if cores != _AIC64_CORE_COUNT:
        return 0
    width = _wave_width(batch, length, heads, cores)
    if width == 1 or (width in _GROUP_RAW_SLOT and stride == conv_strides(heads)[0]):
        return width
    return 0


def _single_input_panel(heads, tile):
    if tile < TILE or heads == TP4_HEADS:
        return _INPUT_K_PANEL
    if heads == TP8_HEADS:
        return _INPUT_K_PANEL_256
    return None


def _packed_input_panel(heads, length, tokens, schedule):
    if schedule not in (_INPUT_PANEL_BLOCK_SCHEDULE, _INPUT_PANEL_SCHEDULE):
        return None
    tiles, tail = divmod(tokens, TILE)
    # Keep the default K tile for partial S4 tiles and narrow S4 projections.
    if length == _SHORT_SEQUENCE and (tail or heads == TP16_HEADS):
        return None
    if heads == TP16_HEADS:
        return _INPUT_K_PANEL if not tail and tiles > 2 else None
    if heads == TP8_HEADS:
        return _INPUT_K_PANEL if not tail else None
    if heads == TP4_HEADS:
        return _INPUT_K_PANEL_256 if tokens <= 2 * TILE else _INPUT_K_PANEL
    return None


def _public_input_panel(shape, heads, cores, stride, schedule, tile, packed_conv):
    if (
        len(shape) != 3
        or cores != _AIC64_CORE_COUNT
        or shape[1] not in _PANEL_LENGTHS
        or shape[2] % INPUT_PROJECTION_K_PANEL
    ):
        return None
    flat, per_head, _ = conv_strides(heads)
    tokens = shape[0] * shape[1]
    if tokens <= TILE and schedule in (_INPUT_PANEL_BLOCK_SCHEDULE, _BETA_GRID_VARIANT):
        return _single_input_panel(heads, tile) if stride == flat else None
    if packed_conv:
        # Per-head Conv keeps its own weight layout while QKV and Z reuse the wide projection schedule.
        panel = _packed_input_panel(heads, shape[1], tokens, schedule)
        if stride == flat or (stride == per_head and panel == _INPUT_K_PANEL):
            return panel
    return None


def _tile_options(shape, heads, cores, stride, schedule, tile, qkv_conv):
    # The direct handoff guarantees uniform, whole sequences per tile.
    packed = qkv_conv and shape[0] >= 2 and shape[1] <= MAX_PACKED_SEQUENCE
    span = (
        _public_wave_span(shape[0], shape[1], heads, cores, stride) if qkv_conv else 0
    )
    panel = _public_input_panel(shape, heads, cores, stride, schedule, tile, packed)
    return packed, span, panel or TILE


def execute_sequence(a, prefix, cores, heads):
    hidden = a["hidden_states"]
    weight = a["conv1d_weight"]
    wc = conv_view(weight, heads)
    stride = tuple(wc.stride())
    kernel_variant, qkv_conv, row_tile = _sequence_schedule(
        hidden, stride, heads, cores
    )
    x = hidden.view(-1, HIDDEN_SIZE)
    tile = row_tile if row_tile is not None else TILE
    rows = ((x.shape[0] + tile - 1) // tile) * tile
    uniform = hidden.ndim == 3
    packed_conv, span, panel_k = _tile_options(
        hidden.shape, heads, cores, stride, kernel_variant, tile, qkv_conv
    )
    public_wave = bool(span)
    wave_tiles = span or 1
    cu = a["state_indices"] if uniform else a["cu_seqlens"]
    dtype = dtypes.int64 if cu.dtype == torch.int64 else dtypes.int32

    def work(width, dtype=torch.bfloat16):
        return torch.empty((rows, width), dtype=dtype, device=x.device)

    p = heads * D
    out = torch.empty_like(x)
    padded = x if x.shape[0] == rows else work(HIDDEN_SIZE)
    flat_wc = weight if stride == conv_strides(heads)[0] else 0
    fa_slot, direct_slot = _projection_slots(kernel_variant, panel_k, qkv_conv)
    fa_fp = fa_slot[1]
    projected = 0.0 if direct_slot == dtypes.float32 else 0
    buffers = (
        _raw_slot(public_wave, wave_tiles)[1]
        if qkv_conv
        else work(3 * p, torch.float32),
        fa_fp,
        work(D),
        work(p),
        work(((heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE),
        work(p),
        work(3 * p),
        work(p),
        projected,
    )
    entry = _compile_sequence(
        heads,
        stride,
        dtype,
        qkv_conv=qkv_conv,
        row_tile=row_tile,
        variant=kernel_variant,
        panel_k=panel_k,
        public_wave=public_wave,
        wave_tiles=wave_tiles,
        packed_conv=packed_conv,
    )
    entry(
        out,
        x,
        padded,
        a["qkv_projection_weight"],
        a["decay_projection_a_weight"],
        a["decay_projection_b_weight"],
        a["beta_projection_weight"],
        a["output_gate_projection_weight"],
        a["output_norm_weight"],
        a["output_projection_weight"],
        wc,
        flat_wc,
        physical_span(a["conv_state"]),
        physical_span(a["checkpoint_state"]),
        a["state_indices"],
        a["conv_num_accepted_tokens"],
        cu,
        a["A_log"],
        a["dt_bias"],
        physical_span(a["replay_u"]),
        physical_span(a["replay_k"]),
        physical_span(a["replay_decay"]),
        *buffers,
        a["conv_state"].stride(0),
        a["checkpoint_state"].stride(0),
        a["replay_u"].stride(0),
        a["replay_k"].stride(0),
        a["replay_decay"].stride(0),
        a["replay_u"].shape[2],
        a["hidden_states"].shape[1] if uniform else 0,
        a["scale"],
        a["lower_bound"],
        a["rms_norm_eps"],
        cores,
    )
    return out.view(a["hidden_states"].shape)


def _execute_mega(arguments):
    tensors = InputValidation.mega_metadata(arguments)
    writable = ("conv_state", "replay_u", "replay_k", "replay_decay")
    cores = InputValidation.real_boundary(tensors, writable)
    with KDAExecutionGuard.ordered(tensors, writable) as launch:
        prefix = InputValidation.validate_mega_values(arguments)
        heads = arguments["beta_projection_weight"].shape[0]
        result = launch(execute_sequence, arguments, prefix, cores, heads)
        globals()["_last_backend"] = "variable_length"
        return result


@KDAExecutionGuard.on_device
def mega_recurrent_kda(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_gate_projection_weight: torch.Tensor,
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-5,
    cu_seqlens: torch.Tensor | None = None,
):
    """通过 PA 状态池和记录池回放 BSH/TH 序列。

    所有池均有 block_num 个块，并通过 state_indices[b] 寻址。
    仅第 0 轴允许非连续，各池独立使用自己的 stride(0)。
    replay 形状为 [block_num,N,S,D]；U、K、decay 分别为 FP32、FP16、FP32。
    当前 D=128。S 表示记录的 token 容量，必须覆盖每个请求的序列长度。
    块 0 是有效块，checkpoint_state 保持只读。
    返回 (out,conv_state,replay_u,replay_k,replay_decay)，后四项与同名输入互为别名。
    """
    out = _execute_mega(locals().copy())
    return out, conv_state, replay_u, replay_k, replay_decay


@export("mega_recurrent_kda")
def export_mega_recurrent_kda():
    """Export every TP through the OpKit batchable factory."""
    for heads in SUPPORTED_HEAD_COUNTS:
        export_sequence(heads)
