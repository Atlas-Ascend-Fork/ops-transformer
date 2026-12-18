# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega Recurrent KDA tests for arch92."""

import ast
import importlib
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


# Sequence dispatch and Native contracts
STATE_OUTPUTS = ("conv_state", "replay_u", "replay_k", "replay_decay")


@pytest.fixture(scope="module")
def sequence():
    tests = Path(__file__).resolve().parents[1]
    with pytest.MonkeyPatch.context() as patch:
        package = ModuleType("_s8_unified_test")
        package.__path__ = [str(tests.parent / "op_dsl" / "arch92")]
        patch.setitem(sys.modules, package.__name__, package)
        patch.syspath_prepend(str(tests))
        common = ops = importlib.import_module(package.__name__ + ".mega_recurrent_kda")
        from assets.impl.inputs import make

        yield common, ops, make


@pytest.fixture(scope="module")
def contracts(sequence):
    from cannbotdsl.aot.collection import observe
    from cannbotdsl.core.compiler import builder
    from cannbotdsl.core.compiler.function import ProviderCallable
    from cannbotdsl.core.contracts.codec import contract_digest

    common, ops, _ = sequence
    requests = []
    launches = []

    @observe
    def record(function, *_args, bound_call, **_kwargs):
        contract = bound_call.contract
        if function.__module__ == common.FusedSequence.__module__:
            receiver = bound_call.trace_arguments.get(bound_call.receiver_parameter)
            key = (function.__name__, contract_digest(contract))
            requests.append((key, dict(vars(receiver)) if receiver is not None else {}))
        return SimpleNamespace(
            so_path="",
            binary_key="",
            content_key="",
            symbol_name=function.__name__,
            contract=contract,
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builder, "compile_to_artifact", record)
        patch.setattr(
            ProviderCallable,
            "__call__",
            lambda self, *args, **kwargs: launches.append(args),
        )
        ops.export_mega_recurrent_kda()
        exported = {}
        for key, receiver in requests:
            assert exported.setdefault(key, receiver) == receiver
        assert len(requests) == len(exported) == 231
        yield exported, requests, launches
        common._compile_variant.cache_clear()


def run_sequence(
    sequence,
    contracts,
    monkeypatch,
    *,
    heads,
    batch,
    weight_layout,
    quota,
    length=8,
    lengths=None,
    input_layout="BSH",
    cu_dtype="int32",
):
    common, ops, make = sequence
    exported, requests, launches = contracts
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            current_stream=lambda _: None,
            is_current_stream_capturing=lambda: True,
        ),
        raising=False,
    )
    info = SimpleNamespace(
        npu_arch="dav-9201", cube_core_num=quota[0], vector_core_num=quota[1]
    )
    monkeypatch.setattr(common.cannbotdsl, "get_platform_info", lambda **_: info)
    args, _, _ = make(
        {
            "N": heads,
            "B": batch,
            "S": length,
            "lengths": lengths or [length] * batch,
            "layout": input_layout,
            "conv_weight_layout": weight_layout,
            "cu_dtype": cu_dtype,
            "replay_u_step": 2,
            "replay_k_step": 3,
            "replay_decay_step": 4,
        },
        device="meta",
    )
    launch_cores = min(quota)
    monkeypatch.setattr(ops.InputValidation, "real_boundary", lambda *_: launch_cores)
    common._compile_variant.cache_clear()
    requests.clear()
    launches.clear()
    with monkeypatch.context() as patch:
        if input_layout == "TH":
            # Meta tensors carry prefix metadata only. Test actual values separately.
            patch.setattr(ops.InputValidation, "validate_mega_values", lambda _: None)
        output, *updated_states = ops.mega_recurrent_kda(**args)
    assert output.shape == args["hidden_states"].shape
    assert all(
        updated is args[name]
        for updated, name in zip(updated_states, STATE_OUTPUTS, strict=True)
    )
    ((key, receiver),) = requests
    assert exported[key] == receiver
    (launch,) = launches
    assert launch[-1] == launch_cores
    return receiver, key, launch, args


@pytest.mark.parametrize(
    "heads,batch,quota",
    [
        (6, 4, 8),
        (6, 8, 16),
        (6, 16, 64),
        (12, 4, 16),
        (12, 8, 32),
        (12, 16, 24),
        (24, 4, 32),
        (24, 8, 64),
        (24, 16, 24),
    ],
)
@pytest.mark.parametrize("weight_layout", ["flat", "per_head"])
def test_small_s8_uses_direct_weights_and_aot(
    sequence, contracts, monkeypatch, heads, batch, quota, weight_layout
):
    fields, _, launch, args = run_sequence(
        sequence,
        contracts,
        monkeypatch,
        heads=heads,
        batch=batch,
        weight_layout=weight_layout,
        quota=(quota, quota),
    )
    assert not fields["sequence_grid"]
    assert launch[2] is launch[1]
    assert launch[22].shape[0] == batch * 8
    weights = launch[11] if weight_layout == "flat" else launch[10]
    assert weights is args["conv1d_weight"]


@pytest.mark.parametrize(
    "length,batch,heads,layout,quota,packed,span",
    [
        (8, 80, 12, "flat", (64, 64), True, 1),
        (16, 128, 12, "flat", (64, 64), True, 2),
        (16, 65, 6, "flat", (64, 64), True, 4),
        (16, 63, 6, "flat", (64, 64), True, 0),
        (16, 128, 12, "shared", (64, 64), True, 0),
        (8, 80, 12, "per_head", (32, 32), True, 0),
        (8, 80, 12, "flat", (20, 20), False, 0),
        (8, 80, 12, "flat", (32, 64), False, 0),
        (7, 80, 12, "flat", (64, 64), False, 0),
        (32, 32, 6, "flat", (64, 64), False, 0),
    ],
)
def test_public_handoff(
    sequence, contracts, monkeypatch, length, batch, heads, layout, quota, packed, span
):
    fields, _, launch, _ = run_sequence(
        sequence,
        contracts,
        monkeypatch,
        heads=heads,
        batch=batch,
        length=length,
        weight_layout=layout,
        quota=quota,
    )
    assert fields["pack_requests"] == packed
    assert fields["wave_output"] == bool(span)
    assert fields["wave_tiles"] == (span or 1)
    assert fields["qkv_conv"] == (packed or length == 32)
    assert isinstance(launch[22], torch.Tensor) != fields["qkv_conv"]


@pytest.mark.parametrize("heads", [6, 12, 24])
@pytest.mark.parametrize("weight_layout", ["flat", "per_head", "shared"])
def test_grid_aot_handles_layout_and_prefix_dtype(
    sequence, contracts, monkeypatch, heads, weight_layout
):
    keys = {}
    for input_layout, cu_dtype, lengths in [
        ("BSH", "int32", [7, 7, 7]),
        ("TH", "int32", [1, 5, 15]),
        ("TH", "int64", [1, 5, 15]),
    ]:
        fields, key, launch, args = run_sequence(
            sequence,
            contracts,
            monkeypatch,
            heads=heads,
            batch=3,
            weight_layout=weight_layout,
            quota=(32, 32),
            length=7,
            lengths=lengths,
            input_layout=input_layout,
            cu_dtype=cu_dtype,
        )
        assert fields["sequence_grid"] and not fields["qkv_conv"]
        assert (
            launch[16]
            is args["state_indices" if input_layout == "BSH" else "cu_seqlens"]
        )
        assert launch[37] == (7 if input_layout == "BSH" else 0)
        assert_grid_workspace(launch, args, 32, weight_layout)
        keys[input_layout, cu_dtype] = key
    assert keys["BSH", "int32"] == keys["TH", "int32"] != keys["TH", "int64"]


def assert_grid_workspace(launch, args, rows, weight_layout):
    output, flat, padded = launch[:3]
    assert (
        flat.untyped_storage()._cdata == args["hidden_states"].untyped_storage()._cdata
    )
    assert output.untyped_storage()._cdata != flat.untyped_storage()._cdata
    assert output.shape == flat.shape
    assert padded.shape == (rows, flat.shape[1])
    assert (padded is flat) == (flat.shape[0] == rows)
    assert launch[23] == launch[30] == 0
    for workspace in (launch[22], *launch[24:30]):
        assert workspace.shape[0] == rows
    weight = args["conv1d_weight"]
    assert launch[10].untyped_storage()._cdata == weight.untyped_storage()._cdata
    if weight_layout == "flat":
        assert launch[11] is weight
    else:
        assert launch[11] == 0
    for index, name in zip(
        (12, 13, 19, 20, 21),
        ("conv_state", "checkpoint_state", *STATE_OUTPUTS[1:]),
        strict=True,
    ):
        pool = args[name]
        span = launch[index]
        assert span.untyped_storage()._cdata == pool.untyped_storage()._cdata
        assert span.storage_offset() == pool.storage_offset()
        assert span.shape == ((pool.shape[0] - 1) * pool.stride(0) + pool[0].numel(),)
    assert launch[31:36] == tuple(
        args[name].stride(0)
        for name in ("conv_state", "checkpoint_state", *STATE_OUTPUTS[1:])
    )


@pytest.mark.parametrize(
    "heads,length,batch,panel,columns",
    [
        (24, 4, 4, 512, False),
        (12, 4, 16, 512, False),
        (6, 4, 16, 512, False),
        (24, 8, 4, 512, False),
        (12, 8, 8, 512, False),
        (6, 8, 16, 128, False),
        (12, 4, 32, 256, False),
        (12, 8, 16, 256, False),
        (12, 16, 8, 256, False),
        (24, 4, 64, 256, True),
        (24, 8, 24, 256, True),
        (24, 16, 16, 256, True),
        (12, 4, 48, 128, False),
        (12, 4, 64, 512, True),
        (12, 8, 64, 512, True),
        (6, 4, 48, 128, False),
        (6, 4, 64, 128, False),
        (6, 4, 96, 128, False),
        (6, 8, 48, 512, True),
        (6, 16, 48, 512, True),
        (6, 16, 64, 128, False),
        (24, 4, 256, 512, True),
        (24, 8, 112, 512, True),
        (24, 8, 127, 512, True),
        (24, 16, 56, 512, True),
        (24, 16, 63, 512, True),
        (12, 4, 256, 512, True),
        (12, 16, 112, 512, True),
        (12, 16, 136, 512, True),
    ],
)
def test_default_input_panel_and_column_order(
    sequence, contracts, monkeypatch, heads, length, batch, panel, columns
):
    options = dict(
        heads=heads, batch=batch, length=length, weight_layout="flat", quota=(64, 64)
    )
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    fields, _, _, _ = run_sequence(sequence, contracts, monkeypatch, **options)
    assert fields["panel_k"] == panel
    assert fields["grouped"] == columns
    assert not (fields["paired"] and columns)


@pytest.mark.parametrize("length,batch", [(8, 129), (16, 65)])
def test_n24_public_input_panel_tail_reuses_the_aligned_native_contract(
    sequence,
    contracts,
    monkeypatch,
    length,
    batch,
):
    common, _, _ = sequence
    options = dict(heads=24, length=length, weight_layout="flat", quota=(64, 64))
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    _, aligned_key, *_ = run_sequence(
        sequence,
        contracts,
        monkeypatch,
        **options,
        batch=batch - 1,
    )
    fields, tail_key, launch, _ = run_sequence(
        sequence, contracts, monkeypatch, **options, batch=batch
    )
    assert fields["pack_requests"] and fields["panel_k"] == 512
    assert tail_key == aligned_key
    output, hidden, padded = launch[:3]
    assert output.shape == hidden.shape == (batch * length, common.HIDDEN_SIZE)
    assert padded is not hidden
    assert (
        padded.shape[0]
        == (batch * length + common.TILE - 1) // common.TILE * common.TILE
    )


@pytest.mark.parametrize("heads", [6, 12, 24])
def test_direct_exports_cover_partial_and_full_tiles(sequence, heads):
    common, _, _ = sequence
    tile = common.TILE
    limit = max(common.architecture().mega_quotas)
    for stride in common.conv_strides(heads):
        expected = set()
        for cores in common.architecture().mega_quotas:
            for length in range(1, tile + 1):
                if tile % length:
                    continue
                # Include batches beyond the finite export range to check saturation.
                for batch in range(
                    tile // length + 1, (limit + 2) * tile // length + 1
                ):
                    shape = (batch, length, common.HIDDEN_SIZE)
                    schedule = common._default_projection_schedule(
                        batch * length, heads, cores
                    )
                    options = common._tile_options(
                        shape, heads, cores, stride, schedule, tile, True
                    )
                    expected.add((schedule, *options))
        assert (
            set(common._direct_exports(heads, stride, range(2, limit + 1))) == expected
        )


def test_compile_cache_separates_group_width_and_default(sequence, contracts):
    common, _, _ = sequence
    common._compile_variant.cache_clear()
    args = (6, common.conv_strides(6)[0], common.dtypes.int32)
    settings = dict(
        qkv_conv=True, variant="sequence_pair_conv", public_wave=True, packed_conv=True
    )
    default = common._compile_sequence(*args, **settings)
    first = common._compile_sequence(*args, **settings, wave_tiles=2)
    second = common._compile_sequence(*args, **settings, wave_tiles=4)
    assert len({default, first, second}) == 3
    assert common._compile_sequence(*args, **settings, wave_tiles=2) is first


def test_compile_cache_rebuilds_closed_or_changed_mode(
    sequence, contracts, monkeypatch
):
    common, _, _ = sequence
    args = (12, common.conv_strides(12)[0], common.dtypes.int32)
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "off")
    initial = common._compile_sequence(*args)
    initial.close()
    refreshed = common._compile_sequence(*args)
    assert refreshed is not initial and not refreshed.closed
    monkeypatch.setenv("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    assert common._compile_sequence(*args) is not refreshed


def test_alternating_public_block_panels_reuse_their_own_entries(
    sequence, contracts, monkeypatch
):
    common, ops, _ = sequence
    _, requests, launches = contracts
    options = dict(heads=12, length=8, weight_layout="flat", quota=(64, 64))
    _, narrow_key, _, narrow = run_sequence(
        sequence, contracts, monkeypatch, **options, batch=79
    )
    _, wide_key, _, wide = run_sequence(
        sequence, contracts, monkeypatch, **options, batch=80
    )
    assert narrow_key != wide_key
    common._compile_variant.cache_clear()
    requests.clear()
    launches.clear()
    for args in (narrow, wide, narrow, wide):
        ops.mega_recurrent_kda(**args)
    assert [key for key, _ in requests] == [narrow_key, wide_key]
    assert len(launches) == 4


def test_alternating_public_waves_at_the_same_token_count_reuses_each_entry(
    sequence, contracts, monkeypatch
):
    common, ops, _ = sequence
    _, requests, launches = contracts
    options = dict(heads=12, weight_layout="flat", quota=(64, 64))
    _, wave_key, _, wave_args = run_sequence(
        sequence, contracts, monkeypatch, **options, batch=64, length=8
    )
    _, old_key, _, old_args = run_sequence(
        sequence, contracts, monkeypatch, **options, batch=32, length=16
    )
    assert wave_key != old_key
    common._compile_variant.cache_clear()
    requests.clear()
    launches.clear()
    for args in (wave_args, old_args, wave_args, old_args):
        ops.mega_recurrent_kda(**args)
    assert [key for key, _ in requests] == [wave_key, old_key]
    assert len(launches) == 4


@pytest.mark.parametrize(
    "length,layout,error",
    [
        (0, "BSH", "sequence length.*positive for BSH layout"),
        (0, "TH", "token count.*positive for TH layout"),
    ],
)
def test_empty_sequence_is_rejected_before_launch(
    sequence, contracts, monkeypatch, length, layout, error
):
    _, ops, make = sequence
    _, requests, launches = contracts
    args, _, _ = make(
        {"N": 6, "B": 1, "S": length, "capacity": 1, "layout": layout}, device="meta"
    )
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=lambda: True),
        raising=False,
    )
    requests.clear()
    launches.clear()
    with pytest.raises(ValueError, match=error):
        ops.mega_recurrent_kda(**args)
    assert not requests and not launches


@pytest.mark.parametrize("prefix", [[0, 1, 10, 26, 43], [0, 1, 1, 26, 43]])
def test_ragged_prefix_validates_actual_lengths(sequence, monkeypatch, prefix):
    common, ops, _ = sequence
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
        raising=False,
    )
    args = {
        "hidden_states": torch.empty((43, common.HIDDEN_SIZE), device="meta"),
        "cu_seqlens": torch.tensor(prefix, dtype=torch.int64),
        "state_indices": torch.tensor([4, 0, 3, 1], dtype=torch.int32),
        "conv_num_accepted_tokens": torch.tensor([1, 0, 2, 3], dtype=torch.int32),
        "conv_state": torch.empty((5, 19, 1), device="meta"),
        "replay_u": torch.empty((5, 6, 17, 1), device="meta"),
    }
    if prefix[1] == prefix[2]:
        with pytest.raises(ValueError, match="TH batch entry 1 has length 0"):
            ops.InputValidation.validate_mega_values(args)
    else:
        assert ops.InputValidation.validate_mega_values(args) == prefix


def test_read_only_and_writable_aliases(sequence):
    _, ops, _ = sequence
    pool = torch.zeros((5, 8), dtype=torch.float32)
    writable = ("replay_u", "replay_decay")
    args = {
        "replay_u": pool[::2],
        "checkpoint_state": pool[1::2],
        "replay_decay": pool[1::2].clone(),
    }
    ops.InputValidation.validate_aliases(args, writable)
    args["replay_decay"] = args["checkpoint_state"]
    with pytest.raises(
        ValueError, match="checkpoint_state and replay_decay overlap in memory"
    ):
        ops.InputValidation.validate_aliases(args, writable)


# Beta grid
SOURCE = (
    Path(__file__).resolve().parents[2] / "op_dsl/arch92/mega_recurrent_kda_kernel.py"
)


def _beta_method(source, class_name, method_name):
    tree = ast.parse(source.read_text("utf-8"))
    kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node
        for node in kernel.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    method.decorator_list = []
    return compile(ast.Module([method], type_ignores=[]), str(source), "exec")


@pytest.fixture(scope="module")
def device_method():
    return _beta_method(SOURCE, "FusedSequence", "project_grid_beta_rows")


@pytest.mark.parametrize("rows,heads,cores", [(32, 6, 8), (64, 12, 16), (128, 24, 64)])
def test_s8_beta_uses_one_cube_for_the_complete_tile(sequence, rows, heads, cores):
    # S8 的 Beta 任务紧跟 QKV、Z 和 Fa，只有对应的 Cube 写回整个行块。
    ops, _, _ = sequence
    source = SOURCE.with_name("mega_recurrent_kda_kernel_s8.py")
    kernel = sys.modules[ops.FusedSequence.__module__]
    assert issubclass(ops.FusedSequence, kernel.S8BetaGrid)
    method = _beta_method(source, "S8BetaGrid", "project_grid_beta")
    width = (heads + 15) // 16 * 16
    task = 4 * heads + 1
    writes = []
    hidden, weight, beta = object(), object(), object()

    class Stage:
        def __init__(self, m, n):
            assert (m, n) == (rows, width)

        def project_to_gm(self, x, w, y, column, k_tiles):
            assert (x, w, y) == (hidden, weight, beta)
            writes.append((core, column, k_tiles))

    scope = dict(
        S4BetaProjectionStage=Stage,
        HIDDEN_SIZE=7168,
        TILE=128,
        get_block_idx=lambda: core,
        get_block_num=lambda: cores,
        cube_sync_all=lambda: None,
        onchip_rewind=lambda **kwargs: None,
    )
    exec(method, scope)
    stage = SimpleNamespace(row_tile=rows, beta_width=width)
    for core in range(cores):
        scope["project_grid_beta"](stage, hidden, weight, beta, task)
    assert writes == [(task % cores, 0, 7168 // 128)]


@pytest.mark.parametrize(
    "tokens,row_tile,quota,task_base,width",
    [
        (15, 16, 8, 7, 16),
        (31, 32, 16, 1, 32),
        (63, 64, 32, 7, 16),
        (1024, 128, 64, 344, 16),
        (4097, 128, 32, 117, 32),
    ],
)
def test_complete_k_for_every_padded_row(
    device_method, tokens, row_tile, quota, task_base, width
):
    hidden_width, panel = 7168, 128
    row_blocks = (tokens + row_tile - 1) // row_tile
    padded_rows = row_blocks * row_tile
    assignments = []
    hidden, workspace, weight = object(), object(), object()

    def tile_slice(tensor, shape, index):
        rows, columns = shape
        row, column = index
        assert column == 0 and columns == (hidden_width if tensor is hidden else width)
        assert rows == row_tile and (row + 1) * rows <= padded_rows
        return tensor, row

    class Stage:
        def __init__(self, rows, output_width):
            assert (rows, output_width) == (row_tile, width)

        def project_to_gm(self, x, w, y, n_index, k_tiles):
            assert x[0] is hidden and y[0] is workspace and x[1] == y[1]
            assert w is weight and n_index == 0 and k_tiles * panel == hidden_width
            assignments.append((x[1], core))

    scope = dict(
        S4BetaProjectionStage=Stage,
        HIDDEN_SIZE=hidden_width,
        TILE=panel,
        tile_slice=tile_slice,
        get_block_idx=lambda: core,
        get_block_num=lambda: quota,
        cube_sync_all=lambda: None,
        onchip_rewind=lambda **kwargs: None,
    )
    exec(device_method, scope)
    stage = SimpleNamespace(row_tile=row_tile, beta_width=width)
    for core in range(quota):
        scope["project_grid_beta_rows"](
            stage, hidden, weight, workspace, task_base, row_blocks
        )

    assert sorted(assignments) == [
        (tile, (task_base + tile) % quota) for tile in range(padded_rows // row_tile)
    ]


# Grouped wave scheduling
@pytest.fixture(scope="module")
def schedule():
    # Run the real host selector and JIT loop as Python on machines without the DSL.
    op = Path(__file__).resolve().parents[2] / "op_dsl" / "arch92"
    source = op / "mega_recurrent_kda.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    definitions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    kernel = next(
        node
        for node in ast.parse(SOURCE.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "FusedSequence"
    )
    loop = next(
        node
        for node in kernel.body
        if getattr(node, "name", "") == "replay_group_waves"
    )
    loop.decorator_list = []
    assignment = next(
        node
        for node in ast.parse(
            (op / "mega_recurrent_kda_common.py").read_text(encoding="utf-8")
        ).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "TILE" for t in node.targets)
    )
    body = [assignment, definitions["_wave_width"], loop]
    namespace = dict(math=math)
    exec(
        compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), namespace
    )
    return namespace


@pytest.mark.parametrize(
    "length,batch,heads",
    [
        (16, 128, 12),
        (16, 256, 12),
        (16, 64, 6),
        (16, 65, 6),
        (16, 35, 12),
        (8, 129, 6),
    ],
)
def test_device_loop_writes_each_batch_and_projects_only_published_tiles(
    schedule, monkeypatch, length, batch, heads
):
    tile = schedule["TILE"]
    width = schedule["_wave_width"](batch, length, heads, 64)
    assert width in (2, 4)
    tokens = batch * length
    tiles = (tokens + tile - 1) // tile
    seen_batches = []
    projected = []
    published = set()
    fences = []

    def replay(*args, load_params):
        sequence, start, end = args[-3:]
        assert sequence == length and not load_params and 0 <= start < end <= batch
        assert end - start <= width * (tile // length)
        seen_batches.extend(range(start, end))

    def publish():
        fences.append(len(seen_batches))
        published.update(seen_batches)

    def project(_out, _gated, _wo, row):
        assert (
            set(range(row * tile // length, min((row + 1) * tile // length, batch)))
            <= published
        )
        projected.append(row)

    params = SimpleNamespace(
        load_gamma=lambda _: None, load_gate_params=lambda *_: None
    )
    recurrent = SimpleNamespace(recurrent=params, output_gate=params, replay=replay)
    monkeypatch.setitem(
        schedule,
        "SequenceProjectionStage",
        lambda _: SimpleNamespace(project_output_row=project),
    )
    monkeypatch.setitem(schedule, "global_sync_all", publish)
    schedule["replay_group_waves"](
        SimpleNamespace(wave_tiles=width, row_tile=tile),
        recurrent,
        out=None,
        gated=SimpleNamespace(shape=(tiles * tile,)),
        wo=None,
        convolved=None,
        decay=None,
        beta=None,
        z=None,
        gamma=None,
        alog=None,
        bias=None,
        checkpoint=None,
        indices=SimpleNamespace(shape=(batch,)),
        cu=None,
        u=None,
        k=None,
        rd=None,
        checkpoint_stride=None,
        scale=None,
        lower=None,
        eps=None,
        sequence=length,
    )
    assert seen_batches == list(range(batch))
    assert projected == list(range(tiles))
    assert fences == [
        min(batch, end * tile // length) for end in range(width, tiles + width, width)
    ]


# Request convolution
class Tensor(np.ndarray):
    def __getitem__(self, key):
        if isinstance(key, tuple):
            key = tuple(slice(None) if item is None else item for item in key)
        return super().__getitem__(key)

    def view(self, *shape):
        return self.reshape(*shape)


def tensor(array):
    return np.asarray(array).view(Tensor)


def cast(value, dtype, mask):
    value = np.asarray(value, dtype=np.float32)
    if dtype == "bf16":
        bits = value.view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view(
            np.float32
        )
    return value


def load(buffer, offset, **kwargs):
    return np.asarray(buffer).reshape(-1)[offset : offset + 64]


def store(buffer, offset, value, *args, **kwargs):
    np.asarray(buffer).reshape(-1)[offset : offset + 64] = value


@pytest.fixture(scope="module")
def device():
    folder = Path(__file__).resolve().parents[2] / "op_dsl" / "arch92"
    namespace = dict(
        const_expr=bool,
        vf=lambda **kw: nullcontext(),
        dtypes=SimpleNamespace(int64=int, bfloat16="bf16", float32="fp32"),
        mem_copy=np.copyto,
        update_mask=lambda width, elem_bits: (width, 0),
        PackMode=SimpleNamespace(B32_TO_B16=0),
        UnpackMode=SimpleNamespace(B16_TO_B32=0),
        vload=load,
        vload_unpack=load,
        vcast=cast,
        vstore_pack=store,
        vmul=lambda a, b, **kw: a * b,
        vmadd=lambda a, b, c, **kw: a * b + c,
        vadd=lambda a, b, **kw: a + b,
        vadds=lambda a, b, **kw: a + b,
        vexp=lambda a, **kw: np.exp(a),
        vneg=lambda a, **kw: -a,
        vdiv=lambda a, b, **kw: a / b,
    )
    nodes = []
    for filename, required in [
        ("mega_recurrent_kda_common.py", {"TILE", "VL", "CONV_KERNEL"}),
        (
            "mega_recurrent_kda_kernel.py",
            {"_PACKED_REQUESTS", "_PACKED_TOKEN_ROWS", "consume_groups"},
        ),
        (
            "mega_recurrent_kda_vector_common.py",
            {
                "compute_block",
                "compute_packed_blocks",
                "filter_value",
                "load_history",
                "load_history_value",
            },
        ),
    ]:
        tree = ast.parse((folder / filename).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                getattr(target, "id", "") in required for target in node.targets
            ):
                nodes.append(node)
            if isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, ast.FunctionDef) and method.name in required:
                        method.decorator_list = []
                        nodes.append(method)
    exec(compile(ast.Module(nodes, []), "packed_conv", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("length", [1, 2, 4, 8, 16])
def test_request_history_and_partial_tile_match_individual_panels(device, length):
    tile, panel = device["TILE"], device["_PACKED_TOKEN_ROWS"]
    history = device["CONV_KERNEL"] - 1
    rng = np.random.default_rng(length)
    batch = tile // length + 5
    channels, column = 3, 1
    width = channels * tile
    stride = (length + history + 3) * width
    slots = rng.permutation(batch + 2)[:batch]
    accepted = np.resize([0, 1, length, 2 if length > 1 else 1], batch)
    raw = tensor(
        rng.normal(size=((batch * length + tile - 1) // tile * tile, tile)).astype("f")
    )
    weights = tensor(rng.normal(size=(history + 1, tile)).astype("f"))
    original = tensor(rng.normal(size=(stride * (batch + 2),)).astype("f"))
    state = original.copy()
    output = tensor(np.full((len(raw), width), -123.5, dtype="f"))
    expected_output, expected_state = output.copy(), original.copy()
    stage = type(
        "Stage",
        (),
        {
            name: device[name]
            for name in (
                "load_history",
                "load_history_value",
                "filter_value",
                "compute_block",
                "compute_packed_blocks",
            )
        },
    )()
    stage.weight = weights
    stage.state = tensor(
        np.zeros((panel + history * device["_PACKED_REQUESTS"], tile), dtype="f")
    )
    stage.out = tensor(np.zeros((panel, tile), dtype="f"))
    for start in range(0, batch, tile // length):
        device["consume_groups"](
            None,
            raw[start * length : start * length + tile],
            stage,
            output,
            state,
            slots,
            accepted,
            stride,
            length,
            width,
            start,
            min(batch - start, tile // length),
            column,
        )
    stage.history = stage.state[:history]
    for i, slot in enumerate(slots):
        stage.load_history(original, slots, accepted, i, column, width, stride)
        stage.compute_block(raw, i * length * tile, length)
        expected_output[
            i * length : (i + 1) * length, column * tile : (column + 1) * tile
        ] = stage.out[:length]
        dest = expected_state[
            slot * stride : slot * stride + (length + history - 1) * width
        ]
        dest.reshape(-1, width)[:, column * tile : (column + 1) * tile] = stage.state[
            1 : history + length
        ]
    np.testing.assert_array_equal(output, expected_output)
    np.testing.assert_array_equal(state, expected_state)
