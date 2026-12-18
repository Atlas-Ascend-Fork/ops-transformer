# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared MegaRecurrentKDA pytest and TTK adapters and local XPU lifecycle."""

import atexit
import csv
import http.client
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path

import yaml
import torch

from . import golden, inputs as fixtures, npu_peer


_XPU_LOG_CHUNK = 64 * 1024
_XPU_LOG_TAIL = 4096


def _xpu_log_tail(log):
    # Read at most four UTF-8 bytes per character without moving the child's cursor.
    size = os.fstat(log.fileno()).st_size
    count = min(size, 4 * _XPU_LOG_TAIL)
    data = os.pread(log.fileno(), count, size - count)
    return data.decode("utf-8", errors="replace")[-_XPU_LOG_TAIL:]


def _heartbeat_error(port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/v1/heartbeat")
        response = connection.getresponse()
        if response.status != 200:
            return f"Heartbeat returned HTTP {response.status}"
        info = json.loads(response.read())
        if not isinstance(info, dict) or info.get("hardware") != "npu":
            return "Heartbeat did not report NPU hardware"
        providers = info.get("providers")
        if not isinstance(providers, list) or "torch" not in providers:
            return "Heartbeat did not report a torch provider"
        return None
    except (OSError, http.client.HTTPException, ValueError) as error:
        return f"Heartbeat failed with {type(error).__name__}: {error}"
    finally:
        connection.close()


def wait_ready(process, port, log):
    deadline = time.monotonic() + 90
    marker = f"xpu_server listening on 127.0.0.1:{port} ".encode()
    offset = 0
    pending = b""
    listening = False
    reason = "No listening message from the local XPU server"
    while process.poll() is None and time.monotonic() < deadline:
        # Confirm our child owns the port. The marker may span two reads.
        if not listening:
            chunk = os.pread(log.fileno(), _XPU_LOG_CHUNK, offset)
            offset += len(chunk)
            data = pending + chunk
            listening = marker in data
            if not listening:
                pending = data[-(len(marker) - 1) :]
                if not chunk:
                    time.sleep(0.3)
                continue
        reason = _heartbeat_error(port)
        if reason is None:
            return
        time.sleep(0.3)
    code = process.poll()
    state = "timed out after 90 seconds" if code is None else f"exited with code {code}"
    raise RuntimeError(
        f"Local XPU server failed to start ({state}): {reason}\n{_xpu_log_tail(log)}"
    )


@contextmanager
def _local_client(switches, config, client, port):
    # Workers load the YAML. The parent reads the live dict returned by get_config().
    old_path = switches.config_path
    had_remote = "remote" in config
    old_remote = config.get("remote")
    remote = dict(
        old_remote or {},
        endpoints=[dict(host="127.0.0.1", port=port)],
        xpu_overlap=False,
    )
    client.write_text(yaml.safe_dump(dict(config, remote=remote)), encoding="utf-8")
    try:
        switches.config_path = str(client)
        config["remote"] = remote
        yield
    finally:
        switches.config_path = old_path
        if had_remote:
            config["remote"] = old_remote
        else:
            config.pop("remote", None)


@contextmanager
def local_xpu(switches):
    from ttk.config.loader import get_config

    config = get_config()
    remote = config.get("remote") or {}
    if switches.validate_only or switches.no_prof or remote.get("endpoints"):
        yield
        return

    with (
        tempfile.TemporaryDirectory(prefix="mkda-") as tmp,
        tempfile.TemporaryFile() as log,
    ):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = Path(tmp) / "server.yaml"
        profile = dict(
            dev_prefix="davinci",
            torch_lib="npu",
            tf_device_type="NPU",
            visible_env="ASCEND_RT_VISIBLE_DEVICES",
            torch_profiler=dict(module="torch_npu.profiler", activities=["CPU", "NPU"]),
        )
        server.write_text(
            yaml.safe_dump(
                dict(
                    hardware={"npu": profile},
                    providers=["torch"],
                    server={"max_concurrent": 1},
                    # Let concurrent TTK workers queue while the single NPU peer starts.
                    execution={"gate_wait_s": 120.0},
                    storage=dict(sync_dir=tmp + "/sync", tmp_dir=tmp + "/tmp"),
                )
            ),
            encoding="utf-8",
        )
        device = 0
        while device in switches.device_blacklist:
            device += 1
        if 0 < switches.device_count <= device:
            raise ValueError("No permitted NPU device for the local XPU server")
        command = [
            sys.executable,
            "-m",
            "ttk.remote.server.xpu_server",
            "--config",
            str(server),
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--devices",
            str(device),
        ]
        process = subprocess.Popen(
            command, start_new_session=True, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            wait_ready(process, port, log)
            with _local_client(switches, config, Path(tmp) / "client.yaml", port):
                print(f"MegaKDA local XPU ready on 127.0.0.1:{port}", flush=True)
                yield
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def configure_e2e(architecture):
    """TTK resolves the CSV API in the parent before creating heartbeat and workers."""
    if os.environ.get("TTK_PARENT_PID") != str(os.getpid()):
        return
    from ttk.config.loader import get_config
    from ttk.switches import get_global_storage

    switches = get_global_storage()
    if switches.test_mode != "framework-api":
        return
    os.environ["KDA_ARCH"] = architecture
    if switches.validate_only or switches.no_prof:
        return
    if (get_config().get("remote") or {}).get("endpoints"):
        return
    resources = ExitStack()
    resources.enter_context(local_xpu(switches))
    atexit.register(resources.close)


_QUOTA_POLICY = {
    "arch35": ("dav-3510", 2),
    "arch92": ("dav-9201", 1),
}


def _assert_environment(require_npu: bool) -> None:
    """Check NPU availability and record the installed runtime versions."""
    if require_npu:
        import torch_npu
        import cannbotdsl

        if not torch.npu.is_available():
            raise RuntimeError(
                "torch.npu.is_available() is False; NPU backend required"
            )
        logging.info(
            "[mkda-ttk] env python=%s torch=%s torch_npu=%s cannbotdsl=%s npu_count=%d",
            sys.version.split()[0],
            torch.__version__,
            torch_npu.__version__,
            cannbotdsl.__version__,
            torch.npu.device_count(),
        )
    else:
        logging.info(
            "[mkda-ttk] CPU chain path: python=%s torch=%s",
            sys.version.split()[0],
            torch.__version__,
        )


def _available_core_quota(architecture=None):
    """Return the largest paired AIC quota available to the current stream."""
    import cannbotdsl  # noqa: PLC0415

    device_id = torch.npu.current_device()
    hardware = torch.npu.get_device_properties(device_id)
    stream = torch.npu.current_stream(device_id)
    platform = cannbotdsl.get_platform_info(stream=stream)
    arch, ratio = _QUOTA_POLICY[architecture or fixtures.selected_architecture()]
    if platform.npu_arch != arch:
        raise RuntimeError(
            f"TTK architecture {arch} does not match device {platform.npu_arch}"
        )
    cube = min(int(hardware.cube_core_num), int(platform.cube_core_num))
    vector = min(int(hardware.vector_core_num), int(platform.vector_core_num))
    return min(cube, vector // ratio)


def _call_with_quota(sample, tensors, scalars, cores: int, *, architecture=None):
    """Use the current stream for automatic quotas and limit explicit requests."""
    available = _available_core_quota(architecture)
    if available < 1:
        raise RuntimeError("Device/stream exposes no usable AIC/AIV core pair")
    if cores == 0:
        # A pooled stream can alias the caller. Resetting it would clear its quota.
        torch.npu.synchronize()
        try:
            return sample(*tensors, *scalars)
        finally:
            torch.npu.synchronize()

    _, ratio = _QUOTA_POLICY[architecture or fixtures.selected_architecture()]
    quota = int(cores)
    if not 1 <= quota <= available:
        raise ValueError(
            f"Requested AIC quota {quota} is outside the current device/stream range [1, {available}]"
        )

    stream = torch.npu.Stream()
    torch.npu.synchronize()
    torch.npu.set_stream_limit(stream, cube_num=quota, vector_num=ratio * quota)
    try:
        with torch.npu.stream(stream):
            out = sample(*tensors, *scalars)
            torch.npu.synchronize()
    finally:
        torch.npu.synchronize()
        torch.npu.reset_stream_limit(stream)
    return out


def _case_architecture(config):
    # The original arch35 tables omit this field in case_config.
    architecture = config.get("architecture", "arch35")
    if architecture not in _QUOTA_POLICY:
        raise ValueError(f"Unsupported MegaKDA architecture: {architecture}")
    return architecture


def _case_configuration(case_id, case_config):
    config = (
        json.loads(case_config) if case_config is not None else fixtures.get(case_id)
    )
    arch = _case_architecture(config)
    if arch != fixtures.selected_architecture():
        raise ValueError(f"Use KDA_ARCH={arch} for case {config['case_id']}")
    return config


def prepare(case_id, case_config=None):
    c = _case_configuration(case_id, case_config)
    a, _, _ = fixtures.make(c)
    return a, c


def save(kind, case_id, value):
    if not os.environ.get("MKDA_RUN_DIR"):
        return
    root = Path(os.environ["MKDA_RUN_DIR"]).resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[5]):
        raise ValueError("Keep validation evidence outside repository")
    dest = root / kind
    dest.mkdir(parents=True, exist_ok=True)
    (dest / (case_id + ".json")).write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8"
    )


def _span(t):
    elements = t.untyped_storage().nbytes() // t.element_size()
    return t.as_strided((elements,), (1,), storage_offset=0)


def _pool_storage(t):
    import torch_npu

    return _span(t) if torch_npu.get_npu_format(t) in (0, 2) else t


def _snapshot(a):
    pools = tuple(k for k in fixtures.PA_POOLS if k in a)
    return {
        k: (_pool_storage(v) if k in pools else v).detach().cpu().clone()
        for k, v in a.items()
        if isinstance(v, torch.Tensor) and (k in pools)
    }


def _unchanged(actual, before, *, name, shape, region):
    # Compare storage bits: unchanged NaN payloads and signed zero must also survive.
    assert fixtures.digest(actual) == fixtures.digest(before), (
        f"Unexpected modification in {name} with shape {list(shape)}: {region}"
    )


def _pool_untouched(t, before, changed, *, name):
    after = _span(t).detach().cpu()
    stride = t.stride(0)
    payload = t[0].numel()
    for slot in range(t.shape[0]):
        start = slot * stride
        rows = changed.get(slot, 0)
        offset = rows * t[0, 0].numel() if rows else 0
        region = (
            f"slot {slot} has sequence length {rows - 2} and allows writes only "
            f"to the first {rows} rows (sequence length + 2), but a change was "
            f"detected in protected rows [{rows}, {t.shape[1]})"
            if slot in changed
            else f"slot {slot} was not selected for this computation, but a change "
            "was detected in this slot"
        )
        _unchanged(
            after[start + offset : start + payload],
            before[start + offset : start + payload],
            name=name,
            shape=t.shape,
            region=region,
        )
        if slot < t.shape[0] - 1:
            _unchanged(
                after[start + payload : start + stride],
                before[start + payload : start + stride],
                name=name,
                shape=t.shape,
                region=(
                    f"storage padding between slots {slot} and {slot + 1} must "
                    f"remain unchanged, but a change was detected in storage "
                    f"elements [{start + payload}, {start + stride}); "
                    f"stride={list(t.stride())}"
                ),
            )
    end = (t.shape[0] - 1) * stride + payload
    _unchanged(
        after[end:],
        before[end:],
        name=name,
        shape=t.shape,
        region=(
            "storage after the last slot must remain unchanged, but a change "
            f"was detected in storage elements [{end}, {after.numel()}); "
            f"stride={list(t.stride())}"
        ),
    )


def _check_bsh_lengths(a, c):
    if a["hidden_states"].ndim != 3:
        return
    lengths = c["lengths"]
    if not lengths:
        return  # Empty batch is rejected by the operator's host validation.
    for index, length in enumerate(lengths[1:], 1):
        if length != lengths[0]:
            raise ValueError(
                "BSH layout requires equal sequence lengths across all batch "
                f"entries; got lengths={lengths}. Batch entry {index} has length {length}"
            )


def _check_mega(a, c, before, result, module):
    _check_bsh_lengths(a, c)
    assert (
        len(result) == 5
        and result[0].shape == a["hidden_states"].shape
        and result[0].dtype == torch.bfloat16
    )
    for actual, key in zip(result[1:], ("conv_state", *fixtures.REPLAY_POOLS)):
        assert actual is a[key], "InplaceOutput must return the original input Tensor"
    _unchanged(
        _span(a["checkpoint_state"]),
        before["checkpoint_state"],
        name="checkpoint_state",
        shape=a["checkpoint_state"].shape,
        region="the entire storage must remain unchanged, but a change was detected",
    )
    lengths = c["lengths"]
    slots = c["state_indices"]
    selected = dict(zip(slots, lengths))
    _pool_untouched(
        a["conv_state"],
        before["conv_state"],
        {slot: length + 2 for slot, length in selected.items()},
        name="conv_state",
    )
    for key in fixtures.REPLAY_POOLS:
        tensor = a[key]
        after = _span(tensor).detach().cpu()
        current = after.as_strided(tensor.shape, tensor.stride())
        original = before[key].as_strided(tensor.shape, tensor.stride())
        stride = tensor.stride(0)
        payload = tensor[0].numel()
        for slot in range(tensor.shape[0]):
            length = selected.get(slot, 0)
            if length:
                assert torch.isfinite(current[slot, :, :length]).all(), (
                    key + " produced NaN/Inf"
                )
            region = (
                f"slot {slot} has sequence length {length} and allows writes only "
                f"to sequence positions [0, {length}), but a change was detected "
                f"in protected positions [{length}, {tensor.shape[2]}) across the heads"
                if slot in selected
                else f"slot {slot} was not selected for this computation, but a change "
                "was detected in this slot"
            )
            _unchanged(
                current[slot, :, length:],
                original[slot, :, length:],
                name=key,
                shape=tensor.shape,
                region=region,
            )
            if slot < tensor.shape[0] - 1:
                _unchanged(
                    after[slot * stride + payload : (slot + 1) * stride],
                    before[key][slot * stride + payload : (slot + 1) * stride],
                    name=key,
                    shape=tensor.shape,
                    region=(
                        f"storage padding between slots {slot} and {slot + 1} must "
                        f"remain unchanged, but a change was detected in storage "
                        f"elements [{slot * stride + payload}, {(slot + 1) * stride}); "
                        f"stride={list(tensor.stride())}"
                    ),
                )
        end = (tensor.shape[0] - 1) * stride + payload
        _unchanged(
            after[end:],
            before[key][end:],
            name=key,
            shape=tensor.shape,
            region=(
                "storage after the last slot must remain unchanged, but a change "
                f"was detected in storage elements [{end}, {after.numel()}); "
                f"stride={list(tensor.stride())}"
            ),
        )
    assert torch.isfinite(result[0]).all(), "out produced NaN/Inf"
    implementation = module._implementation_for_device(a["hidden_states"])
    if c.get("low_rank_gate"):
        expected = "uniform_s6_n64" if c["N"] == 64 else "variable_length_low_rank_gate"
        assert implementation._last_backend == expected
        return
    tp = 96 // c["N"]
    sequence = lengths[0]
    optimized = (
        fixtures.selected_architecture() == "arch35"
        and (c["cores"] or _available_core_quota())
        in implementation.OPTIMIZED_CORE_COUNTS
        and sequence in (4, 8)
        and all(n == sequence for n in lengths)
        and c["B"] % tp == 0
        and 1 <= c["B"] // tp <= 32
    )
    assert implementation._last_backend == (
        f"optimized_s{sequence}" if optimized else "variable_length"
    ), "Unexpected execution branch"


def _device_mega(a, c):
    _assert_environment(True)
    module = fixtures.load_operator()
    device = fixtures.to_npu(a)
    save(
        "input_manifests",
        c["case_id"],
        dict(
            case_id=c["case_id"],
            configuration=c,
            inputs=fixtures.manifest(a),
            actual_inputs=fixtures.manifest(device),
        ),
    )
    before = _snapshot(device)
    result = _call_with_quota(
        lambda: module.mega_recurrent_kda(**device), (), (), c["cores"]
    )
    _check_mega(device, c, before, result, module)
    save(
        "invariant_rows",
        c["case_id"],
        dict(
            status="PASS",
            checks=[
                "shape_dtype",
                "input_aliases",
                "checkpoint_readonly",
                "pool_gaps_unselected_slots",
                "conv_tail",
                "record_tails",
                "finite_outputs",
                "execution_branch",
            ],
        ),
    )
    return result, device


def verify(marker: torch.Tensor, *, case_id: str):
    assert marker.device.type in ("npu", "privateuseone"), (
        "Verify requires an NPU marker"
    )
    arguments, config = prepare(case_id)
    return _device_mega(arguments, config)[0]


def verify_hp(marker: torch.Tensor, *, case_id: str):
    assert marker.device.type == "cpu", "CPU FP32 golden requires a CPU marker"
    arguments, config = prepare(case_id)
    return golden.run_fp32(
        **arguments,
        architecture=_case_architecture(config),
        reference_cores=config["cores"],
    )


def _run_peer(arguments, config):
    architecture = _case_architecture(config)
    if architecture == "arch92":
        return npu_peer.run(**arguments, architecture=architecture)
    return _call_with_quota(
        lambda: npu_peer.run(
            **arguments,
            architecture=architecture,
            reference_cores=config["cores"] or _available_core_quota(architecture),
        ),
        (),
        (),
        config["cores"],
        architecture=architecture,
    )


def verify_peer(marker: torch.Tensor, *, case_id: str):
    arguments, config = prepare(case_id)
    before = fixtures.manifest(arguments)
    outputs = _run_peer(arguments, config)
    assert all(t.device.type in ("npu", "privateuseone") for t in outputs)
    assert fixtures.manifest(arguments) == before
    save(
        "peer_manifests",
        case_id,
        dict(
            case_id=case_id,
            configuration=config,
            reference="torch_npu_small_ops",
            inputs=before,
            output_devices=[str(t.device) for t in outputs],
        ),
    )
    return outputs


def expected(marker: torch.Tensor, *, case_id: str = None, case_config: str = None):
    return torch.ones(3, dtype=torch.float32, device="cpu")


def _binding_detail(error, target, arguments):
    """Explain PyTorch argument binding failures without changing the recorded exception."""
    if type(error) is not RuntimeError or not hasattr(target, "_schema"):
        return None
    schema = target._schema
    message = str(error)
    if not message.startswith(f"{schema.name}() "):
        return None
    parameters = {item.name: item for item in schema.arguments}
    missing = re.search(r"is missing value for argument '([^']+)'", message)
    if missing:
        name = missing.group(1)
        if name not in parameters or name in arguments:
            return None
        kind = {"Tensor": "tensor", "float": "floating-point scalar"}.get(
            str(parameters[name].type), str(parameters[name].type)
        )
        return f"Missing required {kind} argument '{name}'"
    if "expected at most" in message or "Unknown keyword argument" in message:
        for name, value in arguments.items():
            if name not in parameters:
                label = (
                    f"{name}={value!r}"
                    if isinstance(value, (int, float, bool))
                    else name
                )
                return f"Unexpected argument {label}. Remove {name} from the call"
    return None


def reject(marker: torch.Tensor, *, case_id=None, case_config=None, device_inputs=None):
    if marker.device.type not in ("npu", "privateuseone"):
        return expected(marker, case_id=case_id)
    _assert_environment(True)
    c = _case_configuration(case_id, case_config)
    case_id = c["case_id"]
    assert c["expected"] == "REJECT_ATOMIC"
    if device_inputs is None:
        a, _ = prepare(case_id, case_config)
        device = fixtures.to_npu(a)
        fixtures.mutate(device, c["mutation"], c.get("mutation_args"))
    else:
        device = device_inputs
    argument_states = {
        name: (
            "omitted"
            if name not in device
            else "none"
            if device[name] is None
            else "tensor"
            if isinstance(device[name], torch.Tensor)
            else "scalar"
        )
        for name in (*fixtures.NAMES, "cu_seqlens")
    }
    mutation_args = c.get("mutation_args") or {}
    if c["mutation"] == "generic" and mutation_args.get("op") == "set_none":
        target_name = mutation_args["target"]
        assert target_name in device and device[target_name] is None, (
            f"Explicit None was not preserved for {target_name}"
        )
    save(
        "input_manifests",
        case_id,
        dict(
            case_id=case_id,
            configuration=c,
            actual_inputs=fixtures.manifest(device),
            argument_states=argument_states,
            check_type="CONTRACT_NOT_NUMERICAL",
        ),
    )
    watched = _snapshot(device)
    caught = None
    trace = None
    target = fixtures.load_operator().mega_recurrent_kda
    operator_invoked = False

    def invoke():
        nonlocal operator_invoked, caught, trace
        operator_invoked = True
        try:
            return target(**device)
        except Exception as error:
            caught = error
            trace = traceback.format_exc()

    _call_with_quota(invoke, (), (), c["cores"])
    if caught is not None:
        detail = _binding_detail(caught, target, device)
        if detail:
            logging.info(
                "Argument check for %s: %s: %s", case_id, type(caught).__name__, detail
            )
        logging.info("Operator exception for %s:\n%s", case_id, trace)
    atomic = True
    atomic_errors = []
    for key, value in watched.items():
        try:
            _unchanged(
                _pool_storage(device[key]),
                value,
                name=key,
                shape=device[key].shape,
                region=(
                    "the entire monitored region must remain unchanged when an "
                    "input is rejected, but a change was detected"
                ),
            )
        except AssertionError as error:
            atomic = False
            atomic_errors.append(str(error))
    flags = [
        operator_invoked
        and caught is not None
        and type(caught).__name__ in c["exception_types"],
        caught is not None
        and all(re.search(p, str(caught)) is not None for p in c["match_all"]),
        atomic,
    ]
    record = dict(
        case_id=case_id,
        configuration=c,
        check_type="CONTRACT_NOT_NUMERICAL",
        actual_exception=type(caught).__name__ if caught else None,
        actual_message=str(caught),
        operator_invoked=operator_invoked,
        argument_states=argument_states,
        atomic_errors=atomic_errors,
        flags=flags,
        status="PASS" if all(flags) else "FAIL",
        traceback=trace,
    )
    save("contract_rows", case_id, record)
    assert all(flags), json.dumps(record, ensure_ascii=False)
    return torch.tensor(flags, dtype=torch.float32, device=marker.device)


def capture(
    marker: torch.Tensor, *, case_id=None, case_config=None, device_inputs=None
):
    if marker.device.type not in ("npu", "privateuseone"):
        return expected(marker, case_id=case_id)
    _assert_environment(True)
    c = _case_configuration(case_id, case_config)
    case_id = c["case_id"]
    if device_inputs is None:
        cpu, _ = prepare(case_id, case_config)
        device = fixtures.to_npu(cpu)
    else:
        device = device_inputs
        cpu = {"state_indices": device["state_indices"].cpu().clone()}
    target = fixtures.load_operator().mega_recurrent_kda
    writable = ("conv_state", *fixtures.REPLAY_POOLS)

    def check():
        spans = {name: _span(device[name]) for name in writable}
        baseline = {name: span.clone() for name, span in spans.items()}
        eager = target(**device)
        eager_values = [t.clone() for t in eager]
        device["state_indices"].zero_()
        try:
            target(**device)
        except ValueError as error:
            assert "distinct" in str(error)
        else:
            raise AssertionError("Duplicate indices must be rejected in eager mode")
        stream = torch.npu.current_stream()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            assert torch.npu.is_current_stream_capturing()
            captured = target(**device)
        device["state_indices"].copy_(cpu["state_indices"])
        for name, span in spans.items():
            span.copy_(baseline[name])
        graph.replay()
        stream.synchronize()
        for actual, reference in zip(captured, eager_values, strict=True):
            torch.testing.assert_close(
                actual, reference, rtol=0, atol=0, equal_nan=True
            )
        graph.reset()

    # NPU graphs cannot be captured on the default stream.
    cores = c["cores"]
    if cores == 0 and torch.npu.current_stream() == torch.npu.default_stream():
        cores = _available_core_quota()
    _call_with_quota(check, (), (), cores)
    save(
        "capture_rows",
        case_id,
        dict(
            status="PASS",
            checks=[
                "duplicate_eager_rejected",
                "duplicate_placeholder_captured",
                "legal_indices_replayed",
            ],
        ),
    )
    return expected(marker, case_id=case_id).to(marker.device)


def run_pytest_case(case_id):
    c = fixtures.get(case_id)
    marker = torch.empty(1, device="npu")
    if c["expected"] == "REJECT_ATOMIC":
        return reject(marker, case_id=case_id)
    if c["expected"] == "PASS_CAPTURE":
        return capture(marker, case_id=case_id)
    a, _ = prepare(case_id)
    wanted = golden.run_fp32(
        **a,
        architecture=_case_architecture(c),
        reference_cores=c["cores"] or _available_core_quota(),
    )
    actual = verify(marker, case_id=case_id)
    for i, (value, reference) in enumerate(zip(actual, wanted, strict=True)):
        atol = (
            5e-5
            if i == 0 and all(n == 8 for n in c["lengths"]) and c["B"] == 96 // c["N"]
            else 0.005
        )
        torch.testing.assert_close(
            value.cpu(), reference, atol=atol, rtol=0.005, equal_nan=True
        )
    save(
        "pytest_rows", case_id, dict(status="PASS", framework="pytest", configuration=c)
    )


# Observe an invalid internal-format tensor without changing the operator input.
def _snapshot(a):
    import torch_npu

    pools = tuple(k for k in fixtures.PA_POOLS if k in a)
    watched = {}
    for key, value in a.items():
        if not isinstance(value, torch.Tensor) or key not in pools:
            continue
        observed = _pool_storage(value) if key in pools else value
        if observed.device.type in ("npu", "privateuseone"):
            fmt = torch_npu.get_npu_format(observed)
            if fmt not in (0, 2):
                observed = torch_npu.npu_format_cast(observed, 2)
                assert torch_npu.get_npu_format(value) == fmt, (
                    "Observer changed the input storage format"
                )
        watched[key] = observed.detach().cpu().clone()
    return watched


# Preserve the historical transpose view and its PA stride; do not materialize it.
_original_mutate_for_views = fixtures.mutate


def _historical_view_mutation(args, kind, details=None):
    if kind == "generic" and details and details.get("op") == "transpose":
        key = details["target"]
        args[key] = args[key].transpose(*details["dims"])
        return args
    return _original_mutate_for_views(args, kind, details)


fixtures.mutate = _historical_view_mutation

# Compatibility only: build the same negative inputs through supported ND operations.
_portable_mutation_before = fixtures.mutate


def _portable_negative_mutation(args, kind, details=None):
    import torch_npu

    d = details or {}
    key = d.get("target")
    t = args.get(key)
    op = d.get("op")
    if (
        kind == "generic"
        and isinstance(t, torch.Tensor)
        and t.device.type in ("npu", "privateuseone")
    ):
        fmt = int(torch_npu.get_npu_format(t))
        if op in ("dtype", "noncontiguous") and fmt == 29:
            nd = torch_npu.npu_format_cast(t, 2)
            if op == "dtype":
                result = torch_npu.npu_format_cast(
                    nd.to(getattr(torch, d["dtype"])), fmt
                )
                assert (
                    result.dtype == getattr(torch, d["dtype"])
                    and result.shape == t.shape
                    and int(torch_npu.get_npu_format(result)) == fmt
                )
                assert fixtures.digest(result) == fixtures.digest(
                    nd.cpu().to(getattr(torch, d["dtype"]))
                )
            else:
                shape = list(t.shape)
                shape[-1] *= 2
                base = torch.empty(shape, dtype=t.dtype, device=t.device)
                result = base[..., ::2]
                result.copy_(nd)
                assert (
                    result.shape == t.shape
                    and result.dtype == t.dtype
                    and not result.is_contiguous()
                    and fixtures.digest(result) == fixtures.digest(t)
                )
            args[key] = result
            save(
                "mutation_compat_rows",
                os.environ.get("MKDA_ACTIVE_CASE", "unknown"),
                dict(
                    op=op,
                    target=key,
                    source_format=fmt,
                    result_format=int(torch_npu.get_npu_format(result)),
                    shape=list(result.shape),
                    dtype=str(result.dtype),
                    stride=list(result.stride()),
                ),
            )
            return args
        if op == "format_nz":
            nd = torch_npu.npu_format_cast(t, 2)
            result = torch_npu.npu_format_cast(nd, 29)
            assert (
                result.dtype == t.dtype
                and result.shape == t.shape
                and int(torch_npu.get_npu_format(result)) == 29
                and fixtures.digest(result) == fixtures.digest(t)
            )
            args[key] = result
            save(
                "mutation_compat_rows",
                os.environ.get("MKDA_ACTIVE_CASE", "unknown"),
                dict(
                    op=op,
                    target=key,
                    source_format=fmt,
                    result_format=29,
                    shape=list(result.shape),
                    dtype=str(result.dtype),
                ),
            )
            return args
    return _portable_mutation_before(args, kind, details)


fixtures.mutate = _portable_negative_mutation

_portable_transfer_before = fixtures.to_npu


def _portable_empty_transfer(args):
    empty = {
        k: v
        for k, v in args.items()
        if k in fixtures.PA_POOLS and isinstance(v, torch.Tensor) and v.numel() == 0
    }
    if not empty:
        return _portable_transfer_before(args)
    result = _portable_transfer_before(
        {k: v for k, v in args.items() if k not in empty}
    )
    for k, v in empty.items():
        result[k] = torch.empty_strided(
            v.shape, v.stride(), dtype=v.dtype, device="npu"
        )
        assert (
            result[k].shape == v.shape
            and result[k].stride() == v.stride()
            and result[k].numel() == 0
        )
    return result


fixtures.to_npu = _portable_empty_transfer

_negative_before_observation = reject


def reject(marker: torch.Tensor, *, case_id=None, case_config=None, device_inputs=None):
    config = _case_configuration(case_id, case_config)
    os.environ["MKDA_ACTIVE_CASE"] = config["case_id"]
    return _negative_before_observation(
        marker, case_id=case_id, case_config=case_config, device_inputs=device_inputs
    )


# Rank-four negative-format views use a real two-dimensional NZ allocation.
_rank4_digest_before = fixtures.digest


def _read_rank4_nz(t):
    import torch_npu

    assert t.ndim == 4 and int(torch_npu.get_npu_format(t)) == 29
    return torch_npu.npu_format_cast(t.view(-1, t.shape[-1]), 2).cpu().reshape(t.shape)


def _rank4_safe_digest(t):
    import torch_npu

    if (
        t.device.type in ("npu", "privateuseone")
        and t.ndim == 4
        and int(torch_npu.get_npu_format(t)) == 29
    ):
        return _rank4_digest_before(_read_rank4_nz(t))
    return _rank4_digest_before(t)


fixtures.digest = _rank4_safe_digest

_rank4_snapshot_before = _snapshot


def _snapshot(args):
    import torch_npu

    result = {}
    wanted = fixtures.PA_POOLS
    for key, t in args.items():
        if key not in wanted or not isinstance(t, torch.Tensor):
            continue
        if (
            t.ndim == 4
            and t.device.type in ("npu", "privateuseone")
            and int(torch_npu.get_npu_format(t)) == 29
        ):
            result[key] = _read_rank4_nz(t).clone()
        else:
            result.update(_rank4_snapshot_before({key: t}))
    return result


_rank4_mutation_before = fixtures.mutate


def _rank4_negative_format(args, kind, details=None):
    import torch_npu

    d = details or {}
    key = d.get("target")
    t = args.get(key)
    if (
        kind == "generic"
        and d.get("op") == "format_nz"
        and isinstance(t, torch.Tensor)
        and t.ndim == 4
    ):
        assert t.device.type in ("npu", "privateuseone")
        expected = fixtures.digest(t)
        matrix = t.reshape(-1, t.shape[-1])
        result = torch_npu.npu_format_cast(matrix, 29).view(t.shape)
        assert (
            result.shape == t.shape
            and result.dtype == t.dtype
            and int(torch_npu.get_npu_format(result)) == 29
        )
        assert fixtures.digest(result) == expected
        args[key] = result
        save(
            "mutation_compat_rows",
            os.environ["MKDA_ACTIVE_CASE"],
            dict(
                op="format_nz",
                target=key,
                result_format=29,
                shape=list(result.shape),
                dtype=str(result.dtype),
                allocation_shape=list(matrix.shape),
                logical_values_preserved=True,
            ),
        )
        return args
    return _rank4_mutation_before(args, kind, details)


fixtures.mutate = _rank4_negative_format


def _csv_names(config):
    # 保留原有 CSV 的 19 个槽位，仅新投影用例追加低秩权重。
    if config.get("low_rank_gate"):
        return fixtures.CSV_INPUTS
    return (*fixtures.NAMES, "cu_seqlens")


def _declared_inputs(tensors, config):
    """TTK 可能按重载签名为旧清单补齐末尾的可选槽，只允许补入 None。"""
    count = len(_csv_names(config))
    if len(tensors) == len(fixtures.CSV_INPUTS) and count < len(tensors):
        if any(value is not None for value in tensors[count:]):
            raise ValueError("Unexpected projection inputs for a 19-slot case")
        return tensors[:count]
    return tensors


def _csv_arguments(tensors, config):
    tensors = _declared_inputs(tensors, config)
    args = dict(zip(_csv_names(config), tensors, strict=True))
    # The CSV stores non-finite floats as JSON strings. Keep explicit None
    # and other invalid argument types intact for the dispatcher.
    for name in ("scale", "lower_bound", "rms_norm_eps"):
        value = config[name]
        if isinstance(value, str) and value.lower() in ("nan", "inf", "-inf"):
            value = float(value)
        args[name] = value
    return args


def _customize_csv_inputs(*tensors, case_config, input_ranges=None, **_):
    """Populate framework-allocated views with the original seed and PA data."""
    config = _case_configuration(None, case_config)
    tensors = _declared_inputs(tensors, config)
    if config["expected"] == "REJECT_ATOMIC":
        config["_empty_slots"] = [
            name
            for name, value in zip(_csv_names(config), tensors, strict=True)
            if value is None
        ]
    fixtures.apply_input_ranges(config, input_ranges)
    expected, _, _ = fixtures.make(config)
    for name, target in zip(_csv_names(config), tensors, strict=True):
        source = expected.get(name)
        if target is None:
            if source is not None and config["expected"] != "REJECT_ATOMIC":
                raise ValueError(f"Unexpected None for {name}")
            continue
        if source is None:
            if target is not None:
                raise ValueError(f"{name}: expected an absent tensor slot")
            continue
        if (
            target is None
            or target.shape != source.shape
            or target.dtype != source.dtype
            or target.stride() != source.stride()
            or target.storage_offset() != source.storage_offset()
            or (
                name in fixtures.PA_POOLS
                and target.untyped_storage().nbytes()
                != source.untyped_storage().nbytes()
            )
        ):
            raise ValueError(
                f"{name}: CSV tensor declaration disagrees with case {config['case_id']}"
            )
        if name in fixtures.PA_POOLS and not target.is_contiguous():
            _span(target).fill_(43.0)
        target.copy_(source)


def verify_csv(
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
    cu_seqlens: torch.Tensor | None = None,
    output_gate_a_projection_weight: torch.Tensor | None = None,
    output_gate_b_projection_weight: torch.Tensor | None = None,
    *,
    case_config: str,
):
    import torch_npu

    config = _case_configuration(None, case_config)
    tensors = (
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        output_gate_projection_weight,
        output_norm_weight,
        output_projection_weight,
        conv1d_weight,
        conv_state,
        checkpoint_state,
        replay_u,
        replay_k,
        replay_decay,
        state_indices,
        conv_num_accepted_tokens,
        A_log,
        dt_bias,
        cu_seqlens,
    )
    _assert_environment(True)
    if config.get("low_rank_gate"):
        tensors += (output_gate_a_projection_weight, output_gate_b_projection_weight)
    device = _csv_arguments(tensors, config)
    for key in [*(fixtures.NAMES[i] for i in fixtures.WEIGHTS), *fixtures.GATE_FACTORS]:
        if device.get(key) is None:
            continue
        if torch_npu.get_npu_format(device[key]) != 29:
            raise ValueError(
                f"{key}: expected FRACTAL_NZ from the CSV tensor_formats declaration"
            )
    # Each invocation starts from pristine writable pools, even if TTK repeats it.
    # Report the five returned tensors once; inplace_input_indexes would append duplicates.
    for key in ("conv_state", *fixtures.REPLAY_POOLS):
        tensor = device[key]
        device[key] = _span(tensor).clone().as_strided(tensor.shape, tensor.stride())
    module = fixtures.load_operator()
    before = _snapshot(device)
    result = _call_with_quota(
        lambda: module.mega_recurrent_kda(**device), (), (), config["cores"]
    )
    _check_mega(device, config, before, result, module)
    return result


def verify_csv_hp(*tensors, case_config, **_):
    config = _case_configuration(None, case_config)
    if config["expected"] != "PASS_NUMERIC":
        return torch.ones(3, dtype=torch.float32)
    return golden.run_fp32(
        **_csv_arguments(tensors, config),
        architecture=_case_architecture(config),
        reference_cores=config["cores"],
    )


def verify_csv_peer(*tensors, case_config):
    # An independent XPU may serve both architectures in the same process.
    config = json.loads(case_config)
    if config["expected"] != "PASS_NUMERIC":
        return torch.ones(3, dtype=torch.float32)
    args = _csv_arguments(tensors, config)
    before = fixtures.manifest(args)
    outputs = _run_peer(args, config)
    assert all(t.device.type in ("npu", "privateuseone") for t in outputs)
    assert fixtures.manifest(args) == before
    save(
        "peer_manifests",
        config["case_id"],
        dict(
            case_id=config["case_id"],
            reference="torch_npu_small_ops",
            inputs=before,
            output_devices=[str(t.device) for t in outputs],
        ),
    )
    return outputs


def _run_csv(*tensors, case_config):
    # Dispatcher elides trailing arguments equal to their default.
    config = _case_configuration(None, case_config)
    tensors = _declared_inputs(tensors, config)
    tensors = (*tensors, *((None,) * (len(_csv_names(config)) - len(tensors))))
    if config["expected"] == "PASS_NUMERIC":
        return verify_csv(*tensors, case_config=case_config)
    device = _csv_arguments(tensors, config)
    for key in fixtures.PA_POOLS:
        value = device[key]
        if value is not None:
            device[key] = (
                _span(value)
                .clone()
                .as_strided(value.shape, value.stride(), value.storage_offset())
            )
    reference = next(t for t in tensors if t is not None)
    if config["expected"] == "PASS_CAPTURE":
        return capture(reference, case_config=case_config, device_inputs=device)
    mutation = config.get("mutation")
    details = config.get("mutation_args") or {}
    if mutation:
        fixtures.mutate(device, mutation, details)
    return reject(reference, case_config=case_config, device_inputs=device)


_TTK_LIBRARY = None


def _only_megakda(path):
    """Leave namespace discovery intact for mixed or non-CSV inputs."""
    if Path(path).suffix.lower() != ".csv":
        return False
    try:
        with open(path, encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            expected = "torch.ops.cann_ops_transformer.mega_recurrent_kda"
            if next(rows, {}).get("api_name") != expected:
                return False
            return all(row.get("api_name") == expected for row in rows)
    except (OSError, UnicodeError, csv.Error):
        return False


def _reuse_ttk_extension(extension, input_files):
    # TTK imports the torch.ops namespace to register the op. The custom
    # wheel already did that. Importing CANN's full package builds other ops.
    if not os.environ.get("TTK_PARENT_PID") or sys.argv[1:2] != ["e2e"]:
        return
    if extension.__name__ != "cann_ops_transformer_custom" or not input_files:
        return
    if all(_only_megakda(path) for path in input_files):
        sys.modules.setdefault("cann_ops_transformer", extension)


def register_ttk_api():
    """Test-only overload for case metadata. The installed default schema stays unchanged."""
    global _TTK_LIBRARY
    if _TTK_LIBRARY is not None:
        return
    from ttk.switches import get_global_storage

    operator = fixtures.load_operator()
    library = torch.library.Library("cann_ops_transformer", "FRAGMENT")
    fields = ", ".join(f"Tensor? {name}=None" for name in fixtures.CSV_INPUTS)
    library.define(f"mega_recurrent_kda.ttk({fields}, *, str case_config) -> Any")
    library.impl("mega_recurrent_kda.ttk", _run_csv, "PrivateUse1")
    _TTK_LIBRARY = library
    _reuse_ttk_extension(
        operator.extension, getattr(get_global_storage(), "input_files", None)
    )


class MegaRecurrentKdaThirdParty:
    """Let TTK sync the spec together with the reference implementation."""

    def __call__(self, *, case_config, **inputs):
        ordered = tuple(inputs[name] for name in _csv_names(json.loads(case_config)))
        return verify_csv_peer(*ordered, case_config=case_config)


class MegaRecurrentKdaTestSpec:
    tolerance = {
        dtype: {"standard": "cross_check", "level": "L2"}
        for dtype in ("bfloat16", "float16", "float32")
    }
    golden = staticmethod(verify_csv_hp)
    customize_inputs = staticmethod(_customize_csv_inputs)
    third_party = {"torch": MegaRecurrentKdaThirdParty}

    @staticmethod
    def describe(params):
        configure_e2e(params["architecture"])
        return {"dtypes": params["input_dtypes"]}
