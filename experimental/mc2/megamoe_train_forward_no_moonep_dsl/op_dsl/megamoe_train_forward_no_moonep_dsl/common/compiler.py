"""Adapt the physical UB declaration and MIX launch for Native compilation."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .geometry import SIMT_UB_BYTES, UB_BYTES


def compile_isolated(config, precision, source_dir, save_routed, save_shared, options):
    """Build in a fresh interpreter and return the DSL's native callable."""
    from cannbotdsl import load

    directory = tempfile.TemporaryDirectory(prefix="megamoe-native-")
    try:
        binary = Path(directory.name) / "provider.so"
        request = dict(
            config=asdict(config),
            precision=precision,
            source_dir=os.fspath(source_dir) if source_dir is not None else None,
            save_routed=save_routed,
            save_shared=save_shared,
            options=asdict(options),
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        # Exactly one build runs here. A memory-only SDK cache ties its DSO
        # lifetime to the traced function, which can expire before save().
        env["CANNBOTDSL_CACHE_MEM_DISABLE"] = "1"
        subprocess.run(
            [sys.executable, "-B", "-m", __name__, str(binary)],
            input=json.dumps(request),
            text=True,
            env=env,
            check=True,
        )
        program = load(str(binary))
        # DSL load borrows the file, and a subsequent program.save reads it.
        program._megamoe_artifact_directory = directory
        return program
    except BaseException:
        directory.cleanup()
        raise


def physical_ub_source(source, kernel):
    """Native fixed addresses plus a bounded working area for active SIMT.

    The full physical 256 KiB remains addressable in SIMD stages. Dynamic
    working-area declaration leaves at least 32 KiB Data Cache during SIMT;
    this declaration is not a change to the shared M256 tile or its buffers.
    """
    if f"kernel_{kernel}_" not in source:
        return source, dict(root_replacements=0, launch_replacements=0)
    actual, roots = re.subn(
        r"__ubuf__ uint8_t (\w+)\[262144\];",
        lambda m: "__ubuf__ uint8_t* "
        + m[1]
        + " = reinterpret_cast<__ubuf__ uint8_t*>(0);",
        source,
    )
    actual, launches = re.subn(
        rf"(kernel_{kernel}_\w*<<<[^,>]+,)\s*0\s*,",
        lambda m: m[1] + " " + str(SIMT_UB_BYTES) + ",",
        actual,
    )
    if roots != 1 or launches != 1:
        raise RuntimeError(
            f"review DSL UB/launch ABI before training compilation: roots={roots}, launches={launches}"
        )
    return actual, dict(
        root_replacements=roots,
        launch_replacements=launches,
        physical_ub_bytes=UB_BYTES,
        simt_working_area_bytes=SIMT_UB_BYTES,
    )


@contextmanager
def training_compile_scope(
    *,
    default_source_dir="build/training-actual-source",
    kernel,
    atomic_adapter,
    adapter_cache_tag=None,
):
    """Native adapter for the dedicated, single-build worker interpreter.

    The current DSL fixes UB.view at 256 KiB and permits dynamic UB launch
    parameters only for pure SIMT. Match native C API declarations here until
    the frontend exposes both controls for MIX entries. An optional directory
    retains the exact source sent to bisheng. The compiler and cache namespace
    are restored afterward. An adapter-specific tag identifies source changes
    and any layout values used by the adapter.
    """
    import cannbotdsl.core.toolchain.ascendc as toolchain

    cls = toolchain.AscendCCompiler
    original = cls.compile_ascendc_to_so
    tag = os.environ.get("CANNBOTDSL_CACHE_FORMAT_TAG")
    revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    scoped_tag = (tag or "") + ":training-physical-ub:" + kernel + ":" + revision
    if adapter_cache_tag is not None:
        scoped_tag += f":{adapter_cache_tag}"
    os.environ["CANNBOTDSL_CACHE_FORMAT_TAG"] = scoped_tag

    def compile_source(compiler, source, **kwargs):
        actual, report = physical_ub_source(source, kernel)
        if report["root_replacements"]:
            actual, report["aic_atomic_replacements"] = atomic_adapter(actual)
            source_dir = os.environ.get("TRAINING_DSL_SOURCE_DIR", default_source_dir)
            if source_dir:
                digest = hashlib.sha256(actual.encode()).hexdigest()
                directory = Path(source_dir)
                directory.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=directory, delete=False
                ) as f:
                    f.write(actual)
                    temporary = f.name
                os.replace(temporary, directory / (digest + ".asc"))
                report.update(
                    original_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    actual_sha256=digest,
                    adapter_sha256=revision,
                    shared_gmm1_tile_m=256,
                )
                (directory / (digest + ".json")).write_text(
                    json.dumps(report, indent=2) + "\n"
                )
        return original(compiler, actual, **kwargs)

    cls.compile_ascendc_to_so = compile_source
    try:
        yield
    finally:
        cls.compile_ascendc_to_so = original
        if tag is None:
            os.environ.pop("CANNBOTDSL_CACHE_FORMAT_TAG", None)
        else:
            os.environ["CANNBOTDSL_CACHE_FORMAT_TAG"] = tag


def _worker():
    from .config import FixedOwnerConfig
    from ..runtime import _compile_program, create_layout, ProgramOptions

    request = json.load(sys.stdin)
    config = FixedOwnerConfig(**request["config"])
    layout = create_layout(config, request["precision"])
    with _compile_program(
        config,
        layout,
        request["source_dir"],
        request["save_routed"],
        request["save_shared"],
        ProgramOptions(**request["options"]),
        adapt=True,
    ) as program:
        program.save(sys.argv[1])


if __name__ == "__main__":
    _worker()
