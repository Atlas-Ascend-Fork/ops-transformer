# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CANN package/source DUT selection and native-artifact evidence for FlashGDN."""

import argparse
from functools import lru_cache
import hashlib
import importlib
from importlib.machinery import ModuleSpec
import importlib.util
import json
import logging
import os
from pathlib import Path
import pkgutil
import sys
from types import SimpleNamespace

_loaded = None
_identity = None
_source_override_libs = []


def selection():
    kind = os.environ.get("GDN_DUT", "package").strip().lower()
    if kind not in ("package", "source"):
        raise ValueError("GDN_DUT must be package or source")
    root = (
        Path(os.environ.get("GDN_SOURCE_ROOT", Path(__file__).resolve().parents[5]))
        .expanduser()
        .resolve()
    )
    return kind, root


def _ensure_cann_site_packages():
    """Ensure CANN ``python/site-packages`` is discoverable even when CI overrides PYTHONPATH."""
    added = False
    for env_name in (
        "ASCEND_HOME_PATH",
        "ASCEND_TOOLKIT_HOME",
        "ASCEND_AICPU_PATH",
    ):
        root = os.environ.get(env_name)
        if not root:
            continue
        candidate = (
            Path(root).expanduser().joinpath("python", "site-packages").resolve()
        )
        if candidate.is_dir():
            text = str(candidate)
            if text not in sys.path:
                sys.path.append(text)
                added = True
    if added:
        importlib.invalidate_caches()


def _load_cann_package():
    """Locate FlashGDN in the built-in or vendor CANN wheel."""
    _ensure_cann_site_packages()
    candidates = [
        "cann_ops_transformer",
        "cann_ops_transformer_custom",
        "cann_ops_transformer_flash_gdn",
    ]
    candidates.extend(
        sorted(
            module.name
            for module in pkgutil.iter_modules()
            if module.ispkg
            and module.name.startswith("cann_ops_transformer_")
            and module.name not in candidates
        )
    )
    for name in candidates:
        package = f"{name}.ops.attention.flash_gdn"
        try:
            return importlib.import_module(package), package
        except ModuleNotFoundError as error:
            if error.name != package and not package.startswith(f"{error.name}."):
                raise
    # Fallback: import top-level cann_ops_transformer and read torch.ops.
    try:
        importlib.import_module("cann_ops_transformer")
        torch = importlib.import_module("torch")
        ns = torch.ops.cann_ops_transformer
        if hasattr(ns, "flash_gdn"):
            public = SimpleNamespace(
                __file__=importlib.import_module("cann_ops_transformer").__file__,
                flash_gdn=ns.flash_gdn.default,
                flash_gdn_fwd=ns.flash_gdn_fwd.default,
                flash_gdn_metadata=ns.flash_gdn_metadata.default,
            )
            return public, "cann_ops_transformer.ops.attention.flash_gdn"
    except Exception:
        pass
    raise ModuleNotFoundError(
        "FlashGDN was not found in the CANN Python packages; "
        "install the FlashGDN wheel and source the CANN environment, "
        "or set GDN_DUT=source to test the checkout explicitly"
    )


def _check_source_modules(root):
    for name, module in tuple(sys.modules.items()):
        if name == "attention" or name.startswith("attention.flash_gdn"):
            paths = list(getattr(module, "__path__", ()))
            location = getattr(module, "__file__", None)
            if location:
                paths.append(location)
            for path in paths:
                if not Path(path).resolve().is_relative_to(root / "attention"):
                    raise RuntimeError(
                        f"GDN source module {name} comes from another checkout: "
                        f"{path}; start a fresh process"
                    )


def _bind_source_torch_ops(forward_mod, metadata_mod):
    """Rebind ``torch.ops.cann_ops_transformer.flash_gdn*`` when already defined."""
    import torch

    def _normalize_args(args, kwargs):
        if len(args) == 11 and "cu_seqlens_cpu" not in kwargs:
            # Older installed CANN schema (without positional cu_seqlens_cpu):
            # args[10] is seqused.
            args = args[:10] + (None, args[10])
        return args, kwargs

    def _route(*args, **kwargs):
        args, kwargs = _normalize_args(args, kwargs)
        return forward_mod.flash_gdn(*args, **kwargs)

    def _forward(*args, **kwargs):
        args, kwargs = _normalize_args(args, kwargs)
        return forward_mod.flash_gdn_fwd(*args, **kwargs)

    @torch.no_grad()
    def _metadata(
        cu_seqlens=None,
        seqused=None,
        *,
        batch_size,
        nheads_qk,
        nheads_v,
        seqlens,
        headdim_qk=128,
        headdim_v=128,
        enable_grad=False,
        layout="TND",
    ):
        return metadata_mod.flash_gdn_fwd_metadata(
            cu_seqlens,
            seqused,
            batch_size=batch_size,
            nheads_qk=nheads_qk,
            nheads_v=nheads_v,
            seqlens=seqlens,
            headdim_qk=headdim_qk,
            headdim_v=headdim_v,
            enable_grad=enable_grad,
            layout=layout,
        )

    def _guard(name):
        def implementation(*args, **kwargs):
            values = list(args) + list(kwargs.values())
            if torch.is_grad_enabled() and any(
                isinstance(x, torch.Tensor) and x.requires_grad for x in values
            ):
                raise NotImplementedError(
                    "flash_gdn: Backward is not implemented; use no_grad or inference_mode for forward execution"
                )
            with torch._C._AutoDispatchBelowAutograd():
                return getattr(torch.ops.cann_ops_transformer, name).default(
                    *args, **kwargs
                )

        return implementation

    lib = torch.library.Library("cann_ops_transformer", "IMPL")
    for key in ("PrivateUse1", "Meta"):
        lib.impl("flash_gdn", _route, key, allow_override=True)
        lib.impl("flash_gdn_fwd", _forward, key, allow_override=True)
        lib.impl("flash_gdn_metadata", _metadata, key, allow_override=True)
    lib.impl("flash_gdn", _guard("flash_gdn"), "Autograd", allow_override=True)
    lib.impl("flash_gdn_fwd", _guard("flash_gdn_fwd"), "Autograd", allow_override=True)
    lib.impl(
        "flash_gdn_metadata",
        _metadata,
        "CompositeExplicitAutograd",
        allow_override=True,
    )
    _source_override_libs.append(lib)
    ns = torch.ops.cann_ops_transformer
    return SimpleNamespace(
        __file__=str(Path(forward_mod.__file__).resolve()),
        flash_gdn=ns.flash_gdn.default,
        flash_gdn_fwd=ns.flash_gdn_fwd.default,
        flash_gdn_metadata=ns.flash_gdn_metadata.default,
    )


def load():
    """Load the active FlashGDN DUT (``package`` or ``source``) lazily."""
    global _loaded, _identity
    identity = selection()
    if _loaded is not None:
        if identity != _identity:
            raise RuntimeError(
                "GDN DUT source changed in one process; start a fresh process"
            )
        return _loaded

    kind, root = identity
    dsl_pkg_leaf = "op_" + "dsl"
    if kind == "package":
        if any(
            n.startswith(f"attention.flash_gdn.{dsl_pkg_leaf}.") for n in sys.modules
        ):
            raise RuntimeError(
                "source DUT already imported; run package tests in a fresh process"
            )
        public, package = _load_cann_package()
        location = Path(public.__file__).resolve()
        if root in location.parents:
            raise RuntimeError(
                f"package DUT resolves inside source checkout: {location}"
            )
        internal_modules = []
        for stem in ("flash_gdn", "flash_gdn_metadata", "flash_gdn_validation"):
            try:
                internal_modules.append(
                    importlib.import_module(f"{package}.{dsl_pkg_leaf}.{stem}")
                )
            except ModuleNotFoundError:
                internal_modules.append(None)
        modules = tuple(internal_modules)
    else:
        _check_source_modules(root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        importlib.invalidate_caches()
        package = "attention.flash_gdn"
        modules = tuple(
            importlib.import_module(f"{package}.{dsl_pkg_leaf}.{stem}")
            for stem in ("flash_gdn", "flash_gdn_metadata", "flash_gdn_validation")
        )
        expected_dir = root / "attention" / "flash_gdn" / dsl_pkg_leaf
        for mod in modules:
            if Path(mod.__file__).resolve().parent != expected_dir:
                raise RuntimeError(
                    f"GDN DUT imported from another checkout: {mod.__file__}"
                )
        import torch

        if "cann_ops_transformer" not in sys.modules:
            # Register lightweight repo namespace without importing unrelated ops.
            parent = ModuleSpec("cann_ops_transformer", loader=None, is_package=True)
            parent.submodule_search_locations = [
                str(root / "torch_extension" / "cann_ops_transformer")
            ]
            sys.modules[parent.name] = importlib.util.module_from_spec(parent)
            public = importlib.import_module(f"{package}.torch_extension.flash_gdn")
        elif hasattr(torch.ops.cann_ops_transformer, "flash_gdn"):
            # TTK TorchOpsPackageLoader imported installed cann_ops_transformer first:
            # override dispatcher entries in-place so torch.ops routes to source checkout.
            public = _bind_source_torch_ops(modules[0], modules[1])
        else:
            public = importlib.import_module(f"{package}.torch_extension.flash_gdn")
        logging.info(
            "FlashGDN DUT=source forward=%s metadata=%s",
            modules[0].__file__,
            modules[1].__file__,
        )

    _loaded, _identity = (public, modules), identity
    return _loaded


def public_api():
    return load()[0]


def modules():
    return load()[1]


def api():
    """Return namespace exposing ``flash_gdn``, ``flash_gdn_fwd``, ``flash_gdn_metadata``."""
    return public_api()


def produce_metadata(
    *,
    cu_seqlens=None,
    seqused=None,
    batch_size,
    nheads_qk,
    nheads_v,
    seqlens,
    headdim_qk=128,
    headdim_v=128,
    enable_grad=False,
    layout="TND",
    template=None,
):
    """Generate FlashGDN metadata via public API or internal template selector."""
    if template is not None:
        _, producer, _ = modules()
        if producer is None or not hasattr(producer, "_build_flash_gdn_fwd_metadata"):
            raise RuntimeError(
                "forced staged/persistent template selection requires "
                "_build_flash_gdn_fwd_metadata in the active FlashGDN package"
            )
        return producer._build_flash_gdn_fwd_metadata(
            batch_size=batch_size,
            nheads_qk=nheads_qk,
            nheads_v=nheads_v,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            seqlens=seqlens,
            headdim_qk=headdim_qk,
            headdim_v=headdim_v,
            enable_grad=enable_grad,
            layout=layout,
            template=template,
        )
    return public_api().flash_gdn_metadata(
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        batch_size=batch_size,
        nheads_qk=nheads_qk,
        nheads_v=nheads_v,
        seqlens=seqlens,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        enable_grad=enable_grad,
        layout=layout,
    )


@lru_cache(None)
def describe():
    public, internal = load()
    kind, root = selection()
    info = {
        "dut": kind,
        "public_path": str(Path(public.__file__).resolve()),
    }
    if internal[0] is not None:
        digest = hashlib.sha256()
        for path in sorted(Path(internal[0].__file__).parent.glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        info["implementation_path"] = str(Path(internal[0].__file__).resolve())
        info["implementation_sha256"] = digest.hexdigest()
    if kind == "source":
        info["source_root"] = str(root)
    return info


def check_native_reports(folder, *, require_hit=True):
    """Run after workers exit, when the SDK has flushed its native reports."""
    paths = list(Path(folder).rglob("native-*.json"))
    if not paths and require_hit:
        raise AssertionError("no SDK native reports; installed execution is unverified")
    totals = {"installed_hit": 0, "installed_miss": 0}

    def count(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in totals and isinstance(item, (int, float)):
                    totals[key] += item
                elif isinstance(item, (dict, list)):
                    count(item)
        elif isinstance(value, list):
            for item in value:
                count(item)

    for path in paths:
        count(json.loads(path.read_text(encoding="utf-8")))
    if (require_hit and totals["installed_hit"] <= 0) or totals["installed_miss"] != 0:
        raise AssertionError(f"installed native evidence failed: {totals}")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-native", required=True)
    print(check_native_reports(parser.parse_args().check_native))
