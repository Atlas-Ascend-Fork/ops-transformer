# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Standalone TTK TestSpec for the torch and generated inner ACLNN interfaces."""

import importlib
import importlib.util
import sys
from pathlib import Path

_ASSETS = Path(__file__).resolve().parent
_PACKAGE = "fag_ttk_assets"
if _PACKAGE not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _PACKAGE, _ASSETS / "__init__.py", submodule_search_locations=[str(_ASSETS)]
    )
    _package = importlib.util.module_from_spec(_spec)
    sys.modules[_PACKAGE] = _package
    _spec.loader.exec_module(_package)
elif Path(sys.modules[_PACKAGE].__file__).resolve().parent != _ASSETS:
    raise RuntimeError(
        "another FAG asset package is already loaded from a different directory"
    )


def _module(name):
    return importlib.import_module(f"{_PACKAGE}.{name}")


def _canonical(arguments, aclnn=False):
    schema = _module("case_converter.case_schema")
    input_names = schema.ACLNN_INPUT_NAMES if aclnn else schema.INPUT_NAMES
    attr_names = schema.ACLNN_ATTRIBUTE_NAMES if aclnn else schema.ATTRIBUTE_NAMES
    dropout = arguments["dropoutP" if aclnn else "dropout_p"]
    if dropout != 0:
        raise ValueError("FAG references require dropout_p=0")
    tensors = tuple(arguments[name] for name in input_names[: len(schema.INPUT_NAMES)])
    attrs = dict(zip(schema.ATTRIBUTE_NAMES, (arguments[name] for name in attr_names)))
    return tensors, attrs


def _generate(arguments, aclnn=False):
    schema = _module("case_converter.case_schema")
    if arguments.get("fag_case") is None:
        raise ValueError("attributes.fag_case is required; use the FAG case converter")
    case = schema.normalize_case(arguments["fag_case"])
    _, attrs = _canonical(arguments, aclnn)
    expected = schema.api_attributes(case)
    for name, value in expected.items():
        if attrs[name] != value:
            raise ValueError(
                f"{name}: API attribute {attrs[name]!r} differs from fag_case {value!r}"
            )
    inputs = tuple(_module("impl.inputs").make_inputs(case))
    if len(inputs) != 13 or inputs[12] is not None:
        raise ValueError("make_inputs must return 13 slots with dynamic metadata=None")
    # ACLNN's custom-input return contract excludes pure output slots.
    # Its four allocated output buffers remain untouched in the testcase.
    return inputs + (None, None) if aclnn else inputs


def e2e_inputs(
    q,
    k,
    v,
    dout,
    attn_out,
    softmax_lse,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=0.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    dropout_p=0.0,
    seed=None,
    offset=None,
    fag_case=None,
    **kwargs,
):
    return _generate(locals())


def e2e_golden(
    q,
    k,
    v,
    dout,
    attn_out,
    softmax_lse,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=0.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    dropout_p=0.0,
    seed=None,
    offset=None,
    **kwargs,
):
    inputs, attrs = _canonical(locals())
    return _module("impl.golden").backward(inputs, **attrs)


def aclnn_inputs(
    q,
    k,
    v,
    dout,
    attnOut,
    softmaxLse,
    cuSeqlensQOptional,
    cuSeqlensKvOptional,
    sequsedQOptional,
    sequsedKvOptional,
    sinksOptional,
    attnMaskOptional,
    metadataOptional,
    seedOptional,
    offsetOptional,
    softmaxScale,
    maskMode,
    winLeft,
    winRight,
    maxSeqlenQ,
    maxSeqlenKv,
    layoutQOptional,
    layoutKvOptional,
    layoutOutOptional,
    dropoutP=0.0,
    dqOut=None,
    dkOut=None,
    dvOut=None,
    dsinkOut=None,
    fag_case=None,
    **kwargs,
):
    return _generate(locals(), aclnn=True)


def aclnn_golden(
    q,
    k,
    v,
    dout,
    attnOut,
    softmaxLse,
    cuSeqlensQOptional,
    cuSeqlensKvOptional,
    sequsedQOptional,
    sequsedKvOptional,
    sinksOptional,
    attnMaskOptional,
    metadataOptional,
    seedOptional,
    offsetOptional,
    softmaxScale,
    maskMode,
    winLeft,
    winRight,
    maxSeqlenQ,
    maxSeqlenKv,
    layoutQOptional,
    layoutKvOptional,
    layoutOutOptional,
    dropoutP=0.0,
    dqOut=None,
    dkOut=None,
    dvOut=None,
    dsinkOut=None,
    **kwargs,
):
    inputs, attrs = _canonical(locals(), aclnn=True)
    return _module("impl.golden").backward(inputs, **attrs)


def compare(*outputs, compare_context=None, **kwargs):
    # Explicit compare_context is required for TTK injection.
    return _module("impl.compare").compare(
        *outputs, compare_context=compare_context, **kwargs
    )


def e2e_preprocess(
    q,
    k,
    v,
    dout,
    attn_out,
    softmax_lse,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=0.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    dropout_p=0.0,
    seed=None,
    offset=None,
    **kwargs,
):
    inputs, attrs = _canonical(locals())
    return _module("impl.npu_preprocess").run(
        inputs, attrs, key="metadata", case=kwargs.get("fag_case")
    )


def aclnn_preprocess(
    q,
    k,
    v,
    dout,
    attnOut,
    softmaxLse,
    cuSeqlensQOptional,
    cuSeqlensKvOptional,
    sequsedQOptional,
    sequsedKvOptional,
    sinksOptional,
    attnMaskOptional,
    metadataOptional,
    seedOptional,
    offsetOptional,
    softmaxScale,
    maskMode,
    winLeft,
    winRight,
    maxSeqlenQ,
    maxSeqlenKv,
    layoutQOptional,
    layoutKvOptional,
    layoutOutOptional,
    dropoutP=0.0,
    dqOut=None,
    dkOut=None,
    dvOut=None,
    dsinkOut=None,
    **kwargs,
):
    inputs, attrs = _canonical(locals(), aclnn=True)
    return _module("impl.npu_preprocess").run(
        inputs, attrs, key="metadataOptional", case=kwargs.get("fag_case")
    )


class FlashAttnGradSpec:
    customize_inputs = staticmethod(e2e_inputs)
    golden = staticmethod(e2e_golden)
    compare = staticmethod(compare)
    npu_preprocess = staticmethod(e2e_preprocess)


class FlashAttnGradAclnnSpec(FlashAttnGradSpec):
    customize_inputs = staticmethod(aclnn_inputs)
    golden = staticmethod(aclnn_golden)
    npu_preprocess = staticmethod(aclnn_preprocess)


__spec__ = {
    "torch.ops.cann_ops_transformer.flash_attn_grad": "FlashAttnGradSpec",
    "aclnnInnerFlashAttnGrad": "FlashAttnGradAclnnSpec",
}
