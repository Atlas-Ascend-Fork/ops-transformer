/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <stdexcept>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "aicpu/cpu_nodedef_builder.h"
#include "flash_attn_metadata_aicpu.h"

namespace py = pybind11;
namespace {
using Words = py::array_t<int32_t, py::array::c_style>;

void Compute(const py::dict& inputs, const py::dict& attrs, Words output)
{
    auto node = aicpu::NodeDefBuilder::CreateNodeDef();
    if (!node) {
        throw std::runtime_error("Could not allocate FlashAttnMetadata node");
    }
    aicpu::NodeDefBuilder builder(node.get(), "FlashAttnMetadata", "FlashAttnMetadata");
    for (const auto* name : {"cu_seqlens_q", "cu_seqlens_kv", "seqused_q", "seqused_kv"}) {
        auto input = inputs[name];
        if (input.is_none()) {
            builder.Input({name, aicpu::DT_INT32, {0}, nullptr});
        } else {
            if (!Words::check_(input)) {
                throw std::invalid_argument(std::string(name) + " requires a contiguous int32 buffer");
            }
            const auto words = py::reinterpret_borrow<Words>(input);
            builder.Input({name, aicpu::DT_INT32, {words.size()}, const_cast<int32_t*>(words.data())});
        }
    }
    for (auto attr : attrs) {
        const auto name = attr.first.cast<std::string>();
        const auto value = attr.second;
        if (py::isinstance<py::bool_>(value)) {
            builder.Attr(name, value.cast<bool>());
        } else if (py::isinstance<py::int_>(value)) {
            builder.Attr(name, value.cast<int64_t>());
        } else if (py::isinstance<py::float_>(value)) {
            builder.Attr(name, value.cast<float>());
        } else {
            builder.Attr(name, value.cast<std::string>());
        }
    }
    if (attrs.contains("is_grad_enabled") && attrs["is_grad_enabled"].cast<bool>() &&
        attrs["aic_core_num"].cast<int64_t>() > optiling::FAG_CORE_LIST_NUM) {
        throw std::invalid_argument("Gradient metadata exceeds the kernel core-list capacity");
    }
    builder.Output({"metadata", aicpu::DT_INT32, {output.size()}, output.mutable_data()});
    aicpu::CpuKernelContext ctx(aicpu::HOST);
    if (ctx.Init(node.get()) != 0) {
        throw std::runtime_error("Could not initialize FlashAttnMetadata Host context");
    }
    aicpu::FlashAttnMetadataCpuKernel kernel;
    const auto status = kernel.Compute(ctx);
    if (status != 0) {
        throw std::runtime_error("FlashAttnMetadata::Compute failed with status " + std::to_string(status));
    }
}
} // namespace

PYBIND11_MODULE(_flash_attn_metadata_host, module)
{
    module.def("compute", &Compute, py::arg("inputs"), py::arg("attrs"), py::arg("output").noconvert());
}
