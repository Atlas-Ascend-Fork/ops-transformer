# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""arch92 (dav-9201) stream resources for the Mega KDA implementation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Architecture:
    name: str = "dav-9201"
    directory: str = "arch92"
    aiv_per_aic: int = 1


_TARGET = Architecture()


def architecture():
    return _TARGET


def available_aic(ref):
    import cannbotdsl
    import torch

    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    if info.npu_arch != _TARGET.name:
        raise ValueError("Mega KDA arch92 requires a dav-9201 device")
    hardware = torch.npu.get_device_properties(ref.device)
    cube = min(int(hardware.cube_core_num), int(info.cube_core_num))
    vector = min(int(hardware.vector_core_num), int(info.vector_core_num))
    cores = min(cube, vector // _TARGET.aiv_per_aic)
    if cores < 1:
        raise ValueError("Mega KDA requires at least one AIC and its paired AIV cores")
    return cores
