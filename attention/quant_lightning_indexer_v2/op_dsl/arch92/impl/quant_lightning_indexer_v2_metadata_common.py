# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
METADATA_ELEMENTS = 2048
METADATA_FIELDS = 8
ASCEND960_MAX_WORKERS = 80


def worker_geometry(info):
    cubes = int(info.cube_core_num)
    if info.npu_arch not in ("dav-9201", "dav-9202"):
        raise RuntimeError(f"Unsupported arch92 QLI DSL architecture {info.npu_arch!r}")
    workers = min(cubes, int(info.vector_core_num), ASCEND960_MAX_WORKERS)
    if workers < 1:
        raise RuntimeError("QLI requires a complete Cube/Vector group on the input stream")
    return workers
