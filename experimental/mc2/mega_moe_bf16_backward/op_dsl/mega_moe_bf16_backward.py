# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Native CANNBOT-DSL export for the Ascend950 BF16 training configuration."""

import sys
from pathlib import Path

from cannbotdsl import aot

from mega_moe_backward.kernel import compile_program
from mega_moe_backward.schedule import make_schedule


@aot.export("mega_moe_bf16_backward")
def export_mega_moe_bf16_backward():
    hidden, intermediate = 5120, 2304
    experts, cores = 3, 32
    row_capacity = 209715
    recompute, clamp = True, 10.0
    panel = 256
    padded_rows, queue_capacity, *_ = make_schedule(
        [0] * experts, hidden, intermediate, cores, row_capacity, recompute, panel
    )
    compile_program(
        hidden,
        intermediate,
        experts,
        cores,
        recompute,
        clamp,
        padded_rows,
        queue_capacity,
        panel,
    )


if __name__ == "__main__":
    from build_cannbotdsl import publication

    source = Path(__file__).resolve()
    with publication(Path(sys.argv[1])) as staging:
        aot.build(
            collectors=source.parent,
            target="dav-3510",
            output=staging,
            pattern=source.name,
        )
