# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import os
from pathlib import Path
import subprocess
import tempfile
import unittest


def method(source, signature):
    start = source.index(signature)
    indent = source[source.rfind("\n", 0, start) + 1 : start]
    end = source.index("\n" + indent + "}", start) + len(indent) + 2
    return source[start:end] + "\n"


def write_kernel_slices(mc2, work):
    forward = (
        mc2 / "engram_fetch/op_kernel/arch35/engram_fetch_train_arch35.h"
    ).read_text()
    grad = mc2 / "engram_fetch_grad/op_kernel/arch35"
    backward = (grad / "engram_fetch_grad_arch35.h").read_text()
    exchange = (grad / "all_to_all_v_udma_put.h").read_text()

    phases = method(
        forward, "__aicore__ inline void EngramFetchTrainArch35::SendCountPhase("
    )
    phases += method(
        forward,
        "template <bool HasSf>\n__aicore__ inline void EngramFetchTrainArch35::Process(",
    )
    (work / "forward.inc").write_text(phases.replace("EngramFetchTrainArch35::", ""))
    buffers = method(
        forward, "__aicore__ inline void EngramFetchTrainArch35::InitUbBuffers("
    )
    (work / "forward_buffers.inc").write_text(
        buffers.replace("EngramFetchTrainArch35::", "")
    )

    config = exchange[
        exchange.index("struct AllToAllvConfig {") : exchange.index(
            "template <AscendC::HardEvent"
        )
    ]
    (work / "config.inc").write_text(config)
    (work / "send.inc").write_text(
        "".join(
            method(exchange, "__aicore__ inline " + name + "(")
            for name in (
                "GM_ADDR GetRemoteWinAddr",
                "uint64_t GetCommHandle",
                "void Drain",
                "void PushPendingHandle",
                "uint32_t SendOneSlot",
                "void SendUnitRemote",
            )
        )
    )

    allocation = "".join(
        method(backward, "__aicore__ inline " + name + "(")
        for name in (
            "uint32_t EngramFetchGradArch35::CalcTempBufferBytes",
            "void EngramFetchGradArch35::InitBuffers",
        )
    )
    (work / "allocation.inc").write_text(
        allocation.replace("EngramFetchGradArch35::", "")
    )


class DirectTrainingTest(unittest.TestCase):
    def test_training_shared_jetty(self):
        fixtures = Path(__file__).resolve().parent / "engram"
        mc2 = fixtures.parents[3]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            write_kernel_slices(mc2, work)
            (work / "kernel_operator.h").touch()
            hcomm = work / "adv_api/hcomm/hcomm.h"
            hcomm.parent.mkdir(parents=True)
            hcomm.touch()
            binary = work / "train"
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    tmp,
                    "-I",
                    str(mc2 / "common/moe/op_kernel"),
                    "-I",
                    str(mc2 / "engram_fetch_grad/op_kernel"),
                    str(fixtures / "test_engram_train_shared_jetty.cpp"),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
