"""CPU-only checks for the public MLA workspace and launch contract."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class WorkspaceContractTest(unittest.TestCase):
    def test_supported_workspace_layout(self):
        source = r"""
#include "mla_prologue_mxfp8_tp4_contract.h"
using namespace dsv4_mla_contract;
static_assert(sizeof(RawTilingData) == 24, "tiling ABI");
static_assert(LaunchBlocks(4,4) == 28 && LaunchBlocks(4,8) == 28, "M4 blocks");
static_assert(LaunchBlocks(8,4) == 16 && LaunchBlocks(8,8) == 28, "M8 blocks");
static_assert(Workspace(4,4).allocatedBytes == 94720, "M4TP4 workspace");
static_assert(Workspace(4,8).allocatedBytes == 94720, "M4TP8 workspace");
static_assert(Workspace(8,4).allocatedBytes == 189440, "M8TP4 workspace");
static_assert(Workspace(8,8).allocatedBytes == 123904, "M8TP8 workspace");
static_assert(!Supported(6,4) && !Supported(4,2), "unsupported shapes");
int main() {
    for (unsigned m : {4u, 8u}) {
        for (unsigned tp : {4u, 8u}) {
            auto w = Workspace(m, tp);
            if (w.xq + m * 4096 > w.xScale || w.xScale + m * 128 > w.qa ||
                w.qa + m * 1024 * 2 > w.kv || w.kv + m * 512 * 2 > w.qb ||
                w.qb + m * QWidth(tp) * 2 > w.allocatedBytes) { return 1; }
        }
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as temporary:
            binary = str(Path(temporary) / "contract")
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++11",
                    "-x",
                    "c++",
                    "-",
                    "-include",
                    "initializer_list",
                    "-I",
                    str(ROOT / "op_kernel"),
                    "-o",
                    binary,
                ],
                input=source,
                text=True,
                check=True,
            )
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    unittest.main()
