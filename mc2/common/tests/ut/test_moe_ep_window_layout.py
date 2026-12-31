# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile and exercise the production MoE window calculation without Torch/NPU.

Run with: python -m unittest discover -s mc2/common/tests/ut -p test_moe_ep_window_layout.py
"""

import ast
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest


SOURCE_DIR = Path(__file__).resolve().parents[2] / "torch_extension"
ALIGNMENT = 2 * 1024 * 1024


def definition(source, marker):
    start = source.index(marker)
    brace = source.index("{", start)
    depth, end = 1, brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    if marker.startswith("struct "):
        end += 1
    return source[start:end]


MAIN = r"""
int main() {
    MoeEpWindowParams params{};
    int64_t ranksPerServer = 0;
    bool closOnly = false;
    while (std::cin >> params.epWorldSize >> params.numMaxTokensPerRank >> params.hidden
           >> params.numExperts >> params.topK >> ranksPerServer >> closOnly) {
        std::cout << CalcMoeCommBufferBytes(params, ranksPerServer, closOnly) << '\n';
    }
    return std::cin.eof() ? 0 : 1;
}
"""


class MoeEpWindowLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (SOURCE_DIR / "csrc/elastic_buffer.cpp").read_text(encoding="utf-8")
        constants = [
            next(
                line
                for line in source.splitlines()
                if line.startswith("constexpr ") and f" {name} =" in line
            )
            for name in (
                "BUFFER_ALIGNMENT",
                "MOE_CHANNEL_HANDLE_NUM",
                "MOE_EP_WIN_ADDR_ALIGN",
                "MOE_EP_UB_ALIGN",
                "MOE_EP_MAX_OUT_DTYPE_SIZE",
                "MOE_EP_METADATA_DTYPE_SIZE",
                "MOE_EP_STATE_DTYPE_SIZE",
                "MOE_EP_SHARED_JETTY_NUM",
                "MOE_EP_FULLMESH_CHANNEL_BUDGET",
                "MOE_EP_FULLMESH_DISPATCH_NOTIFY_COUNT",
                "dumpMetadataBytes",
                "perCoreDiagBytes",
            )
        ]
        definitions = [
            definition(source, "static inline int64_t CeilDiv("),
            definition(source, "static inline int64_t AlignTo("),
            definition(source, "struct MoeEpWindowParams {"),
            definition(source, "static int64_t CalcMoeCommBufferBytes("),
        ]
        compiler = (
            shutil.which(os.environ["CXX"])
            if os.environ.get("CXX")
            else (shutil.which("c++") or shutil.which("g++") or shutil.which("clang++"))
        )
        if compiler is None:
            raise RuntimeError(
                "C++17 compiler required for MoE window tests; set CXX to its executable"
            )
        directory = tempfile.TemporaryDirectory(prefix="moe_ep_window_")
        cls.addClassCleanup(directory.cleanup)
        path = Path(directory.name) / "window.cpp"
        path.write_text(
            "#include <algorithm>\n#include <cstdint>\n#include <iostream>\n"
            "#include <stdexcept>\n"
            "#define TORCH_CHECK(condition, ...) "
            "do { if (!(condition)) throw std::runtime_error(#condition); } while (false)\n"
            + "\n".join(constants + definitions)
            + MAIN,
            encoding="utf-8",
        )
        cls.executable = Path(directory.name) / "window.exe"
        result = subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(path),
                "-o",
                str(cls.executable),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def window_bytes(self, cases):
        result = subprocess.run(
            [str(self.executable)],
            input="\n".join(" ".join(map(str, case)) for case in cases) + "\n",
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        values = [int(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(values), len(cases))
        return values

    def check_state_anchors(self, anchors, clos_only):
        cases, expected = [], []
        for ep, state_bytes, boundary_n, after_boundary_n in anchors:
            for n, residue in [(boundary_n, 0), (after_boundary_n, 512)]:
                # State no longer contains N*K token flags. With H=128, E=2P, K=2,
                # payload slots are dispatch=1024, combine=512, stash=512 B.
                payload = ep * n * 1024 + n * 2 * 512 + n * 512
                raw = state_bytes + payload
                self.assertEqual(raw % ALIGNMENT, residue)
                cases.append((ep, n, 128, ep * 2, 2, ep, int(clos_only)))
                expected.append((raw + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT)
        # The two probes expose both positive and negative 512-byte changes
        # in the state reservation despite the final 2 MiB alignment.
        actual = self.window_bytes(cases)
        self.assertEqual(actual, expected)
        if clos_only:
            auto_cases = [case[:-1] + (0,) for case in cases[1::2]]
            for shared, auto in zip(actual[1::2], self.window_bytes(auto_cases)):
                self.assertNotEqual(shared, auto)

    def test_auto_window_state_without_token_flags(self):
        self.check_state_anchors(
            [
                (2, 164352, 3465, 2880),
                (8, 195072, 1489, 4076),
                (15, 198144, 733, 1726),
            ],
            False,
        )

    def test_clos_small_groups_use_shared_window_layout(self):
        self.check_state_anchors(
            [
                (2, 283136, 4017, 3432),
                (8, 682496, 361, 2948),
                (15, 1148416, 925, 1918),
            ],
            True,
        )

    def test_shared_layout_uses_64_jettys(self):
        self.check_state_anchors(
            [
                (16, 1214976, 3209, 3092),
                (32, 2279936, 3785, 2868),
                (64, 4409856, 841, 372),
            ],
            True,
        )

    def test_auto_16_rank_regression(self):
        self.check_state_anchors([(16, 192512, 3032, 2915)], False)

    def test_clos_buffer_hint_covers_direct_window_and_is_2mb_aligned(self):
        anchors = [
            (2, 311808),
            (8, 760320),
            (15, 1283584),
            (16, 1358336),
            (32, 2554368),
            (64, 4946432),
        ]
        cases = [(ep, 8, 128, ep * 2, 2, ep, 1) for ep, _ in anchors]
        for (ep, required), allocated in zip(anchors, self.window_bytes(cases)):
            with self.subTest(ep=ep):
                self.assertGreaterEqual(allocated, required)
                self.assertLess(allocated - required, ALIGNMENT)
                self.assertEqual(allocated % ALIGNMENT, 0)

    def test_auto_reserves_larger_combine_region(self):
        # H=4080, K=16 puts the weight vector past an 8192-byte slot boundary.
        # Both topologies reserve space for either Combine mode before Dispatch runs.
        cases = [
            (16, 1024, 4080, 256, 16, 16, 0),
            (16, 1024, 4080, 256, 16, 16, 1),
            (16, 1024, 4080, 256, 32, 16, 0),
            (16, 1024, 4080, 256, 16, 8, 0),
            (16, 1024, 4080, 256, 32, 4, 0),
        ]
        expected = []
        for case in cases:
            ep, nmt, _, _, k, ranks_per_server, clos = case
            state = 1214976 if clos else 192512
            regular = k * 8192
            reduced = 0 if clos else min(k, ep) * 8704
            # Hybrid reserves a scale-out slot and status per domain, plus a full stash slot.
            domains = ep // ranks_per_server
            extra = 4608 if domains == 1 else domains * (13312 + 512) + 13312
            raw = state + nmt * (ep * 12800 + max(regular, reduced) + extra)
            expected.append((raw + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT)
        self.assertEqual(self.window_bytes(cases), expected)

    def test_actual_topology_selects_window_capacity(self):
        cases = [
            (64, 4096, 5120, 256, 10, r, clos)
            for r, clos in [(64, 0), (8, 0), (1, 0), (64, 1)]
        ]
        self.assertEqual(
            self.window_bytes(cases),
            [mib * 1024 * 1024 for mib in [4412, 4982, 8678, 4416]],
        )

    def test_combine_completion_flags_and_persistent_source_remain(self):
        # Each raw budget is 512 B past a 2 MiB boundary: removing the constant
        # source or completion flags lowers the allocation; restoring N*K flags raises it.
        cases = [
            (64, n, 128, 128, k, 64, clos)
            for n, k, clos in [
                (2737, 10, 0),
                (2363, 32, 0),
                (2708, 10, 1),
                (1244, 32, 1),
            ]
        ]
        self.assertEqual(
            self.window_bytes(cases),
            [mib * 1024 * 1024 for mib in [188, 188, 190, 104]],
        )


class MoeEpArgumentValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = SOURCE_DIR / "elastic_buffer.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_check_moe_ep_args"
        )

        def check(condition, message):
            if not condition:
                raise RuntimeError(message())

        scope = {"torch": SimpleNamespace(_check=check)}
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"),
            scope,
        )
        cls.check_args = staticmethod(scope["_check_moe_ep_args"])

    def test_accepts_all_supported_boundaries(self):
        cases = [
            (2, 1, 1, 2, 1),
            (1024, 2**32 - 1, 8192, 2048, 32),
        ]
        for case in cases:
            with self.subTest(case=case):
                self.check_args(*case)

    def test_rejects_each_invalid_argument(self):
        cases = [
            ((2, 1, 1, 1, 1), "num_experts only support"),
            ((2, 1, 1, 2049, 1), "num_experts only support"),
            ((2, 1, 1, 2, 0), "topk only support"),
            ((2, 1, 1, 2, 33), "topk only support"),
            ((1, 1, 1, 2, 1), "world_size must be"),
            ((1025, 1, 1, 2048, 1), "world_size must be"),
            ((2, 1, 1, 3, 1), "divisible by world_size"),
            ((2, 1, 0, 2, 1), "hidden must be"),
            ((2, 1, 8193, 2, 1), "hidden must be"),
            ((2, 0, 1, 2, 1), "num_max_tokens_per_rank must be"),
            ((2, 2**32, 1, 2, 1), "num_max_tokens_per_rank must be"),
        ]
        for case, message in cases:
            with self.subTest(case=case):
                with self.assertRaisesRegex(RuntimeError, message):
                    self.check_args(*case)


class MoeEpCommAlgorithmTest(unittest.TestCase):
    def test_comm_alg_accepts_supported_values(self):
        source = SOURCE_DIR / "elastic_buffer.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_check_moe_comm_alg"
        ]
        constants = [
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id
                in {"_MOE_COMM_ALG_AUTO", "_MOE_COMM_ALG_CLOS_ONLY", "_MOE_COMM_ALGS"}
                for target in node.targets
            )
        ]

        def check(condition, message):
            if not condition:
                raise RuntimeError(message())

        scope = {"torch": SimpleNamespace(_check=check)}
        exec(
            compile(
                ast.Module(body=constants + nodes, type_ignores=[]), str(source), "exec"
            ),
            scope,
        )
        for algorithm in ("auto", "clos_only"):
            with self.subTest(algorithm=algorithm):
                scope["_check_moe_comm_alg"](algorithm)

    def test_comm_alg_rejects_empty_and_unknown_values(self):
        source = SOURCE_DIR / "elastic_buffer.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        constants = {"_MOE_COMM_ALG_AUTO", "_MOE_COMM_ALG_CLOS_ONLY", "_MOE_COMM_ALGS"}
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_check_moe_comm_alg":
                nodes.append(node)
            elif isinstance(node, ast.Assign) and all(
                isinstance(target, ast.Name) and target.id in constants
                for target in node.targets
            ):
                nodes.append(node)

        def check(condition, message):
            if not condition:
                raise RuntimeError(message())

        scope = {"torch": SimpleNamespace(_check=check)}
        exec(
            compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope
        )
        for algorithm in ["", "shared_jetty", "fullmesh", None]:
            with self.subTest(algorithm=algorithm):
                with self.assertRaisesRegex(RuntimeError, "comm_alg must be"):
                    scope["_check_moe_comm_alg"](algorithm)


if __name__ == "__main__":
    unittest.main()
