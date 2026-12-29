# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pure-Python contract checks; no NPU or torch installation required."""

import ast
import csv
import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assets.case_converter import case_schema as schema
from assets.case_converter.convert import load_cases, main, write_cases


class CaseConverterTests(unittest.TestCase):
    def test_original_full_matrix_coverage_and_names(self):
        cases = schema.core_cases(include_excluded=True)
        self.assertEqual(len(cases), 96)
        self.assertEqual(len(set(c["testcase_name"] for c in cases)), 96)
        counts = Counter(c["remark"].split("=")[1] for c in cases)
        self.assertEqual(
            counts,
            dict(
                basic=36,
                head_dim=12,
                route=6,
                seqused=18,
                empty=12,
                noncontiguous=6,
                gqa=6,
            ),
        )
        self.assertEqual({c["dtype"] for c in cases}, {"float16", "bfloat16"})
        self.assertEqual({c["layout"] for c in cases}, {"BSND", "BNSD", "TND"})
        smoke = schema.smoke_cases(include_excluded=True)
        self.assertEqual(len(smoke), 6)
        self.assertTrue(all(c in cases for c in smoke))
        det = schema.deterministic_cases(include_excluded=True)
        self.assertEqual(len(det), 6)
        self.assertTrue(all(c["deterministic"] and c["use_sinks"] for c in det))

    def test_table_contract_and_attribute_aliases(self):
        for c in schema.core_cases(include_excluded=True) + schema.deterministic_cases(
            include_excluded=True
        ):
            for mode in ("e2e", "aclnn"):
                with self.subTest(case=c["testcase_name"], mode=mode):
                    row = schema.ttk_row(c, mode)
                    self.assertEqual(set(row), set(schema.FIELDNAMES))
                    shapes = ast.literal_eval(row["tensor_view_shapes"])
                    dtypes = ast.literal_eval(row["tensor_dtypes"])
                    ranges = ast.literal_eval(row["input_data_ranges"])
                    self.assertEqual(len(shapes), 13 if mode == "e2e" else 19)
                    if mode == "aclnn":
                        self.assertEqual(shapes[13:15], (None, None))
                    self.assertEqual(len(shapes), len(dtypes))
                    self.assertEqual(len(shapes), len(ranges))
                    self.assertEqual(shapes[12], (-1,))
                    self.assertEqual(dtypes[12], "int32")
                    self.assertEqual(
                        ast.literal_eval(row["output_tensor_indexes"]),
                        () if mode == "e2e" else (15, 16, 17, 18),
                    )
                    self.assertTrue(
                        all((s is None) == (d is None) for s, d in zip(shapes, dtypes))
                    )
                    attrs = ast.literal_eval(row["attributes"])
                    expected = schema.api_attributes(c)
                    for key, val in expected.items():
                        self.assertEqual(
                            attrs[key if mode == "e2e" else schema.ATTRIBUTE_MAP[key]],
                            val,
                        )
                    self.assertEqual(attrs["fag_case"], c)
                    if c["layout"] == "TND":
                        self.assertEqual(shapes[5], (c["N1"], sum(c["q_lengths"])))
                        self.assertEqual(shapes[6], (c["B"] + 1,))

    def test_noncontiguous_storage_is_real_padding(self):
        c = next(
            c for c in schema.core_cases(include_excluded=True) if c["noncontiguous"]
        )
        row = schema.ttk_row(c)
        shapes = ast.literal_eval(row["tensor_view_shapes"])
        storage = ast.literal_eval(row["tensor_storage_shapes"])
        strides = ast.literal_eval(row["tensor_view_strides"])
        for i in range(5):
            self.assertEqual(storage[i][-1], shapes[i][-1] + 1)
            self.assertEqual(strides[i][-2], storage[i][-1])
        self.assertIsNone(storage[12])
        self.assertIsNone(strides[12])

    def test_input_validation(self):
        for case in (
            dict(N1=3, N2=2),
            dict(D=769),
            dict(D=128, Dv=64),
            dict(dtype="float32"),
            dict(layout="BSH"),
            dict(mask_mode=2),
            dict(seqused_q=[999, 0]),
            dict(q_lengths=[1]),
            dict(softmax_scale=float("nan")),
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                schema.normalize_case(case)

    def test_csv_roundtrip_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.csv"
            cases = schema.smoke_cases(include_excluded=True)
            self.assertEqual(write_cases(cases, path, "e2e"), 6)
            self.assertEqual(load_cases(path), cases)
            self.assertEqual(load_cases(path.with_suffix(".cases.json")), cases)
            with self.assertRaises(FileExistsError):
                write_cases(cases, path)
            before = path.read_bytes()
            with self.assertRaises(SystemExit):
                main(
                    [
                        "--input",
                        str(path),
                        "--output",
                        str(path),
                        "--mode",
                        "aclnn",
                        "--force",
                    ]
                )
            self.assertEqual(path.read_bytes(), before)
            write_cases(cases, path, "aclnn", force=True)
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["api_name"], schema.ACLNN_API)

    def test_default_suites_match_shipped_subset_and_cli(self):
        shipped = Path(__file__).resolve().parents[1] / "assets/testcase"
        excluded = schema.SEED42_EXCLUDED_CASE_NAMES
        full = schema.core_cases(include_excluded=True) + schema.deterministic_cases(
            include_excluded=True
        )
        self.assertEqual(len(excluded), 37)
        self.assertTrue(excluded <= {c["testcase_name"] for c in full})
        with tempfile.TemporaryDirectory() as temp:
            for suite, build, expected_count in (
                ("core", schema.core_cases, 63),
                ("deterministic", schema.deterministic_cases, 2),
                ("smoke", schema.smoke_cases, 3),
            ):
                cases = build()
                self.assertEqual(len(cases), expected_count)
                self.assertEqual(
                    cases,
                    [
                        c
                        for c in build(include_excluded=True)
                        if c["testcase_name"] not in excluded
                    ],
                )
                self.assertTrue(all(c["seed"] == 42 for c in cases))
                for mode in ("e2e", "aclnn"):
                    with self.subTest(suite=suite, mode=mode):
                        path = Path(temp) / f"fag_{suite}_{mode}.csv"
                        main(["--suite", suite, "--mode", mode, "--output", str(path)])
                        self.assertEqual(load_cases(path), cases)
                        self.assertEqual(
                            path.read_text(encoding="utf-8"),
                            (shipped / "manual" / path.name).read_text(
                                encoding="utf-8"
                            ),
                        )
                        self.assertEqual(
                            path.with_suffix(".cases.json").read_text(encoding="utf-8"),
                            (shipped / path.with_suffix(".cases.json").name).read_text(
                                encoding="utf-8"
                            ),
                        )
            expected_all = schema.core_cases() + schema.deterministic_cases()
            self.assertEqual(len(expected_all), 65)
            self.assertEqual(load_cases(shipped / "all.cases.json"), expected_all)
            for mode in ("e2e", "aclnn"):
                path = Path(temp) / f"all_{mode}.csv"
                main(["--suite", "all", "--mode", mode, "--output", str(path)])
                self.assertEqual(load_cases(path), expected_all)
                self.assertEqual(
                    path.with_suffix(".cases.json").read_text(encoding="utf-8"),
                    (shipped / "all.cases.json").read_text(encoding="utf-8"),
                )

    def test_explicit_full_matrix_and_external_inputs_are_preserved(self):
        complete = {
            "core": schema.core_cases(include_excluded=True),
            "deterministic": schema.deterministic_cases(include_excluded=True),
            "smoke": schema.smoke_cases(include_excluded=True),
        }
        complete["all"] = complete["core"] + complete["deterministic"]
        with tempfile.TemporaryDirectory() as temp:
            for suite, expected in complete.items():
                path = Path(temp) / f"full_{suite}.csv"
                main(
                    [
                        "--suite",
                        suite,
                        "--include-excluded",
                        "--mode",
                        "e2e",
                        "--output",
                        str(path),
                    ]
                )
                self.assertEqual(load_cases(path), expected)
            original = next(
                c
                for c in complete["core"]
                if c["testcase_name"] in schema.SEED42_EXCLUDED_CASE_NAMES
            )
            for seed in (42, 0):
                with self.subTest(external_seed=seed):
                    case = dict(original, seed=seed)
                    source = Path(temp) / f"input_{seed}.json"
                    source.write_text(json.dumps([case]), encoding="utf-8")
                    output = Path(temp) / f"external_{seed}.csv"
                    main(
                        [
                            "--input",
                            str(source),
                            "--mode",
                            "e2e",
                            "--output",
                            str(output),
                        ]
                    )
                    self.assertEqual(load_cases(output), [case])
                    with self.assertRaises(SystemExit):
                        main(
                            [
                                "--input",
                                str(source),
                                "--include-excluded",
                                "--mode",
                                "e2e",
                                "--output",
                                str(output),
                                "--force",
                            ]
                        )
                    self.assertEqual(load_cases(output), [case])

    def test_xlsx_business_input(self):
        try:
            import openpyxl
        except ImportError:
            self.skipTest("openpyxl is required only for XLSX conversion")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.xlsx"
            book = openpyxl.Workbook()
            sheet = book.active
            sheet.append(
                [
                    "testcase_name",
                    "B",
                    "S1",
                    "S2",
                    "layout",
                    "dtype",
                    "q_lengths",
                    "kv_lengths",
                ]
            )
            sheet.append(["variable", 2, 9, 12, "TND", "bf16", "[0,9]", "[12,4]"])
            book.save(path)
            book.close()
            cases = load_cases(path)
            self.assertEqual(cases[0]["q_lengths"], [0, 9])
            self.assertEqual(cases[0]["dtype"], "bfloat16")


class SpecContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "assets/spec.py"
        spec = importlib.util.spec_from_file_location("fag_spec_test", path)
        cls.spec = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.spec)

    def test_interface_names_and_explicit_context(self):
        self.assertEqual(set(self.spec.__spec__), {schema.E2E_API, schema.ACLNN_API})
        self.assertIn(
            "compare_context", inspect.signature(self.spec.compare).parameters
        )
        for mode in ("e2e", "aclnn"):
            expected_names = (
                schema.INPUT_NAMES if mode == "e2e" else schema.ACLNN_INPUT_NAMES
            )
            attrs = (
                schema.ATTRIBUTE_NAMES
                if mode == "e2e"
                else schema.ACLNN_ATTRIBUTE_NAMES
            )
            for kind in ("inputs", "golden", "preprocess"):
                params = list(
                    inspect.signature(getattr(self.spec, f"{mode}_{kind}")).parameters
                )
                tail = schema.E2E_DROPOUT_ARGS if mode == "e2e" else ("dropoutP",)
                expected = expected_names + attrs + tail
                self.assertEqual(params[: len(expected)], list(expected))
                self.assertNotIn("context", params)

    def test_generation_preserves_aclnn_output_buffers(self):
        c = schema.smoke_cases()[0]
        args = {name: object() for name in schema.ACLNN_INPUT_NAMES}
        args.update(
            {schema.ATTRIBUTE_MAP[k]: v for k, v in schema.api_attributes(c).items()}
        )
        args.update({name: object() for name in schema.OUTPUT_NAMES})
        args["fag_case"] = c
        made = tuple([object()] * 12 + [None])
        inputs = mock.Mock(make_inputs=mock.Mock(return_value=made))
        original = self.spec._module
        with mock.patch.object(
            self.spec,
            "_module",
            side_effect=lambda n: inputs if n == "impl.inputs" else original(n),
        ):
            actual = self.spec.aclnn_inputs(**args)
        self.assertEqual(actual, made + (None, None))
        self.assertEqual(len(actual), 15)

    def test_dropout_is_not_silently_ignored(self):
        case = schema.smoke_cases()[0]
        with self.assertRaisesRegex(ValueError, "dropout_p=0"):
            self.spec.e2e_inputs(
                *([None] * 13),
                fag_case=case,
                dropout_p=0.1,
                **schema.api_attributes(case),
            )
        with self.assertRaisesRegex(ValueError, "dropout_p=0"):
            schema.ttk_row(dict(case, dropout_p=0.1), "aclnn")

    def test_call_attributes_cannot_silently_disagree_with_case(self):
        c = schema.smoke_cases()[0]
        kwargs = schema.api_attributes(c)
        kwargs["mask_mode"] = 4
        with self.assertRaisesRegex(ValueError, "differs from fag_case"):
            self.spec.e2e_inputs(*([None] * 13), fag_case=c, **kwargs)


if __name__ == "__main__":
    unittest.main()
