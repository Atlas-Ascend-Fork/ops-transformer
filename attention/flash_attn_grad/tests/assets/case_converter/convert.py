#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Convert canonical CSV/XLSX cases, or generated suites, to executable TTK CSV."""

import argparse
import ast
import csv
import json
import sys
from pathlib import Path

if __package__:
    from .case_schema import (
        FIELDNAMES,
        core_cases,
        deterministic_cases,
        normalize_case,
        smoke_cases,
        ttk_row,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from case_schema import (
        FIELDNAMES,
        core_cases,
        deterministic_cases,
        normalize_case,
        smoke_cases,
        ttk_row,
    )


def load_cases(path, sheet=None):
    path = Path(path)
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    elif path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl

        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            worksheet = book[sheet] if sheet else book.worksheets[0]
            values = iter(worksheet.values)
            header = next(values)
            rows = [
                dict(zip(header, values))
                for values in values
                if any(v is not None for v in values)
            ]
        finally:
            book.close()
    else:
        raise ValueError("input must be canonical CSV, XLSX/XLSM or cases JSON")
    if not isinstance(rows, list):
        raise ValueError("case JSON must be a list")
    result = []
    for index, row in enumerate(rows, 2):
        try:
            if "tensor_view_shapes" in row:
                attrs = ast.literal_eval(row["attributes"])
                if "fag_case" not in attrs:
                    raise ValueError("existing TTK rows require attributes.fag_case")
                row = dict(
                    attrs["fag_case"],
                    testcase_name=row["testcase_name"],
                    is_enabled=row.get("is_enabled", True),
                    remark=row.get("remark", ""),
                )
            result.append(normalize_case(row))
        except (TypeError, ValueError, KeyError, SyntaxError) as exc:
            raise ValueError(f"{path}: row {index}: {exc}") from exc
    return result


def write_cases(cases, output, mode="e2e", json_output=None, force=False):
    output = Path(output)
    json_output = (
        Path(json_output) if json_output else output.with_suffix(".cases.json")
    )
    if output.resolve() == json_output.resolve():
        raise ValueError("CSV and JSON outputs must be different")
    for path in (output, json_output):
        if path.exists() and not force:
            raise FileExistsError(f"refusing to overwrite {path}; pass --force")
    normalized = [normalize_case(c) for c in cases]
    names = [c["testcase_name"] for c in normalized]
    if len(names) != len(set(names)):
        raise ValueError("duplicate testcase_name")
    rows = [ttk_row(c, mode) for c in normalized]
    output.parent.mkdir(parents=True, exist_ok=True)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    json_output.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return len(normalized)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--suite", choices=("smoke", "core", "deterministic", "all"))
    source.add_argument("--input", type=Path)
    parser.add_argument("--sheet", help="XLSX sheet; default first sheet")
    parser.add_argument("--mode", choices=("e2e", "aclnn"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--include-excluded",
        action="store_true",
        help="restore the original full seed-42 matrix; valid only with --suite",
    )
    args = parser.parse_args(argv)
    if args.include_excluded and not args.suite:
        parser.error("--include-excluded requires --suite; --input is never filtered")
    if args.input:
        targets = (
            args.output,
            args.json_output or args.output.with_suffix(".cases.json"),
        )
        if any(args.input.resolve() == p.resolve() for p in targets):
            parser.error("input must not be either output")
        cases = load_cases(args.input, args.sheet)
    else:
        if args.suite == "all":
            cases = core_cases(
                include_excluded=args.include_excluded
            ) + deterministic_cases(include_excluded=args.include_excluded)
        else:
            cases = {
                "core": core_cases,
                "deterministic": deterministic_cases,
                "smoke": smoke_cases,
            }[args.suite](include_excluded=args.include_excluded)
    count = write_cases(cases, args.output, args.mode, args.json_output, args.force)
    print(f"wrote {count} {args.mode} cases to {args.output}")


if __name__ == "__main__":
    main()
