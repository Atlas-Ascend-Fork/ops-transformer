# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Small public-API cases shared by eager and TTK --aclgraph validation."""

import csv
import json
from pathlib import Path


def rows():
    for layout in ("TND", "BSND", "BNSD"):
        for index, (state_dtype, bias_mode, flags, final, chunks) in enumerate(
            (
                ("float32", "normal", (True, True, True), True, True),
                ("bfloat16", "random", (True, True, False), True, False),
                (None, "random", (False, True, True), False, True),
                (None, "none", (False, False, True), False, False),
            ),
            1,
        ):
            length = 65
            lengths = [length, length if index == 4 else 1]
            packed = layout == "TND"
            total = sum(lengths)
            q_shape = (
                (total, 1, 128)
                if packed
                else (2, 1, length, 128)
                if layout == "BNSD"
                else (2, length, 1, 128)
            )
            v_shape = (
                (total, 2, 128)
                if packed
                else (2, 2, length, 128)
                if layout == "BNSD"
                else (2, length, 2, 128)
            )
            scalar = (total, 2) if packed else (2, length, 2)
            gate = flags[1]
            used = not packed and index != 4
            shapes = (
                q_shape,
                q_shape,
                v_shape,
                scalar,
                scalar,
                (-1,),
                (2, 2, 128, 128) if state_dtype else None,
                (2,) if gate else None,
                (2,) if gate and bias_mode != "none" else None,
                (3,) if packed else None,
                (2,) if used else None,
            )
            dtypes = (
                "bfloat16",
                "bfloat16",
                "bfloat16",
                "bfloat16" if gate else "float32",
                "bfloat16" if flags[2] else "float32",
                "int32",
                state_dtype or "float32",
                "float32",
                "float32",
                "int32",
                "int32",
            )
            case = f"GDN-GRAPH-{layout}-{index:02d}"
            attrs = dict(
                layout=layout,
                inference=True,
                valid_lengths=lengths,
                initial_state_mode="random" if state_dtype else "none",
                dt_bias_mode=bias_mode,
                distribution=0.5,
                seed=101 + index,
                cu_seqlens_value=[0, lengths[0], total] if packed else None,
                seqused_value=lengths if used else None,
                omitted_attributes="",
                testcase_name=case,
                test_config=json.dumps(
                    dict(kind="accuracy", category="graph_smoke"), separators=(",", ":")
                ),
                use_qk_l2norm_in_kernel=flags[0],
                use_gate_in_kernel=flags[1],
                use_beta_sigmoid_in_kernel=flags[2],
                output_final_state=final,
                return_intermediate_states=chunks,
                disable_recompute=True,
                allow_neg_eigval=index == 4,
                scale=128**-0.5,
            )
            yield dict(
                testcase_name=case,
                api_name="torch.ops.cann_ops_transformer.flash_gdn",
                tensor_view_shapes=repr(shapes),
                tensor_dtypes=repr(dtypes),
                attributes=repr(attrs),
                input_data_ranges=repr(
                    tuple((0, 0) if i == 5 else (None, None) for i in range(11))
                ),
                is_enabled="TRUE",
                golden_api="",
                remark="Public schema graph regression: dynamic metadata, optional state/bias, tail and output slots",
            )


def write(path):
    cases = list(rows())
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)


if __name__ == "__main__":
    write(Path(__file__).resolve().parents[1] / "cases/flash_gdn_graph_smoke.csv")
