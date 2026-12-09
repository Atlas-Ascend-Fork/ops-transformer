#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from .common import *
import torch
import torch_npu
import hashlib
from script import toolss
from .registry import class_registry
from ml_dtypes import float8_e4m3fn, float8_e5m2
from script import generate_mx_data
from script import generate_hifloat4_data
from script.generate_float_data import (
    new_trans_np_fp4_e1m2_tensor_to_bfloat16,
    new_trans_np_fp4_e2m1_tensor_to_bfloat16,
)
from .aclnnAllGatherMatmul import AllGatherMatmul


class AllGatherMatmulV2GraphModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        x1,
        x2,
        hcomm_info,
        world_size,
        bias,
        x1scale,
        x2scale,
        is_gather_output,
        out_dtype,
        x1_dtype,
        x2_dtype,
        x1scale_dtype,
        x2scale_dtype,
        block_size,
        group_sizes,
        tensor_allgather,
        tensor_allgather_x1scale,
        is_mxfp,
        is_quant,
        is_bias,
        is_trans_b,
        hcom_type,
        per_block_flag,
        comm_mode,
        is_hif4,
    ):
        if is_trans_b:
            x2 = x2.t()
            if is_mxfp:
                x2scale = torch.transpose(x2scale, 0, 1)
            if per_block_flag:
                x2scale = x2scale.t()
        if hcom_type == "mc2":
            output, gather_output, _ = torch_npu.npu_all_gather_quant_mm(
                x1,
                x2,
                hcomm_info,
                world_size,
                bias=bias,
                x1_scale=x1scale,
                x2_scale=x2scale,
                quant_scale=None,
                block_size=block_size,
                gather_index=0,
                gather_output=is_gather_output,
                comm_turn=0,
                group_sizes=group_sizes,
                amax_output=False,
                y_dtype=OUT_DTYPE_ENUM[out_dtype],
                x1_dtype=DTYPE_ENUM[x1_dtype],
                x2_dtype=DTYPE_ENUM[x2_dtype],
                x1_scale_dtype=DTYPE_ENUM[x1scale_dtype],
                x2_scale_dtype=DTYPE_ENUM[x2scale_dtype],
                comm_mode=comm_mode,
            )
        else:
            dist._all_gather_base(tensor_allgather, x1)
            if is_mxfp or per_block_flag or is_hif4:
                dist._all_gather_base(tensor_allgather_x1scale, x1scale)
                x1scale = tensor_allgather_x1scale
            if not is_quant:
                output = torch.matmul(tensor_allgather, x2)
                if is_bias:
                    output += bias
            else:
                output = torch_npu.npu_quant_matmul(
                    x1=tensor_allgather,
                    x2=x2,
                    pertoken_scale=x1scale,
                    scale=x2scale,
                    offset=None,
                    bias=bias,
                    output_dtype=OUT_DTYPE_ENUM[out_dtype],
                    x1_dtype=DTYPE_ENUM[x1_dtype],
                    x2_dtype=DTYPE_ENUM[x2_dtype],
                    pertoken_scale_dtype=DTYPE_ENUM[x1scale_dtype],
                    scale_dtype=DTYPE_ENUM[x2scale_dtype],
                    group_sizes=group_sizes,
                    y_scale=None,
                )
            gather_output = tensor_allgather if is_gather_output else None
        return output, gather_output


@class_registry("aclnnAllGatherMatmulV2")
class AllGatherMatmulV2(AllGatherMatmul):
    def get_npu_outputs(self):
        return [self.output_npu, getattr(self, "gather_output_npu", None)]

    def __init__(self, case, rank, dist=None, hcomm_info=None):
        super().__init__(case, rank, dist, hcomm_info)
        self.per_block_flag = case["per_block_flag"] if "per_block_flag" in case else 0
        self.block_size = case["block_size"] if "block_size" in case else 0
        self.group_size = case["group_size"]
        self.group_sizes = self.unpack_group_size(self.group_size)
        self.is_bias = case["is_bias"]
        if self.is_bias:
            self.bias_shape = case["input_tensor_shape"][2]
            self.bias_dtype = case["input_tensor_dtype"][2]
            self.bias_range = case["input_tensor_range"][2]
        self.x1scale_shape = case["x1scale_shape"]
        self.x1scale_dtype = case["x1scale_dtype"]
        self.x1scale_range = case["x1scale_range"]
        self.x2scale_shape = case["x2scale_shape"]
        self.x2scale_dtype = case["x2scale_dtype"]
        self.x2scale_range = case["x2scale_range"]
        self.output_dtype = case["outdtype"]
        self.comm_mode = None
        if "comm_mode" in case:
            self.comm_mode = case["comm_mode"]
        self.is_quant = 0 if self.x1_dtype in ["fp16", "bf16"] else 1
        self.is_mxFp = True if self.x1scale_dtype == "fp8_e8m0" else False
        self.x1scale = None
        self.x2scale = None
        self.bias = None
        self.tensor_allgather_x1scale = None
        self.is_mxfp4 = True if self.x1_dtype in ["fp4_e2m1", "fp4_e1m2"] else False
        self.is_hif4 = True if self.x1_dtype in ["hif4", "hifloat4"] else False
        # mxfp4场景，左右矩阵使用uint8存储fp4，为了保证数据量一致，对应shape最内轴减半
        if "aclnn" != self.scene and self.is_mxfp4:
            self.gather_out_shape_orig = self.gather_out_shape[:]
            self.gather_out_shape[-1] = self.gather_out_shape[-1] >> 1
        if self.is_hif4:
            self.gather_out_shape_orig = self.gather_out_shape[:]
            self.gather_out_shape[-1] = self.gather_out_shape[-1] >> 1

    def generate_mx_fp_data(self):
        dtype_map = {
            "fp8_e5m2": "float8_e5m2",
            "fp8_e4m3fn": "float8_e4m3fn",
            "fp8_e8m0": "float8_e8m0",
            "fp4_e2m1": "float4_e2m1",
            "fp4_e1m2": "float4_e1m2",
        }

        x1_fp32 = self.create_array(
            "x1", self.x1_shape, self.x1_range, "fp32", self.input_path, self.seed
        )
        x2_fp32 = self.create_array(
            "x2",
            self.x2_shape,
            self.x2_range,
            "fp32",
            self.input_path,
            self.weight_seed,
        )
        x1, x1scale = generate_mx_data.mx_quantize(
            x1_fp32, dtype_map[self.x1_dtype], axis=-1, block_size=32, round_mode="rint"
        )
        if self.is_trans_b:
            x2, x2scale = generate_mx_data.mx_quantize(
                x2_fp32,
                dtype_map[self.x2_dtype],
                axis=-1,
                block_size=32,
                round_mode="rint",
            )
        else:
            x2, x2scale = generate_mx_data.mx_quantize(
                x2_fp32,
                dtype_map[self.x2_dtype],
                axis=0,
                block_size=32,
                round_mode="rint",
            )
        if "cpu" in self.scene and self.is_mxfp4:
            x1 = self.trans_to_float32(self.array(x1), self.x1_dtype)
            x2 = self.trans_to_float32(self.array(x2), self.x2_dtype)
        if self.is_mxfp4 and "cpu" not in self.scene:
            x1 = func.pack_int4(x1)
            x1 = x1.reshape(self.x1_shape[0], self.x1_shape[1] >> 1)
            x2 = func.pack_int4(x2)
            x2 = x2.reshape(self.x2_shape[0], self.x2_shape[1] >> 1)

        if self.save_flag:
            self.save(x1, self.input_path, "x1.bin")
            self.save(x2, self.input_path, "x2.bin")
            self.save(x1scale, self.input_path, "x1scale.bin")
            self.save(x2scale, self.input_path, "x2scale.bin")

        #  x2 [n,k]，x2_scale [n, ceil(k,32)]
        if self.is_trans_b and "graph" not in self.scene:
            x2 = x2.transpose()
            x2scale = x2scale.transpose(1, 0, 2)

        self.x1 = self.tensor(x1)
        self.x2 = self.tensor(x2)
        self.x1scale = (
            self.tensor(x1scale).reshape(self.x1scale_shape[0], -1)
            if "cpu" in self.scene
            else self.tensor(x1scale)
        )
        if "cpu" in self.scene:
            self.x2scale = (
                self.tensor(x2scale).reshape(-1, self.x2scale_shape[0])
                if self.is_trans_b
                else self.tensor(x2scale)
                .permute(0, 2, 1)
                .reshape(-1, self.x2scale_shape[1])
            )
        else:
            self.x2scale = (
                self.tensor(x2scale)
                if self.is_trans_b
                else self.tensor(x2scale).contiguous()
            )

    def generate_hif4_fp_data(self):
        m, K = self.x1_shape
        ngroup = (K + 63) // 64
        rng1 = np.random.RandomState(self.seed)
        rng2 = np.random.RandomState(self.weight_seed)
        x1 = generate_hifloat4_data.generate_hif4_packed(m, K, rng1)
        x1scale = generate_hifloat4_data.generate_hif4_scale(m, ngroup, rng1)
        x1scale = x1scale.astype(np.int32).reshape(m, ngroup, 1)
        if self.is_trans_b:
            n, K2 = self.x2_shape
            x2 = generate_hifloat4_data.generate_hif4_packed(n, K2, rng2)
            x2scale = generate_hifloat4_data.generate_hif4_scale(n, ngroup, rng2)
            x2scale = x2scale.astype(np.int32).reshape(n, ngroup, 1)
        else:
            K2, N = self.x2_shape
            x2 = generate_hifloat4_data.generate_hif4_packed(K2, N, rng2)
            x2scale = generate_hifloat4_data.generate_hif4_scale(ngroup, N, rng2)
            x2scale = x2scale.astype(np.int32).reshape(ngroup, N, 1)
        if self.save_flag:
            self.save(x1, self.input_path, "x1.bin")
            self.save(x2, self.input_path, "x2.bin")
            self.save(x1scale, self.input_path, "x1scale.bin")
            self.save(x2scale, self.input_path, "x2scale.bin")
        self.x1 = self.tensor(x1)
        self.x2 = self.tensor(x2)
        self.x1scale = self.tensor(x1scale)
        self.x2scale = self.tensor(x2scale)

    def get_input_weight(self, weight_same=0):
        if self.is_mxFp:
            self.generate_mx_fp_data()
        elif self.is_hif4:
            self.generate_hif4_fp_data()
        else:
            super().get_input_weight(self.weight_same)

    def get_tmp_tensor(self):
        if self.is_bias:
            bias = self.create_array(
                "bias",
                self.bias_shape,
                self.bias_range,
                self.bias_dtype,
                self.input_path,
                self.rank * 3,
            )
            self.bias = self.tensor(bias)
        if "cpu" not in self.scene:
            if self.x1_dtype in UNSUPPORTED_DTYPES:
                self.tensor_allgather = (
                    torch.zeros(self.gather_out_shape, dtype=torch.float32)
                    .to(TORCH_DTYPE_MAP[self.x1_dtype])
                    .to(self.device)
                )
            else:
                self.tensor_allgather = torch.zeros(
                    self.gather_out_shape, dtype=TORCH_DTYPE_MAP[self.x1_dtype]
                ).to(self.device)
            if self.is_mxFp or self.per_block_flag or self.is_hif4:
                if self.is_hif4:
                    allgather_x1scale_shape = [
                        self.x1scale_shape[0] * self.world_size,
                        self.x1scale_shape[1],
                        1,
                    ]
                elif self.is_mxFp:
                    allgather_x1scale_shape = [
                        self.x1scale_shape[0] * self.world_size,
                        self.x1scale_shape[1],
                        2,
                    ]
                else:
                    allgather_x1scale_shape = [
                        self.x1scale_shape[0] * self.world_size,
                        self.x1scale_shape[1],
                    ]
                if self.x1scale_dtype in UNSUPPORTED_DTYPES:
                    self.tensor_allgather_x1scale = (
                        torch.zeros(allgather_x1scale_shape, dtype=torch.float32)
                        .to(TORCH_DTYPE_MAP[self.x1scale_dtype])
                        .to(self.device)
                    )
                else:
                    self.tensor_allgather_x1scale = torch.zeros(
                        allgather_x1scale_shape,
                        dtype=TORCH_DTYPE_MAP[self.x1scale_dtype],
                    ).to(self.device)
        if (not self.is_mxFp and not self.is_hif4) and self.is_quant:
            x1scale = self.create_array(
                "x1scale",
                self.x1scale_shape,
                self.x1scale_range,
                self.x1scale_dtype,
                self.input_path,
                self.rank * 11,
            )
            x2scale = self.create_array(
                "x2scale",
                self.x2scale_shape,
                self.x2scale_range,
                self.x2scale_dtype,
                self.input_path,
                self.rank * 11,
            )
            self.x1scale = self.tensor(x1scale)
            self.x2scale = self.tensor(x2scale)
            if self.is_trans_b and self.per_block_flag and "graph" not in self.scene:
                self.x2scale = self.x2scale.t()

    def get_hccl_mm(self):
        dist._all_gather_base(self.tensor_allgather, self.x1)
        if self.is_mxFp or self.per_block_flag or self.is_hif4:
            dist._all_gather_base(self.tensor_allgather_x1scale, self.x1scale)
            x1scale = self.tensor_allgather_x1scale
        else:
            x1scale = self.x1scale
        x2_arg = self.x2.t() if (self.is_trans_b and self.is_hif4) else self.x2
        x2scale_arg = (
            self.x2scale.permute(1, 0, 2)
            if (self.is_trans_b and self.is_hif4)
            else self.x2scale
        )
        if not self.is_quant:
            self.output_golden = torch.matmul(self.tensor_allgather, x2_arg)
            if self.is_bias:
                self.output_golden += self.bias
        else:
            self.output_golden = torch_npu.npu_quant_matmul(
                x1=self.tensor_allgather,
                x2=x2_arg,
                pertoken_scale=x1scale,
                scale=x2scale_arg,
                offset=None,
                bias=self.bias,
                output_dtype=OUT_DTYPE_ENUM[self.output_dtype],
                x1_dtype=DTYPE_ENUM[self.x1_dtype],
                x2_dtype=DTYPE_ENUM[self.x2_dtype],
                pertoken_scale_dtype=DTYPE_ENUM[self.x1scale_dtype],
                scale_dtype=DTYPE_ENUM[self.x2scale_dtype],
                group_sizes=self.group_sizes,
                y_scale=None,
            )
            # self.save(self.output_golden, self.output_path, self.output_hccl_name)
        self.gather_output_golden = self.tensor_allgather
        if self.scene == "aclnn_golden":
            self.save(self.output_golden, self.output_path, self.output_hccl_name)
            if self.is_gather_output:
                self.save(
                    self.gather_output_golden,
                    self.output_path,
                    self.gather_output_hccl_name,
                )

    def get_cpu(self):
        if self.is_hif4:
            self._get_cpu_hif4()
            return
        x1 = self.x1.to(torch.float32)
        all_gather_list = [torch.zeros_like(x1) for _ in range(self.world_size)]
        dist.all_gather(all_gather_list, x1)
        all_gather_out = torch.cat(all_gather_list, dim=0)
        if self.is_gather_output:
            self.gather_output_cpu = all_gather_out
        if "recheck" not in self.scene:
            if self.is_gather_output:
                self.save(
                    all_gather_out.numpy(),
                    self.output_path,
                    self.gather_output_cpu_name,
                )
        x2 = self.x2.to(torch.float32)
        bias = self.bias.to(torch.float32) if self.is_bias else None
        if not self.is_quant:  # 情形1:非量化
            output = torch.matmul(all_gather_out, x2)
            if self.is_bias:
                output += bias
        else:
            x1scale = self.x1scale.to(torch.float32)
            x2scale = self.x2scale.to(torch.float32)
            if self.per_block_flag:  # 情形4：per_block量化
                all_gather_scale_list = [
                    torch.zeros_like(x1scale) for _ in range(self.world_size)
                ]
                dist.all_gather(all_gather_scale_list, x1scale)
                all_gather_scale_out = torch.cat(all_gather_scale_list, dim=0)
                output = func.per_block_cpu_compute(
                    self.group_size, all_gather_out, x2, all_gather_scale_out, x2scale
                )
                # output = func.per_block_cpu_compute(self.group_size, all_gather_out, x2, x1scale, x2scale)
            elif self.is_mxFp:  # 情形5:mxfp量化
                all_gather_scale_list = [
                    torch.zeros_like(x1scale) for _ in range(self.world_size)
                ]
                dist.all_gather(all_gather_scale_list, x1scale)
                all_gather_scale_out = torch.cat(all_gather_scale_list, dim=0)

                all_gather_out = all_gather_out.numpy()
                x2 = x2.numpy()
                all_gather_scale_out = all_gather_scale_out.numpy()
                x2scale = x2scale.numpy()

                output = self.mxfp_cpu_compute(
                    all_gather_out, x2, all_gather_scale_out, x2scale
                )
                if self.is_bias:
                    output += bias
            else:  # 情形2/3 per_tensor
                output = torch.matmul(all_gather_out, x2)
                if self.is_bias:
                    output += bias
                double_scale = func.scale_generate(x1scale.numpy() * x2scale.numpy())
                double_scale_tensor = torch.unsqueeze(
                    torch.from_numpy(double_scale), dim=1
                ).to(torch.float32)
                output *= double_scale_tensor
        self.output_cpu = output
        if "recheck" not in self.scene:
            self.save(output, self.output_path, self.output_cpu_name)

    def _get_cpu_hif4(self):
        ag = [torch.zeros_like(self.x1) for _ in range(self.world_size)]
        dist.all_gather(ag, self.x1)
        all_gather_out = torch.cat(ag, dim=0)
        ags = [torch.zeros_like(self.x1scale) for _ in range(self.world_size)]
        dist.all_gather(ags, self.x1scale)
        all_gather_scale_out = torch.cat(ags, dim=0)
        if self.is_gather_output:
            self.gather_output_cpu = torch.from_numpy(
                generate_hifloat4_data.decode_hif4_codes(
                    generate_hifloat4_data.unpack_hif4_codes(all_gather_out.numpy())
                )
            )
            if "recheck" not in self.scene:
                self.save(
                    self.gather_output_cpu.numpy(),
                    self.output_path,
                    self.gather_output_cpu_name,
                )
        output = self.hif4_cpu_compute(
            all_gather_out.numpy(),
            self.x2.numpy(),
            all_gather_scale_out.numpy(),
            self.x2scale.numpy(),
            self.is_trans_b,
        )
        if self.is_bias:
            output = output + self.bias.to(torch.float32)
        self.output_cpu = output
        if "recheck" not in self.scene:
            self.save(output, self.output_path, self.output_cpu_name)

    def get_npu(self):
        x2_arg = self.x2.t() if (self.is_trans_b and self.is_hif4) else self.x2
        self.output_npu, self.gather_output_npu, _ = torch_npu.npu_all_gather_quant_mm(
            self.x1,
            x2_arg,
            self.hcomm_info,
            self.world_size,
            bias=self.bias,
            x1_scale=self.x1scale,
            x2_scale=self.x2scale,
            quant_scale=None,
            block_size=self.block_size,
            gather_index=0,
            gather_output=self.is_gather_output,
            comm_turn=0,
            group_sizes=self.group_sizes,
            amax_output=False,
            y_dtype=OUT_DTYPE_ENUM[self.output_dtype],
            x1_dtype=DTYPE_ENUM[self.x1_dtype],
            x2_dtype=DTYPE_ENUM[self.x2_dtype],
            x1_scale_dtype=DTYPE_ENUM[self.x1scale_dtype],
            x2_scale_dtype=DTYPE_ENUM[self.x2scale_dtype],
            comm_mode=self.comm_mode,
        )
        # self.save(self.output_npu, self.output_path, self.output_npu_name)
        return self.output_npu

    def get_graph(self, hcom_type="mc2"):
        if hcom_type not in ["mc2", "hccl_mm"]:
            print(f"[ERROR] unsupported hcom_type {hcom_type}")
            sys.exit(1)
        model = AllGatherMatmulV2GraphModel()
        model = self.define_model(model, self.graph_type)
        out_graph = model(
            self.x1,
            self.x2,
            self.hcomm_info,
            self.world_size,
            self.bias,
            self.x1scale,
            self.x2scale,
            self.is_gather_output,
            self.output_dtype,
            self.x1_dtype,
            self.x2_dtype,
            self.x1scale_dtype,
            self.x2scale_dtype,
            self.block_size,
            self.group_sizes,
            self.tensor_allgather,
            self.tensor_allgather_x1scale,
            self.is_mxFp,
            self.is_quant,
            self.is_bias,
            self.is_trans_b,
            hcom_type,
            self.per_block_flag,
            comm_mode=self.comm_mode,
            is_hif4=self.is_hif4,
        )
        if hcom_type == "mc2":
            self.output_npu, self.gather_output_npu = out_graph
            return self.output_npu
        else:
            self.output_golden, self.gather_output_golden = out_graph

    def compare(self, rank=0, check_md5=0):
        op = self.case["op_name"]
        cpu_input_path = self.resolve_path(
            "bin_path",
            self.op_name,
            self.case_name,
            "output",
            str(self.rank),
            self.output_cpu_name,
        )
        if self.is_gather_output:
            gather_cpu_input_path = self.resolve_path(
                "bin_path",
                self.op_name,
                self.case_name,
                "output",
                str(self.rank),
                self.gather_output_cpu_name,
            )
        if self.case["scene"] in [
            "compare",
            "aclnn",
        ]:  # aclnn场景，golden和npu从已保存文件中读取
            output_npu_path = self.resolve_path(
                "bin_path",
                self.op_name,
                self.case_name,
                "output",
                str(rank),
                self.output_npu_name,
            )
            output_golden_path = self.resolve_path(
                "bin_path",
                self.op_name,
                self.case_name,
                "output",
                str(rank),
                self.output_hccl_name,
            )
            np_dtype = NUMPY_DTYPE_MAP[self.output_dtype]
            # bf16场景 单独处理
            if self.output_dtype == "bf16":
                self.output_npu = torch.tensor(
                    np.fromfile(output_npu_path, np_dtype).astype(np.float32)
                ).to(torch.bfloat16)
                self.output_golden = torch.tensor(
                    np.fromfile(output_golden_path, np_dtype).astype(np.float32)
                ).to(torch.bfloat16)
            else:
                self.output_npu = torch.tensor(np.fromfile(output_npu_path, np_dtype))
                self.output_golden = torch.tensor(
                    np.fromfile(output_golden_path, np_dtype)
                )
            output_npu = self.output_npu.cpu().view(-1)
            output_golden = self.output_golden.cpu().view(-1)
            if self.is_gather_output:
                gather_output_npu_path = self.resolve_path(
                    "bin_path",
                    self.op_name,
                    self.case_name,
                    "output",
                    str(rank),
                    self.gather_output_npu_name,
                )
                gather_output_golden_path = self.resolve_path(
                    "bin_path",
                    self.op_name,
                    self.case_name,
                    "output",
                    str(rank),
                    self.gather_output_hccl_name,
                )
                if self.x1_dtype == "bf16":
                    self.gather_output_npu = torch.tensor(
                        np.fromfile(gather_output_npu_path, bfloat16).astype(np.float32)
                    ).to(torch.bfloat16)
                    self.gather_output_golden = torch.tensor(
                        np.fromfile(gather_output_golden_path, bfloat16).astype(
                            np.float32
                        )
                    ).to(torch.bfloat16)
                elif self.x1_dtype == "fp16":
                    self.gather_output_npu = torch.tensor(
                        np.fromfile(gather_output_npu_path, np.float16)
                    )
                    self.gather_output_golden = torch.tensor(
                        np.fromfile(gather_output_golden_path, np.float16)
                    )
                elif self.x1_dtype == "hif8":
                    self.gather_output_npu = torch.tensor(
                        np.fromfile(
                            gather_output_npu_path, NUMPY_DTYPE_MAP[self.x1_dtype]
                        ).astype(np.float32)
                    ).to(torch.float32)
                    self.gather_output_golden = torch.tensor(
                        np.fromfile(
                            gather_output_golden_path, NUMPY_DTYPE_MAP[self.x1_dtype]
                        ).astype(np.float32)
                    ).to(torch.float32)
                elif self.x1_dtype in ["fp8_e5m2", "fp8_e4m3fn"]:
                    self.gather_output_npu = torch.tensor(
                        np.fromfile(gather_output_npu_path, np.uint8).astype(np.float32)
                    ).to(torch.float32)
                    self.gather_output_golden = torch.tensor(
                        np.fromfile(gather_output_golden_path, np.uint8).astype(
                            np.float32
                        )
                    ).to(torch.float32)
                elif self.is_mxfp4:
                    gather_npu_packed = np.fromfile(gather_output_npu_path, np.uint8)
                    gather_golden_packed = np.fromfile(
                        gather_output_golden_path, np.uint8
                    )
                    self.gather_output_npu = torch.from_numpy(
                        self.trans_to_float32(
                            self.unpack_int4(gather_npu_packed), self.x1_dtype
                        ).reshape(self.gather_out_shape)
                    )
                    self.gather_output_golden = torch.from_numpy(
                        self.trans_to_float32(
                            self.unpack_int4(gather_golden_packed), self.x1_dtype
                        ).reshape(self.gather_out_shape)
                    )
                elif self.is_hif4:
                    gather_npu_packed = np.fromfile(gather_output_npu_path, np.uint8)
                    gather_golden_packed = np.fromfile(
                        gather_output_golden_path, np.uint8
                    )
                    self.gather_output_npu = torch.from_numpy(
                        generate_hifloat4_data.decode_hif4_codes(
                            generate_hifloat4_data.unpack_hif4_codes(gather_npu_packed)
                        ).reshape(self.gather_out_shape)
                    )
                    self.gather_output_golden = torch.from_numpy(
                        generate_hifloat4_data.decode_hif4_codes(
                            generate_hifloat4_data.unpack_hif4_codes(
                                gather_golden_packed
                            )
                        ).reshape(self.gather_out_shape)
                    )
                else:
                    self.gather_output_npu = torch.tensor(
                        np.fromfile(gather_output_npu_path, self.x1_dtype).astype(
                            np.float32
                        )
                    ).to(torch.float32)
                    self.gather_output_golden = torch.tensor(
                        np.fromfile(gather_output_golden_path, self.x1_dtype).astype(
                            np.float32
                        )
                    ).to(torch.float32)
                gather_output_golden = (
                    self.gather_output_golden.to(torch.float32).cpu().view(-1)
                )
                gather_output_npu = (
                    self.gather_output_npu.to(torch.float32).cpu().view(-1)
                )
        else:
            output_npu = self.output_npu.cpu().view(-1)
            output_golden = self.output_golden.cpu().view(-1)
            if self.is_gather_output:
                if self.x1_dtype in ["fp16", "bf16"]:
                    gather_output_npu = self.gather_output_npu.cpu().view(-1)
                    gather_output_golden = self.gather_output_golden.cpu().view(-1)
                elif self.x1_dtype == "hif8":
                    gather_output_npu = torch.from_numpy(
                        self.gather_output_npu.cpu()
                        .numpy()
                        .view(hifloat8)
                        .astype(np.float32)
                    ).view(-1)
                    gather_output_golden = torch.from_numpy(
                        self.gather_output_golden.cpu()
                        .numpy()
                        .view(hifloat8)
                        .astype(np.float32)
                    ).view(-1)
                elif self.is_mxfp4:
                    gather_output_npu = (
                        torch.from_numpy(
                            self.trans_to_float32(
                                self.unpack_int4(self.gather_output_npu.cpu().numpy()),
                                self.x1_dtype,
                            ).reshape(self.gather_out_shape_orig)
                        )
                        .to(torch.float32)
                        .view(-1)
                    )
                    gather_output_golden = (
                        torch.from_numpy(
                            self.trans_to_float32(
                                self.unpack_int4(
                                    self.gather_output_golden.cpu().numpy()
                                ),
                                self.x1_dtype,
                            ).reshape(self.gather_out_shape_orig)
                        )
                        .to(torch.float32)
                        .view(-1)
                    )
                elif self.is_hif4:
                    gather_output_npu = (
                        torch.from_numpy(
                            generate_hifloat4_data.decode_hif4_codes(
                                generate_hifloat4_data.unpack_hif4_codes(
                                    self.gather_output_npu.cpu().numpy()
                                )
                            ).reshape(self.gather_out_shape_orig)
                        )
                        .to(torch.float32)
                        .view(-1)
                    )
                    gather_output_golden = (
                        torch.from_numpy(
                            generate_hifloat4_data.decode_hif4_codes(
                                generate_hifloat4_data.unpack_hif4_codes(
                                    self.gather_output_golden.cpu().numpy()
                                )
                            ).reshape(self.gather_out_shape_orig)
                        )
                        .to(torch.float32)
                        .view(-1)
                    )
                else:
                    gather_output_npu = (
                        self.gather_output_npu.to(torch.float32).cpu().view(-1)
                    )
                    gather_output_golden = (
                        self.gather_output_golden.to(torch.float32).cpu().view(-1)
                    )
        output_cpu = torch.from_numpy(np.fromfile(cpu_input_path, np.float32))
        if self.is_gather_output:
            gather_output_cpu = torch.from_numpy(
                np.fromfile(gather_cpu_input_path, np.float32)
            )
        rst_npu = checkResult(output_npu, output_cpu, "{}_dq_npu".format(self.bin_name))
        rst_npu.print_result()
        rst_gpu = checkResult(
            output_golden, output_cpu, "{}_dq_gpu".format(self.bin_name)
        )
        rst_gpu.print_result()
        str1, str2 = rst_npu.check_result(rst_gpu)
        if "error" in str1:
            res = "FAIL"
        else:
            res = "PASS"
        if self.is_gather_output:
            rst_gather_npu = checkResult(
                gather_output_npu, gather_output_cpu, "{}_dq_npu".format(self.bin_name)
            )
            rst_gather_npu.print_result()
            rst_gather_gpu = checkResult(
                gather_output_golden,
                gather_output_cpu,
                "{}_dq_gpu".format(self.bin_name),
            )
            rst_gather_gpu.print_result()
            str3, str4 = rst_gather_npu.check_result(rst_gather_gpu)
            if "error" in str3:
                res = "FAIL"
        compare_rank = rank if self.case["scene"] in ["compare", "aclnn"] else self.rank
        print("[INFO] device_{} 精度结果为：{}".format(compare_rank, res))
        print(
            "[INFO] device_{} 精度计算结束：{} ".format(
                compare_rank, time.strftime("%H:%M:%S", time.localtime())
            )
        )
        with open("{}_result.csv".format(op), "a") as f:
            f.write(self.case_name + "," + str(compare_rank) + "," + str(res) + "\n")
        if res == "PASS" and self.scene in (
            "one_hccl_npu_baseline",
            "one_hccl_graph_baseline",
        ):
            self.save_baseline()
        return res

    def unpack_int4(self, src):
        """
        Unpack uint8 array (each byte contains two int4 values) into a uint8 array
        where each element represents one int4 value (in low 4 bits, value 0-15).
        """
        if src.dtype != np.uint8:
            raise RuntimeError(f"Input dtype must be uint8, got {src.dtype}")
        src = src.flatten()
        low_nibbles = src & 0x0F
        high_nibbles = (src >> 4) & 0x0F
        unpacked = np.empty((src.size * 2,), dtype=np.uint8)
        unpacked[0::2] = low_nibbles
        unpacked[1::2] = high_nibbles
        return unpacked

    def get_command(self, binary, rankid):
        command = [f"nohup {self.root_path}/bin_path/{binary}"]
        command.append(f"--x1_shape {','.join(map(str, self.x1_shape))}")
        command.append(f"--x2_shape {','.join(map(str, self.x2_shape))}")
        command.append(
            f"--bias_shape {','.join(map(str, self.bias_shape if self.is_bias else [None]))}"
        )
        command.append(f"--quant_flag {self.is_quant}")
        if self.is_quant:
            command.append("--is_hccl_mm  1")
        if self.is_mxFp:
            command.append("--is_mxFp  1")
        command.append(f"--transpose_b_flag {1 if self.is_trans_b else 0}")
        command.append(f"--bias_flag {self.is_bias}")
        command.append(
            f"--input_tensor_dtype {','.join(map(str, self.case['input_tensor_dtype']))}"
        )
        command.append(f"--input_tensor_format {','.join(map(str, self.case_format))}")
        command.append(f"--output_shape {','.join(map(str, self.output_shape))}")
        command.append(f"--block_size {str(self.block_size)}")
        command.append(f"--per_block_flag {str(self.per_block_flag).lower()}")
        command.append(
            f"--scale1_shape {','.join(map(str, self.case['x1scale_shape']))}"
        )
        command.append(
            f"--scale2_shape {','.join(map(str, self.case['x2scale_shape']))}"
        )
        command.append(f"--scale1_dtype {self.x1scale_dtype}")
        command.append(f"--scale2_dtype {self.x2scale_dtype}")
        command.append(f"--output_dtype {self.output_dtype}")
        command.append(f"--output_format {self.output_format}")
        command.append(f"--n_dev {self.world_size}")
        command.append(f"--bin_path {self.bin_path}")
        command.append(f"--loop_cnt {self.loop}")
        command.append(f"--gatherout_shape {','.join(map(str, self.gather_out_shape))}")
        command.append(f"--groupSize {self.group_size}")
        command.append(f"--is_gather_output {self.is_gather_output}")
        command.append(f"--comm_mode {self.comm_mode}")
        command.append(f"--rankId {rankid} \&")
        aclnn_command = " ".join(command)
        return aclnn_command

    def process_aclnn(self):
        self.root_path = os.path.abspath(os.getcwd())
        self.case_format = ["ND", "ND", "ND"]
        self.output_format = self.case_format[0]
        self.bin_path = (
            self.root_path + "/bin_path/" + self.op_name + "/" + self.case_name
        )
        print(f"bin_path: {self.bin_path}")
        result = subprocess.check_output(["uname", "-a"]).decode("utf-8")
        arch = "aarch" if "aarch64" in result.lower() else "x86"
        exe_binary = self.op_name + "_" + arch
        if self.case["scene"] == "aclnn" and self.case["soc"] == "910D":
            ranktable_cmd = (
                f"cp -f {self.root_path}/bin_path/{self.world_size}P1K/*.json ./"
            )
            mc2_sh = self.case_name + "_mc2"
            # 移除已有shell文件
            mv_command = (
                f"rm -rf bin_path/{self.op_name}/{self.case_name}/{self.case_name}*.sh"
            )
            ret = subprocess.run(mv_command, shell=True)
            # 拼二进制执行命令
            for i in range(self.world_size):
                aclnn_command = self.get_command(exe_binary, i)
                print(f"[INFO] rank:{i}, aclnn command:{aclnn_command}")
                # 命令写入shell
                ret = subprocess.check_output(
                    f"echo {aclnn_command} >> {self.bin_path}/{mc2_sh}.sh", shell=True
                )
            if ret:
                print(f"Generate shell command excute result: {ret}")
            sh_command = f"bash bin_path/{self.op_name}/{self.case_name}/{mc2_sh}.sh"
            print(f"[INFO] sh command:{sh_command}")
            pre_pids = get_pids(exe_binary)
            try:
                ret = subprocess.run(sh_command, shell=True)
            except subprocess.CalledProcessError:
                print(f"Aclnn command excute result: {ret}")
            # 获取当前进程的pid
            current_pids = get_pids(exe_binary)
            target_pid = [pid for pid in current_pids if pid not in pre_pids]
            print(f"进程名 {exe_binary} 对应的PID: {target_pid}")
            # 等待aaa进程结束
            print("等待进程结束...")
            while True:
                # 检查PID是否存活
                alive_pids = [pid for pid in target_pid if psutil.pid_exists(pid)]
                if not alive_pids:
                    break
                print(f"进程 {exe_binary} (PID:{alive_pids}) 仍在运行...", end="\r")
                time.sleep(1)
