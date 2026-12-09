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
from op_class.aclnnMatmulAllReduceV2 import MatmulAllReduceV2
import torch
from torch.distributed import ReduceOp
from .registry import class_registry
import os


# 此函数仅A16W8支持
class WeightQuantMatmulAllReduceGraphModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        x1,
        x2,
        hcom,
        bias,
        antiquant_scale,
        antiquant_offset,
        x3,
        antiquant_group_size,
        x1_golden,
        bias_golden,
        is_nz,
        is_x3,
        is_trans_b,
        x2_dtype,
        hcom_type,
        is_antiquant_offset,
        soc,
    ):
        if is_trans_b:
            x2 = x2.t()
        if len(antiquant_scale.shape) == 2 and is_trans_b:
            antiquant_scale = antiquant_scale.t()
            if is_antiquant_offset:
                antiquant_offset = antiquant_offset.t()
        if is_nz:
            x2 = torch_npu.npu_format_cast(x2, 29)
        if hcom_type == "mc2":
            if soc == "910D":
                output = torch_npu.npu_mm_all_reduce_base(
                    x1=x1,
                    x2=x2,
                    hcom=hcom,
                    reduce_op="sum",
                    bias=bias,
                    antiquant_scale=antiquant_scale,
                    antiquant_offset=antiquant_offset,
                    x3=x3,
                    antiquant_group_size=antiquant_group_size,
                    x2_dtype=DTYPE_ENUM[x2_dtype],
                )
            else:
                output = torch_npu.npu_mm_all_reduce_base(
                    x1=x1,
                    x2=x2,
                    hcom=hcom,
                    reduce_op="sum",
                    bias=bias,
                    antiquant_scale=antiquant_scale,
                    antiquant_offset=antiquant_offset,
                    x3=x3,
                    antiquant_group_size=antiquant_group_size,
                )
        elif hcom_type == "hccl_mm":
            if soc == "910D":
                output = torch_npu.npu_weight_quant_batchmatmul(
                    x=x1_golden,
                    weight=x2,
                    antiquant_scale=antiquant_scale,
                    antiquant_offset=antiquant_offset,
                    bias=bias_golden,
                    antiquant_group_size=antiquant_group_size,
                    weight_dtype=DTYPE_ENUM[x2_dtype],
                )
            else:
                output = torch_npu.npu_weight_quant_batchmatmul(
                    x=x1_golden,
                    weight=x2,
                    antiquant_scale=antiquant_scale,
                    antiquant_offset=antiquant_offset,
                    bias=bias_golden,
                    antiquant_group_size=antiquant_group_size,
                )
            if is_x3:
                output = output.reshape(x3.shape)
                output = torch.add(output, x3)
            dist.all_reduce(output, op=ReduceOp.SUM)  # torch.float16
        else:
            print("In allreduce a16w8 get_graph,wrong type..")
        return output


@class_registry("aclnnWeightQuantMatmulAllReduce")
class WeightQuantMatmulAllReduce(MatmulAllReduceV2):
    def __init__(self, case, rank, dist=None, hcomm_info=None):
        super().__init__(case, rank, dist, hcomm_info)
        self.is_nz = case["is_nz"]
        self.is_antiquant_scale = case["is_antiquant_scale"]
        self.antiquant_scale_shape = case["antiquant_scale_shape"]
        self.antiquant_scale_range = case["antiquant_scale_range"]
        self.antiquant_scale_dtype = case["antiquant_scale_dtype"]
        self.is_antiquant_offset = case["is_antiquant_offset"]
        self.antiquant_offset_shape = case["antiquant_offset_shape"]
        self.antiquant_offset_range = case["antiquant_offset_range"]
        self.antiquant_offset_dtype = case["antiquant_offset_dtype"]
        self.is_group_size = case["is_group_size"]
        self.antiquant_group_size = (
            case["antiquant_group_size"] if self.is_group_size else 0
        )
        self.quant_mode = case["quant_mode"]
        # a16w4场景下，cpu阶段也落盘输入bin文件，供后续aclnn场景复用
        if self.quant_mode == "a16w4" and "cpu" in self.scene:
            self.save_flag = True
        self.antiquant_scale = None
        self.antiquant_offset = None
        self.output_dtype = self.x1_dtype
        self.bias_golden = None

    def get_input_weight(self, weight_same=0):
        # cpu场景用array, npu场景为tensor
        if "cpu" in self.scene or "aclnn" in self.scene:
            self.x1 = self.create_array(
                "x1",
                self.x1_shape,
                self.x1_range,
                self.x1_dtype,
                self.input_path,
                self.seed,
            )
            self.x2 = self.create_array(
                "x2",
                self.x2_shape,
                self.x2_range,
                self.x2_dtype,
                self.input_path,
                self.seed,
            )
            if self.is_trans_b:
                self.x2 = self.x2.T
            # npu_weight_quant_batchmatmul接口，x1仅支持2维
            if len(self.x1_shape) == 3:
                self.x1_golden = self.x1.reshape(-1, self.x1_shape[-1])
            else:
                self.x1_golden = self.x1
            self.save(self.x1_golden, self.input_path, "x1_golden.bin")
        else:
            x1 = self.create_array(
                "x1",
                self.x1_shape,
                self.x1_range,
                self.x1_dtype,
                self.input_path,
                self.seed,
            )
            x2 = self.create_array(
                "x2",
                self.x2_shape,
                self.x2_range,
                self.x2_dtype,
                self.input_path,
                self.seed,
            )
            self.x1 = self.tensor(x1)
            self.x2 = self.tensor(x2)
            # 图模式转置要放在图内
            if self.is_trans_b and "graph" not in self.scene:
                self.x2 = self.x2.t()
            # npu_weight_quant_batchmatmul接口，x1仅支持2维
            if len(self.x1_shape) == 3:
                self.x1_golden = self.x1.reshape(-1, self.x1_shape[-1])
            else:
                self.x1_golden = self.x1

    def get_tmp_tensor(self):
        # cpu场景用array, npu场景为tensor
        if "cpu" in self.scene or "aclnn" in self.scene:
            self.antiquant_scale = self.create_array(
                "antiquant_scale",
                self.antiquant_scale_shape,
                self.antiquant_scale_range,
                self.antiquant_scale_dtype,
                self.input_path,
                self.seed,
            )
            if len(self.antiquant_scale.shape) == 2 and self.is_trans_b:
                self.antiquant_scale = self.antiquant_scale.T
            if self.is_antiquant_offset:
                self.antiquant_offset = self.create_array(
                    "antiquant_offset",
                    self.antiquant_offset_shape,
                    self.antiquant_offset_range,
                    self.antiquant_offset_dtype,
                    self.input_path,
                    self.seed,
                )
                if len(self.antiquant_offset.shape) == 2 and self.is_trans_b:
                    self.antiquant_offset = self.antiquant_offset.T
            # npu_weight_quant_batchmatmul接口，当output=bf16时,bias=fp32
            if self.is_bias:
                self.bias = self.create_array(
                    "bias",
                    self.bias_shape,
                    self.bias_range,
                    self.bias_dtype,
                    self.input_path,
                    self.rank * 3,
                )
                self.bias_golden = self.bias
                self.save(self.bias_golden, self.input_path, "bias_fp32.bin")
            if self.is_x3:
                self.x3 = self.create_array(
                    "x3",
                    self.x3_shape,
                    self.x3_range,
                    self.x3_dtype,
                    self.input_path,
                    self.rank * 6,
                )
        else:
            antiquant_scale = self.create_array(
                "antiquant_scale",
                self.antiquant_scale_shape,
                self.antiquant_scale_range,
                self.antiquant_scale_dtype,
                self.input_path,
                self.seed,
            )
            self.antiquant_scale = self.tensor(antiquant_scale)
            if (
                len(self.antiquant_scale.shape) == 2
                and self.is_trans_b
                and "graph" not in self.scene
            ):
                self.antiquant_scale = self.antiquant_scale.t()
                print(
                    f"antiquant scale trans!!!, shape after trans is {self.antiquant_scale.shape}"
                )
            if self.is_antiquant_offset:
                antiquant_offset = self.create_array(
                    "antiquant_offset",
                    self.antiquant_offset_shape,
                    self.antiquant_offset_range,
                    self.antiquant_offset_dtype,
                    self.input_path,
                    self.seed,
                )
                self.antiquant_offset = self.tensor(antiquant_offset)
                if (
                    len(self.antiquant_offset.shape) == 2
                    and self.is_trans_b
                    and "graph" not in self.scene
                ):
                    self.antiquant_offset = self.antiquant_offset.t()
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
                # npu_weight_quant_batchmatmul接口，当output=bf16时,bias=fp32
                self.bias_golden = self.bias
            if self.is_x3:
                x3 = self.create_array(
                    "x3",
                    self.x3_shape,
                    self.x3_range,
                    self.x3_dtype,
                    self.input_path,
                    self.rank * 6,
                )
                self.x3 = self.tensor(x3)

    # 此接口不支持weight_dtype=int4（此接口仅支持A16W8）
    def get_hccl_mm(self):
        if self.quant_mode == "a16w8":
            if self.soc == "910D":
                mm_output = torch_npu.npu_weight_quant_batchmatmul(
                    x=self.x1_golden,
                    weight=self.x2,
                    antiquant_scale=self.antiquant_scale,
                    antiquant_offset=self.antiquant_offset,
                    bias=self.bias_golden,
                    antiquant_group_size=self.antiquant_group_size,
                    weight_dtype=DTYPE_ENUM[self.x2_dtype],
                )
            else:
                mm_output = torch_npu.npu_weight_quant_batchmatmul(
                    x=self.x1_golden,
                    weight=self.x2,
                    antiquant_scale=self.antiquant_scale,
                    antiquant_offset=self.antiquant_offset,
                    bias=self.bias_golden,
                    antiquant_group_size=self.antiquant_group_size,
                )
            if self.is_x3:
                mm_output = mm_output.reshape(self.x3.shape)
                mm_output = torch.add(mm_output, self.x3)
            dist.all_reduce(mm_output, op=ReduceOp.SUM)  # torch.float16
            self.output_golden = mm_output
        else:  ## a16w4场景，仅生成输入，golden输出在--scene aclnn内与mc2一并执行
            try:
                dist.destroy_process_group()
            except:
                pass
            self.output_golden = None

        return self.output_golden

    # 此接口不支持weight_dtype=int4（此接口仅支持A16W8）
    def get_npu(self):
        if self.soc == "910D":
            self.output_npu = torch_npu.npu_mm_all_reduce_base(
                x1=self.x1,
                x2=self.x2,
                hcom=self.hcomm_info,
                reduce_op="sum",
                bias=self.bias,
                antiquant_scale=self.antiquant_scale,
                antiquant_offset=self.antiquant_offset,
                x3=self.x3,
                antiquant_group_size=self.antiquant_group_size,
                x2_dtype=DTYPE_ENUM[self.x2_dtype],
            )
        else:
            self.output_npu = torch_npu.npu_mm_all_reduce_base(
                x1=self.x1,
                x2=self.x2,
                hcom=self.hcomm_info,
                reduce_op="sum",
                bias=self.bias,
                antiquant_scale=self.antiquant_scale,
                antiquant_offset=self.antiquant_offset,
                x3=self.x3,
                antiquant_group_size=self.antiquant_group_size,
            )
        return self.output_npu

    # 此函数不支持weight_dtype=int4（此函数仅支持A16W8）
    def get_graph(self, hcom_type="mc2"):
        model = WeightQuantMatmulAllReduceGraphModel()
        model = self.define_model(model, self.graph_type)
        output = model(
            x1=self.x1,
            x2=self.x2,
            hcom=self.hcomm_info,
            bias=self.bias,
            antiquant_scale=self.antiquant_scale,
            antiquant_offset=self.antiquant_offset,
            x3=self.x3,
            antiquant_group_size=self.antiquant_group_size,
            x1_golden=self.x1_golden,
            bias_golden=self.bias_golden,
            is_nz=self.is_nz,
            is_x3=self.is_x3,
            is_trans_b=self.is_trans_b,
            x2_dtype=self.x2_dtype,
            hcom_type=hcom_type,
            is_antiquant_offset=self.is_antiquant_offset,
            soc=self.soc,
        )
        if hcom_type == "mc2":
            self.output_npu = output
        elif hcom_type == "hccl_mm":
            self.output_golden = output
        else:
            print("In allreduce a16w8 get_graph,wrong type..")
        return output

    # cpu-golden: ( (weight + offset)*antiquant_scale ) * input + bias --> x3 --->allreduce
    def get_cpu(self):
        # x1/x2均为numpy.array
        x1 = self.x1.astype(np.float32)
        x2 = self.x2.astype(np.float32)
        antiquant_scale = self.antiquant_scale.astype(np.float32)
        if self.is_group_size:
            for i in range(self.x1_shape[-1]):
                group_size_dim = i // self.antiquant_group_size
                if self.is_antiquant_offset:
                    antiquant_offset = self.antiquant_offset.astype(np.float32)
                    x2[i, :] = (
                        x2[i, :] + antiquant_offset[group_size_dim, :]
                    ) * antiquant_scale[group_size_dim, :]
                else:
                    x2[i, :] = x2[i, :] * antiquant_scale[group_size_dim, :]
        else:
            if self.is_antiquant_offset:
                antiquant_offset = self.antiquant_offset.astype(np.float32)
                x2 = x2 + antiquant_offset
            x2 = x2 * antiquant_scale
        x2 = x2.astype(np.float32)
        mm = np.matmul(x1, x2)
        if self.is_bias:
            bias = self.bias
            mm += bias
        if self.is_x3:
            x3 = self.x3.astype(np.float32)
            mm += x3
        mm = torch.from_numpy(mm)
        dist.all_reduce(mm, op=ReduceOp.SUM)
        self.output_cpu = mm
        if "recheck" not in self.scene:
            self.save(mm, self.output_path, self.output_cpu_name)

    def get_command(self, binary, rank=0, is_david=0):
        case_format = ["ND", "ND", "ND"] if not self.is_nz else ["ND", "NZ", "ND"]
        input_tensor_dtype = (
            ",".join(map(str, self.case["input_tensor_dtype"]))
            + ","
            + self.case["antiquant_scale_dtype"]
            + ","
            + self.case["antiquant_offset_dtype"]
        )
        input_tensor_format = ",".join(map(str, case_format)) + ",ND" + ",ND"
        if self.is_x3:
            input_tensor_dtype = input_tensor_dtype + "," + self.case["x3_dtype"]
            input_tensor_format = input_tensor_format + ",ND"
        bin_path = self.bin_path
        is_quant = self.quant_mode.upper()
        command = [f"{MAIN_PATH}/cpp/bin/{binary}"]
        command.append(f"--is_quant {is_quant}")
        command.append(f"--x1_shape {','.join(map(str, self.x1_shape))}")
        command.append(f"--x2_shape {','.join(map(str, self.x2_shape))}")
        command.append(f"--transpose_b_flag {int(self.is_trans_b)}")
        command.append(f"--input_tensor_dtype {input_tensor_dtype}")
        command.append(f"--input_tensor_format {input_tensor_format}")
        command.append(f"--output_shape {','.join(map(str, self.output_shape))}")
        command.append(f"--output_dtype {self.output_dtype}")
        command.append(f"--output_format {self.output_format}")
        command.append(f"--n_dev {self.world_size}")
        if self.soc == "910D":
            dev_num = self.dev_num if self.dev_num > 0 else self.world_size
            command.append(f"--dev_num {dev_num}")
        command.append(f"--bin_path {bin_path}")
        command.append(f"--loop_cnt {self.loop}")
        command.append(f"--bias_shape {self.output_shape[-1]}")
        command.append(f"--bias_flag {self.is_bias}")
        command.append(f"--x3_flag {self.is_x3}")
        if self.is_x3:
            command.append(f"--x3_shape {','.join(map(str, self.x3_shape))}")
        if self.is_antiquant_offset:
            command.append(f"--antiquant_offset_flag {self.is_antiquant_offset}")
        command.append(
            f"--antiquant_scale_shape {','.join(map(str, self.antiquant_scale_shape))}"
        )
        command.append(
            f"--antiquant_offset_shape {','.join(map(str, self.antiquant_offset_shape))}"
        )
        command.append(f"--antiquant_group_size {self.antiquant_group_size}")
        if self.quant_mode == "a16w4":
            command.append("--is_hccl_mm 1")
        if is_david:
            command.append(f"--rankId {rank} \&")
        aclnn_command = " ".join(command)
        return aclnn_command

    def process_aclnn(self):
        # WeightQuantMatmulAllReduce(a16w4) 重写process_aclnn，支持aclnn_prof场景和跨机场景
        import psutil
        from script.func import get_pids

        result = subprocess.check_output(["uname", "-a"]).decode("utf-8")
        arch = "aarch" if "aarch64" in result.lower() else "x86"
        exe_binary = self.op_name + "_" + arch
        # 仅910D david场景支持aclnn_prof
        if self.case["soc"] != "910D" or "aclnn_prof" not in self.scene:
            MatmulAllReduceV2.process_aclnn(self)
            return
        # --- 以下为 910D + aclnn_prof 专属逻辑 ---
        # 移除已有shell文件
        mv_command = (
            f"rm -rf bin_path/{self.op_name}/{self.case_name}/{self.case_name}*.sh"
        )
        subprocess.run(mv_command, shell=True)
        prof_output_dir = f"./profiling_aclnn_{self.case_name}"
        sh_file_path = f"{self.bin_path}/{self.case_name}.sh"
        # 跨机场景下仅为本server的rank生成命令
        if os.environ.get("RANK_TABLE_FILE") and self.server_num > 1:
            local_rank_list = list(
                range(
                    self.server_index * self.dev_num,
                    (self.server_index + 1) * self.dev_num,
                )
            )
        else:
            local_rank_list = list(range(self.world_size))
        # 生成shell：每个rank的命令用msprof包裹
        with open(sh_file_path, "w") as f:
            if os.environ.get("RANK_TABLE_FILE"):
                for i in local_rank_list:
                    aclnn_command = self.get_command(exe_binary, i, 1)
                    # get_command is_david=1时末尾有 "--rankId {i} &"，去掉后用msprof包裹
                    aclnn_command = aclnn_command.rstrip().rstrip("&").rstrip()
                    prof_command = (
                        f'msprof --output="{prof_output_dir}" {aclnn_command} &'
                    )
                    print(f"[INFO] rank:{i}, aclnn_prof command:{prof_command}")
                    f.write(prof_command + "\n")
            else:
                aclnn_command = self.get_command(exe_binary)
                aclnn_command = aclnn_command.rstrip().rstrip("&").rstrip()
                prof_command = f'msprof --output="{prof_output_dir}" {aclnn_command}'
                print(f"[INFO] aclnn_prof command:{prof_command}")
                f.write(prof_command + "\n")
        # 执行shell
        sh_command = (
            f"bash bin_path/{self.op_name}/{self.case_name}/{self.case_name}.sh"
        )
        print(f"[INFO] aclnn_prof sh command:{sh_command}")
        pre_binary_pids = get_pids(exe_binary)
        pre_prof_pids = get_pids("msprof")
        try:
            subprocess.run(sh_command, shell=True)
        except subprocess.CalledProcessError:
            print("Aclnn_prof command execute error")
        # 等待二进制进程结束
        current_pids = get_pids(exe_binary)
        target_pid = [pid for pid in current_pids if pid not in pre_binary_pids]
        print(f"进程名 {exe_binary} 对应的PID: {target_pid}")
        print("等待二进制进程结束...")
        while True:
            alive_pids = [pid for pid in target_pid if psutil.pid_exists(pid)]
            if not alive_pids:
                break
            print(f"进程 {exe_binary} (PID:{alive_pids}) 仍在运行...", end="\r")
            time.sleep(1)
        print(f"进程 {exe_binary} 已全部结束")
        # 等待 msprof 进程结束，确保 profiling 数据落盘
        current_prof_pids = get_pids("msprof")
        target_prof_pid = [pid for pid in current_prof_pids if pid not in pre_prof_pids]
        print(f"进程名 msprof 对应的PID: {target_prof_pid}")
        print("等待msprof进程结束，profiling数据落盘...")
        while True:
            alive_prof_pids = [pid for pid in target_prof_pid if psutil.pid_exists(pid)]
            if not alive_prof_pids:
                break
            print(f"进程 msprof (PID:{alive_prof_pids}) 仍在运行...", end="\r")
            time.sleep(1)
        print("msprof 进程已全部结束，开始解析 profiling 数据")
        # 解析 profiling 数据（无RANKTABLE场景，op_summary包含多卡数据，需要按Device_id分组统计）
        if os.environ.get("RANK_TABLE_FILE"):
            result = func.parse_aclnn_profiling(self.case, prof_output_dir)
        else:
            result = func.parse_aclnn_profiling_multicard(
                self.case, prof_output_dir, self.world_size
            )
        if result[0] is not None:
            mc2_prof, golden_prof, hccl_prof, matmul_prof = result
            print(
                f"[INFO] mc2_prof: {mc2_prof}, golden_prof: {golden_prof}, hccl_prof: {hccl_prof}, matmul_prof: {matmul_prof}"
            )
            func.save_aclnn_prof_result_csv(
                self.case, mc2_prof, golden_prof, hccl_prof, matmul_prof
            )
