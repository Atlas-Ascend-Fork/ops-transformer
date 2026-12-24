# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import pytest
import torch
import torch_npu
from numpy.testing import assert_allclose
from kernels import LightningAttentionBaseline, LightningAttention
from kernels.lightning_attn import lightning_attn_forward
from utils import (
    ShapeConfig,
    AttentionConfig,
    VerificationConfig,
    NormalDist,
    LaplaceDist,
    DegenerateDist,
    gen_rand_tensor,
    gen_rand_qkv,
    get_dtype_name,
    get_device_ai_cores,
    get_device_vector_cores,
    build_slope_tensor,
)
from typing import Tuple, List
import logging

log = logging.getLogger()


class ForwardOutputVsBaselineRand:
    """Validation suite comparing LightningAttention outputs to baseline implementation."""

    @pytest.fixture(scope="class")
    @classmethod
    @torch._disable_dynamo(recursive=False)
    def output(
        cls,
        qkv_rand_ref_tensors: Tuple[torch.Tensor, ...],
        lightning_attn: LightningAttention,
        slope_ref_tensor: torch.Tensor,
        shape_config: ShapeConfig,
        attn_config: AttentionConfig,
        verification_config: VerificationConfig,
    ) -> torch.Tensor:
        """Shared output computation for all tests in this class."""

        q, k, v = qkv_rand_ref_tensors
        q = q.to(attn_config.attn_dtype).to(verification_config.device)
        k = k.to(attn_config.attn_dtype).to(verification_config.device)
        v = v.to(attn_config.attn_dtype).to(verification_config.device)
        slope_ref_tensor = slope_ref_tensor.to(verification_config.device)
        results = lightning_attn(q, k, v, slope_ref_tensor)
        return results

    @pytest.fixture(scope="class")
    @classmethod
    @torch._disable_dynamo(recursive=False)
    def output_ref(
        cls,
        qkv_rand_ref_tensors: Tuple[torch.Tensor, ...],
        baseline_lightning_attn: LightningAttentionBaseline,
        slope_ref_tensor: torch.Tensor,
        verification_config: VerificationConfig,
    ) -> torch.Tensor:
        """Shared refernce output computation for all tests in this class."""
        q, k, v = qkv_rand_ref_tensors
        q = q.to(verification_config.ref_dtype).cpu()
        k = k.to(verification_config.ref_dtype).cpu()
        v = v.to(verification_config.ref_dtype).cpu()
        slope_ref_tensor = slope_ref_tensor.to(verification_config.ref_dtype).cpu()
        results = baseline_lightning_attn(q, k, v, slope_ref_tensor)
        return results

    def test_equal_shapes(self, output: torch.Tensor, output_ref: torch.Tensor) -> None:
        assert output.shape == output_ref.shape

    def test_no_nan_values(
        self, output: torch.Tensor, output_ref: torch.Tensor
    ) -> None:
        assert not torch.isnan(output_ref).any(), "Reference output contains NaN values"
        assert not torch.isnan(output).any(), "Output contains NaN values"

    def test_close_values(
        self,
        output: torch.Tensor,
        output_ref: torch.Tensor,
        verification_config: VerificationConfig,
    ) -> None:
        """Test that output and  output_ref are close."""

        output_f32 = output.float().cpu()
        output_ref_f32 = output_ref.float()

        assert_allclose(
            output_f32.numpy(),
            output_ref_f32.numpy(),
            atol=verification_config.atol,
            rtol=verification_config.rtol,
        )


@pytest.mark.parametrize(
    "shape_config",
    [
        ShapeConfig.from_4d_shape(
            batch_size=1, num_heads=16, seq_len=256, head_hidden_size=d
        )
        for d in [64, 128]
    ],
    ids=lambda x: str(x.shape_4d_id()),
    indirect=True,
)
class TestForwardBaselineRand(ForwardOutputVsBaselineRand):
    """Validation against baseline"""


@pytest.mark.parametrize(
    "shape_config",
    [
        ShapeConfig.from_4d_shape(
            batch_size=1, num_heads=16, seq_len=128, head_hidden_size=144
        )
    ],
    ids=lambda x: str(x.shape_4d_id()),
    indirect=True,
)
class TestForwardRejectsOverL0HeadDim:
    """dimSize=144 is a multiple of 16 but exceeds the per-core L0A/L0B capacity.

    It must be rejected on the host instead of failing inside kernel buffer initialization.
    dimSize=128 (the largest supported boundary) is covered by TestForwardBaselineRand.
    """

    def test_head_dim_144_is_rejected(
        self,
        lightning_attn: LightningAttention,
        qkv_rand_ref_tensors: Tuple[torch.Tensor, ...],
        slope_ref_tensor: torch.Tensor,
        attn_config: AttentionConfig,
        verification_config: VerificationConfig,
    ) -> None:
        q, k, v = qkv_rand_ref_tensors
        q = q.to(attn_config.attn_dtype).to(verification_config.device)
        k = k.to(attn_config.attn_dtype).to(verification_config.device)
        v = v.to(attn_config.attn_dtype).to(verification_config.device)
        slope_ref_tensor = slope_ref_tensor.to(verification_config.device)
        with pytest.raises(RuntimeError, match="head dimension"):
            lightning_attn(q, k, v, slope_ref_tensor)


@pytest.mark.parametrize(
    "shape_config",
    [
        ShapeConfig.from_4d_shape(
            batch_size=1, num_heads=16, seq_len=128, head_hidden_size=64
        )
    ],
    ids=lambda x: str(x.shape_4d_id()),
    indirect=True,
)
class TestForwardSlopeRateDtypeValidation:
    """The decay generators read slopeRate as a float32 buffer."""

    @pytest.fixture(scope="class")
    @classmethod
    def qkv_inputs(
        cls, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> Tuple[torch.Tensor, ...]:
        b, n, s, d = shape_config.shape_4d()
        device = verification_config.device
        torch.manual_seed(0)
        q = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        k = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        v = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        return q, k, v

    def test_accepts_fp32_slope(
        self,
        qkv_inputs: Tuple[torch.Tensor, ...],
        shape_config: ShapeConfig,
        verification_config: VerificationConfig,
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        q, k, v = qkv_inputs
        slope = build_slope_tensor(n).float().to(verification_config.device)
        _, out = lightning_attn_forward(q, k, v, slope, False)
        assert out.shape == (b, n, s, d)

    @pytest.mark.parametrize(
        "slope_dtype", [torch.bfloat16, torch.float16, torch.float64, torch.int32]
    )
    def test_rejects_non_fp32_slope(
        self,
        qkv_inputs: Tuple[torch.Tensor, ...],
        shape_config: ShapeConfig,
        verification_config: VerificationConfig,
        slope_dtype: torch.dtype,
    ) -> None:
        q, k, v = qkv_inputs
        slope = (
            build_slope_tensor(shape_config.num_heads)
            .to(slope_dtype)
            .to(verification_config.device)
        )
        with pytest.raises(RuntimeError, match="slopeRate"):
            lightning_attn_forward(q, k, v, slope, False)


class TestForwardDeviceValidation:
    """All consumed tensors must be NPU tensors on the same device as query.

    PrivateUse1 dispatch does not unify input devices, so mixed CPU/NPU or different NPUs would
    otherwise pass host checks and hand foreign raw pointers to the kernel.
    """

    def test_rejects_query_on_cpu(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        dev = verification_config.device
        q = torch.randn((b, n, s, d), dtype=torch.bfloat16, device="cpu")
        k = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        v = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        slope = build_slope_tensor(n).float().to(dev)
        with pytest.raises(RuntimeError, match="NPU"):
            lightning_attn_forward(q, k, v, slope, False)

    def test_rejects_cross_device_key(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        dev = verification_config.device
        q = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        k = torch.randn((b, n, s, d), dtype=torch.bfloat16, device="cpu")
        v = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        slope = build_slope_tensor(n).float().to(dev)
        with pytest.raises(RuntimeError, match="same device"):
            lightning_attn_forward(q, k, v, slope, False)

    def test_rejects_different_npus(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> None:
        if torch.npu.device_count() < 2:
            pytest.skip("requires at least two NPUs")
        b, n, s, d = shape_config.shape_4d()
        dev = verification_config.device
        other = torch.device(f"npu:{(dev.index + 1) % torch.npu.device_count()}")
        q = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        k = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=other)
        v = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        slope = build_slope_tensor(n).float().to(dev)
        with pytest.raises(RuntimeError, match="same device"):
            lightning_attn_forward(q, k, v, slope, False)


class TestForwardMetaValidation:
    """Meta dispatch must validate rank before touching dim 3.

    The op schema only constrains the argument type, not its rank. Reading q.sizes()[3] on a
    rank-3 Meta tensor would be an out-of-bounds access, so the Meta kernel must reject it with
    the same clear error as the device path instead of crashing.
    """

    def test_rejects_3d_meta_input(self) -> None:
        batch, seq_len, hidden = 2, 16, 64
        q = torch.empty((batch, seq_len, hidden), dtype=torch.bfloat16, device="meta")
        k = torch.empty((batch, seq_len, hidden), dtype=torch.bfloat16, device="meta")
        v = torch.empty((batch, seq_len, hidden), dtype=torch.bfloat16, device="meta")
        slope = torch.empty((2,), dtype=torch.float32, device="meta")
        with pytest.raises(RuntimeError, match="4D"):
            lightning_attn_forward(q, k, v, slope, False)
