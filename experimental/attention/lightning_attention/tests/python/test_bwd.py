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
from kernels.lightning_attn import lightning_attn_backward
from utils import (
    ShapeConfig,
    AttentionConfig,
    VerificationConfig,
    build_slope_tensor,
)
from typing import Tuple
import logging

log = logging.getLogger()


@pytest.fixture(scope="class")
def lightning_attn_train(lightning_attn: LightningAttention) -> LightningAttention:
    """Initializes a LightningAttention module with configuration parameters in train mode"""
    lightning_attn.isTraining = True
    return lightning_attn.train()


@pytest.fixture(scope="class")
def baseline_lightning_attn_train(
    baseline_lightning_attn: LightningAttentionBaseline,
) -> LightningAttentionBaseline:
    """Initializes a LightningAttentionBaseline module with configuration parameters in train mode"""
    return baseline_lightning_attn.train()


@pytest.fixture(scope="class")
def qkv_rand_ref_tensors_with_grads(
    qkv_rand_ref_tensors: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, ...]:
    return tuple(t.requires_grad_() for t in qkv_rand_ref_tensors)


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
class TestBackwardOutputVsBaselineRand:
    """Validation suite comparing LightningAttention backward outputs to baseline implementation."""

    @pytest.fixture(scope="class")
    @classmethod
    @torch._disable_dynamo(recursive=False)
    def output_grads(
        cls,
        qkv_rand_ref_tensors_with_grads: Tuple[torch.Tensor, ...],
        lightning_attn_train: LightningAttention,
        slope_ref_tensor: torch.Tensor,
        attn_config: AttentionConfig,
        verification_config: VerificationConfig,
    ) -> Tuple[torch.Tensor | None, ...]:
        """Shared output computation for all tests in this class."""

        q, k, v = qkv_rand_ref_tensors_with_grads
        q = q.to(attn_config.attn_dtype).to(verification_config.device)
        k = k.to(attn_config.attn_dtype).to(verification_config.device)
        v = v.to(attn_config.attn_dtype).to(verification_config.device)
        slope_ref_tensor = slope_ref_tensor.to(verification_config.device)
        results = lightning_attn_train(q, k, v, slope_ref_tensor)

        q.retain_grad()
        k.retain_grad()
        v.retain_grad()
        results.sum().backward()

        return q.grad, k.grad, v.grad

    @pytest.fixture(scope="class")
    @classmethod
    @torch._disable_dynamo(recursive=False)
    def output_grads_ref(
        cls,
        qkv_rand_ref_tensors_with_grads: Tuple[torch.Tensor, ...],
        baseline_lightning_attn_train: LightningAttentionBaseline,
        slope_ref_tensor: torch.Tensor,
        verification_config: VerificationConfig,
    ) -> Tuple[torch.Tensor | None, ...]:
        """Shared refernce output computation for all tests in this class."""
        q, k, v = qkv_rand_ref_tensors_with_grads
        q = q.to(verification_config.ref_dtype).cpu()
        k = k.to(verification_config.ref_dtype).cpu()
        v = v.to(verification_config.ref_dtype).cpu()
        slope_ref_tensor = slope_ref_tensor.to(verification_config.ref_dtype).cpu()
        results = baseline_lightning_attn_train(q, k, v, slope_ref_tensor)

        q.retain_grad()
        k.retain_grad()
        v.retain_grad()
        results.sum().backward()

        return q.grad, k.grad, v.grad

    def test_q_equal_shape(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
    ) -> None:
        grad, _, _ = output_grads
        grad_ref, _, _ = output_grads_ref
        assert grad.shape == grad_ref.shape

    def test_k_equal_shape(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
    ) -> None:
        _, grad, _ = output_grads
        _, grad_ref, _ = output_grads_ref
        assert grad.shape == grad_ref.shape

    def test_v_equal_shape(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
    ) -> None:
        _, _, grad = output_grads
        _, _, grad_ref = output_grads_ref
        assert grad.shape == grad_ref.shape

    def test_q_no_nan_values(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
    ) -> None:
        grad, _, _ = output_grads
        grad_ref, _, _ = output_grads_ref
        assert not torch.isnan(grad_ref).any(), "Reference q grad contains NaN values"
        assert not torch.isnan(grad).any(), "q grad contains NaN values"

    def test_k_no_nan_values(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
    ) -> None:
        _, grad, _ = output_grads
        _, grad_ref, _ = output_grads_ref
        assert not torch.isnan(grad_ref).any(), "Reference k grad contains NaN values"
        assert not torch.isnan(grad).any(), "k grad contains NaN values"

    def test_v_no_nan_values(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
    ) -> None:
        _, _, grad = output_grads
        _, _, grad_ref = output_grads_ref
        assert not torch.isnan(grad_ref).any(), "Reference kvgrad contains NaN values"
        assert not torch.isnan(grad).any(), "v grad contains NaN values"

    def test_q_close_values(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
        verification_config: VerificationConfig,
    ) -> None:
        """Test that output output_grads and output_grads_ref are close."""

        grad, _, _ = output_grads
        grad_ref, _, _ = output_grads_ref

        grad_f32 = grad.float().cpu()
        grad_ref_f32 = grad_ref.float()

        assert_allclose(
            grad_f32.numpy(),
            grad_ref_f32.numpy(),
            atol=verification_config.atol,
            rtol=verification_config.rtol,
        )

    def test_k_close_values(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
        verification_config: VerificationConfig,
    ) -> None:
        """Test that output output_grads and output_grads_ref are close."""

        _, grad, _ = output_grads
        _, grad_ref, _ = output_grads_ref

        grad_f32 = grad.float().cpu()
        grad_ref_f32 = grad_ref.float()

        assert_allclose(
            grad_f32.numpy(),
            grad_ref_f32.numpy(),
            atol=verification_config.atol,
            rtol=verification_config.rtol,
        )

    def test_v_close_values(
        self,
        output_grads: Tuple[torch.Tensor, ...],
        output_grads_ref: Tuple[torch.Tensor, ...],
        verification_config: VerificationConfig,
    ) -> None:
        """Test that output output_grads and output_grads_ref are close."""

        _, _, grad = output_grads
        _, _, grad_ref = output_grads_ref

        grad_f32 = grad.float().cpu()
        grad_ref_f32 = grad_ref.float()

        assert_allclose(
            grad_f32.numpy(),
            grad_ref_f32.numpy(),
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
class TestBackwardKvStateValidation:
    """A non-empty kvState is a forward cache and must be validated before the kernel reads it.

    An empty kvState keeps the recalculation branch; the negative cases below make sure a
    cache with a wrong length, shape, dtype or layout is rejected instead of read silently.
    """

    @staticmethod
    def _chunk_num(seq_len: int) -> int:
        block_size = 128  # LO_CMM128_BLOCK_SIZE
        return (seq_len + block_size - 1) // block_size

    @pytest.fixture(scope="class")
    @classmethod
    def bwd_inputs(
        cls, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> Tuple[torch.Tensor, ...]:
        b, n, s, d = shape_config.shape_4d()
        device = verification_config.device
        torch.manual_seed(0)
        grad = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        q = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        k = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        v = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        slope = build_slope_tensor(n).float().to(device)
        return grad, q, k, v, slope

    @staticmethod
    def _run_backward(
        bwd_inputs: Tuple[torch.Tensor, ...], kv_state: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        grad, q, k, v, slope = bwd_inputs
        return lightning_attn_backward(grad, q, k, v, slope, kv_state)

    def test_empty_cache_uses_recompute_branch(
        self, bwd_inputs: Tuple[torch.Tensor, ...], shape_config: ShapeConfig
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        kv_state = torch.empty(
            (0, 0, 0, 0, 0), dtype=torch.float32, device=bwd_inputs[0].device
        )
        grad_q, grad_k, grad_v = self._run_backward(bwd_inputs, kv_state)
        assert grad_q.shape == (b, n, s, d)
        assert grad_k.shape == (b, n, s, d)
        assert grad_v.shape == (b, n, s, d)

    def test_rejects_wrong_length_cache(
        self, bwd_inputs: Tuple[torch.Tensor, ...], shape_config: ShapeConfig
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        chunk_num = self._chunk_num(s)
        kv_state = torch.empty(
            (b, n, chunk_num - 1, d, d),
            dtype=torch.float32,
            device=bwd_inputs[0].device,
        )
        with pytest.raises(RuntimeError, match="kvState shape does not match"):
            self._run_backward(bwd_inputs, kv_state)

    def test_rejects_wrong_shape_cache(
        self, bwd_inputs: Tuple[torch.Tensor, ...], shape_config: ShapeConfig
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        chunk_num = self._chunk_num(s)
        kv_state = torch.empty(
            (b, n, d, chunk_num, d), dtype=torch.float32, device=bwd_inputs[0].device
        )
        with pytest.raises(RuntimeError, match="kvState shape does not match"):
            self._run_backward(bwd_inputs, kv_state)

    def test_rejects_wrong_dtype_cache(
        self, bwd_inputs: Tuple[torch.Tensor, ...], shape_config: ShapeConfig
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        chunk_num = self._chunk_num(s)
        kv_state = torch.empty(
            (b, n, chunk_num, d, d), dtype=torch.bfloat16, device=bwd_inputs[0].device
        )
        with pytest.raises(RuntimeError, match="float32"):
            self._run_backward(bwd_inputs, kv_state)

    def test_rejects_non_contiguous_cache(
        self, bwd_inputs: Tuple[torch.Tensor, ...], shape_config: ShapeConfig
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        chunk_num = self._chunk_num(s)
        base = torch.empty(
            (b, n, chunk_num, d, d + 1),
            dtype=torch.float32,
            device=bwd_inputs[0].device,
        )
        kv_state = base[..., :d]
        assert kv_state.shape == (b, n, chunk_num, d, d)
        assert not kv_state.is_contiguous()
        with pytest.raises(RuntimeError, match="contiguous"):
            self._run_backward(bwd_inputs, kv_state)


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
class TestBackwardRejectsOverL0HeadDim:
    """dimSize=144 is a multiple of 16 but exceeds the per-core L0A/L0B capacity.

    It must be rejected on the host instead of failing inside kernel buffer initialization.
    dimSize=128 (the largest supported boundary) is covered by TestBackwardOutputVsBaselineRand.
    """

    def test_head_dim_144_is_rejected(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> None:
        b, n, s, d = shape_config.shape_4d()
        device = verification_config.device
        torch.manual_seed(0)
        grad = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        q = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        k = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        v = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        slope = build_slope_tensor(n).float().to(device)
        kv_state = torch.empty((0, 0, 0, 0, 0), dtype=torch.float32, device=device)
        with pytest.raises(RuntimeError, match="head dimension"):
            lightning_attn_backward(grad, q, k, v, slope, kv_state)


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
class TestBackwardSlopeRateDtypeValidation:
    """The decay generators read slopeRate as a float32 buffer."""

    def _inputs(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> Tuple[torch.Tensor, ...]:
        b, n, s, d = shape_config.shape_4d()
        device = verification_config.device
        torch.manual_seed(0)
        grad = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        q = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        k = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        v = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=device)
        kv_state = torch.empty((0, 0, 0, 0, 0), dtype=torch.float32, device=device)
        return grad, q, k, v, kv_state

    def test_accepts_fp32_slope(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> None:
        grad, q, k, v, kv_state = self._inputs(shape_config, verification_config)
        b, n, s, d = shape_config.shape_4d()
        slope = build_slope_tensor(n).float().to(verification_config.device)
        grad_q, grad_k, grad_v = lightning_attn_backward(grad, q, k, v, slope, kv_state)
        assert grad_q.shape == (b, n, s, d)

    @pytest.mark.parametrize(
        "slope_dtype", [torch.bfloat16, torch.float16, torch.float64, torch.int32]
    )
    def test_rejects_non_fp32_slope(
        self,
        shape_config: ShapeConfig,
        verification_config: VerificationConfig,
        slope_dtype: torch.dtype,
    ) -> None:
        grad, q, k, v, kv_state = self._inputs(shape_config, verification_config)
        slope = (
            build_slope_tensor(shape_config.num_heads)
            .to(slope_dtype)
            .to(verification_config.device)
        )
        with pytest.raises(RuntimeError, match="slopeRate"):
            lightning_attn_backward(grad, q, k, v, slope, kv_state)


class TestBackwardDeviceValidation:
    """All consumed tensors must be NPU tensors on the same device as query.

    PrivateUse1 dispatch does not unify input devices, so mixed CPU/NPU or different NPUs would
    otherwise pass host checks and hand foreign raw pointers to the kernel.
    """

    def _base(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> Tuple[torch.Tensor, ...]:
        b, n, s, d = shape_config.shape_4d()
        dev = verification_config.device
        torch.manual_seed(0)
        grad = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        q = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        k = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        v = torch.randn((b, n, s, d), dtype=torch.bfloat16, device=dev)
        kv_state = torch.empty((0, 0, 0, 0, 0), dtype=torch.float32, device=dev)
        slope = build_slope_tensor(n).float().to(dev)
        return grad, q, k, v, slope, kv_state

    def test_rejects_query_on_cpu(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> None:
        grad, q, k, v, slope, kv_state = self._base(shape_config, verification_config)
        q = q.cpu()
        with pytest.raises(RuntimeError, match="NPU"):
            lightning_attn_backward(grad, q, k, v, slope, kv_state)

    def test_rejects_cross_device_grad(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> None:
        grad, q, k, v, slope, kv_state = self._base(shape_config, verification_config)
        grad = grad.cpu()
        with pytest.raises(RuntimeError, match="same device"):
            lightning_attn_backward(grad, q, k, v, slope, kv_state)

    def test_rejects_different_npus(
        self, shape_config: ShapeConfig, verification_config: VerificationConfig
    ) -> None:
        if torch.npu.device_count() < 2:
            pytest.skip("requires at least two NPUs")
        grad, q, k, v, slope, kv_state = self._base(shape_config, verification_config)
        dev = verification_config.device
        other = torch.device(f"npu:{(dev.index + 1) % torch.npu.device_count()}")
        k = k.to(other)
        with pytest.raises(RuntimeError, match="same device"):
            lightning_attn_backward(grad, q, k, v, slope, kv_state)


class TestBackwardMetaValidation:
    """Meta dispatch must validate rank before touching dim 3.

    The op schema only constrains the argument type, not its rank. Reading q.sizes()[3] on a
    rank-3 Meta tensor would be an out-of-bounds access, so the Meta kernel must reject it with
    the same clear error as the device path instead of crashing.
    """

    def test_rejects_3d_meta_input(self) -> None:
        batch, seq_len, hidden = 2, 16, 64
        grad = torch.empty(
            (batch, seq_len, hidden), dtype=torch.bfloat16, device="meta"
        )
        q = torch.empty((batch, seq_len, hidden), dtype=torch.bfloat16, device="meta")
        k = torch.empty((batch, seq_len, hidden), dtype=torch.bfloat16, device="meta")
        v = torch.empty((batch, seq_len, hidden), dtype=torch.bfloat16, device="meta")
        slope = torch.empty((2,), dtype=torch.float32, device="meta")
        kv_state = torch.empty((0, 0, 0, 0, 0), dtype=torch.float32, device="meta")
        with pytest.raises(RuntimeError, match="4D"):
            lightning_attn_backward(grad, q, k, v, slope, kv_state)
