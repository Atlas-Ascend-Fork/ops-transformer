# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Chunk-local backward orchestration and shared WY/inverse matrix contractions."""

from __future__ import annotations
from cannbotdsl import (
    Constexpr,
    MemLoc,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
    range_constexpr,
)
from cannbotdsl.lang.control_flow import range as drange
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    update_mask,
    vadd,
    vcast,
    vdeinterleave,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vload_unpack,
    vmem_bar,
    vmul,
    vreduce_sum,
    vreinterpret,
    vstore,
    vstore_first,
    vstore_pack,
    vstore_strided,
    vsub,
)
from cannbotdsl.ops.sync import vec_sync_all
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

if __package__:
    from .flash_kda_grad_state import _cast_reverse_state_nz
    from .flash_kda_grad_causal import (
        CausalOperandVector,
        CausalResultVector,
        DirectCausalDeltaVector,
        InverseMaskVector,
    )
    from .flash_kda_grad_outputs import (
        BaseGradientVector,
        BetaCombineVector,
        ChunkGradientVector,
        ValueBetaEpilogueVector,
        _accumulate_gate_bins,
    )
    from .flash_kda_grad_buffer import (
        ChunkWorkspace,
        CHUNK_SIZE,
        KEY_DIM,
        LANES,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        _FixedScratchSlot,
        _MatrixSlotView,
        _cube_ring,
        _finish_aligned_chunk_handoff,
        _full_token_tile,
        _split_bf16_odd,
        _sync_cube_vector_handoff,
        _sync_completed_cube_epilogue,
    )
    from . import flash_kda_grad_metadata as _metadata
else:
    from flash_kda_grad_state import _cast_reverse_state_nz
    from flash_kda_grad_causal import (
        CausalOperandVector,
        CausalResultVector,
        DirectCausalDeltaVector,
        InverseMaskVector,
    )
    from flash_kda_grad_outputs import (
        BaseGradientVector,
        BetaCombineVector,
        ChunkGradientVector,
        ValueBetaEpilogueVector,
        _accumulate_gate_bins,
    )
    from flash_kda_grad_buffer import (
        ChunkWorkspace,
        CHUNK_SIZE,
        KEY_DIM,
        LANES,
        SUPPORTED_HEAD_DIM,
        VALUE_DIM,
        _FixedScratchSlot,
        _MatrixSlotView,
        _cube_ring,
        _finish_aligned_chunk_handoff,
        _full_token_tile,
        _split_bf16_odd,
        _sync_cube_vector_handoff,
        _sync_completed_cube_epilogue,
    )
    import flash_kda_grad_metadata as _metadata


class ChunkBackward:
    """Run the dependent WY inverse and local-gradient stages per chunk."""

    def __init__(
        self,
        fuse_base=False,
        resident_dr=None,
        resident_dw=None,
        adjacent_decay=False,
        cube_causal=False,
        bounded_decay=0,
        prefetch_base_inputs=False,
        staged_centered=False,
        resident_beta=False,
        panel_scratch=None,
        resident_dkg=None,
        keep_key=False,
        stage_norm=False,
        staged=False,
    ):
        self.vector = ChunkGradientVector(
            batch_rows=True,
            fuse_base=fuse_base,
            resident_dr=resident_dr,
            resident_dw=resident_dw,
            cube_operands=cube_causal,
            prefetch_norm=keep_key and stage_norm,
        )
        self.cube_causal = cube_causal
        self.resident_beta = resident_beta and not cube_causal
        if self.resident_beta:
            # The two panel slots are outputs of causal. Keep the activation
            # separate from both until the final beta epilogue.
            self.vector.beta_values = _FixedScratchSlot(self.vector.beta_tile)
        self.vector.cache_causal_inputs = cube_causal
        if cube_causal:
            self.inverse_mask = InverseMaskVector(self.vector)
            self.causal_operands = CausalOperandVector(False, self.vector)
            # Only the operand builder reads the cached input panels.
            self.vector.cache_causal_inputs = False
            self.causal_result = CausalResultVector(False, self.vector)
        self.wy_operands = WyOperandVector(self.vector, prefetch_base_inputs)
        self.value_beta = ValueBetaEpilogueVector(self.vector)
        self.wy_result = WyResultVector(
            self.vector, self.value_beta, prefetch_base_inputs
        )
        self.base_gradient = BaseGradientVector(
            self.vector, prefetch_base_inputs, resident_dkg
        )
        self.beta_combine = BetaCombineVector(self.vector)
        self.direct_delta = DirectCausalDeltaVector(
            self.vector,
            adjacent_decay,
            bounded_decay,
            prefetch_qk=staged_centered,
            pipeline_centered=staged_centered,
            panel_scratch=panel_scratch,
            keep_key=keep_key,
            staged=staged,
        )
        dw_l1 = self.direct_delta.panel.wy_dw if prefetch_base_inputs else None
        self.matmul = ChunkGradientMatmul(self.vector.causal_l1, dw_l1)

    @jit
    def _process_single_aiv_cube_causal(
        self,
        gm_query,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower_unmasked,
        gm_cube_q,
        gm_cube_k,
        gm_cube_beta,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        scale,
        chunk,
        valid_rows,
    ):
        for row_half in range_constexpr(0, 2):
            self.inverse_mask.process_chunk(
                gm_d_lower_unmasked, None, chunk, valid_rows, row_half
            )
            self.vector.load_causal_cache(gm_query, gm_keys, gm_gamma, chunk, row_half)
            self.causal_operands.process_chunk_pair(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                None,  # lower coefficients are already in UB
                None,
                None,
                None,  # high operands in L1
                None,
                None,
                None,  # low operands in L1
                None,
                None,
                None,  # coefficient matrices in L1
                scale,
                chunk,
                valid_rows,
                0,
                CHUNK_SIZE,
                row_half=row_half,
            )
            vec_sync_all()
        _sync_cube_vector_handoff(1, reset_sync_id=True)

        # The fused base epilogue leaves the base Q/K scratch unused. Stage
        # whole Cube products there and consume each half using the same UB.
        shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        self.matmul.compute_causal(
            None,
            None,
            None,
            None,
            None,
            None,
            tile_slice(gm_cube_q, shape, (chunk, 0)),
            None,
            tile_slice(gm_cube_k, shape, (chunk, 0)),
            None,
            tile_slice(gm_cube_beta, shape, (chunk, 0)),
            None,
            None,
            None,
        )
        _sync_cube_vector_handoff(2, reset_sync_id=True)

        for row_half in range_constexpr(0, 2):
            self.causal_result.publish_cube_half(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_cube_q,
                gm_cube_k,
                gm_cube_beta,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                chunk,
                valid_rows,
                row_half,
            )
            vec_sync_all()

    @jit
    def process_chunk(
        self,
        gm_inverse,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_beta_v,
        gm_d_beta_k,
        gm_d_beta_wy,
        gm_d_lower_unmasked,
        gm_qg,
        gm_kg,
        gm_d_qg,
        gm_d_kg,
        gm_d_gate_last,
        gm_d_query_base,
        gm_d_key_base,
        gm_d_gate_base,
        gm_query,
        gm_d_Aqk,
        gm_d_beta_matrix,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        gm_d_value,
        gm_d_beta,
        scale: dtypes.float32,
        fused_beta: dtypes.int64,
        inverse_factor: dtypes.float32,
        chunk,
        valid_rows,
        diagonal_ready,
        wy_d_v_new,
        wy_d_w,
        prepared_dr=None,
        wy_ready: dtypes.int64 = 0,
        retain_qk_base: dtypes.int64 = 0,
        reuse_wy_for_qk: Constexpr[bool] = False,
        fused_gate: dtypes.int64 = 0,
        retained_query=None,
        retained_key=None,
        raw_input=None,
        wy_sources=None,
        saved_lambda=None,
        staged: Constexpr[bool] = False,
        beta_diagonal=None,
        direct_outputs: dtypes.int64 = 0,
        use_l2norm: dtypes.int64 = 0,
        prescaled_a: Constexpr[bool] = False,
        packed_wy: Constexpr[bool] = False,
        clip_wy: Constexpr[bool] = False,
        packed_output: Constexpr[bool] = False,
    ):
        raw_ready = dtypes.int64(0)
        # These two contractions consume only prepared StageTwo gradients
        # and Akk. They can execute while AIV constructs weighted V/K.
        inverse = tile_slice(gm_inverse, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0))
        dr_operand = prepared_dr
        if const_expr(prepared_dr is None):
            dr_operand = tile_slice(
                gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)
            )
        dw_operand = tile_slice(
            gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)
        )
        # Only the resident path has a free causal result slot and L1
        # coefficient storage during the WY inverse products.
        resident_wy_inputs = reuse_wy_for_qk and self.base_gradient.prefetch
        prefetched_dw = dw_operand
        reuse_lower = (
            resident_wy_inputs and self.resident_beta and wy_sources is not None
        )
        reuse_wy = reuse_lower and not staged
        early_lambda = reuse_wy and saved_lambda is not None
        # A full saved-state tile can reuse the diagonal of lambda @ R.T.
        # The sigmoid derivative cancels beta in the denominator. Keep the
        # original reduction for tails, grouped heads and other activations.
        cube_beta = dtypes.int64(0)
        if const_expr(reuse_lower and beta_diagonal is not None):
            if diagonal_ready and retain_qk_base and use_l2norm and fused_beta:
                if self.direct_delta.bounded_decay and inverse_factor == 1.0:
                    cube_beta = dtypes.int64(1)
        lambda_l1 = None
        if const_expr(reuse_lower and not early_lambda):
            # Late lambda also supports staged schedules retaining explicit dW.
            lambda_l1 = self.matmul.pair_left_l1.next_write()
        if const_expr(reuse_wy):
            prefetched_dw = None
        elif const_expr(resident_wy_inputs):
            # The original FP32 dW stays live for the diagonal correction.
            # Its Cube operand can be published while Cube loads dR and Akk.
            self.wy_operands.publish_dw(
                wy_d_w, self.matmul.key_gradient_l1.next_write(), valid_rows
            )
            prefetched_dw = None
        if const_expr(resident_wy_inputs):
            key_product = from_tensor(
                self.direct_delta.panel.result,
                layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            )
            value_product = key_product
        else:
            value_product = tile_slice(
                gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)
            )
            key_product = tile_slice(
                gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)
            )
        split_wy = resident_wy_inputs and self.resident_beta
        if const_expr(not early_lambda and (split_wy or not resident_wy_inputs)):
            cached_inverse, cached_dr = self.matmul.compute_weighted_beta_gradient(
                inverse,
                dr_operand,
                value_product,
                prefetch_dw=prefetched_dw,
                lambda_l1=lambda_l1,
            )
        cached_dkbeta = None
        cached_gamma = None
        cached_key = None
        cached_value = None
        weighted_l1 = None
        if const_expr(resident_wy_inputs):
            cached_dkbeta = self.vector.wy_dkbeta
            if const_expr(self.base_gradient.resident_dkg is not None):
                # Qg/Kg stay in their own 32 KiB through the base epilogue.
                if const_expr(clip_wy) and valid_rows < CHUNK_SIZE:
                    # Load the five resident inputs after the dW publication.
                    # No consumer reads the padded GM staging slots.
                    self.vector.load_wy_tail(
                        gm_values,
                        gm_keys,
                        gm_gamma,
                        gm_qg,
                        gm_kg,
                        chunk,
                        valid_rows,
                        prefetched=packed_wy,
                    )
                    wy_ready = dtypes.int64(1)
                else:
                    self.base_gradient.load_resident_inputs(gm_qg, gm_kg, chunk)
                if const_expr(not reuse_wy):
                    cached_dkbeta = tile_slice(
                        self.vector.value_gradient.next_write(),
                        (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                        (0, 0),
                    )
            cached_gamma = self.vector.wy_gamma
            # Keep V in the first half until dBeta is reduced. Rows 64..127
            # hold K until the subsequent causal unpacking.
            raw = self.vector.value_output.next_write()
            cached_key = tile_slice(raw, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (1, 0))
            cached_value = tile_slice(raw, (CHUNK_SIZE, VALUE_DIM), (0, 0))
            if const_expr(not reuse_lower):
                # The coefficient matrix is unused until the causal handoff.
                # Reuse its two halves and its existing L1 synchronization ID.
                shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
                pool = self.direct_delta.panel.coeff_high
                weighted_l1 = (
                    tile_slice(pool, shape, (0, 0)),
                    tile_slice(pool, shape, (1, 0)),
                )
        self.wy_operands.process_chunk(
            gm_values,
            gm_keys,
            gm_gamma,
            gm_beta,
            gm_weighted_v,
            gm_weighted_k,
            chunk,
            valid_rows=valid_rows,
            cached_gamma=cached_gamma,
            cached_key=cached_key,
            cached_value=cached_value,
            weighted_l1=weighted_l1,
            wy_ready=wy_ready,
            cache_only=reuse_lower,
        )
        resident_inverse = (
            resident_wy_inputs
            and gm_query.dtype == dtypes.bfloat16
            and gm_keys.dtype == dtypes.bfloat16
        )
        if const_expr(resident_inverse):
            # Causal preparation consumes the raw lower product before
            # its column result can overwrite this scratch slot.
            gm_d_lower_unmasked = tile_slice(
                self.direct_delta.panel.result, (CHUNK_SIZE, CHUNK_SIZE), (2, 0)
            )
        wy_beta = None
        panels = None
        activated = None
        wy_dv_out = None
        if const_expr(self.resident_beta):
            wy_dv_out = gm_d_value
            wy_beta = self.vector.beta_gradient_sum
            panels = self.vector.beta_panels
            activated = self.vector.beta_tile
        if const_expr(reuse_wy):
            # Early lambda is already available in both precisions. Otherwise
            # save its FP32 image before K reuses the panel FIXPIPE channel.
            if const_expr(not early_lambda):
                mem_copy(wy_d_w, value_product)
            if cube_beta:
                # dV and the dBeta residual only need the saved operands.
                # The AIV can process them while Cube computes K and dLower.
                self.base_gradient.prepare_private_value(
                    wy_d_v_new, wy_d_w, cached_value, wy_beta, valid_rows
                )
            if const_expr(early_lambda):
                self.matmul.compute_reused_wy(
                    saved_lambda,
                    wy_sources[0],
                    wy_sources[1],
                    key_product,
                    gm_d_lower_unmasked,
                )
            else:
                self.matmul.compute_reused_wy(
                    self.matmul.pair_left_l1.next_read(),
                    wy_sources[0],
                    wy_sources[1],
                    key_product,
                    gm_d_lower_unmasked,
                )
        elif const_expr(split_wy):
            # Consume V before K reuses the same FIXPIPE slot. When
            # weighted operands are elided only one sum per row survives.
            terms = self.vector.beta_panels.view(2 * CHUNK_SIZE)
            if const_expr(beta_diagonal is not None) and cube_beta:
                self.wy_result._beta_residual(
                    value_product, cached_value, wy_d_v_new, wy_beta
                )
            else:
                self.wy_result.accumulate_half(
                    value_product,
                    cached_value,
                    wy_d_v_new,
                    diagonal_ready,
                    terms,
                    fold_pairs=reuse_lower,
                )
            self.value_beta.store_wy_rows(
                gm_d_value,
                value_product,
                chunk,
                0,
                valid_rows,
                CHUNK_SIZE,
                retired_dr=wy_d_v_new,
            )
            cached_inverse, cached_dw = self.matmul.compute_weighted_beta_gradient(
                inverse,
                dw_operand,
                key_product,
                cached_inverse=cached_inverse,
                key_gradient=True,
                use_prefetched_dw=True,
                reuse_inverse_l0a=reuse_lower,
            )
            # Base consumes the original, uncorrected FP32 product. When the
            # lower weight plane is free, write that copy in the K reduction.
            beta_product = key_product
            retained_product = cached_dkbeta
            if const_expr(self.base_gradient.resident_dkg is None):
                mem_copy(cached_dkbeta, key_product)
                beta_product = cached_dkbeta
                retained_product = None
            gm_d_beta_k = cached_dkbeta
            # Keep K consumption in the same specialization as the V terms
            # and product aliases. The runtime branch captures all three.
            shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
            exponential = tile_slice(
                self.vector.value_gradient.next_read(), shape, (1, 0)
            )
            raw_gamma = None
            if const_expr(reuse_lower):
                # No weighted K publication. Form exp(g) once at the
                # first consumer and keep it for the Base epilogue.
                raw_gamma = cached_gamma
            if const_expr(beta_diagonal is not None) and cube_beta:
                self.wy_result._retain_key(
                    beta_product, raw_gamma, retained_product, exponential
                )
            else:
                self.wy_result.accumulate_half(
                    beta_product,
                    cached_key,
                    wy_d_w,
                    diagonal_ready,
                    terms,
                    gate=exponential,
                    result=wy_beta,
                    retain=retained_product,
                    raw_gamma=raw_gamma,
                    fold_pairs=reuse_lower,
                )
        elif const_expr(resident_wy_inputs):
            cached_inverse, cached_dw = self.matmul.compute_weighted_beta_gradient(
                inverse,
                dw_operand,
                key_product,
                key_gradient=True,
                use_prefetched_dw=True,
            )
            mem_copy(cached_dkbeta, key_product)
            gm_d_beta_k = cached_dkbeta
            cached_inverse, cached_dr = self.matmul.compute_weighted_beta_gradient(
                inverse,
                dr_operand,
                value_product,
                cached_inverse=cached_inverse,
            )
            gm_d_beta_v = value_product
        else:
            cached_inverse, cached_dw = self.matmul.compute_weighted_beta_gradient(
                inverse,
                dw_operand,
                key_product,
                cached_inverse=cached_inverse,
                key_gradient=True,
                use_prefetched_dw=True,
            )
            _sync_cube_vector_handoff(0, reset_sync_id=True)
        if const_expr(not split_wy):
            self.wy_result.process_chunk(
                gm_d_beta_v,
                gm_d_beta_k,
                gm_values,
                gm_keys,
                gm_gamma,
                gm_d_beta_wy,
                chunk,
                diagonal_ready,
                wy_d_v_new,
                wy_d_w,
                resident_wy=wy_beta,
                gm_dv_out=wy_dv_out,
                cached_dkbeta=cached_dkbeta,
                cached_key=cached_key,
                cached_value=cached_value,
                valid_rows=valid_rows,
                products_ready=resident_wy_inputs,
            )
        if const_expr(staged and reuse_lower):
            # Keep the FIXPIPE order V -> consume -> K -> consume -> lower.
            # The next causal VF consumes the last tile in the same order
            # as the explicit inverse chain, including on a tail chunk.
            self.matmul.compute_saved_lower(
                self.matmul.pair_left_l1.next_read(), wy_sources[1], gm_d_lower_unmasked
            )
        elif const_expr(not reuse_wy):
            self.matmul.compute_inverse_chain(
                inverse,
                dr_operand,
                dw_operand,
                tile_slice(gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
                tile_slice(gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)),
                tile_slice(gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)),
                cached_inverse=cached_inverse,
                cached_dr=cached_dr,
                cached_dw=cached_dw,
                weighted_l1=weighted_l1,
            )
        if const_expr(not self.vector.fuse_base):
            keep_gate = 0
            if const_expr(resident_inverse):
                keep_gate = fused_gate
            if const_expr(
                resident_wy_inputs and self.base_gradient.resident_dkg is not None
            ):
                # Both resident base producers can keep dGate in UB
                # when the clipped gate epilogue retains the causal pair.
                resident_tail = dtypes.int64(0)
                if const_expr(raw_input is not None):
                    resident_tail = raw_input[3]
                if const_expr(reuse_wy):
                    self.base_gradient.process_adjoint_chunk(
                        wy_d_v_new,
                        wy_d_w,
                        key_product,
                        cached_value,
                        cached_key,
                        cached_gamma,
                        gm_d_qg,
                        gm_d_gate_last,
                        gm_d_value,
                        wy_beta,
                        gm_d_gate_base,
                        chunk,
                        valid_rows,
                        keep_gate,
                        diagonal_ready,
                        cube_beta,
                        keep_tail=resident_tail,
                        packed_output=packed_output,
                    )
                else:
                    # The WY diagonal has finished reading dR and dW. They now
                    # hold dQBase/dKBase, including the padded part of short tiles.
                    self.base_gradient.process_resident_chunk(
                        gm_qg,
                        gm_kg,
                        gm_d_qg,
                        gm_d_gate_last,
                        wy_d_v_new,
                        wy_d_w,
                        gm_d_gate_base,
                        chunk,
                        valid_rows,
                        cached_key,
                        cached_gamma,
                        cached_dkbeta,
                        keep_gate,
                        keep_tail=resident_tail,
                    )
                if not retain_qk_base:
                    shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
                    mem_copy(tile_slice(gm_d_query_base, shape, (chunk, 0)), wy_d_v_new)
                    mem_copy(tile_slice(gm_d_key_base, shape, (chunk, 0)), wy_d_w)
            else:
                emit_gm_base = 1
                if const_expr(reuse_wy_for_qk):
                    if retain_qk_base:
                        # The WY residual correction has consumed both FP32 inputs.
                        # Keep the base panels in those same slots until Q/K writeback.
                        self.base_gradient.process_chunk(
                            gm_keys,
                            gm_qg,
                            gm_kg,
                            gm_gamma,
                            gm_beta,
                            gm_d_beta_k,
                            gm_d_qg,
                            gm_d_kg,
                            gm_d_gate_last,
                            wy_d_v_new,
                            wy_d_w,
                            gm_d_gate_base,
                            chunk,
                            valid_rows,
                            resident_base=True,
                            cached_dkbeta=cached_dkbeta,
                            cached_gamma=cached_gamma,
                            cached_key=cached_key,
                            keep_gate=keep_gate,
                        )
                        emit_gm_base = 0
                if emit_gm_base:
                    self.base_gradient.process_chunk(
                        gm_keys,
                        gm_qg,
                        gm_kg,
                        gm_gamma,
                        gm_beta,
                        gm_d_beta_k,
                        gm_d_qg,
                        gm_d_kg,
                        gm_d_gate_last,
                        gm_d_query_base,
                        gm_d_key_base,
                        gm_d_gate_base,
                        chunk,
                        valid_rows,
                        cached_dkbeta=cached_dkbeta,
                        cached_gamma=cached_gamma,
                        cached_key=cached_key,
                        keep_gate=keep_gate,
                    )
        # The first feature consumes the whole inverse result through the
        # same FIXPIPE channel. Its release also guards subsequent reuse.
        if const_expr(not resident_inverse):
            _sync_cube_vector_handoff(1, reset_sync_id=True)
        if const_expr(self.cube_causal):
            self._process_single_aiv_cube_causal(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower_unmasked,
                gm_d_query_base,
                gm_d_key_base,
                gm_d_beta_matrix,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                scale,
                chunk,
                valid_rows,
            )
            self.value_beta.process_chunk(
                gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows
            )
            _sync_cube_vector_handoff(3, reset_sync_id=True)
        else:
            # Cube completion is already published. Mask and round coefficients
            # at their consumer instead of writing an intermediate through GM.
            raw_ready = self.direct_delta.process_chunk(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower_unmasked,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                gm_d_beta_matrix,
                scale,
                chunk,
                valid_rows,
                panels=panels,
                cached_key=cached_key,
                fused_gate=fused_gate,
                retain_qk_pair=retain_qk_base,
                retained_query=retained_query,
                retained_key=retained_key,
                raw_input=raw_input,
                beta_diagonal=beta_diagonal,
                cube_beta=cube_beta,
                prescaled_a=prescaled_a,
            )
            if const_expr(not self.resident_beta):
                self.value_beta.process_chunk(
                    gm_beta,
                    gm_d_beta_v,
                    gm_d_value,
                    chunk,
                    valid_rows,
                    cached_beta=activated,
                )
                # Only this path issues value/beta stores after the
                # causal drain. Resident WY already wrote both halves.
                _sync_completed_cube_epilogue(3, reset_sync_id=True)
        # Apply the residual to the raw Cube diagonal, or merge the two
        # original beta branches. Both paths round only at writeback.
        self.beta_combine.process_chunk_single_pair(
            gm_beta,
            gm_d_beta_wy,
            gm_d_beta_pair,
            gm_d_beta,
            chunk,
            valid_rows,
            fused_beta,
            inverse_factor,
            panels=panels,
            cached_beta=activated,
            beta_diagonal=beta_diagonal,
            cube_beta=cube_beta,
            packed_output=packed_output,
        )
        if const_expr(self.cube_causal):
            _sync_cube_vector_handoff(0, reset_sync_id=True)
        elif const_expr(not early_lambda) or not (
            cube_beta and raw_ready and direct_outputs
        ):
            # Scratch destinations can be read back in the same chunk. With
            # both public stores issued and the raw gate already in UB, dBeta
            # can drain alongside the gate VF until the final chunk handoff.
            _sync_completed_cube_epilogue(0, reset_sync_id=True)
        return raw_ready


@jit
def _finish_full_track_chunk(
    gm_effective_query,
    gm_effective_key,
    gm_value,
    gm_activated_beta,
    gm_Akk,
    gm_saved_qg,
    gm_saved_kg,
    gm_g_cumsum,
    gm_stage_two_d_v_new,
    gm_stage_two_d_w,
    gm_stage_two_d_qg,
    gm_stage_two_d_kg,
    gm_stage_two_d_Aqk,
    gm_stage_two_d_gate_last,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_public_d_value,
    gm_public_d_beta,
    gm_raw_gate,
    gm_A_log,
    gm_dt_bias,
    gm_q_rstd,
    gm_k_rstd,
    gm_public_d_query,
    gm_public_d_key,
    gm_public_d_gate,
    gm_public_dA,
    gm_public_dBias,
    gm_inverse,
    gm_values,
    gm_keys,
    gm_gamma,
    gm_beta,
    gm_d_v_new_low,
    gm_d_w_low,
    gm_weighted_v,
    gm_weighted_k,
    gm_d_beta_v,
    gm_d_beta_k,
    gm_d_beta_wy,
    gm_d_lower_unmasked,
    gm_qg,
    gm_kg,
    gm_d_qg,
    gm_d_kg,
    gm_d_gate_last,
    gm_d_query_base,
    gm_d_key_base,
    gm_d_gate_base,
    gm_query,
    gm_d_Aqk,
    gm_d_beta_matrix,
    gm_d_query_pair,
    gm_d_key_pair,
    gm_d_gate_pair,
    gm_d_beta_pair,
    gm_d_value,
    gm_d_beta,
    scale: dtypes.float32,
    fused_beta: dtypes.int64,
    inverse_factor: dtypes.float32,
    has_bias: dtypes.int64,
    use_l2norm: dtypes.int64,
    lower_bound: dtypes.float32,
    beta_fp32: Constexpr[bool],
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    aligned_only: Constexpr[bool],
    cube_causal: Constexpr[bool],
    resident_dqg=None,
    resident_dr=None,
    resident_dw=None,
    task_context=None,
    cached_dr_low=None,
):
    gm_inverse = tile_slice(gm_inverse, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0))
    gm_values = tile_slice(
        gm_values, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_keys = tile_slice(
        gm_keys, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_gamma = tile_slice(
        gm_gamma, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_beta = tile_slice(gm_beta, (CHUNK_SIZE,), (get_block_idx(),))
    gm_d_v_new_low = tile_slice(
        gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_w_low = tile_slice(
        gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_weighted_v = tile_slice(
        gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_weighted_k = tile_slice(
        gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta_v = tile_slice(
        gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta_k = tile_slice(
        gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta_wy = tile_slice(gm_d_beta_wy, (CHUNK_SIZE,), (get_block_idx(),))
    gm_d_lower_unmasked = tile_slice(
        gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0)
    )
    gm_qg = tile_slice(gm_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0))
    gm_kg = tile_slice(gm_kg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0))
    gm_d_qg = tile_slice(
        gm_d_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_kg = tile_slice(
        gm_d_kg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_gate_last = tile_slice(
        gm_d_gate_last, (1, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_query_base = tile_slice(
        gm_d_query_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_key_base = tile_slice(
        gm_d_key_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_gate_base = tile_slice(
        gm_d_gate_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_query = tile_slice(
        gm_query, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_Aqk = tile_slice(gm_d_Aqk, (CHUNK_SIZE, CHUNK_SIZE), (get_block_idx(), 0))
    gm_d_beta_matrix = tile_slice(
        gm_d_beta_matrix, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_query_pair = tile_slice(
        gm_d_query_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_key_pair = tile_slice(
        gm_d_key_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_gate_pair = tile_slice(
        gm_d_gate_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
    )
    gm_d_beta_pair = tile_slice(gm_d_beta_pair, (CHUNK_SIZE,), (get_block_idx(),))
    gm_d_beta = tile_slice(gm_d_beta, (CHUNK_SIZE,), (get_block_idx(),))
    # The fused epilogue is specialized for aligned-only inputs. Keep the
    # mixed kernel unchanged to avoid regressions on short tail workloads.
    process = ChunkBackward(
        fuse_base=True,
        # Every call here has 64 valid rows and a built-in bounded gate.
        # A6 needs masked *state workspace* even for full rows; that does
        # not invalidate the relative-gate recurrence in this epilogue.
        adjacent_decay=True,
        cube_causal=cube_causal,
    )
    vector = process.vector
    task = selected_task
    if const_expr(task_context is None):
        context = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
    else:
        context = task_context
    (
        seq_idx,
        compact_token_start,
        first_chunk,
        task_chunks,
        seq_len,
        value_head,
        flat_chunk_start,
    ) = context
    raw_batch = 0
    raw_token_start = compact_token_start
    if padded_layout:
        raw_batch = seq_idx
        raw_token_start = 0
    qk_head = value_head
    query_source = gm_effective_query[raw_batch, qk_head, None, None]
    key_source = gm_effective_key[raw_batch, qk_head, None, None]
    value_source = gm_value[raw_batch, value_head, None, None]
    qg_source = gm_saved_qg[raw_batch, value_head, None, None]
    kg_source = gm_saved_kg[raw_batch, value_head, None, None]
    gamma_source = gm_g_cumsum[raw_batch, value_head, None, None]
    d_v_new_source = gm_stage_two_d_v_new[0, 0, None, None]
    d_w_source = gm_stage_two_d_w[0, 0, None, None]
    d_qg_source = gm_stage_two_d_qg[0, 0, None, None]
    d_kg_source = gm_stage_two_d_kg[0, 0, None, None]
    d_gate_last_source = gm_stage_two_d_gate_last[0, 0, None, None]
    beta_source = gm_activated_beta[raw_batch, value_head, None, None]
    value_destination = gm_public_d_value[raw_batch, value_head, None, None]
    beta_destination = gm_public_d_beta[raw_batch, value_head, None, 0]
    raw_gate_source = gm_raw_gate[raw_batch, value_head, None, None]
    gate_destination = gm_public_d_gate[raw_batch, value_head, None, None]
    vector.begin_gate_task()
    # All scratch tensors above are already sliced to this core's slot.
    chunk = selected_chunk
    scratch_chunk = dtypes.int64(0)
    # The caller selected a complete chunk; later or earlier chunks may be masked.
    valid_rows = CHUNK_SIZE
    raw_row_start = raw_token_start + chunk * CHUNK_SIZE
    compact_row_start = get_block_idx() * CHUNK_SIZE
    inverse_batch = dtypes.int64(raw_batch)
    inverse_row_start = raw_row_start
    inverse_source = gm_Akk[inverse_batch, value_head, None, None]
    d_Aqk_source = gm_stage_two_d_Aqk[get_block_idx(), 0, None, None]
    gm_query = _full_token_tile(query_source, raw_row_start, KEY_DIM)
    gm_keys = _full_token_tile(key_source, raw_row_start, KEY_DIM)
    gm_values = _full_token_tile(value_source, raw_row_start, VALUE_DIM)
    gm_gamma = _full_token_tile(gamma_source, raw_row_start, KEY_DIM)
    gm_d_qg = _full_token_tile(d_qg_source, compact_row_start, KEY_DIM)
    gm_d_kg = _full_token_tile(d_kg_source, compact_row_start, KEY_DIM)
    gm_d_Aqk = _full_token_tile(d_Aqk_source, 0, CHUNK_SIZE)
    # This track only ever receives a complete chunk, so the saved caches are
    # fully defined and the original-stride view stays valid here. Tails are
    # handled by _finish_masked_track_chunk, which masks undefined columns.
    gm_inverse = _full_token_tile(inverse_source, inverse_row_start, CHUNK_SIZE)
    gm_qg = _full_token_tile(qg_source, raw_row_start, KEY_DIM)
    gm_kg = _full_token_tile(kg_source, raw_row_start, KEY_DIM)
    gm_d_value = _full_token_tile(value_destination, raw_row_start, VALUE_DIM)
    if beta_destination.physical_layout.stride[-2] == 1:
        gm_d_beta = tile_slice(
            beta_destination.view(beta_destination.shape[-2])[
                raw_row_start : raw_row_start + CHUNK_SIZE,
            ],
            (CHUNK_SIZE,),
            (0,),
        )
    vector.load_fp32_row(
        d_gate_last_source,
        get_block_idx(),
        gm_d_gate_last,
        scratch_chunk,
        True,
        SUPPORTED_HEAD_DIM,
        6,
    )
    prepared_dr = None
    if const_expr(cached_dr_low is not None):
        # The state step already rounded this operand. The WY diagonal
        # still uses the unrounded FP32 pair, including the second half.
        if const_expr(resident_dr is not None):
            prepared_dr = cached_dr_low
        else:
            prepared_dr = tile_slice(
                cached_dr_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (get_block_idx(), 0)
            )
    for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
        half_start = row_half * (CHUNK_SIZE // 2)
        if const_expr(cached_dr_low is None):
            vector.load_full_chunk_rows(
                d_v_new_source,
                compact_row_start + half_start,
                gm_d_v_new_low,
                half_start,
                SUPPORTED_HEAD_DIM,
                True,
                resident=resident_dr,
            )
        dw_half = resident_dw
        if const_expr(resident_dw is not None):
            dw_half = tile_slice(
                resident_dw, (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM), (row_half, 0)
            )
        vector.load_full_chunk_rows(
            d_w_source,
            compact_row_start + half_start,
            gm_d_w_low,
            half_start,
            SUPPORTED_HEAD_DIM,
            True,
            resident=dw_half,
        )
    diagonal_ready = 1
    if beta_source.physical_layout.stride[-2] == 1:
        vector.load_contiguous_beta_chunk(
            beta_source, raw_row_start, gm_beta, scratch_chunk
        )
    else:
        vector.load_strided_beta_chunk(
            beta_source, raw_row_start, gm_beta, scratch_chunk
        )
    _sync_cube_vector_handoff(0)
    if const_expr(resident_dr is not None):
        wy_dr = resident_dr
        wy_dw = resident_dw
    else:
        wy_dr = _full_token_tile(d_v_new_source, compact_row_start, SUPPORTED_HEAD_DIM)
        wy_dw = _full_token_tile(d_w_source, compact_row_start, SUPPORTED_HEAD_DIM)
    process.process_chunk(
        gm_inverse,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_beta_v,
        gm_d_beta_k,
        gm_d_beta_wy,
        gm_d_lower_unmasked,
        gm_qg,
        gm_kg,
        gm_d_qg,
        gm_d_kg,
        gm_d_gate_last,
        gm_d_query_base,
        gm_d_key_base,
        gm_d_gate_base,
        gm_query,
        gm_d_Aqk,
        gm_d_beta_matrix,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        gm_d_value,
        gm_d_beta,
        scale,
        fused_beta,
        inverse_factor,
        scratch_chunk,
        valid_rows,
        diagonal_ready,
        wy_dr,
        wy_dw,
        prepared_dr=prepared_dr,
    )
    # Keep one 32-row UB working set. Finish Q/K before reusing it for
    # the second half, and carry the gate terminal prefix across both.
    vector._reset_fused_terminal()
    row_shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
    for row_half in range_constexpr(0, 2):
        dqg_half = None
        if const_expr(resident_dqg is not None):
            dqg_half = tile_slice(resident_dqg, row_shape, (row_half, 0))
        vector.prefetch_fused_base_half(
            gm_qg,
            gm_kg,
            gm_gamma,
            gm_d_beta_k,
            gm_d_kg,
            gm_d_gate_last,
            scratch_chunk,
            row_half,
            gm_dqg=gm_d_qg if resident_dqg is None else None,
        )
        mem_copy(
            vector.batch_fp32[0],
            tile_slice(gm_d_query_pair, row_shape, (row_half, 0)),
        )
        mem_copy(
            vector.batch_fp32[1],
            tile_slice(gm_d_key_pair, row_shape, (row_half, 0)),
        )
        mem_copy(
            vector.batch_fp32[2],
            tile_slice(gm_d_gate_pair, row_shape, (row_half, 0)),
        )
        mem_copy(vector.batch_bf16[0], tile_slice(gm_query, row_shape, (row_half, 0)))
        mem_copy(vector.batch_bf16[1], tile_slice(gm_keys, row_shape, (row_half, 0)))
        vector.fuse_base_chunk(
            gm_keys,
            gm_qg,
            gm_kg,
            gm_gamma,
            gm_d_beta_k,
            gm_d_qg,
            gm_d_kg,
            gm_d_gate_last,
            gm_d_gate_pair,
            scratch_chunk,
            row_half=row_half,
            resident_dqg=dqg_half,
        )
        vector.finish_single_head_chunk(
            gm_d_query_base,
            gm_d_query_pair,
            gm_d_key_base,
            gm_d_key_pair,
            gm_effective_query,
            gm_effective_key,
            gm_q_rstd,
            gm_k_rstd,
            gm_public_d_query,
            gm_public_d_key,
            scratch_chunk,
            raw_batch,
            qk_head,
            raw_row_start,
            raw_batch,
            raw_row_start,
            use_l2norm,
            resident_pair=True,
            selected_half=row_half,
        )
    vec_sync_all()
    vector.begin_gate_chunk()
    alog = gm_A_log[value_head]
    for half in range(get_subblock_id(), 2, get_subblock_dim()):
        vector.begin_gate_half()
        vector.gate_full_chunk(
            gm_d_gate_base,
            gm_d_gate_pair,
            raw_gate_source,
            gm_dt_bias,
            gate_destination,
            scratch_chunk,
            raw_row_start,
            half,
            value_head,
            alog,
            has_bias,
            False,
            lower_bound,
        )
        vector.accumulate_gate_chunk(half)
    if beta_destination.physical_layout.stride[-2] != 1:
        vector.store_beta_window(
            gm_d_beta, scratch_chunk, beta_destination, raw_row_start, valid_rows
        )

    vector.finish_gate_task_atomic(gm_public_dA, gm_public_dBias, value_head, has_bias)

    if padded_layout and selected_chunk == 0:
        vector.zero_task_padding(
            gm_public_d_value,
            gm_public_d_beta,
            gm_public_d_gate,
            gm_public_d_query,
            gm_public_d_key,
            seq_idx,
            value_head,
            1,
            seq_len,
        )
    if const_expr(aligned_only):
        # process_chunk has retired the Cube consumers. Notify Cube when the
        # vector epilogues finish, before it reuses the shared UB storage.
        _finish_aligned_chunk_handoff()
    else:
        _sync_cube_vector_handoff(1)


@jit
def _select_chunk_input(
    source, staged, source_row, chunk, width: Constexpr[int], direct
):
    """Select complete original GM rows or the existing padded staging tile."""
    selected = tile_slice(staged, (CHUNK_SIZE, width), (chunk, 0))
    if const_expr(source.dtype == staged.dtype):
        if direct:
            selected = _full_token_tile(source, source_row, width)
    return selected


@jit
def _finish_masked_track_chunk(
    gm_effective_query,
    gm_effective_key,
    gm_value,
    gm_activated_beta,
    gm_Akk,
    gm_saved_qg,
    gm_saved_kg,
    gm_g_cumsum,
    gm_stage_two_d_v_new,
    gm_stage_two_d_w,
    gm_stage_two_d_qg,
    gm_stage_two_d_kg,
    gm_stage_two_d_Aqk,
    gm_stage_two_d_gate_last,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_public_d_value,
    gm_public_d_beta,
    gm_raw_gate,
    gm_A_log,
    gm_dt_bias,
    gm_q_rstd,
    gm_k_rstd,
    gm_public_d_query,
    gm_public_d_key,
    gm_public_d_gate,
    gm_public_dA,
    gm_public_dBias,
    gm_inverse,
    gm_values,
    gm_keys,
    gm_gamma,
    gm_beta,
    gm_d_v_new_low,
    gm_d_w_low,
    gm_weighted_v,
    gm_weighted_k,
    gm_d_beta_v,
    gm_d_beta_k,
    gm_d_beta_wy,
    gm_d_lower_unmasked,
    gm_qg,
    gm_kg,
    gm_d_qg,
    gm_d_kg,
    gm_d_gate_last,
    gm_d_query_base,
    gm_d_key_base,
    gm_d_gate_base,
    gm_query,
    gm_d_Aqk,
    gm_d_beta_matrix,
    gm_d_query_pair,
    gm_d_key_pair,
    gm_d_gate_pair,
    gm_d_beta_pair,
    gm_d_value,
    gm_d_beta,
    scale: dtypes.float32,
    fused_beta: dtypes.int64,
    inverse_factor: dtypes.float32,
    heads_per_key_head: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    use_l2norm: dtypes.int64,
    softplus: dtypes.int64,
    lower_bound: dtypes.float32,
    beta_fp32: Constexpr[bool],
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    resident_dqg=None,
    resident_dr=None,
    resident_dw=None,
    task_context=None,
    cached_dr_low=None,
    gate_bins=None,
    gate_bias=None,
    group_alog: dtypes.float32 = 0.0,
    use_gate_bins=0,
    publish_gate_bins=0,
    staged_slot=None,
    resident_dkg=None,
    resident_aux=None,
    wy_ready: dtypes.int64 = 0,
    following=None,
    gate_writer=None,
    carry_source=None,
    qterm_sources=None,
    wy_sources=None,
    saved_lambda=None,
    segmented_scan: Constexpr[bool] = False,
    packed_track: Constexpr[bool] = False,
    project_with_gate: Constexpr[bool] = False,
    prescaled_a: Constexpr[bool] = False,
):
    next_ready = dtypes.int64(0)
    # Both schedules may bind four 64-row gradient slots. The
    # schedule controls GM indices independently of local panel ownership.
    resident_pipeline = (
        resident_dqg is not None and resident_dr is not None and resident_dw is not None
    )
    direct_bins = None
    bins_added = dtypes.int64(0)
    if const_expr(
        resident_pipeline and gate_bins is not None and gate_bias is not None
    ):
        direct_bins = gate_bins
    # Saved private chunks can use the same independent rstd channel
    # as staged chunks. The scale loads do not touch the carry or dG.
    early_scales = staged or wy_sources is not None
    process = ChunkBackward(
        bounded_decay=fused_gate * (1 - softplus),
        prefetch_base_inputs=resident_pipeline,
        staged_centered=resident_pipeline,
        resident_beta=resident_pipeline,
        panel_scratch=resident_dqg,
        resident_dkg=resident_dkg,
        stage_norm=early_scales,
        staged=staged,
        keep_key=(
            resident_pipeline
            and resident_aux is not None
            and gm_effective_query.dtype == dtypes.bfloat16
            and gm_effective_key.dtype == dtypes.bfloat16
        ),
    )
    vector = process.vector
    block_idx = get_block_idx()
    task = selected_task
    if const_expr(task_context is None):
        context = _metadata._task_info(gm_task_metadata, gm_sequence_lengths, task)
    else:
        context = task_context
    gradient_slot = get_block_idx()
    if const_expr(staged_slot is not None):
        gradient_slot = staged_slot
    elif const_expr(staged):
        gradient_slot = context[6] + task + selected_chunk
    (
        seq_idx,
        compact_token_start,
        first_chunk,
        chunks,
        seq_len,
        value_head,
        flat_chunk_start,
    ) = context
    raw_batch = 0
    raw_token_start = compact_token_start
    if padded_layout:
        raw_batch = seq_idx
        raw_token_start = 0
    qk_head = value_head // heads_per_key_head
    query_source = gm_effective_query[raw_batch, qk_head, None, None]
    key_source = gm_effective_key[raw_batch, qk_head, None, None]
    value_source = gm_value[raw_batch, value_head, None, None]
    qg_source = gm_saved_qg[raw_batch, value_head, None, None]
    kg_source = gm_saved_kg[raw_batch, value_head, None, None]
    gamma_source = gm_g_cumsum[raw_batch, value_head, None, None]
    if const_expr(resident_dr is not None):
        d_v_new_source = from_tensor(
            resident_dr, layout=make_layout((1, 1, CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )
    else:
        d_v_new_source = gm_stage_two_d_v_new[0, 0, None, None]
    if const_expr(resident_dw is not None):
        d_w_source = from_tensor(
            resident_dw, layout=make_layout((1, 1, CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )
    else:
        d_w_source = gm_stage_two_d_w[0, 0, None, None]
    if const_expr(resident_dqg is not None):
        d_qg_source = from_tensor(
            resident_dqg, layout=make_layout((1, 1, CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )
    else:
        d_qg_source = gm_stage_two_d_qg[0, 0, None, None]
    d_kg_source = gm_stage_two_d_kg[0, 0, None, None]
    d_gate_last_source = gm_stage_two_d_gate_last[0, 0, None, None]
    beta_source = gm_activated_beta[raw_batch, value_head, None, None]
    value_destination = gm_public_d_value[raw_batch, value_head, None, None]
    beta_destination = gm_public_d_beta[raw_batch, value_head, None, 0]
    raw_gate_source = gm_raw_gate[raw_batch, value_head, None, None]
    gate_destination = gm_public_d_gate[raw_batch, value_head, None, None]
    chunk = selected_chunk
    if gm_inverse.shape[0] > 0:
        if chunk < chunks:
            # Preserve this head's contributions until the group is complete.
            scratch_chunk = (
                block_idx * heads_per_key_head + value_head % heads_per_key_head
            )
            if const_expr(segmented_scan):
                # Uniform saved-state segments only dispatch full, contiguous chunks.
                valid_rows = CHUNK_SIZE
            else:
                valid_rows = seq_len - chunk * CHUNK_SIZE
                if valid_rows > CHUNK_SIZE:
                    valid_rows = CHUNK_SIZE
            raw_row_start = raw_token_start + chunk * CHUNK_SIZE
            compact_row_start = block_idx * CHUNK_SIZE
            value_row = gradient_slot * CHUNK_SIZE
            weight_row = compact_row_start
            query_row = compact_row_start
            if const_expr(resident_dr is not None):
                value_row = 0
            if const_expr(resident_dw is not None):
                weight_row = 0
            if const_expr(resident_dqg is not None):
                query_row = 0
            inverse_batch = dtypes.int64(raw_batch)
            inverse_row_start = raw_row_start
            inverse_source = gm_Akk[inverse_batch, value_head, None, None]
            d_Aqk_source = gm_stage_two_d_Aqk[block_idx, 0, None, None]
            direct_inputs = 0
            if const_expr(
                query_source.dtype == gm_query.dtype
                and key_source.dtype == gm_keys.dtype
                and value_source.dtype == gm_values.dtype
                and inverse_source.dtype == gm_inverse.dtype
                and qg_source.dtype == gm_qg.dtype
                and kg_source.dtype == gm_kg.dtype
                and gamma_source.dtype == gm_gamma.dtype
            ):
                # In the packed saved specialization the five WY sources
                # and causal query have clipped UB readers, including tails.
                if const_expr(segmented_scan or packed_track):
                    direct_inputs = 1
                else:
                    if (
                        valid_rows == CHUNK_SIZE
                        and query_source.physical_layout.stride[-1] == 1
                        and key_source.physical_layout.stride[-1] == 1
                        and value_source.physical_layout.stride[-1] == 1
                        and inverse_source.physical_layout.stride[-1] == 1
                        and qg_source.physical_layout.stride[-1] == 1
                        and kg_source.physical_layout.stride[-1] == 1
                        and gamma_source.physical_layout.stride[-1] == 1
                    ):
                        direct_inputs = 1
            # V/K/gamma and Qg/Kg have a dedicated UB cache in this
            # schedule. Only the valid prefix needs to cross from GM.
            clip_wy = (
                resident_pipeline
                and resident_dkg is not None
                and wy_sources is not None
                and resident_aux is not None
                and gm_query.dtype == dtypes.bfloat16
                and key_source.dtype == gm_keys.dtype
                and value_source.dtype == gm_values.dtype
                and qg_source.dtype == gm_qg.dtype
                and kg_source.dtype == gm_kg.dtype
                and gamma_source.dtype == gm_gamma.dtype
            )
            direct_wy = direct_inputs
            if const_expr(clip_wy and not packed_track) and valid_rows < CHUNK_SIZE:
                if (
                    key_source.physical_layout.stride[-1] == 1
                    and value_source.physical_layout.stride[-1] == 1
                    and qg_source.physical_layout.stride[-1] == 1
                    and kg_source.physical_layout.stride[-1] == 1
                    and gamma_source.physical_layout.stride[-1] == 1
                ):
                    direct_wy = 1
            # With lambda already in L1 the query is the last reason to
            # round-trip through padded GM. Clip it at the causal UB load.
            if const_expr(
                not packed_track
                and clip_wy
                and saved_lambda is not None
                and cached_dr_low is not None
                and resident_dqg is not None
                and process.direct_delta.normalized_key is not None
                and query_source.dtype == dtypes.bfloat16
                and gm_keys.dtype == dtypes.bfloat16
            ):
                if query_source.physical_layout.stride[-1] == 1:
                    direct_inputs = direct_wy
            # A direct tile already has full GM inputs and, on the resident
            # path, all producer gradients. Keep both half-row loops off
            # that path. Fallback copies still join at the same handoff.
            if direct_inputs == 0:
                for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
                    half_start = row_half * (CHUNK_SIZE // 2)
                    destination_row = scratch_chunk * CHUNK_SIZE + half_start
                    half_rows = max(0, min(CHUNK_SIZE // 2, valid_rows - half_start))
                    # Keep all masked inputs on the same half-tile path.
                    # An empty second half clears its destination without reading GM.
                    vector.load_full_chunk_rows(
                        query_source,
                        raw_row_start + half_start,
                        gm_query,
                        destination_row,
                        SUPPORTED_HEAD_DIM,
                        valid_rows=half_rows,
                    )
                    if not direct_wy:
                        vector.load_full_chunk_rows(
                            key_source,
                            raw_row_start + half_start,
                            gm_keys,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=half_rows,
                        )
                        vector.load_full_chunk_rows(
                            value_source,
                            raw_row_start + half_start,
                            gm_values,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=half_rows,
                        )
                    if const_expr(saved_lambda is None):
                        vector.load_full_chunk_rows(
                            inverse_source,
                            inverse_row_start + half_start,
                            gm_inverse,
                            destination_row,
                            CHUNK_SIZE,
                            valid_rows=half_rows,
                            column_limit=valid_rows,
                        )
                    if not direct_wy:
                        vector.load_full_chunk_rows(
                            qg_source,
                            raw_row_start + half_start,
                            gm_qg,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=half_rows,
                        )
                        vector.load_full_chunk_rows(
                            kg_source,
                            raw_row_start + half_start,
                            gm_kg,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=half_rows,
                        )
                        vector.load_full_chunk_rows(
                            gamma_source,
                            raw_row_start + half_start,
                            gm_gamma,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=half_rows,
                        )
                    if const_expr(resident_dkg is None):
                        vector.load_full_chunk_rows(
                            d_kg_source,
                            compact_row_start + half_start,
                            gm_d_kg,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=half_rows,
                        )
                    if const_expr(resident_aux is None):
                        vector.load_full_chunk_rows(
                            d_Aqk_source,
                            half_start,
                            gm_d_Aqk,
                            destination_row,
                            CHUNK_SIZE,
                            valid_rows=half_rows,
                        )
            if const_expr(cached_dr_low is None or not resident_pipeline):
                for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
                    half_start = row_half * (CHUNK_SIZE // 2)
                    destination_row = scratch_chunk * CHUNK_SIZE + half_start
                    half_rows = max(0, min(CHUNK_SIZE // 2, valid_rows - half_start))
                    if const_expr(cached_dr_low is None):
                        vector.load_full_chunk_rows(
                            d_v_new_source,
                            value_row + half_start,
                            gm_d_v_new_low,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            True,
                            valid_rows=half_rows,
                        )
                    if const_expr(not resident_pipeline):
                        vector.load_full_chunk_rows(
                            d_w_source,
                            weight_row + half_start,
                            gm_d_w_low,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            True,
                            valid_rows=half_rows,
                        )
                    if const_expr(resident_dqg is None):
                        vector.load_full_chunk_rows(
                            d_qg_source,
                            query_row + half_start,
                            gm_d_qg,
                            destination_row,
                            SUPPORTED_HEAD_DIM,
                            valid_rows=half_rows,
                        )
            diagonal_ready = 0
            if const_expr(vector.correct_wy_diagonal):
                if valid_rows == CHUNK_SIZE:
                    diagonal_ready = 1
            beta_staging = gm_beta
            if const_expr(resident_pipeline):
                beta_staging = None
            if valid_rows == CHUNK_SIZE:
                if beta_source.physical_layout.stride[-2] == 1:
                    vector.load_contiguous_beta_chunk(
                        beta_source, raw_row_start, beta_staging, scratch_chunk
                    )
                else:
                    vector.load_strided_beta_chunk(
                        beta_source, raw_row_start, beta_staging, scratch_chunk
                    )
            else:
                vector.load_beta_window(
                    beta_source, raw_row_start, beta_staging, scratch_chunk, valid_rows
                )
            # Full direct inputs and the low dR operand have already been
            # published at the state boundary. Only staged copies need this
            # additional AIV-to-Cube publication before loading Akk.
            if const_expr(resident_pipeline and cached_dr_low is not None):
                if direct_inputs == 0:
                    _sync_cube_vector_handoff(0, reset_sync_id=True)
            else:
                _sync_cube_vector_handoff(0, reset_sync_id=True)
            prepared_dr = None
            if const_expr(cached_dr_low is not None):
                # The state producer has already published the complete NZ
                # operand. WY still reads the original FP32 diagonal.
                prepared_dr = cached_dr_low
            process_chunk = scratch_chunk
            process_gm_inverse = gm_inverse
            process_gm_values = gm_values
            process_gm_keys = gm_keys
            process_gm_gamma = gm_gamma
            process_gm_beta = gm_beta
            process_gm_d_v_new_low = gm_d_v_new_low
            process_gm_d_w_low = gm_d_w_low
            process_gm_weighted_v = gm_weighted_v
            process_gm_weighted_k = gm_weighted_k
            process_gm_d_beta_v = gm_d_beta_v
            process_gm_d_beta_k = gm_d_beta_k
            process_gm_d_beta_wy = gm_d_beta_wy
            process_gm_d_lower_unmasked = gm_d_lower_unmasked
            process_gm_qg = gm_qg
            process_gm_kg = gm_kg
            process_gm_d_qg = gm_d_qg
            process_gm_d_kg = gm_d_kg
            process_gm_d_gate_last = gm_d_gate_last
            process_gm_d_query_base = gm_d_query_base
            process_gm_d_key_base = gm_d_key_base
            process_gm_d_gate_base = gm_d_gate_base
            process_gm_query = gm_query
            process_gm_d_Aqk = gm_d_Aqk
            process_gm_d_beta_matrix = gm_d_beta_matrix
            process_gm_d_query_pair = gm_d_query_pair
            process_gm_d_key_pair = gm_d_key_pair
            process_gm_d_gate_pair = gm_d_gate_pair
            process_gm_d_beta_pair = gm_d_beta_pair
            process_gm_d_value = gm_d_value
            process_gm_d_beta = gm_d_beta
            process_chunk = 0
            process_gm_inverse = _select_chunk_input(
                inverse_source,
                gm_inverse,
                inverse_row_start,
                scratch_chunk,
                CHUNK_SIZE,
                direct_inputs,
            )
            process_gm_values = _select_chunk_input(
                value_source,
                gm_values,
                raw_row_start,
                scratch_chunk,
                SUPPORTED_HEAD_DIM,
                direct_wy,
            )
            process_gm_keys = _select_chunk_input(
                key_source,
                gm_keys,
                raw_row_start,
                scratch_chunk,
                SUPPORTED_HEAD_DIM,
                direct_wy,
            )
            process_gm_gamma = _select_chunk_input(
                gamma_source,
                gm_gamma,
                raw_row_start,
                scratch_chunk,
                SUPPORTED_HEAD_DIM,
                direct_wy,
            )
            process_gm_beta = tile_slice(gm_beta, (CHUNK_SIZE,), (scratch_chunk,))
            process_gm_d_v_new_low = tile_slice(
                gm_d_v_new_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_d_w_low = tile_slice(
                gm_d_w_low, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_weighted_v = tile_slice(
                gm_weighted_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_weighted_k = tile_slice(
                gm_weighted_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_d_beta_v = tile_slice(
                gm_d_beta_v, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_d_beta_k = tile_slice(
                gm_d_beta_k, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_d_beta_wy = tile_slice(
                gm_d_beta_wy, (CHUNK_SIZE,), (scratch_chunk,)
            )
            process_gm_d_lower_unmasked = tile_slice(
                gm_d_lower_unmasked, (CHUNK_SIZE, CHUNK_SIZE), (scratch_chunk, 0)
            )
            process_gm_qg = _select_chunk_input(
                qg_source,
                gm_qg,
                raw_row_start,
                scratch_chunk,
                SUPPORTED_HEAD_DIM,
                direct_wy,
            )
            process_gm_kg = _select_chunk_input(
                kg_source,
                gm_kg,
                raw_row_start,
                scratch_chunk,
                SUPPORTED_HEAD_DIM,
                direct_wy,
            )
            process_gm_d_qg = tile_slice(
                gm_d_qg, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            if const_expr(resident_dqg is not None):
                process_gm_d_qg = _full_token_tile(
                    d_qg_source, query_row, SUPPORTED_HEAD_DIM
                )
            process_gm_d_kg = None
            if const_expr(resident_dkg is None):
                process_gm_d_kg = _select_chunk_input(
                    d_kg_source,
                    gm_d_kg,
                    compact_row_start,
                    scratch_chunk,
                    SUPPORTED_HEAD_DIM,
                    direct_inputs,
                )
            if const_expr(resident_aux is None):
                process_gm_d_gate_last = tile_slice(
                    d_gate_last_source, (1, SUPPORTED_HEAD_DIM), (block_idx, 0)
                )
            else:
                process_gm_d_gate_last = tile_slice(
                    resident_aux, (1, SUPPORTED_HEAD_DIM), (CHUNK_SIZE // 2, 0)
                )
            process_gm_d_query_base = tile_slice(
                gm_d_query_base,
                (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                (scratch_chunk, 0),
            )
            process_gm_d_key_base = tile_slice(
                gm_d_key_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_d_gate_base = tile_slice(
                gm_d_gate_base, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_query = _select_chunk_input(
                query_source,
                gm_query,
                raw_row_start,
                scratch_chunk,
                SUPPORTED_HEAD_DIM,
                direct_inputs,
            )
            if const_expr(resident_aux is None):
                process_gm_d_Aqk = _select_chunk_input(
                    d_Aqk_source, gm_d_Aqk, 0, scratch_chunk, CHUNK_SIZE, direct_inputs
                )
            else:
                process_gm_d_Aqk = from_tensor(
                    resident_aux, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE))
                )
            process_gm_d_beta_matrix = tile_slice(
                gm_d_beta_matrix,
                (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                (scratch_chunk, 0),
            )
            process_gm_d_query_pair = tile_slice(
                gm_d_query_pair,
                (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                (scratch_chunk, 0),
            )
            process_gm_d_key_pair = tile_slice(
                gm_d_key_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_d_gate_pair = tile_slice(
                gm_d_gate_pair, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_d_beta_pair = tile_slice(
                gm_d_beta_pair, (CHUNK_SIZE,), (scratch_chunk,)
            )
            process_gm_d_value = tile_slice(
                gm_d_value, (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (scratch_chunk, 0)
            )
            process_gm_d_beta = tile_slice(gm_d_beta, (CHUNK_SIZE,), (scratch_chunk,))
            # Packed saved outputs can retire the last partial tile at
            # the producer. dBeta has a unit token stride by construction.
            direct_value = 1
            direct_beta = 1
            if const_expr(not packed_track):
                direct_value = (
                    valid_rows == CHUNK_SIZE
                    and value_destination.physical_layout.stride[-1] == 1
                )
                direct_beta = (
                    valid_rows == CHUNK_SIZE
                    and beta_destination.physical_layout.stride[-2] == 1
                )
            if direct_value:
                process_gm_d_value = _full_token_tile(
                    value_destination, raw_row_start, SUPPORTED_HEAD_DIM
                )
            if direct_beta:
                process_gm_d_beta = tile_slice(
                    beta_destination.view(beta_destination.shape[-2])[
                        raw_row_start : raw_row_start + valid_rows,
                    ],
                    (CHUNK_SIZE,),
                    (0,),
                )
            if const_expr(resident_pipeline):
                process_gm_beta = None
            reuse_wy_for_qk = resident_pipeline
            # Match the staged causal producer's two independent FP32 panels.
            pair_panels = (
                reuse_wy_for_qk
                and resident_dqg is not None
                and process_gm_query.dtype == dtypes.bfloat16
                and process_gm_keys.dtype == dtypes.bfloat16
            )
            # Query DMA may start as soon as WY releases its private slot.
            # The cached key then replaces dAqk after coefficient preparation.
            retained_query = None
            retained_key = None
            if const_expr(pair_panels and resident_aux is not None):
                retained_query = from_tensor(
                    resident_aux,
                    dtype=dtypes.bfloat16,
                    layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                )
                if const_expr(process.direct_delta.normalized_key is not None):
                    retained_key = retained_query
                    retained_query = process.direct_delta.normalized_key
            # Short tiles already have padded Q/K in scratch. Keep the
            # two base tiles and both feature panels until the valid rows
            # are normalized, including when the causal panel was rejected.
            retain_tail = (
                pair_panels
                and resident_dkg is not None
                and retained_query is not None
                and process.direct_delta.normalized_key is not None
            )
            retain_qk_base = 0
            if const_expr(retain_tail):
                retain_qk_base = (
                    direct_inputs or valid_rows < CHUNK_SIZE
                ) and heads_per_key_head == 1
            elif const_expr(reuse_wy_for_qk):
                retain_qk_base = direct_inputs and heads_per_key_head == 1
            wy_d_r = _full_token_tile(d_v_new_source, value_row, SUPPORTED_HEAD_DIM)
            wy_d_w = _full_token_tile(d_w_source, weight_row, SUPPORTED_HEAD_DIM)
            resident_gate = (
                pair_panels
                and raw_gate_source.dtype == dtypes.bfloat16
                and gate_destination.dtype == dtypes.bfloat16
            )
            raw_input = None
            if const_expr(resident_gate):
                # Only this tail consumer reads both causal panels directly
                # from UB. Other tails still require the GM copies.
                resident_tail = dtypes.int64(0)
                if const_expr(resident_dkg is not None and direct_bins is not None):
                    if use_gate_bins and has_bias and not softplus:
                        resident_tail = dtypes.int64(1)
                raw_input = (raw_gate_source, raw_row_start, fused_gate, resident_tail)
            beta_diagonal = None
            if const_expr(
                pair_panels
                and retained_query is not None
                and resident_dkg is not None
                and wy_sources is not None
                and beta_destination.dtype == dtypes.bfloat16
            ):
                # Direct causal uses rows 12 and 13 for flags and centers.
                # Row 14 is free through the beta store on this schedule.
                beta_diagonal = vector.fp32_rows[14]
            # Overlap the two small scale transfers with the WY contractions.
            rstd_ready = None
            if const_expr(
                early_scales
                and resident_gate
                and retained_query is not None
                and process.direct_delta.normalized_key is not None
            ):
                rstd_ready = dtypes.int64(0)
                if const_expr(packed_track):
                    # TND scales have independent storage until Q/K retire.
                    # Only request the live rows on a partial final chunk.
                    vector.prefetch_head_scales(
                        gm_q_rstd,
                        gm_k_rstd,
                        raw_batch,
                        qk_head,
                        raw_row_start,
                        live_rows=valid_rows,
                    )
                    rstd_ready = dtypes.int64(1)
                elif (
                    retain_qk_base
                    and use_l2norm
                    and fused_gate
                    and valid_rows == CHUNK_SIZE
                ):
                    rstd_ready = dtypes.int64(1)
                    vector.prefetch_head_scales(
                        gm_q_rstd, gm_k_rstd, raw_batch, qk_head, raw_row_start
                    )
            raw_ready = process.process_chunk(
                process_gm_inverse,
                process_gm_values,
                process_gm_keys,
                process_gm_gamma,
                process_gm_beta,
                process_gm_d_v_new_low,
                process_gm_d_w_low,
                process_gm_weighted_v,
                process_gm_weighted_k,
                process_gm_d_beta_v,
                process_gm_d_beta_k,
                process_gm_d_beta_wy,
                process_gm_d_lower_unmasked,
                process_gm_qg,
                process_gm_kg,
                process_gm_d_qg,
                process_gm_d_kg,
                process_gm_d_gate_last,
                process_gm_d_query_base,
                process_gm_d_key_base,
                process_gm_d_gate_base,
                process_gm_query,
                process_gm_d_Aqk,
                process_gm_d_beta_matrix,
                process_gm_d_query_pair,
                process_gm_d_key_pair,
                process_gm_d_gate_pair,
                process_gm_d_beta_pair,
                process_gm_d_value,
                process_gm_d_beta,
                scale,
                fused_beta,
                inverse_factor,
                process_chunk,
                valid_rows,
                diagonal_ready,
                wy_d_r,
                wy_d_w,
                prepared_dr=prepared_dr,
                # All live packed prefixes arrived through the state handoff.
                packed_wy=packed_track,
                wy_ready=1 if packed_track else wy_ready * direct_inputs,
                clip_wy=clip_wy,
                packed_output=packed_track,
                retain_qk_base=retain_qk_base,
                reuse_wy_for_qk=reuse_wy_for_qk,
                fused_gate=fused_gate,
                retained_query=retained_query,
                retained_key=retained_key,
                raw_input=raw_input,
                wy_sources=wy_sources,
                saved_lambda=saved_lambda,
                prescaled_a=prescaled_a,
                staged=staged,
                beta_diagonal=beta_diagonal,
                direct_outputs=direct_value and direct_beta,
                use_l2norm=use_l2norm,
            )
            # Nonresident outputs need a drain before the gate reads scratch.
            if const_expr(not resident_pipeline):
                _sync_completed_cube_epilogue(1, reset_sync_id=True)
            alog = group_alog
            if fused_gate and not use_gate_bins:
                alog = gm_A_log[value_head]
            if const_expr(qterm_sources is not None and saved_lambda is not None):
                # WY has retired H, R and lambda. The chunk handoff drains
                # these four AIC reads before the next reverse step. Reuse the
                # 32 KiB H plane for two *dense* NZ planes, not two row views
                # of H with the old 128-row pitch. Never cross an owner split.
                if qterm_sources[5] and chunk > qterm_sources[4]:
                    prior_row = raw_row_start - CHUNK_SIZE
                    do_next = qterm_sources[0][raw_batch, value_head, None, None]
                    qg_next = qterm_sources[1][raw_batch, value_head, None, None]
                    kg_next = qterm_sources[2][raw_batch, value_head, None, None]
                    w_next = qterm_sources[3][raw_batch, value_head, None, None]
                    mem_copy(
                        saved_lambda, _full_token_tile(do_next, prior_row, VALUE_DIM)
                    )
                    mem_copy(
                        wy_sources[1], _full_token_tile(qg_next, prior_row, KEY_DIM)
                    )
                    kg_slot = from_tensor(
                        wy_sources[0],
                        layout=make_layout((CHUNK_SIZE, KEY_DIM)),
                        data_format="nz",
                        physical_layout=make_layout(
                            (KEY_DIM // 16, CHUNK_SIZE // 16, 16, 16)
                        ),
                    )
                    w_slot = from_tensor(
                        wy_sources[0],
                        offset=CHUNK_SIZE * KEY_DIM * 2,
                        layout=make_layout((CHUNK_SIZE, KEY_DIM)),
                        data_format="nz",
                        physical_layout=make_layout(
                            (KEY_DIM // 16, CHUNK_SIZE // 16, 16, 16)
                        ),
                    )
                    mem_copy(kg_slot, _full_token_tile(kg_next, prior_row, KEY_DIM))
                    mem_copy(w_slot, _full_token_tile(w_next, prior_row, KEY_DIM))
            carry_tail_ready = dtypes.int64(0)
            if const_expr(
                carry_source is not None
                and pair_panels
                and resident_dkg is not None
                and retained_query is not None
                and process.direct_delta.normalized_key is not None
            ):
                if retain_qk_base and valid_rows == CHUNK_SIZE and chunk > 0:
                    next_ready = dtypes.int64(1)
                    if const_expr(resident_gate) and fused_gate:
                        # The raw gate still occupies the lower 16 KiB of dKg.
                        # The coefficient half is dead after the beta epilogue.
                        # Start the next reverse step's last 32 rows during dG.
                        half_tile = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
                        mem_copy(
                            tile_slice(resident_dkg, half_tile, (1, 0)),
                            tile_slice(
                                carry_source[seq_idx, value_head, None, None],
                                half_tile,
                                (3, 0),
                            ),
                        )
                        carry_tail_ready = dtypes.int64(1)
            # Both reads must run before the next state pass skips its
            # loads. Only a single head with full resident epilogues has
            # two dead slots and a consecutive dR in this worker's range.
            if const_expr(
                following is not None
                and resident_gate
                and pair_panels
                and resident_aux is not None
                and resident_dkg is not None
                and resident_dr is not None
                and process.direct_delta.normalized_key is not None
            ):
                if const_expr(following[0].dtype == dtypes.bfloat16):
                    if (
                        retain_qk_base
                        and fused_gate
                        and chunk < following[2]
                        and (chunk + 2) * CHUNK_SIZE <= seq_len
                        and following[0].physical_layout.stride[-2] == KEY_DIM
                        and following[0].physical_layout.stride[-1] == 1
                    ):
                        next_ready = dtypes.int64(1)
            if const_expr(resident_gate) and fused_gate and valid_rows == CHUNK_SIZE:
                gate_key = None
                if const_expr(project_with_gate):
                    # The single-head private specialization has both K
                    # panels and its scale in UB. Retire dK alongside dG.
                    gate_key = (wy_d_w, resident_dqg, retained_key)
                vector.gate_resident_chunk(
                    raw_gate_source,
                    gm_dt_bias,
                    gate_destination,
                    raw_row_start,
                    value_head,
                    alog,
                    has_bias,
                    softplus,
                    lower_bound,
                    raw_ready=raw_ready,
                    next_state=(following, gradient_slot, next_ready),
                    cached_bias=gate_bias,
                    direct_bins=direct_bins,
                    use_bins=use_gate_bins,
                    gate_key=gate_key,
                )
                if (
                    const_expr(direct_bins is not None)
                    and use_gate_bins
                    and has_bias
                    and not softplus
                ):
                    bins_added = dtypes.int64(1)
            elif (
                const_expr(
                    resident_gate
                    and resident_dkg is not None
                    and direct_bins is not None
                )
                and fused_gate
                and use_gate_bins
                and has_bias
                and not softplus
            ):
                # Both gate planes are live until the value store reuses them.
                vector.gate_resident_tail(
                    raw_gate_source,
                    gate_destination,
                    raw_row_start,
                    valid_rows,
                    gate_bias,
                    alog,
                    lower_bound,
                    direct_bins,
                    raw_ready,
                )
                bins_added = dtypes.int64(1)
            else:
                if fused_gate:
                    vector.begin_gate_task()
                vector.begin_gate_chunk()
                for half in range(get_subblock_id(), 2, get_subblock_dim()):
                    vector.begin_gate_half()
                    gate_rows = valid_rows
                    if fused_gate:
                        if const_expr(not resident_gate) and valid_rows == CHUNK_SIZE:
                            vector.gate_full_chunk(
                                gm_d_gate_base,
                                gm_d_gate_pair,
                                raw_gate_source,
                                gm_dt_bias,
                                gate_destination,
                                scratch_chunk,
                                raw_row_start,
                                half,
                                value_head,
                                alog,
                                has_bias,
                                softplus,
                                lower_bound,
                                panel_pair=pair_panels,
                            )
                            gate_rows = 0
                        else:
                            vector.gate_padded_chunk(
                                gm_d_gate_base,
                                gm_d_gate_pair,
                                raw_gate_source,
                                gm_dt_bias,
                                gate_destination,
                                scratch_chunk,
                                raw_row_start,
                                valid_rows,
                                half,
                                value_head,
                                alog,
                                has_bias,
                                softplus,
                                lower_bound,
                            )
                            gate_rows = 0
                    elif const_expr(gate_destination.dtype == dtypes.float32):
                        vector.gate_external_chunk(
                            gm_d_gate_base,
                            gm_d_gate_pair,
                            gate_destination,
                            scratch_chunk,
                            raw_row_start,
                            valid_rows,
                            half,
                        )
                        gate_rows = 0
                    for reverse_row in range(gate_rows):
                        row = valid_rows - reverse_row - 1
                        vector.gate_row(
                            gm_d_gate_base,
                            gm_d_gate_pair,
                            raw_gate_source,
                            gm_dt_bias,
                            gate_destination,
                            scratch_chunk * CHUNK_SIZE + row,
                            raw_row_start + row,
                            half,
                            value_head,
                            alog,
                            fused_gate,
                            has_bias,
                            softplus,
                            lower_bound,
                        )
                    if fused_gate:
                        vector.accumulate_gate_chunk(half)
            if not direct_value:
                for row_half in range(get_subblock_id(), 2, get_subblock_dim()):
                    half_start = row_half * (CHUNK_SIZE // 2)
                    vector.store_value_window(
                        gm_d_value,
                        scratch_chunk * CHUNK_SIZE + half_start,
                        value_destination,
                        raw_row_start + half_start,
                        max(0, min(CHUNK_SIZE // 2, valid_rows - half_start)),
                    )
            if not direct_beta:
                vector.store_beta_window(
                    gm_d_beta,
                    scratch_chunk,
                    beta_destination,
                    raw_row_start,
                    valid_rows,
                )
            if heads_per_key_head == 1:
                # This value head is the only contributor to its Q/K head.
                # Consume the just-produced rows before the next chunk.
                head_output_rows = valid_rows
                head_output_start = 0
                if valid_rows == CHUNK_SIZE:
                    emit_gm_qk = 1
                    if const_expr(reuse_wy_for_qk):
                        if retain_qk_base:
                            pair_tiles = None
                            if const_expr(pair_panels):
                                pair_tiles = (vector.wy_gamma, resident_dqg)
                            vector.finish_single_head_chunk(
                                wy_d_r,
                                gm_d_query_pair,
                                wy_d_w,
                                gm_d_key_pair,
                                gm_effective_query,
                                gm_effective_key,
                                gm_q_rstd,
                                gm_k_rstd,
                                gm_public_d_query,
                                gm_public_d_key,
                                scratch_chunk,
                                raw_batch,
                                qk_head,
                                raw_row_start,
                                raw_batch,
                                raw_row_start,
                                use_l2norm,
                                resident_base=True,
                                pair_tiles=pair_tiles,
                                retained_query=retained_query,
                                retained_key=retained_key,
                                carry_source=carry_source,
                                carry_tail_ready=carry_tail_ready,
                                projected_key=project_with_gate,
                                rstd_ready=rstd_ready,
                                next_args=(
                                    following,
                                    next_ready,
                                    gradient_slot,
                                    resident_dr,
                                    context,
                                    chunk,
                                    padded_layout,
                                    resident_dkg,
                                ),
                            )
                            emit_gm_qk = 0
                    if emit_gm_qk:
                        vector.finish_single_head_chunk(
                            gm_d_query_base,
                            gm_d_query_pair,
                            gm_d_key_base,
                            gm_d_key_pair,
                            gm_effective_query,
                            gm_effective_key,
                            gm_q_rstd,
                            gm_k_rstd,
                            gm_public_d_query,
                            gm_public_d_key,
                            scratch_chunk,
                            raw_batch,
                            qk_head,
                            raw_row_start,
                            raw_batch,
                            raw_row_start,
                            use_l2norm,
                        )
                    head_output_rows = 0
                elif const_expr(retain_tail):
                    # The gate and value stores use the two output slots.
                    # The retained Q/K inputs are disjoint from both slots.
                    if const_expr(packed_track):
                        # The tail gate has released the whole dKg slot.
                        # Hide the upper half of the next reverse input
                        # under normalization, before dW becomes available.
                        if chunk > 0:
                            mem_copy(
                                resident_dkg,
                                tile_slice(
                                    carry_source[seq_idx, value_head, None, None],
                                    (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                                    (1, 0),
                                ),
                            )
                    vector.finish_single_head_chunk(
                        wy_d_r,
                        gm_d_query_pair,
                        wy_d_w,
                        gm_d_key_pair,
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        scratch_chunk,
                        raw_batch,
                        qk_head,
                        raw_row_start,
                        raw_batch,
                        raw_row_start,
                        use_l2norm,
                        valid_rows=valid_rows,
                        resident_base=True,
                        pair_tiles=(vector.wy_gamma, resident_dqg),
                        retained_query=retained_query,
                        retained_key=retained_key,
                        clip_resident=True,
                        rstd_ready=rstd_ready if packed_track else None,
                    )
                    if const_expr(packed_track) and chunk > 0:
                        mem_copy(
                            wy_d_w,
                            tile_slice(
                                carry_source[seq_idx, value_head, None, None],
                                (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                                (0, 0),
                            ),
                        )
                        next_ready = dtypes.int64(1)
                    head_output_start = valid_rows
                elif valid_rows > 1:
                    # A single valid row uses the scalar path below. For
                    # larger tails clip all public transfers to valid_rows.
                    vector.finish_single_head_chunk(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        scratch_chunk,
                        raw_batch,
                        qk_head,
                        raw_row_start,
                        raw_batch,
                        raw_row_start,
                        use_l2norm,
                        valid_rows=valid_rows,
                    )
                    head_output_start = valid_rows
                for row in range(
                    head_output_start + get_subblock_id(),
                    head_output_rows,
                    get_subblock_dim(),
                ):
                    scratch_row = scratch_chunk * CHUNK_SIZE + row
                    vector.begin_head_row()
                    vector.add_head_row(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        scratch_row,
                    )
                    vector.finish_head_row(
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        raw_batch,
                        qk_head,
                        raw_row_start + row,
                        raw_batch,
                        raw_row_start + row,
                        use_l2norm,
                    )
            if const_expr(resident_pipeline):
                # Drain staged stores before rebinding the chunk window.
                # Private bins may queue behind the dQ/dK stores on MTE3.
                if const_expr(staged) or not bins_added:
                    _sync_completed_cube_epilogue(2, reset_sync_id=True)
            else:
                _sync_cube_vector_handoff(2, reset_sync_id=True)
    elif fused_gate and chunk < chunks:
        # Empty inverse schedules still publish a zero contribution below.
        vector.begin_gate_task()
    if fused_gate:
        if chunk < chunks:
            if const_expr(gate_bins is not None):
                if use_gate_bins:
                    _accumulate_gate_bins(
                        gate_bins,
                        vector.gate_task_bias_sum,
                        vector.gate_task_alog_sum,
                        gm_public_dA,
                        gm_public_dBias,
                        value_head,
                        has_bias,
                        publish_gate_bins,
                        writer=gate_writer,
                        already_added=bins_added if direct_bins is not None else None,
                    )
            if not use_gate_bins:
                vector.finish_gate_task_atomic(
                    gm_public_dA,
                    gm_public_dBias,
                    value_head,
                    has_bias,
                    writer=gate_writer,
                )

    # Keep the pre-merge boundary when scratch is read or reused below.
    # Otherwise the final chunk handoff also publishes the parameter bins.
    if (
        const_expr(not resident_pipeline)
        or heads_per_key_head > 1
        or (padded_layout and selected_chunk == 0)
    ):
        _sync_completed_cube_epilogue(1, reset_sync_id=True)
    # Earlier value heads in this group left FP32 Q/K contributions in
    # this core's slots. Only the last head normalizes and writes the sum.
    if (
        gm_effective_query.shape[2] > 0
        and heads_per_key_head > 1
        and value_head % heads_per_key_head == heads_per_key_head - 1
    ):
        chunk_start = selected_chunk * CHUNK_SIZE
        valid = min(CHUNK_SIZE, max(seq_len - chunk_start, 0))
        if valid > 1:
            vector.finish_single_head_chunk(
                gm_d_query_base,
                gm_d_query_pair,
                gm_d_key_base,
                gm_d_key_pair,
                gm_effective_query,
                gm_effective_key,
                gm_q_rstd,
                gm_k_rstd,
                gm_public_d_query,
                gm_public_d_key,
                block_idx * heads_per_key_head,
                raw_batch,
                qk_head,
                raw_token_start + chunk_start,
                raw_batch,
                raw_token_start + chunk_start,
                use_l2norm,
                valid_rows=valid,
                group_heads=heads_per_key_head,
            )
        else:
            for row in range(get_subblock_id(), valid, get_subblock_dim()):
                vector.begin_head_row()
                for local_head in range(heads_per_key_head):
                    scratch_row = (
                        block_idx * heads_per_key_head + local_head
                    ) * CHUNK_SIZE + row
                    vector.add_head_row(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        scratch_row,
                    )
                vector.finish_head_row(
                    gm_effective_query,
                    gm_effective_key,
                    gm_q_rstd,
                    gm_k_rstd,
                    gm_public_d_query,
                    gm_public_d_key,
                    raw_batch,
                    qk_head,
                    raw_token_start + chunk_start + row,
                    raw_batch,
                    raw_token_start + chunk_start + row,
                    use_l2norm,
                )

    if padded_layout and selected_chunk == 0:
        vector.zero_task_padding(
            gm_public_d_value,
            gm_public_d_beta,
            gm_public_d_gate,
            gm_public_d_query,
            gm_public_d_key,
            seq_idx,
            value_head,
            heads_per_key_head,
            seq_len,
        )
    # A resident local decision publishes no flag for an AIC scalar read.
    # Even rejected panels have drained their FIXPIPE results. Keep the
    # Vector -> Cube boundary for the next chunk's scratch rebind, and keep
    # the two-way join whenever any input route can still use a GM flag.
    retired = (
        resident_pipeline
        and resident_aux is not None
        and resident_dkg is not None
        and gm_effective_query.dtype == dtypes.bfloat16
        and gm_effective_key.dtype == dtypes.bfloat16
        and gm_query.dtype == dtypes.bfloat16
        and gm_keys.dtype == dtypes.bfloat16
        and process.resident_beta
        and process.base_gradient.prefetch
        and process.direct_delta.panel_scratch is not None
        and process.direct_delta.panel.local_decision
    )
    _sync_cube_vector_handoff(2, reset_sync_id=True, cube_retired=retired)
    return next_ready


class ChunkGradientMatmul:
    """Cube contractions for WY, inverse, and causal gradients."""

    def __init__(self, causal_l1=None, dw_l1=None):
        self.causal_l1 = causal_l1
        # Nonresident paths use compact views of the first L0 slot.
        self._operand_a_storage = _cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self._operand_b_storage = _cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.shared_c = _cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        # Stage 1 runs after Stage 2 in the fused kernel. These addresses
        # reuse its L0 range and stay disjoint within Stage 1.
        self.inverse_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.gradient_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        if dw_l1 is None:
            self.key_gradient_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
                depth=1,
            )
        else:
            self.key_gradient_l1 = _FixedScratchSlot(dw_l1)
        self.inverse_l0a = _MatrixSlotView(
            self._operand_a_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.gradient_l0b = _MatrixSlotView(
            self._operand_b_storage, (SUPPORTED_HEAD_DIM, CHUNK_SIZE)
        )
        self.gradient_l0c = _MatrixSlotView(
            self.shared_c, (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        )
        # Saved WY uses the two slots already allocated by _SharedCubeScope.
        # Alternate B/C slots 0,1,0 for lambda, key and lower so that each
        # next load and MMAD can overlap the preceding MMAD and FIXPIPE.
        # The saved state and staged dW are mutually exclusive key operands.
        lower_a = self._operand_a_storage
        key_b = self._operand_b_storage
        key_c = self.shared_c
        if dw_l1 is not None:
            layout = make_layout((2 * CHUNK_SIZE, SUPPORTED_HEAD_DIM))
            lower_a = _cube_ring(MemLoc.L0A, dtypes.bfloat16, layout, depth=1, _slot=1)
            key_b = _cube_ring(MemLoc.L0B, dtypes.bfloat16, layout, depth=1, _slot=1)
            key_c = _cube_ring(MemLoc.L0C, dtypes.float32, layout, depth=1, _slot=1)
        self.state_l0b = _MatrixSlotView(key_b, (VALUE_DIM, KEY_DIM))
        self.key_l0b = _MatrixSlotView(key_b, (SUPPORTED_HEAD_DIM, CHUNK_SIZE))
        self.key_l0c = _MatrixSlotView(key_c, (CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        self.pair_left_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.pair_right_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.pair_left_l0a = _MatrixSlotView(lower_a, (CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        self.pair_right_l0b = _MatrixSlotView(
            self._operand_b_storage, (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        )
        self.pair_l0c = _MatrixSlotView(self.shared_c, (CHUNK_SIZE, CHUNK_SIZE))

        self.left_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.right_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.left_l0a = _MatrixSlotView(
            self._operand_a_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.right_l0b = _MatrixSlotView(
            self._operand_b_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.inverse_result_l0c = _MatrixSlotView(
            self.shared_c, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.matrix_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        )
        self.feature_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.matrix_l0a = _MatrixSlotView(
            self._operand_a_storage, (CHUNK_SIZE, CHUNK_SIZE)
        )
        self.feature_l0b = _MatrixSlotView(
            self._operand_b_storage, (SUPPORTED_HEAD_DIM, CHUNK_SIZE)
        )
        self.causal_result_l0c = _MatrixSlotView(
            self.shared_c, (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        )

    def compute_weighted_beta_gradient(
        self,
        gm_inverse,
        gm_gradient,
        gm_result,
        *,
        cached_inverse=None,
        key_gradient=False,
        prefetch_dw=None,
        use_prefetched_dw=False,
        lambda_l1=None,
        reuse_inverse_l0a=False,
    ):
        if cached_inverse is None:
            mem_copy(self.inverse_l1.next_write(), gm_inverse)
            cached_inverse = self.inverse_l1.next_read()
        gradient = self.key_gradient_l1 if key_gradient else self.gradient_l1
        if not use_prefetched_dw and gm_gradient.memloc != MemLoc.L1:
            mem_copy(gradient.next_write(), gm_gradient)
        if prefetch_dw is not None:
            # dW owns its own L1 channel. Start its transfer before dR's MMA.
            mem_copy(self.key_gradient_l1.next_write(), prefetch_dw)
        cached_gradient = (
            gm_gradient if gm_gradient.memloc == MemLoc.L1 else gradient.next_read()
        )
        right = self.gradient_l0b
        result = self.gradient_l0c
        if reuse_inverse_l0a:
            # Only AIV work intervenes between Akk.T @ dR and Akk.T @ dW.
            # Keep the first MMAD's transposed inverse resident in L0A.
            right = self.key_l0b
            result = self.key_l0c
        else:
            mem_copy(self.inverse_l0a.next_write(), cached_inverse.permute((1, 0)))
        mem_copy(right.next_write(), cached_gradient.permute((1, 0)))
        matmul(
            result.next_write(),
            self.inverse_l0a.next_read(),
            right.next_read(),
            init=True,
        )
        product = result.next_read()
        mem_copy(gm_result, product)
        if lambda_l1 is not None:
            mem_copy(lambda_l1, product)
        return cached_inverse, cached_gradient

    def compute_reused_wy(
        self, lambda_l1, state_l1, value_l1, key_product, lower_product
    ):
        # H is stored V-first. Cube transposes its right operand implicitly.
        # Start the independent H load before waiting for lambda in L1.
        mem_copy(self.state_l0b.next_write(), state_l1.permute((1, 0)))
        mem_copy(self.pair_left_l0a.next_write(), lambda_l1)
        left = self.pair_left_l0a.next_read()
        matmul(self.key_l0c.next_write(), left, self.state_l0b.next_read(), init=True)
        mem_copy(key_product, self.key_l0c.next_read())
        mem_copy(self.pair_right_l0b.next_write(), value_l1)
        matmul(
            self.pair_l0c.next_write(), left, self.pair_right_l0b.next_read(), init=True
        )
        mem_copy(lower_product, self.pair_l0c.next_read())

    def compute_saved_lower(self, lambda_l1, value_l1, lower_product):
        # R = Akk @ (weighted_V - weighted_K @ H.T). In exact arithmetic
        # (Akk.T @ dR) @ R.T is the complete inverse-chain product. Leave
        # negation and strict triangular masking to the causal consumer.
        mem_copy(self.pair_left_l0a.next_write(), lambda_l1)
        mem_copy(self.pair_right_l0b.next_write(), value_l1)
        matmul(
            self.pair_l0c.next_write(),
            self.pair_left_l0a.next_read(),
            self.pair_right_l0b.next_read(),
            init=True,
        )
        mem_copy(lower_product, self.pair_l0c.next_read())

    def compute_inverse_chain(
        self,
        gm_inverse,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_lower_unmasked,
        *,
        cached_inverse=None,
        cached_dr=None,
        cached_dw=None,
        weighted_l1=None,
    ):
        # FIXPIPE rounds each intermediate to BF16 directly in L1. Channel
        # dependencies order FIXPIPE -> MTE1 without GM or a Vector round-trip.
        pair_sum = self.pair_l0c.next_write()
        dr = cached_dr
        if dr is None:
            mem_copy(self.pair_left_l1.next_write(), gm_d_v_new_low)
            dr = self.pair_left_l1.next_read()
        if weighted_l1 is None:
            mem_copy(self.pair_right_l1.next_write(), gm_weighted_v)
            weighted_v = self.pair_right_l1.next_read()
        else:
            weighted_v = weighted_l1[0]
        mem_copy(self.pair_left_l0a.next_write(), dr)
        mem_copy(self.pair_right_l0b.next_write(), weighted_v)
        matmul(
            pair_sum,
            self.pair_left_l0a.next_read(),
            self.pair_right_l0b.next_read(),
            init=True,
        )
        dw = cached_dw
        if dw is None:
            mem_copy(self.pair_left_l1.next_write(), gm_d_w_low)
            dw = self.pair_left_l1.next_read()
        if weighted_l1 is None:
            mem_copy(self.pair_right_l1.next_write(), gm_weighted_k)
            weighted_k = self.pair_right_l1.next_read()
        else:
            weighted_k = weighted_l1[1]
        mem_copy(self.pair_left_l0a.next_write(), dw)
        mem_copy(self.pair_right_l0b.next_write(), weighted_k)
        matmul(
            pair_sum,
            self.pair_left_l0a.next_read(),
            self.pair_right_l0b.next_read(),
            init=False,
        )
        mem_copy(
            self.right_l1.next_write(),
            self.pair_l0c.next_read(),
        )
        inverse = cached_inverse
        if inverse is None:
            mem_copy(self.left_l1.next_write(), gm_inverse)
            inverse = self.left_l1.next_read()
        mem_copy(self.left_l0a.next_write(), inverse.permute((1, 0)))
        mem_copy(self.right_l0b.next_write(), self.right_l1.next_read().permute((1, 0)))
        matmul(
            self.inverse_result_l0c.next_write(),
            self.left_l0a.next_read(),
            self.right_l0b.next_read(),
            init=True,
        )
        mem_copy(
            self.left_l1.next_write(),
            self.inverse_result_l0c.next_read(),
        )
        inverse = cached_inverse
        if inverse is None:
            mem_copy(self.right_l1.next_write(), gm_inverse)
            inverse = self.right_l1.next_read()
        mem_copy(self.left_l0a.next_write(), self.left_l1.next_read())
        mem_copy(self.right_l0b.next_write(), inverse)
        matmul(
            self.inverse_result_l0c.next_write(),
            self.left_l0a.next_read(),
            self.right_l0b.next_read(),
            init=True,
        )
        mem_copy(
            gm_d_lower_unmasked,
            self.inverse_result_l0c.next_read(),
        )

    def _load_causal_operands(self, gm_matrix, gm_feature, transpose_matrix: bool):
        if const_expr(self.causal_l1 is not None):
            mem_copy(
                self.matrix_l0a.next_write(),
                gm_matrix.permute((1, 0)) if transpose_matrix else gm_matrix,
            )
            mem_copy(self.feature_l0b.next_write(), gm_feature.permute((1, 0)))
        else:
            mem_copy(self.matrix_l1.next_write(), gm_matrix)
            mem_copy(self.feature_l1.next_write(), gm_feature)
            mem_copy(
                self.matrix_l0a.next_write(),
                (
                    self.matrix_l1.next_read().permute((1, 0))
                    if transpose_matrix
                    else self.matrix_l1.next_read()
                ),
            )
            mem_copy(
                self.feature_l0b.next_write(),
                self.feature_l1.next_read().permute((1, 0)),
            )

    def _accumulate_causal_feature_split(
        self,
        gm_matrix,
        gm_feature_high,
        gm_feature_low,
        result,
        transpose_matrix: bool,
        initialize: bool,
    ):
        # Both products use the identical coefficient matrix. Keep its L0A
        # view alive through high then low; only the feature operand changes.
        # No extra storage or change to the FP32 accumulation order is needed.
        self._load_causal_operands(gm_matrix, gm_feature_high, transpose_matrix)
        matrix = self.matrix_l0a.next_read()
        matmul(result, matrix, self.feature_l0b.next_read(), init=initialize)
        if const_expr(self.causal_l1 is not None):
            mem_copy(self.feature_l0b.next_write(), gm_feature_low.permute((1, 0)))
        else:
            mem_copy(self.feature_l1.next_write(), gm_feature_low)
            mem_copy(
                self.feature_l0b.next_write(),
                self.feature_l1.next_read().permute((1, 0)),
            )
        matmul(result, matrix, self.feature_l0b.next_read(), init=False)

    def _compute_causal_feature_split(
        self,
        gm_matrix,
        gm_feature_high,
        gm_feature_low,
        gm_output,
        transpose_matrix: bool,
    ):
        result = self.causal_result_l0c.next_write()
        self._accumulate_causal_feature_split(
            gm_matrix, gm_feature_high, gm_feature_low, result, transpose_matrix, True
        )
        mem_copy(
            gm_output,
            self.causal_result_l0c.next_read(),
        )

    def compute_causal(
        self,
        gm_output_matrix,
        gm_inverse_matrix,
        gm_inverse_unweighted,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_query_exp,
        gm_d_key_row_exp,
        gm_d_key_col_output,
        gm_d_key_col_inverse,
        gm_d_beta_matrix,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
    ):
        if const_expr(self.causal_l1 is not None):
            gm_query_exp = self.causal_l1[0]
            gm_key_exp = self.causal_l1[1]
            gm_key_inverse_exp = self.causal_l1[2]
            gm_query_exp_low = self.causal_l1[3]
            gm_key_exp_low = self.causal_l1[4]
            gm_key_inverse_exp_low = self.causal_l1[5]
            gm_output_matrix = self.causal_l1[6]
            gm_inverse_unweighted = self.causal_l1[7]
        # The shared row path uses beta * BF16(dL). Use that same dL
        # for the transposed path, with beta carried by the split feature.
        # Independently rounding beta*dL breaks the row/column cancellation
        # of gate derivatives, which the reverse scan amplifies in dA.
        column_inverse = gm_inverse_unweighted
        self._compute_causal_feature_split(
            gm_output_matrix,
            gm_key_inverse_exp,
            gm_key_inverse_exp_low,
            gm_d_query_exp,
            False,
        )
        column_sum = self.causal_result_l0c.next_write()
        self._accumulate_causal_feature_split(
            gm_output_matrix, gm_query_exp, gm_query_exp_low, column_sum, True, True
        )
        self._accumulate_causal_feature_split(
            column_inverse, gm_key_exp, gm_key_exp_low, column_sum, True, False
        )
        mem_copy(
            gm_d_key_col_output,
            self.causal_result_l0c.next_read(),
        )
        self._compute_causal_feature_split(
            gm_inverse_unweighted,
            gm_key_inverse_exp,
            gm_key_inverse_exp_low,
            gm_d_beta_matrix,
            False,
        )


class WyOperandVector:
    """Form beta-weighted BF16 operands for the four WY Cube products."""

    def __init__(self, shared: ChunkWorkspace, cache_exp=False):
        self.cache_exp = cache_exp
        self.exp_pool = shared.value_gradient
        self.batch_values, self.batch_keys = shared.batch_bf16
        self.batch_gamma = shared.batch_fp32[0]
        self.beta = shared.beta_values

    @jit
    def publish_dw(self, source, destination, valid_rows):
        """Cast the resident dW tile directly into the Cube's NZ operand."""
        # A tail has no WY diagonal correction. Clear only its padding so
        # that the inverse product cannot observe uninitialized values.
        if valid_rows < CHUNK_SIZE:
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=full)
                for row in range(valid_rows, CHUNK_SIZE):
                    start = row * SUPPORTED_HEAD_DIM
                    vstore(source, start, zero, full)
                    vstore(source, start + LANES, zero, full)
                vmem_bar("vst_vld")
        # The exp cache has not been filled yet. Reuse its leading storage
        # for a single complete tile, including one pad block per NZ plane.
        packed = from_tensor(
            self.exp_pool.next_write(),
            dtype=dtypes.bfloat16,
            data_format="nz",
            layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            physical_layout=make_layout(
                (SUPPORTED_HEAD_DIM // 16, CHUNK_SIZE // 16, 16, 16),
                stride=((CHUNK_SIZE + 1) * 16, 256, 16, 1),
            ),
        )
        _cast_reverse_state_nz(source, packed)
        mem_copy(destination, packed)

    @jit
    def process_chunk(
        self,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_weighted_values,
        gm_weighted_keys,
        chunk,
        valid_rows=CHUNK_SIZE,
        cached_gamma=None,
        cached_key=None,
        cached_value=None,
        weighted_l1=None,
        wy_ready: dtypes.int64 = 0,
        cache_only: Constexpr[bool] = False,
    ):
        shape = (CHUNK_SIZE // 2, SUPPORTED_HEAD_DIM)
        weighted_v, weighted_k = self.batch_values, self.batch_keys
        if const_expr(weighted_l1 is not None and not cache_only):
            # The first 32 KiB are available until the diagonal correction.
            # Add one 32-byte block per column group to stagger UB bank access.
            half_rows = CHUNK_SIZE // 2
            aligned = (half_rows + 1) * SUPPORTED_HEAD_DIM * 2
            nz = make_layout(
                (SUPPORTED_HEAD_DIM // 16, half_rows // 16, 16, 16),
                stride=((half_rows + 1) * 16, 256, 16, 1),
            )
            work = self.exp_pool.next_write()
            weighted_v = from_tensor(
                work,
                dtype=dtypes.bfloat16,
                data_format="nz",
                layout=make_layout(shape),
                physical_layout=nz,
            )
            weighted_k = from_tensor(
                work,
                dtype=dtypes.bfloat16,
                data_format="nz",
                layout=make_layout(shape),
                physical_layout=nz,
                offset=aligned,
            )
        # Both row halves consume the same immutable coefficient tile.
        if const_expr(gm_beta is not None):
            mem_copy(
                self.beta.next_write(), tile_slice(gm_beta, (CHUNK_SIZE,), (chunk,))
            )
        # Reuse the three input tiles from the preceding state pass only
        # when the caller also selected the direct, unpadded input path.
        full = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
        if wy_ready == 0:
            if const_expr(cached_value is not None):
                mem_copy(cached_value, tile_slice(gm_values, full, (chunk, 0)))
            if const_expr(cached_key is not None):
                mem_copy(cached_key, tile_slice(gm_keys, full, (chunk, 0)))
            if const_expr(cached_gamma is not None):
                mem_copy(cached_gamma, tile_slice(gm_gamma, full, (chunk, 0)))
        if const_expr(not cache_only):
            # The single AIV fills both halves before Cube consumes this L1
            # bank. Keep its publication in the same scope as the dW write.
            for row_half in range_constexpr(0, 2):
                row_tile = chunk * 2 + row_half
                values = self.batch_values
                if const_expr(cached_value is not None):
                    values = tile_slice(cached_value, shape, (row_half, 0))
                else:
                    mem_copy(values, tile_slice(gm_values, shape, (row_tile, 0)))
                keys = self.batch_keys
                if const_expr(cached_key is not None):
                    keys = tile_slice(cached_key, shape, (row_half, 0))
                else:
                    mem_copy(keys, tile_slice(gm_keys, shape, (row_tile, 0)))
                gamma = self.batch_gamma
                if const_expr(cached_gamma is not None):
                    gamma = tile_slice(cached_gamma, shape, (row_half, 0))
                else:
                    mem_copy(gamma, tile_slice(gm_gamma, shape, (row_tile, 0)))
                cached = None
                if const_expr(self.cache_exp):
                    # Base consumes these exponentials in place and leaves
                    # its FP32 gate result here on the resident path.
                    cached = tile_slice(
                        self.exp_pool.next_write(), shape, (2 + row_half, 0)
                    )
                self._weight_chunk(
                    values,
                    keys,
                    gamma,
                    self.beta.next_read(),
                    row_half * (CHUNK_SIZE // 2),
                    weighted_v,
                    weighted_k,
                    cached,
                    publish_nz=weighted_l1 is not None,
                )
                if const_expr(weighted_l1 is not None):
                    mem_copy(
                        tile_slice(weighted_l1[0], shape, (row_half, 0)), weighted_v
                    )
                    mem_copy(
                        tile_slice(weighted_l1[1], shape, (row_half, 0)), weighted_k
                    )
                else:
                    mem_copy(
                        tile_slice(gm_weighted_values, shape, (row_tile, 0)), weighted_v
                    )
                    mem_copy(
                        tile_slice(gm_weighted_keys, shape, (row_tile, 0)), weighted_k
                    )

    @jit
    def _weight_half(self, values, keys, gamma, offset, factor, full, cached):
        value = vcast(
            vload_unpack(values, offset, unpack_mode=UnpackMode.B16_TO_B32),
            dtypes.float32,
            mask=full,
        )
        key = vcast(
            vload_unpack(keys, offset, unpack_mode=UnpackMode.B16_TO_B32),
            dtypes.float32,
            mask=full,
        )
        gate = vexp(vload(gamma, offset), mask=full)
        if const_expr(cached is not None):
            vstore(cached, offset, gate, full)
        value_product = vmul(factor, value, mask=full)
        key_product = vmul(factor, vmul(gate, key, mask=full), mask=full)
        value_low = vcast(value_product, dtypes.bfloat16, mask=full)
        key_low = vcast(key_product, dtypes.bfloat16, mask=full)
        return value_low, key_low

    @jit
    def _weight_chunk(
        self,
        values,
        keys,
        gamma,
        beta,
        token_start,
        weighted_values,
        weighted_keys,
        cached=None,
        publish_nz: Constexpr[bool] = False,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            active = full
            if const_expr(publish_nz):
                active, _ = update_mask(SUPPORTED_HEAD_DIM, elem_bits=16)
            for row in drange(0, CHUNK_SIZE // 2, 1, unroll=4):
                factor = vload_broadcast(beta, token_start + row)
                start = row * SUPPORTED_HEAD_DIM
                value0, key0 = self._weight_half(
                    values, keys, gamma, start, factor, full, cached
                )
                value1, key1 = self._weight_half(
                    values, keys, gamma, start + LANES, factor, full, cached
                )
                if const_expr(publish_nz):
                    # The two casts put BF16 in even halfwords. One store
                    # publishes all eight NZ blocks, skipping the bank pad.
                    packed_value, _ = vdeinterleave(
                        vreinterpret(value0, dtypes.uint16),
                        vreinterpret(value1, dtypes.uint16),
                    )
                    packed_key, _ = vdeinterleave(
                        vreinterpret(key0, dtypes.uint16),
                        vreinterpret(key1, dtypes.uint16),
                    )
                    step = weighted_values.physical_layout.stride[0] // 16
                    vstore_strided(
                        weighted_values,
                        row * 16,
                        vreinterpret(packed_value, dtypes.bfloat16),
                        active,
                        block_stride=step,
                        repeat_stride=0,
                    )
                    vstore_strided(
                        weighted_keys,
                        row * 16,
                        vreinterpret(packed_key, dtypes.bfloat16),
                        active,
                        block_stride=step,
                        repeat_stride=0,
                    )
                else:
                    vstore_pack(
                        weighted_values,
                        start,
                        value0,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        weighted_keys, start, key0, full, pack_mode=PackMode.B32_TO_B16
                    )
                    vstore_pack(
                        weighted_values,
                        start + LANES,
                        value1,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        weighted_keys,
                        start + LANES,
                        key1,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            vmem_bar("vst_vld")


class WyResultVector:
    """Reduce the two beta-gradient branches after the WY Cube products."""

    def __init__(self, shared: ChunkWorkspace, value_beta, cache_exp=False):
        self.value_beta = value_beta
        self.cache_exp = cache_exp
        self.exp_pool = shared.value_gradient
        self.diagonal_value, self.diagonal_key = shared.wy_diagonal_residual
        self.block_fp32 = shared.batch_fp32
        self.block_bf16 = shared.batch_bf16
        self.block_beta = shared.batch_scalar

    @jit
    def process_chunk(
        self,
        gm_d_value,
        gm_d_key,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_d_beta,
        chunk,
        diagonal_ready,
        wy_d_v_new,
        wy_d_w,
        resident_wy=None,
        gm_dv_out=None,
        valid_rows=CHUNK_SIZE,
        cached_dkbeta=None,
        cached_key=None,
        cached_value=None,
        products_ready: Constexpr[bool] = False,
    ):
        """Reduce WY beta rows, optionally restoring the FP32 identity contribution."""
        # With both products and raw inputs resident, consume the complete
        # V tile before its 16 KiB slot is reused for the single dV store.
        whole = (
            products_ready
            and self.cache_exp
            and resident_wy is not None
            and cached_key is not None
            and cached_value is not None
        )
        rows = CHUNK_SIZE if whole else CHUNK_SIZE // 2
        parts = CHUNK_SIZE // rows
        if const_expr(whole):
            # One AIV owns the entire tile on A6. Make this consumer
            # unconditional so the FIXPIPE slot can stay live through WY.
            shape = (CHUNK_SIZE, SUPPORTED_HEAD_DIM)
            gamma = tile_slice(self.exp_pool.next_read(), shape, (1, 0))
            self._reduce_beta_chunk(
                gm_d_value,
                cached_dkbeta,
                cached_value,
                cached_key,
                gamma,
                resident_wy,
                wy_d_v_new,
                wy_d_w,
                diagonal_ready,
            )
            if const_expr(gm_dv_out is not None):
                self.value_beta.store_wy_rows(
                    gm_dv_out, gm_d_value, chunk, 0, valid_rows, CHUNK_SIZE
                )
        else:
            for part in range(get_subblock_id(), parts, get_subblock_dim()):
                row_tile = chunk * parts + part
                shape = (rows, SUPPORTED_HEAD_DIM)
                d_value, d_key, gamma = self.block_fp32
                if const_expr(products_ready):
                    d_value = tile_slice(gm_d_value, shape, (part, 0))
                    d_key = tile_slice(cached_dkbeta, shape, (part, 0))
                elif const_expr(cached_dkbeta is not None) and valid_rows == CHUNK_SIZE:
                    d_key = tile_slice(cached_dkbeta, shape, (part, 0))
                values, keys = self.block_bf16
                if const_expr(cached_key is not None):
                    keys = tile_slice(cached_key, shape, (part, 0))
                if const_expr(not products_ready):
                    mem_copy(d_value, tile_slice(gm_d_value, shape, (row_tile, 0)))
                    mem_copy(d_key, tile_slice(gm_d_key, shape, (row_tile, 0)))
                if const_expr(cached_value is not None):
                    values = tile_slice(cached_value, shape, (part, 0))
                else:
                    mem_copy(values, tile_slice(gm_values, shape, (row_tile, 0)))
                if const_expr(cached_key is None):
                    mem_copy(keys, tile_slice(gm_keys, shape, (row_tile, 0)))
                if const_expr(self.cache_exp):
                    gamma = tile_slice(
                        self.exp_pool.next_read(), shape, (parts + part, 0)
                    )
                else:
                    mem_copy(gamma, tile_slice(gm_gamma, shape, (row_tile, 0)))
                diagonal_value, diagonal_key = self.diagonal_value, self.diagonal_key
                if const_expr(products_ready):
                    # Both FP32 residual sources are still resident until Base.
                    diagonal_value = tile_slice(wy_d_v_new, shape, (part, 0))
                    diagonal_key = tile_slice(wy_d_w, shape, (part, 0))
                elif diagonal_ready:
                    mem_copy(diagonal_value, tile_slice(wy_d_v_new, shape, (part, 0)))
                    mem_copy(diagonal_key, tile_slice(wy_d_w, shape, (part, 0)))
                out = self.block_beta
                if const_expr(resident_wy is not None):
                    out = tile_slice(resident_wy, (rows,), (part,))
                self._reduce_beta_chunk(
                    d_value,
                    d_key,
                    values,
                    keys,
                    gamma,
                    out,
                    diagonal_value,
                    diagonal_key,
                    diagonal_ready,
                )
                if const_expr(gm_dv_out is not None):
                    # WY applies its diagonal correction in registers only.
                    # d_value still contains the original FP32 Cube product.
                    self.value_beta.store_wy_rows(
                        gm_dv_out, d_value, row_tile, part, valid_rows, rows
                    )
                if const_expr(resident_wy is None):
                    mem_copy(tile_slice(gm_d_beta, (rows,), (row_tile,)), out)

    @jit
    def _beta_residual(self, product, features, dr, result):
        # Cube rounded dR and lambda for the two GEMMs. Restore both low
        # parts on V while the original FIXPIPE product and dR are live.
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in drange(0, CHUNK_SIZE, 1, unroll=2):
                total = vdups(0.0, dtypes.float32, mask=full)
                for half in range_constexpr(0, 2):
                    pos = row * SUPPORTED_HEAD_DIM + half * LANES
                    grad = vload(dr, pos)
                    _, residual = _split_bf16_odd(grad, full)
                    lam = vload(product, pos)
                    _, error = _split_bf16_odd(lam, full)
                    residual = vadd(residual, error, mask=full)
                    value = vcast(
                        vload_unpack(features, pos, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    term = vmul(residual, value, mask=full)
                    if const_expr(half == 0):
                        total = term
                    else:
                        total = vadd(total, term, mask=full)
                vstore_first(result, row, vreduce_sum(total, mask=full))
            vmem_bar("vst_vld")

    @jit
    def _retain_key(self, product, raw_gamma, retain, gate):
        # Base still needs the uncorrected FIXPIPE result and exp(gamma).
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for block in drange(0, CHUNK_SIZE * 2, 1, unroll=4):
                pos = block * LANES
                vstore(retain, pos, vload(product, pos), full)
                vstore(gate, pos, vexp(vload(raw_gamma, pos), mask=full), full)
            vmem_bar("vst_vld")

    @jit
    def accumulate_half(
        self,
        product,
        features,
        diagonal,
        diagonal_ready,
        terms,
        gate=None,
        result=None,
        retain=None,
        raw_gamma=None,
        fold_pairs: Constexpr[bool] = False,
    ):
        if diagonal_ready:
            self._accumulate_half(
                product,
                features,
                diagonal,
                terms,
                gate,
                result,
                retain,
                True,
                raw_gamma,
                fold_pairs,
            )
        else:
            self._accumulate_half(
                product,
                features,
                diagonal,
                terms,
                gate,
                result,
                retain,
                False,
                raw_gamma,
                fold_pairs,
            )

    @jit
    def _accumulate_half(
        self,
        product,
        features,
        diagonal,
        terms,
        gate,
        result,
        retain,
        correct: Constexpr[bool],
        raw_gamma=None,
        fold_pairs: Constexpr[bool] = False,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            for row in drange(0, CHUNK_SIZE, 1, unroll=2):
                total = vdups(0.0, dtypes.float32, mask=one)
                for half in range_constexpr(0, 2):
                    pos = row * SUPPORTED_HEAD_DIM + half * LANES
                    feature = vcast(
                        vload_unpack(features, pos, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    if const_expr(raw_gamma is not None):
                        decay = vexp(vload(raw_gamma, pos), mask=full)
                        vstore(gate, pos, decay, full)
                        feature = vmul(decay, feature, mask=full)
                    elif const_expr(gate is not None):
                        feature = vmul(vload(gate, pos), feature, mask=full)
                    grad = vload(product, pos)
                    if const_expr(retain is not None):
                        vstore(retain, pos, grad, full)
                    if const_expr(correct):
                        original = vload(diagonal, pos)
                        rounded = vcast(original, dtypes.bfloat16, mask=full)
                        diff = vsub(
                            original,
                            vcast(rounded, dtypes.float32, mask=full),
                            mask=full,
                        )
                        grad = vadd(grad, diff, mask=full)
                    if const_expr(fold_pairs):
                        # V and K share the FIXPIPE slot. Fold each pair of
                        # half-rows in registers and keep one scalar per row.
                        term = vmul(grad, feature, mask=full)
                        if const_expr(half == 0):
                            total = term
                        else:
                            total = vadd(total, term, mask=full)
                    else:
                        subtotal = vreduce_sum(
                            vmul(grad, feature, mask=full), mask=full
                        )
                        if const_expr(result is None):
                            vstore_first(terms, row * 2 + half, subtotal)
                        else:
                            # Keep the original V0,K0,V1,K1 summation order.
                            saved = vload_broadcast(terms, row * 2 + half)
                            total = vadd(total, saved, mask=one)
                            total = vadd(total, subtotal, mask=one)
                if const_expr(fold_pairs):
                    folded = vreduce_sum(total, mask=full)
                    if const_expr(result is None):
                        vstore_first(terms, row, folded)
                    else:
                        merged = vadd(vload_broadcast(terms, row), folded, mask=one)
                        vstore_first(result, row, merged)
                elif const_expr(result is not None):
                    vstore_first(result, row, total)
            vmem_bar("vst_vld")

    @jit
    def _reduce_beta_chunk(
        self,
        d_value,
        d_key,
        values,
        keys,
        gamma,
        out,
        diagonal_value,
        diagonal_key,
        diagonal_ready=0,
    ):
        # Runtime switches are resolved on the scalar side of the VF boundary.
        if diagonal_ready:
            self._reduce_beta_chunk_constexpr(
                d_value,
                d_key,
                values,
                keys,
                gamma,
                out,
                diagonal_value,
                diagonal_key,
                True,
            )
        else:
            self._reduce_beta_chunk_constexpr(
                d_value,
                d_key,
                values,
                keys,
                gamma,
                out,
                diagonal_value,
                diagonal_key,
                False,
            )

    @jit
    def _reduce_beta_chunk_constexpr(
        self,
        d_value,
        d_key,
        values,
        keys,
        gamma,
        out,
        diagonal_value,
        diagonal_key,
        diagonal_ready: Constexpr[bool] = 0,
    ):
        dv_stride, dk_stride = (
            d_value.physical_layout.stride[0],
            d_key.physical_layout.stride[0],
        )
        v_stride, k_stride = (
            values.physical_layout.stride[0],
            keys.physical_layout.stride[0],
        )
        g_stride = gamma.physical_layout.stride[0]
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            for row in range(d_value.shape[0]):
                total = vdups(0.0, dtypes.float32, mask=one)
                for half in range_constexpr(0, 2):
                    offset = half * LANES
                    value = vcast(
                        vload_unpack(
                            values,
                            row * v_stride + offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    key = vcast(
                        vload_unpack(
                            keys,
                            row * k_stride + offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    gate = vload(gamma, row * g_stride + offset)
                    if const_expr(not self.cache_exp):
                        gate = vexp(gate, mask=full)
                    d_value_row = vload(d_value, row * dv_stride + offset)
                    d_key_row = vload(d_key, row * dk_stride + offset)
                    if const_expr(diagonal_ready != 0):
                        diagonal_offset = row * SUPPORTED_HEAD_DIM + offset
                        value_fp32 = vload(diagonal_value, diagonal_offset)
                        key_fp32 = vload(diagonal_key, diagonal_offset)
                        value_low = vcast(value_fp32, dtypes.bfloat16, mask=full)
                        key_low = vcast(key_fp32, dtypes.bfloat16, mask=full)
                        value_residual = vsub(
                            value_fp32,
                            vcast(value_low, dtypes.float32, mask=full),
                            mask=full,
                        )
                        key_residual = vsub(
                            key_fp32,
                            vcast(key_low, dtypes.float32, mask=full),
                            mask=full,
                        )
                        d_value_row = vadd(d_value_row, value_residual, mask=full)
                        d_key_row = vadd(d_key_row, key_residual, mask=full)
                    value_term = vmul(d_value_row, value, mask=full)
                    key_term = vmul(d_key_row, vmul(gate, key, mask=full), mask=full)
                    total = vadd(total, vreduce_sum(value_term, mask=full), mask=one)
                    total = vadd(total, vreduce_sum(key_term, mask=full), mask=one)
                vstore_first(out, row, total)
            # Publish the row scalars for the following DMA or resident combine.
            vmem_bar("vst_vld")
