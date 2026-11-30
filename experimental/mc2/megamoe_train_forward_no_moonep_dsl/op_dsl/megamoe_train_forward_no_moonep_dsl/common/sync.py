"""Synchronization for activation, GMM output and epilogue credits."""

import cannbotdsl as dsl
from cannbotdsl import dtypes
from cannbotdsl._mlir import ir
from cannbotdsl._mlir.dialects import arith, asccube, ascvec
from cannbotdsl.ops.arch import get_ctrl, set_ctrl
from cannbotdsl.ops.sync import cube_sync_wait

from .geometry import CACHELINE_WORDS


# Combine

# Adapted from Huawei Technologies' mega_moe_gmm2_combine.h, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


@dsl.jit
def wait_activation_ready(ready, rows, intermediate, step, ready_index):
    expected = ((rows + step - 1) // step) * ((2 * intermediate + 255) // 256)
    observed = dsl.scalar.load_bypass(ready.ptr((ready_index,)))
    while observed != expected:
        start = dsl.get_system_cycle()
        while dsl.get_system_cycle() - start < 200:
            pass
        observed = dsl.scalar.load_bypass(ready.ptr((ready_index,)))


# Aiv0 sync


def aiv0_event(pipe, event_id, cube, arrive):
    dialect = asccube if cube else ascvec
    emit = dialect.sync_intra_arrive if arrive else dialect.sync_intra_wait
    value = arith.ConstantOp(ir.IntegerType.get_signless(64), event_id).result
    op = emit(int(pipe), value)
    op.attributes["cannir.sync.banks"] = ir.IntegerAttr.get(
        ir.IntegerType.get_signless(32), 1
    )


# Adapted from Huawei Technologies' Gmm1UbActivationSync / shared epilogue, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


@dsl.jit
def gmm1_slot_event(slot, ready, cube, arrive):
    base = 4 if ready else 6
    pipe = dsl.PIPE.FIXPIPE if cube else dsl.PIPE.V
    if slot == 0:
        aiv0_event(pipe, base, cube, arrive)
    else:
        aiv0_event(pipe, base + 1, cube, arrive)


@dsl.jit
def drain_gmm1_slots(submitted):
    if submitted == 1:
        gmm1_slot_event(0, False, True, False)
    elif submitted > 1:
        gmm1_slot_event(submitted % 2, False, True, False)
        gmm1_slot_event(1 - submitted % 2, False, True, False)


@dsl.jit
def retire_shared_output(counter, row):
    cube_sync_wait(dsl.PIPE.FIXPIPE, dsl.PIPE.S, 0)
    dsl.scalar.cube_store_bypass(
        counter.ptr(((row // 256) * CACHELINE_WORDS,)), 1, atomic_add=True
    )


MAX_PENDING_TILES = 15
AIV_FLAG_OFFSET = 16


@dsl.jit
def reserve_epilogue_credit(pending, event_pair, aiv_subblock):
    if pending == MAX_PENDING_TILES:
        dsl.cube_sync_intra_wait(
            dsl.PIPE.S, event_pair + 1 + aiv_subblock * AIV_FLAG_OFFSET
        )
        pending = pending - 1
    return pending + 1


@dsl.jit
def publish_gmm_output(event_pair, aiv_subblock):
    dsl.cube_sync_intra_arrive(
        dsl.PIPE.FIXPIPE, event_pair + aiv_subblock * AIV_FLAG_OFFSET
    )


@dsl.jit
def wait_gmm_output(event_pair):
    dsl.vec_sync_intra_wait(dsl.PIPE.MTE2, event_pair)


@dsl.jit
def acknowledge_epilogue(event_pair):
    dsl.vec_sync_intra_arrive(dsl.PIPE.MTE3, event_pair + 1)


@dsl.jit
def drain_epilogue_credits(pending, event_pair, aiv_subblock):
    for _ in dsl.range(pending):
        dsl.cube_sync_intra_wait(
            dsl.PIPE.S, event_pair + 1 + aiv_subblock * AIV_FLAG_OFFSET
        )


# Overflow mode

# Adapted from MegaMoe::ProcessWave / AscendC GetCtrlSpr/SetCtrlSpr, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


@dsl.jit
def disable_overflow_mode():
    original = dtypes.uint64(get_ctrl())
    cleared = dsl.scalar.clear_nthbit(original, 60)
    set_ctrl(dtypes.int64(cleared))
    return original - cleared


@dsl.jit
def restore_overflow_mode(saved_bit):
    current = dtypes.uint64(get_ctrl())
    cleared = dsl.scalar.clear_nthbit(current, 60)
    set_ctrl(dtypes.int64(cleared + saved_bit))


@dsl.jit
def wait_equals(flags, index, target):
    observed = dsl.scalar.load_bypass(flags.ptr((index,)))
    while observed != target:
        start = dsl.get_system_cycle()
        while dsl.get_system_cycle() - start < 100:
            pass
        observed = dsl.scalar.load_bypass(flags.ptr((index,)))
