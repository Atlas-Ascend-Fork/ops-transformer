#pragma once
#ifndef CRA_QROW64_HYBRID_ENABLE
#define CRA_QROW64_HYBRID_ENABLE 1
#endif
#ifndef CRA_HYBRID_RESTORE_BF16
#define CRA_HYBRID_RESTORE_BF16 1
#endif
#ifndef CRA_HYBRID_TRIGGER_GAP
#define CRA_HYBRID_TRIGGER_GAP 16
#endif
#ifndef CRA_HYBRID_FP16_HEADROOM_BITS
#define CRA_HYBRID_FP16_HEADROOM_BITS 0
#endif
#if CRA_QROW64_HYBRID_ENABLE && CRA_QROW64_CUBE_RESCALE_ENABLE
#error Hybrid SS channel cannot be combined with R41 early-alpha flags
#endif
#ifndef CRA_QROW64_STATE_QUEUE_ENABLE
#define CRA_QROW64_STATE_QUEUE_ENABLE 1
#endif
#ifndef CRA_HYBRID_SKIP_FIRST_SS
#define CRA_HYBRID_SKIP_FIRST_SS 1
#endif
#if CRA_QROW64_HYBRID_ENABLE && !CRA_QROW64_STATE_QUEUE_ENABLE
#error R57 UB history requires the frozen R55 state queue
#endif
#ifndef CRA_UB_GUARD_FUSION_ENABLE
#define CRA_UB_GUARD_FUSION_ENABLE 0
#endif
#if CRA_UB_GUARD_FUSION_ENABLE != 0 && CRA_UB_GUARD_FUSION_ENABLE != 1
#error CRA_UB_GUARD_FUSION_ENABLE must be 0 or 1
#endif
#if CRA_UB_GUARD_FUSION_ENABLE && \
    (!CRA_QROW64_HYBRID_ENABLE || !CRA_QROW64_STATE_QUEUE_ENABLE || CRA_QROW64_CUBE_RESCALE_ENABLE)
#error R58 snapshots alias inactive AlphaUb and require the UB-history queue branch
#endif
namespace CraHybrid {
// R57 keeps one persistent FP32 history and reuses the original final dump.
constexpr unsigned HistoryUb = 182528U;
constexpr unsigned HistoryBytes = 129U * 64U * sizeof(float);
constexpr unsigned HistoryEnd = HistoryUb + HistoryBytes;
constexpr unsigned DeltaUb = 119168U;
#if CRA_UB_GUARD_FUSION_ENABLE
// Delta owns64float only. The next512B are inactive old-alpha scratch in
// this branch; never combine this alias with Cube-rescale/AlphaUb readers.
constexpr unsigned SnapshotUb = DeltaUb + 64U * sizeof(float);
constexpr unsigned SnapshotBytes = 256U;
static_assert(SnapshotUb == 119424U);
static_assert(SnapshotUb + 2U * SnapshotBytes <= 120192U);
#endif
constexpr unsigned DumpReadyFlag = 5U;
constexpr unsigned MergeAckFlag = 7U;
static_assert(HistoryEnd == 215552U && HistoryEnd <= 253952U);
static_assert(DeltaUb + 64U * sizeof(float) <= 120192U);
constexpr unsigned TriggerGap = CRA_HYBRID_TRIGGER_GAP;
constexpr unsigned DecisionUb = 120320U;
constexpr unsigned ActualBUb = 120384U;
constexpr unsigned DiagUb = 120576U;
constexpr unsigned OnesUb = 128768U;
constexpr unsigned DiagL1 = 167936U;
constexpr unsigned DiagBytes = 8192U;
constexpr unsigned OnesL1 = 200704U;
constexpr unsigned OnesBytes = 2048U;
static_assert(DecisionUb + 64U <= ActualBUb);
static_assert(ActualBUb + 128U <= DiagUb);
static_assert(DiagUb + DiagBytes <= OnesUb);
static_assert(OnesUb + OnesBytes <= 131072U);
static_assert(DiagL1 + 4U * DiagBytes == OnesL1);
static_assert(OnesL1 + 2U * OnesBytes <= 20U * 16384U);
#if CRA_HYBRID_RESTORE_BF16
using RestoreT = bfloat16_t;
#else
using RestoreT = half; // LIMITED prototype, not the broad-range candidate.
#endif
} // namespace CraHybrid
