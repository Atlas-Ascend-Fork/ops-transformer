#pragma once
#include "cra_stage_debug_build_config.h"
// Read-only cache hints overlap admission metadata with existing initialization.
#ifndef CRA_ENTRY_METADATA_PREFETCH_ENABLE
#define CRA_ENTRY_METADATA_PREFETCH_ENABLE 1
#endif
// Physical Q128/K256; boundary-only admission and zero padding.
#ifndef CRA_GENERIC_TAIL_FALLBACK_ENABLE
#define CRA_GENERIC_TAIL_FALLBACK_ENABLE 1
#endif
// Packaged R67 defaults: the exact validated ON build profile.
// Command-line overrides remain available; no build-system changes are needed.
#ifndef CRA_UB_SCALAR_GAP_ENABLE
#define CRA_UB_SCALAR_GAP_ENABLE 1
#endif
#ifndef CRA_UB_LAZY_REFERENCE_ENABLE
#define CRA_UB_LAZY_REFERENCE_ENABLE 1
#endif
#ifndef CRA_QROW64_QKB_EARLY_ENABLE
#define CRA_QROW64_QKB_EARLY_ENABLE 1
#endif
#ifndef CRA_QROW64_V_GM_PREFETCH_ENABLE
#define CRA_QROW64_V_GM_PREFETCH_ENABLE 1
#endif
#ifndef CRA_UB_GUARD_FUSION_ENABLE
#define CRA_UB_GUARD_FUSION_ENABLE 1
#endif
#ifndef CRA_HYBRID_RESTORE_BF16
#define CRA_HYBRID_RESTORE_BF16 1
#endif
#ifndef CRA_QROW64_HYBRID_ENABLE
#define CRA_QROW64_HYBRID_ENABLE 1
#endif
#ifndef CRA_QROW64_CUBE_RESCALE_ENABLE
#define CRA_QROW64_CUBE_RESCALE_ENABLE 0
#endif
#ifndef CRA_QROW64_UB_CLEAN_ENABLE
#define CRA_QROW64_UB_CLEAN_ENABLE 1
#endif
#ifndef CRA_EXP_PRE_SHIFT_BITS
#define CRA_EXP_PRE_SHIFT_BITS 0
#endif
#ifndef CRA_PERFORMANCE_ONLY
#define CRA_PERFORMANCE_ONLY 0
#endif
#ifndef CRA_QROW64_KS_WINDOW_ENABLE
#define CRA_QROW64_KS_WINDOW_ENABLE 1
#endif
#ifndef CRA_QROW64_FIXCFG_REUSE_ENABLE
#define CRA_QROW64_FIXCFG_REUSE_ENABLE 1
#endif
#ifndef CRA_QROW64_V20_ENABLE
#define CRA_QROW64_V20_ENABLE 1
#endif
#ifndef CRA_FIXPIPE_SCALE_VECTOR_ENABLE
#define CRA_FIXPIPE_SCALE_VECTOR_ENABLE 0
#endif
#ifndef CRA_DENSE64_C0_RING_RAIL_ENABLE
#define CRA_DENSE64_C0_RING_RAIL_ENABLE 1
#endif
#ifndef CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE
#define CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE 1
#endif
#ifndef CRA_DENSE64_PPS_STREAM_ENABLE
#define CRA_DENSE64_PPS_STREAM_ENABLE 0
#endif
#ifndef CRA_DENSE64_QK_ADVANCE_ENABLE
#define CRA_DENSE64_QK_ADVANCE_ENABLE 1
#endif
#ifndef CRA_DENSE64_QPHASE_ENABLE
#define CRA_DENSE64_QPHASE_ENABLE 1
#endif
#ifndef CRA_DENSE64_COMPACT_P_ENABLE
#define CRA_DENSE64_COMPACT_P_ENABLE 1
#endif
#ifndef CRA_DENSE64_ORDERED_FIX_ENABLE
#define CRA_DENSE64_ORDERED_FIX_ENABLE 1
#endif
#ifndef CRA_DENSE64_ADDRESS_ABI_ENABLE
#define CRA_DENSE64_ADDRESS_ABI_ENABLE 1
#endif
#ifndef CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE
#define CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE 1
#endif
#ifndef CRA_DENSE64_STATIC_GROUP_ENABLE
#define CRA_DENSE64_STATIC_GROUP_ENABLE 1
#endif
#ifndef CRA_ENTRY_TILING_PREFETCH_ENABLE
#define CRA_ENTRY_TILING_PREFETCH_ENABLE 1
#endif
#ifndef CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE
#define CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE 1
#endif
#ifndef CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
#define CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE 1
#endif
#ifndef CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
#define CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE 1
#endif
#ifndef CRA_KV_PARTIAL_PV_STREAM_ENABLE
#define CRA_KV_PARTIAL_PV_STREAM_ENABLE 1
#endif
#ifndef CRA_TILE_READY_FUSED_PS_ENABLE
#define CRA_TILE_READY_FUSED_PS_ENABLE 1
#endif
#ifndef CRA_KV_OVERLAP_ENABLE
#define CRA_KV_OVERLAP_ENABLE 1
#endif
#ifndef CRA_KV_QUARTER_STREAM_ENABLE
#define CRA_KV_QUARTER_STREAM_ENABLE 1
#endif
#ifndef CRA_KV_HALF_PARALLEL_ENABLE
#define CRA_KV_HALF_PARALLEL_ENABLE 1
#endif
#ifndef CRA_TILE_READY_EXECUTOR_ENABLE
#define CRA_TILE_READY_EXECUTOR_ENABLE 1
#endif
#ifndef CRA_PIPELINE_QK_LOOKAHEAD
#define CRA_PIPELINE_QK_LOOKAHEAD 1
#endif
#ifndef CRA_PV_L0AB_ALIAS_ENABLE
#define CRA_PV_L0AB_ALIAS_ENABLE 0
#endif
#ifndef CRA_GMAX_EARLY
#define CRA_GMAX_EARLY 1
#endif
#ifndef CRA_FIXPIPE_AFFINE_ENABLE
#define CRA_FIXPIPE_AFFINE_ENABLE 1
#endif
#ifndef CRA_AFFINE_COEFF_FAST
#define CRA_AFFINE_COEFF_FAST 1
#endif
#ifndef CRA_QK_ORIENTATION_ENABLE
#define CRA_QK_ORIENTATION_ENABLE 1
#endif
#ifndef CRA_TILE_STREAM_ENABLE
#define CRA_TILE_STREAM_ENABLE 1
#endif
#ifndef CRA_PS_STATIC_PAIR_ENABLE
#define CRA_PS_STATIC_PAIR_ENABLE 0
#endif
#ifndef CRA_NEXT_K_STAGE_ENABLE
#define CRA_NEXT_K_STAGE_ENABLE 1
#endif
#ifndef CRA_PS_SEPARATE_VF_ENABLE
#define CRA_PS_SEPARATE_VF_ENABLE 1
#endif

#include "cra_cube_rescale_layout.h"
#include "cra_hybrid_layout.h"

// Remove legacy UB initialization only for the selected Q64 V20 executor.
#ifndef CRA_QROW64_UB_CLEAN_ENABLE
#define CRA_QROW64_UB_CLEAN_ENABLE 1
#endif
#if CRA_QROW64_UB_CLEAN_ENABLE != 0 && CRA_QROW64_UB_CLEAN_ENABLE != 1
#error CRA_QROW64_UB_CLEAN_ENABLE must be 0 or 1
#endif

// Separate K-scale windows reduce ND2NZ instruction-context pressure.
// OFF preserves the frozen Q64 V20/Fixpipe-reuse source path.
#ifndef CRA_QROW64_KS_WINDOW_ENABLE
#define CRA_QROW64_KS_WINDOW_ENABLE 0
#endif
#if CRA_QROW64_KS_WINDOW_ENABLE != 0 && CRA_QROW64_KS_WINDOW_ENABLE != 1
#error CRA_QROW64_KS_WINDOW_ENABLE must be 0 or 1
#endif

// Experimental first-tile-reference executor. This changes the numerical
// reference and remains opt-in until its supported numeric domain is closed.
#ifndef CRA_TILE_READY_EXECUTOR_ENABLE
#define CRA_TILE_READY_EXECUTOR_ENABLE 0
#endif
#if CRA_TILE_READY_EXECUTOR_ENABLE != 0 && CRA_TILE_READY_EXECUTOR_ENABLE != 1
#error CRA_TILE_READY_EXECUTOR_ENABLE must be 0 or 1
#endif
// K/V prefetch experiment. OFF preserves the frozen tile-ready executor.
#ifndef CRA_KV_OVERLAP_ENABLE
#define CRA_KV_OVERLAP_ENABLE 0
#endif
#if CRA_KV_OVERLAP_ENABLE != 0 && CRA_KV_OVERLAP_ENABLE != 1
#error CRA_KV_OVERLAP_ENABLE must be 0 or 1
#endif

// Split steady S tiles along KV across both AIVs; tile0 keeps its full owner.
#ifndef CRA_KV_HALF_PARALLEL_ENABLE
#define CRA_KV_HALF_PARALLEL_ENABLE 0
#endif
#if CRA_KV_HALF_PARALLEL_ENABLE != 0 && CRA_KV_HALF_PARALLEL_ENABLE != 1
#error CRA_KV_HALF_PARALLEL_ENABLE must be 0 or 1
#endif

// Stream each steady KV128 rail as two independently owned KV64 pieces.
#ifndef CRA_KV_QUARTER_STREAM_ENABLE
#define CRA_KV_QUARTER_STREAM_ENABLE 0
#endif
#if CRA_KV_QUARTER_STREAM_ENABLE != 0 && CRA_KV_QUARTER_STREAM_ENABLE != 1
#error CRA_KV_QUARTER_STREAM_ENABLE must be 0 or 1
#endif

// Reuse the existing direct-P fused Pscale path on steady KV64 pieces.
#ifndef CRA_TILE_READY_FUSED_PS_ENABLE
#define CRA_TILE_READY_FUSED_PS_ENABLE 0
#endif
#if CRA_TILE_READY_FUSED_PS_ENABLE != 0 && CRA_TILE_READY_FUSED_PS_ENABLE != 1
#error CRA_TILE_READY_FUSED_PS_ENABLE must be 0 or 1
#endif

// Consume the two steady P rails as separate native K128 PV reductions.
#ifndef CRA_KV_PARTIAL_PV_STREAM_ENABLE
#define CRA_KV_PARTIAL_PV_STREAM_ENABLE 0
#endif
#if CRA_KV_PARTIAL_PV_STREAM_ENABLE != 0 && CRA_KV_PARTIAL_PV_STREAM_ENABLE != 1
#error CRA_KV_PARTIAL_PV_STREAM_ENABLE must be 0 or 1
#endif

// Three S generations for the existing PA -> future QK -> PB schedule.
#ifndef CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
#define CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE 0
#endif
#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE != 0 && CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE != 1
#error CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE must be 0 or 1
#endif
#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
#define CRA_S3_SLOT_COUNT 3U
#define CRA_S3_SLOT_BYTES 49152U
#define CRA_S3_VIEW_HALF_ELEMENTS 73728U
#endif

// Deliver one complete, densely stored KV128 S half to each Vector rail.
#ifndef CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
#define CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE 0
#endif
#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE != 0 && CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE != 1
#error CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE must be 0 or 1
#endif
#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
#define CRA_DENSE_S3_SLOT_BYTES 40960U
#define CRA_DENSE_S3_VIEW_HALF_ELEMENTS 61440U
#endif

// Keep the full0 FIX configuration across the unchanged dense steady copies.
#ifndef CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE
#define CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE 0
#endif
#if CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE != 0 && CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE != 1
#error CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE must be 0 or 1
#endif

// Specialize only the two fixed Dense64 groups; keep the parent VF available.
#ifndef CRA_DENSE64_STATIC_GROUP_ENABLE
#define CRA_DENSE64_STATIC_GROUP_ENABLE 0
#endif
#if CRA_DENSE64_STATIC_GROUP_ENABLE != 0 && CRA_DENSE64_STATIC_GROUP_ENABLE != 1
#error CRA_DENSE64_STATIC_GROUP_ENABLE must be 0 or 1
#endif

// Remove only Dense64 group1's output-unreachable next-group work.
#ifndef CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE
#define CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE 0
#endif
#if CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE != 0 && CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE != 1
#error CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE must be 0 or 1
#endif

// Derive active P/PS/index pointers inside one existing common byte UB view.
#ifndef CRA_DENSE64_ADDRESS_ABI_ENABLE
#define CRA_DENSE64_ADDRESS_ABI_ENABLE 0
#endif
#if CRA_DENSE64_ADDRESS_ABI_ENABLE != 0 && CRA_DENSE64_ADDRESS_ABI_ENABLE != 1
#error CRA_DENSE64_ADDRESS_ABI_ENABLE must be 0 or 1
#endif

// Split each dense S half into two independently published, ordered quarters.
#ifndef CRA_DENSE64_ORDERED_FIX_ENABLE
#define CRA_DENSE64_ORDERED_FIX_ENABLE 0
#endif
#if CRA_DENSE64_ORDERED_FIX_ENABLE != 0 && CRA_DENSE64_ORDERED_FIX_ENABLE != 1
#error CRA_DENSE64_ORDERED_FIX_ENABLE must be 0 or 1
#endif

// Compact only the active Dense64 P quarters before restoring the existing L1 layout.
#ifndef CRA_DENSE64_COMPACT_P_ENABLE
#define CRA_DENSE64_COMPACT_P_ENABLE 0
#endif
#if CRA_DENSE64_COMPACT_P_ENABLE != 0 && CRA_DENSE64_COMPACT_P_ENABLE != 1
#error CRA_DENSE64_COMPACT_P_ENABLE must be 0 or 1
#endif

// Separate the two ordered Dense64 quarter UB phases without changing VF math.
#ifndef CRA_DENSE64_QPHASE_ENABLE
#define CRA_DENSE64_QPHASE_ENABLE 0
#endif
#if CRA_DENSE64_QPHASE_ENABLE != 0 && CRA_DENSE64_QPHASE_ENABLE != 1
#error CRA_DENSE64_QPHASE_ENABLE must be 0 or 1
#endif
#if CRA_DENSE64_QPHASE_ENABLE
#define CRA_DENSE_S3_QPHASE_QUARTER_HALF_STRIDE 8320U
#endif

// Publish each compact P data plane before the quarter's final Pscale ready.
#ifndef CRA_DENSE64_PPS_STREAM_ENABLE
#define CRA_DENSE64_PPS_STREAM_ENABLE 0
#endif
#if CRA_DENSE64_PPS_STREAM_ENABLE != 0 && CRA_DENSE64_PPS_STREAM_ENABLE != 1
#error CRA_DENSE64_PPS_STREAM_ENABLE must be 0 or 1
#endif
#if CRA_DENSE64_PPS_STREAM_ENABLE
#define CRA_DENSE64_PPS_DATA0_FLAG(quarter) ((quarter) == 0U ? 2U : 8U)
#define CRA_DENSE64_PPS_DATA1_FLAG(quarter) ((quarter) == 0U ? 7U : 15U)
#endif

// Submit each steady future QK before the current PV input waits.
#ifndef CRA_DENSE64_QK_ADVANCE_ENABLE
#define CRA_DENSE64_QK_ADVANCE_ENABLE 0
#endif
#ifndef CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE
#define CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE 0
#endif
#if CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE != 0 && CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE != 1
#error CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE must be 0 or 1
#endif
#if CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE && (!CRA_DENSE64_QK_ADVANCE_ENABLE || CRA_DENSE64_PPS_STREAM_ENABLE)
#error QK rail interleave requires QK advance and the original independent P/PS path
#endif
#if CRA_DENSE64_QK_ADVANCE_ENABLE != 0 && CRA_DENSE64_QK_ADVANCE_ENABLE != 1
#error CRA_DENSE64_QK_ADVANCE_ENABLE must be 0 or 1
#endif

// Hint the common base-tiling cache lines before entry object initialization.
#ifndef CRA_ENTRY_TILING_PREFETCH_ENABLE
#define CRA_ENTRY_TILING_PREFETCH_ENABLE 0
#endif
#if CRA_ENTRY_TILING_PREFETCH_ENABLE != 0 && CRA_ENTRY_TILING_PREFETCH_ENABLE != 1
#error CRA_ENTRY_TILING_PREFETCH_ENABLE must be 0 or 1
#endif

// Cube-resident accumulation on the unchanged direct-linear-v9 probability encoding.
#define CRA_P_SLOT_COUNT 20
#define CRA_OUTPUT_ACK_SYNC_MODE 4
#define CRA_OUTPUT_ACK_FLAG 1
// User-tunable exponent offset; folded into the existing Pscale constant.
#include "cra_exp_shift_config.h"

#ifndef CRA_QK_ORIENTATION_ENABLE
#define CRA_QK_ORIENTATION_ENABLE 0
#endif
#if CRA_QK_ORIENTATION_ENABLE != 0 && CRA_QK_ORIENTATION_ENABLE != 1
#error CRA_QK_ORIENTATION_ENABLE must be 0 or 1
#endif
#if CRA_QK_ORIENTATION_ENABLE
#define CRA_QK_ORIENT_TEMPLATE template <bool OrientQK>
#define CRA_QK_ORIENT_ARGS <OrientQK>
#define CRA_QK_ORIENT_MEMBER template
#define CRA_QK_LAYOUT_VALUE(oriented, legacy) ((OrientQK) ? (oriented) : (legacy))
#define CRA_QK_PROCESS_NAME ProcessImpl
#else
#define CRA_QK_ORIENT_TEMPLATE
#define CRA_QK_ORIENT_ARGS
#define CRA_QK_ORIENT_MEMBER
#define CRA_QK_LAYOUT_VALUE(oriented, legacy) legacy
#define CRA_QK_PROCESS_NAME Process
#endif

#ifndef CRA_TILE_STREAM_ENABLE
#define CRA_TILE_STREAM_ENABLE 0
#endif
#if CRA_TILE_STREAM_ENABLE != 0 && CRA_TILE_STREAM_ENABLE != 1
#error CRA_TILE_STREAM_ENABLE must be 0 or 1
#endif

// R2 independent experiments. Disabled paths preserve the frozen R1 branch.
#ifndef CRA_PS_STATIC_PAIR_ENABLE
#define CRA_PS_STATIC_PAIR_ENABLE 0
#endif
#if CRA_PS_STATIC_PAIR_ENABLE != 0 && CRA_PS_STATIC_PAIR_ENABLE != 1
#error CRA_PS_STATIC_PAIR_ENABLE must be 0 or 1
#endif
#ifndef CRA_NEXT_K_STAGE_ENABLE
#define CRA_NEXT_K_STAGE_ENABLE 0
#endif
#if CRA_NEXT_K_STAGE_ENABLE != 0 && CRA_NEXT_K_STAGE_ENABLE != 1
#error CRA_NEXT_K_STAGE_ENABLE must be 0 or 1
#endif

// R3: separate full256 post-anchor PS from the direct-P VF.
#ifndef CRA_PS_SEPARATE_VF_ENABLE
#define CRA_PS_SEPARATE_VF_ENABLE 0
#endif
#if CRA_PS_SEPARATE_VF_ENABLE != 0 && CRA_PS_SEPARATE_VF_ENABLE != 1
#error CRA_PS_SEPARATE_VF_ENABLE must be 0 or 1
#endif
#if CRA_PS_SEPARATE_VF_ENABLE && (CRA_PS_STATIC_PAIR_ENABLE || !CRA_TILE_STREAM_ENABLE)
#error Separate PS requires tile stream and disables static-pair Vector A
#endif

#if CRA_TILE_READY_EXECUTOR_ENABLE && \
    (!CRA_QK_ORIENTATION_ENABLE || (!CRA_PV_L0AB_ALIAS_ENABLE && !CRA_KV_OVERLAP_ENABLE) || \
     !CRA_FIXPIPE_AFFINE_ENABLE || !CRA_TILE_STREAM_ENABLE)
#error Tile-ready executor requires oriented QK, PV operand buffering, Fixpipe affine, and tile-stream storage
#endif
#if CRA_KV_OVERLAP_ENABLE && (!CRA_TILE_READY_EXECUTOR_ENABLE || !CRA_QK_ORIENTATION_ENABLE || \
                              CRA_PV_L0AB_ALIAS_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE || !CRA_TILE_STREAM_ENABLE)
#error K/V overlap requires tile-ready executor, oriented QK, single PV operand bank, Fixpipe affine, and tile-stream storage
#endif

#if CRA_KV_HALF_PARALLEL_ENABLE && \
    (!CRA_KV_OVERLAP_ENABLE || !CRA_TILE_READY_EXECUTOR_ENABLE || !CRA_QK_ORIENTATION_ENABLE || \
     CRA_PV_L0AB_ALIAS_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE || !CRA_TILE_STREAM_ENABLE)
#error KV half parallel requires the K/V overlap executor, oriented QK, single PV bank, Fixpipe affine, and tile-stream storage
#endif

#if CRA_KV_QUARTER_STREAM_ENABLE && \
    (!CRA_KV_HALF_PARALLEL_ENABLE || !CRA_KV_OVERLAP_ENABLE || !CRA_TILE_READY_EXECUTOR_ENABLE || \
     !CRA_QK_ORIENTATION_ENABLE || CRA_PV_L0AB_ALIAS_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE || !CRA_TILE_STREAM_ENABLE)
#error KV quarter stream requires dual rails, K/V overlap, tile-ready, oriented QK, single PV bank, Fixpipe affine, and tile-stream storage
#endif

#if CRA_TILE_READY_FUSED_PS_ENABLE && \
    (!CRA_KV_QUARTER_STREAM_ENABLE || !CRA_KV_HALF_PARALLEL_ENABLE || !CRA_KV_OVERLAP_ENABLE || \
     !CRA_TILE_READY_EXECUTOR_ENABLE || !CRA_QK_ORIENTATION_ENABLE || CRA_PV_L0AB_ALIAS_ENABLE || \
     !CRA_FIXPIPE_AFFINE_ENABLE || !CRA_TILE_STREAM_ENABLE)
#error Tile-ready fused PS requires KV quarter stream, dual rails, K/V overlap, oriented QK, single PV bank, Fixpipe affine, and tile-stream storage
#endif

#if CRA_KV_PARTIAL_PV_STREAM_ENABLE && \
    (!CRA_TILE_READY_FUSED_PS_ENABLE || !CRA_KV_QUARTER_STREAM_ENABLE || !CRA_KV_HALF_PARALLEL_ENABLE || \
     !CRA_KV_OVERLAP_ENABLE || !CRA_TILE_READY_EXECUTOR_ENABLE || !CRA_QK_ORIENTATION_ENABLE || \
     CRA_PV_L0AB_ALIAS_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE || !CRA_TILE_STREAM_ENABLE)
#error Partial PV stream requires fused PS, quarter rails, K/V overlap, tile-ready, oriented QK, single PV bank, Fixpipe affine, and tile-stream storage
#endif

#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE && !CRA_KV_PARTIAL_PV_STREAM_ENABLE
#error Three S generations require the partial PV stream
#endif

#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE && !CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
#error Dense S halves require the three-generation partial PV stream
#endif

#if CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE && !CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
#error Dense FIX configuration reuse requires dense S halves
#endif

#if CRA_ENTRY_TILING_PREFETCH_ENABLE && !CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE
#error Entry tiling prefetch requires dense FIX configuration reuse
#endif

#if CRA_DENSE64_STATIC_GROUP_ENABLE && (!CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE || !CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE)
#error Static Dense64 groups require dense S and FIX configuration reuse
#endif

#if CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE && !CRA_DENSE64_STATIC_GROUP_ENABLE
#error Dense64 lookahead trimming requires static groups
#endif

#if CRA_DENSE64_ADDRESS_ABI_ENABLE && \
    (!CRA_DENSE64_STATIC_GROUP_ENABLE || !CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE || \
     !CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE || !CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE)
#error Dense64 address ABI requires the affine trimmed static Dense FIX stack
#endif

#if CRA_DENSE64_ORDERED_FIX_ENABLE && \
    (!CRA_DENSE64_ADDRESS_ABI_ENABLE || !CRA_DENSE64_STATIC_GROUP_ENABLE || !CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE || \
     !CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE || !CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE)
#error Ordered Dense64 FIX requires the address ABI and affine trimmed static Dense FIX stack
#endif

#if CRA_DENSE64_COMPACT_P_ENABLE && \
    (!CRA_DENSE64_ORDERED_FIX_ENABLE || !CRA_DENSE64_ADDRESS_ABI_ENABLE || !CRA_DENSE64_STATIC_GROUP_ENABLE || \
     !CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE || !CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE || \
     !CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE)
#error Compact Dense64 P requires the ordered S64 and affine address-ABI Dense FIX stack
#endif

#if CRA_DENSE64_QPHASE_ENABLE && \
    (!CRA_DENSE64_ORDERED_FIX_ENABLE || !CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE || !CRA_DENSE64_ADDRESS_ABI_ENABLE)
#error Dense64 quarter phase requires the ordered trimmed address-ABI stack
#endif

#if CRA_DENSE64_PPS_STREAM_ENABLE && \
    (!CRA_DENSE64_QPHASE_ENABLE || !CRA_DENSE64_COMPACT_P_ENABLE || !CRA_DENSE64_ORDERED_FIX_ENABLE || \
     !CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE || !CRA_DENSE64_ADDRESS_ABI_ENABLE || !CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE || \
     !CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE)
#error Dense64 PPS streaming requires the frozen qphase compact ordered address-ABI Dense affine stack
#endif

#if CRA_DENSE64_QK_ADVANCE_ENABLE && \
    (!CRA_DENSE64_QPHASE_ENABLE || !CRA_DENSE64_COMPACT_P_ENABLE || !CRA_DENSE64_ORDERED_FIX_ENABLE || \
     !CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE || !CRA_DENSE64_ADDRESS_ABI_ENABLE || !CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE || \
     !CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE || !CRA_KV_OVERLAP_ENABLE || !CRA_QK_ORIENTATION_ENABLE || \
     !CRA_FIXPIPE_AFFINE_ENABLE || CRA_PV_L0AB_ALIAS_ENABLE)
#error Advanced Dense64 QK requires the qphase compact ordered affine stack and nonaliased QK/PV operands
#endif

// Five C0 score quarters and independent per-rail K ready/read leases.
#ifndef CRA_DENSE64_C0_RING_RAIL_ENABLE
#define CRA_DENSE64_C0_RING_RAIL_ENABLE 0
#endif
#if CRA_DENSE64_C0_RING_RAIL_ENABLE != 0 && CRA_DENSE64_C0_RING_RAIL_ENABLE != 1
#error CRA_DENSE64_C0_RING_RAIL_ENABLE must be 0 or 1
#endif
#if CRA_DENSE64_C0_RING_RAIL_ENABLE && (!CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE || !CRA_DENSE64_QPHASE_ENABLE || \
                                        CRA_DENSE64_PPS_STREAM_ENABLE || CRA_PV_L0AB_ALIAS_ENABLE)
#error C0 ring requires rail QK, qphase, ordinary PPS and disjoint PV operands
#endif

// Spatial query-row ownership. Disabled keeps the frozen dense executor.
#ifndef CRA_QROW64_V20_ENABLE
#define CRA_QROW64_V20_ENABLE 0
#endif
#if CRA_QROW64_V20_ENABLE != 0 && CRA_QROW64_V20_ENABLE != 1
#error CRA_QROW64_V20_ENABLE must be 0 or 1
#endif
#if CRA_QROW64_V20_ENABLE && \
    (!CRA_DENSE64_QK_ADVANCE_ENABLE || !CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE || !CRA_QK_ORIENTATION_ENABLE || \
     !CRA_FIXPIPE_AFFINE_ENABLE || CRA_FIXPIPE_SCALE_VECTOR_ENABLE || CRA_PV_L0AB_ALIAS_ENABLE)
#error Query64 V20 requires the independent advanced affine Fixpipe stack
#endif

// Keep the unchanged score layout configuration across steady S transfers.
#ifndef CRA_QROW64_FIXCFG_REUSE_ENABLE
#define CRA_QROW64_FIXCFG_REUSE_ENABLE 0
#endif
#if CRA_QROW64_FIXCFG_REUSE_ENABLE != 0 && CRA_QROW64_FIXCFG_REUSE_ENABLE != 1
#error CRA_QROW64_FIXCFG_REUSE_ENABLE must be 0 or 1
#endif
#if CRA_QROW64_FIXCFG_REUSE_ENABLE && !CRA_QROW64_V20_ENABLE
#error Query64 Fixpipe configuration reuse requires Query64 V20
#endif
#if CRA_QROW64_KS_WINDOW_ENABLE && (!CRA_QROW64_V20_ENABLE || !CRA_QROW64_FIXCFG_REUSE_ENABLE)
#error K scale windows require the frozen Query64 V20 Fixpipe-reuse stack
#endif

// Advance V GM-to-L1 submission without changing the K/V MTE2 FIFO order.
#ifndef CRA_QROW64_V_GM_PREFETCH_ENABLE
#define CRA_QROW64_V_GM_PREFETCH_ENABLE 0
#endif
#if CRA_QROW64_V_GM_PREFETCH_ENABLE != 0 && CRA_QROW64_V_GM_PREFETCH_ENABLE != 1
#error CRA_QROW64_V_GM_PREFETCH_ENABLE must be 0 or 1
#endif
#if CRA_QROW64_V_GM_PREFETCH_ENABLE && (!CRA_QROW64_V20_ENABLE || CRA_QROW64_CUBE_RESCALE_ENABLE)
#error V GM prefetch requires the Query64 two-bank V executor
#endif

// Fill the current PV preparation window with the already-loaded QK B rail.
#ifndef CRA_QROW64_QKB_EARLY_ENABLE
#define CRA_QROW64_QKB_EARLY_ENABLE 0
#endif
#if CRA_QROW64_QKB_EARLY_ENABLE != 0 && CRA_QROW64_QKB_EARLY_ENABLE != 1
#error CRA_QROW64_QKB_EARLY_ENABLE must be 0 or 1
#endif
#if CRA_QROW64_QKB_EARLY_ENABLE && \
    (!CRA_QROW64_V20_ENABLE || !CRA_QROW64_HYBRID_ENABLE || !CRA_QROW64_STATE_QUEUE_ENABLE || \
     !CRA_QK_ORIENTATION_ENABLE || CRA_QROW64_CUBE_RESCALE_ENABLE || CRA_PV_L0AB_ALIAS_ENABLE)
#error Early QKB requires the independent Query64 hybrid queue and disjoint QK/PV operands
#endif

// Keep each quiet row's reference until that row itself crosses TriggerGap.
// The OFF branch preserves the frozen R63 running-prefix/snapshot code.
#ifndef CRA_UB_LAZY_REFERENCE_ENABLE
#define CRA_UB_LAZY_REFERENCE_ENABLE 0
#endif
#if CRA_UB_LAZY_REFERENCE_ENABLE != 0 && CRA_UB_LAZY_REFERENCE_ENABLE != 1
#error CRA_UB_LAZY_REFERENCE_ENABLE must be 0 or 1
#endif
#if CRA_UB_LAZY_REFERENCE_ENABLE && \
    (!CRA_QROW64_V20_ENABLE || !CRA_QROW64_HYBRID_ENABLE || !CRA_QROW64_STATE_QUEUE_ENABLE || \
     !CRA_UB_GUARD_FUSION_ENABLE || CRA_QROW64_CUBE_RESCALE_ENABLE)
#error Lazy reference requires the fused Query64 UB-history queue
#endif

// Reduce the maximum gap in V, then compare the positive half bits in Scalar.
#ifndef CRA_UB_SCALAR_GAP_ENABLE
#define CRA_UB_SCALAR_GAP_ENABLE 0
#endif
#if CRA_UB_SCALAR_GAP_ENABLE != 0 && CRA_UB_SCALAR_GAP_ENABLE != 1
#error CRA_UB_SCALAR_GAP_ENABLE must be 0 or 1
#endif
#if CRA_UB_SCALAR_GAP_ENABLE && \
    (!CRA_UB_LAZY_REFERENCE_ENABLE || !CRA_UB_GUARD_FUSION_ENABLE || !CRA_QROW64_HYBRID_ENABLE || \
     !CRA_QROW64_STATE_QUEUE_ENABLE || CRA_HYBRID_TRIGGER_GAP != 16)
#error Scalar gap requires the lazy fused UB queue and TriggerGap16
#endif

// Current metadata FD backend and independently selectable coalescing experiment.
#ifndef CRA_LATEST_FD_ENABLE
#define CRA_LATEST_FD_ENABLE 1
#endif
#ifndef CRA_FD_COALESCE_ENABLE
#define CRA_FD_COALESCE_ENABLE 0
#endif

// Correctness fallback until the pre-existing multi-core V20 failure is isolated.
#ifndef CRA_LATEST_MULTICORE_FALLBACK_ENABLE
#define CRA_LATEST_MULTICORE_FALLBACK_ENABLE 1
#endif
