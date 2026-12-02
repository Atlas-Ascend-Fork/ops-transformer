# ChunkKdaFwd Design

## 1 Goal and compatibility

The [README](../README_en.md) and [ACLNN reference](aclnnChunkKdaFwd_en.md) define the supported inputs.
Existing ACLNN signatures, Python keyword arguments, metadata compatibility and the 12 returned slots are preserved.
The supported domain is narrowed to equal K/V dimensions of 64 or 128 and chunk size 64.

## 2 Execution

The existing Python wrapper calls the unchanged two-stage ACLNN API, which selects the single-launch or staged path.
The device computation contains Gate/Prepare, Post-WU, FwdH and Finalize stages.
A2/A3 use one physical launch. A5 dense, aligned BF16 128-dimensional inputs also use one launch.
Other multi-chunk A5 inputs use four launches of the internal `ChunkKdaFwdStage` operator, resetting event state at each launch boundary.
Only the internal operator takes `stage`, `qg_scaled` and `u_seed`. The original `ChunkKdaFwd` definition keeps its 11 outputs and seven attributes.

Gate produces FP32 chunk-local log2 cumulative decay. Prepare computes Aqk/Akk, gated Query and W/U seeds.
Post-WU computes `w = Akk @ w_seed`, `u = Akk @ u_seed` and the decayed Key.
FwdH computes `v_new = u - w @ h_prev` and the FP32 recurrent state update.
Finalize computes `attn_out = qg_scaled @ h + Aqk @ v_new`.
GVA maps consecutive value-head groups to their shared q/k head.
FwdH uses private helpers within this operator.

## 3 Storage and outputs

Final attention output is sequence-major; other token intermediates are head-major. Chunk states are chunk-major.
State transpose and optional output conditions follow the existing API. Python returns the original initial-state object in slot 12.
Single-launch hidden outputs use kernel workspace. Cross-launch intermediates use executor-owned GM tensors, reusing public output storage when supplied.
The additional private L0 outputs do not change the 11 ACLNN tensor output slots.

## 4 Tiling and validation

`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` declare the `FAST_K128` boolean parameter.
Host code uses `GET_TPL_TILING_KEY`, and the device entry instantiates the generic 64-dimensional or specialized 128-dimensional template.
The internal operator uses `stage` as a runtime attribute.

Validation uses the original 50 ST cases and their unchanged data, CPU references and precision standards on A2/A5.
Additional checks cover Python compatibility, optional outputs, layouts, parameter rejection and issue #8394 completion.
