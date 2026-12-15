# ApplyRotaryPosEmbTensorMoveFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:48:26.631Z pushedAt=2026-11-25T07:56:02.252Z nl=2 -->

## Fusion Pattern

Delete the redundant TensorMove nodes before the query/key inputs of the ApplyRotaryPosEmb operator (TensorMove is an identity copy), and connect their upstream producers directly to the ApplyRotaryPosEmb inputs, as shown in the following figure.

![](../../../docs/en/figures/ApplyRotaryPosEmbTensorMoveFusionPass_1.png)

During fusion, the input/output control edges of the TensorMove nodes are transferred to the ApplyRotaryPosEmb node to keep the execution order unchanged. Because TensorMove is an identity copy, the input description of ApplyRotaryPosEmb does not need to be refreshed.

## Constraints

- No platform gating. It takes effect on all platforms that support the ApplyRotaryPosEmb graph mode (for example, Ascend 950PR&950DT and Ascend 960DT products).
- Only the TensorMove nodes before the query (input 0) and key (input 1) inputs of ApplyRotaryPosEmb are processed. The cos/sin inputs are not processed.
- The output of TensorMove can only be consumed by this ApplyRotaryPosEmb node (single consumer). Otherwise no fusion is performed.
- The corresponding output of the TensorMove upstream producer can only be consumed by this TensorMove node (single consumer). Otherwise no fusion is performed.
- The query and key paths are determined independently. If one path meets the condition, that path is fused.
