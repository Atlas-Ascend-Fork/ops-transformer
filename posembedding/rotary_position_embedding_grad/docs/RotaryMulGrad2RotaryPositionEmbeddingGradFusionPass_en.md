# RotaryMulGrad2RotaryPositionEmbeddingGradFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:50:59.542Z pushedAt=2026-11-25T07:56:02.280Z nl=2 -->

## Fusion Pattern

Replace the RotaryMulGrad operator in the graph with the RotaryPositionEmbeddingGrad operator (mode=0), as shown in the following figure.

![](../../../docs/en/figures/RotaryMulGrad2RotaryPositionEmbeddingGradFusionPass_1.png)

Input mapping: dy/r1/r2/x of RotaryMulGrad map to dy/cos/sin/x of RotaryPositionEmbeddingGrad respectively. Outputs dx/dr1/dr2 correspond to dx/dcos/dsin respectively.

## Applicable Products

<!-- npu="950,960" id1 -->
Ascend 950PR&950DT products, Ascend 960DT products
<!-- end id1 -->

## Constraints

- Only the RotaryMulGrad operator with 4 inputs is matched (x, r1, r2, and dy are all required inputs).
- The optional attribute need_backward (default true) of RotaryMulGrad determines whether x is connected to the fusion node. When need_backward is true, x is connected.
  When need_backward is false, x is not connected, and the optional input x of RotaryPositionEmbeddingGrad is empty.
- After fusion, the replaced subgraph re-derives the output shape based on the shape/dtype/format of the original inputs. If the derivation fails, the fusion is abandoned.
