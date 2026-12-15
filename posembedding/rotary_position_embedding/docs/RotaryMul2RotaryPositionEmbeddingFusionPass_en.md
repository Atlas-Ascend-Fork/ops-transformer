# RotaryMul2RotaryPositionEmbeddingFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:50:24.387Z pushedAt=2026-11-25T07:56:02.270Z nl=2 -->

## Fusion Pattern

Replace the RotaryMul operator in the graph with the RotaryPositionEmbedding operator (mode=0), as shown in the following figure.

![](../../../docs/en/figures/RotaryMul2RotaryPositionEmbeddingFusionPass_1.png)

Input mapping: x/r1/r2 of RotaryMul map to x/cos/sin of RotaryPositionEmbedding respectively. The optional input rotate is not connected.

## Applicable Products

<!-- npu="950,960" id1 -->
Ascend 950PR&950DT products, Ascend 960DT products
<!-- end id1 -->

## Constraints

- Only RotaryMul operators with three inputs are matched (x, r1, and r2 are all required inputs).
- After fusion, the replacement subgraph re-derives the output shape based on the shape/dtype/format of the original inputs. If the derivation fails, the fusion is abandoned.
