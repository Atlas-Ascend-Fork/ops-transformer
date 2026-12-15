# InterleaveRope2RotaryPositionEmbeddingFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:48:57.710Z pushedAt=2026-11-25T07:56:02.255Z nl=2 -->

## Fusion Pattern

Replace the InterleaveRope operator in the graph with the RotaryPositionEmbedding operator (mode=3), as shown in the following figure.

![](../../../docs/en/figures/InterleaveRope2RotaryPositionEmbeddingFusionPass_1.png)

The inputs of InterleaveRope and RotaryPositionEmbedding correspond one-to-one (x/cos/sin). The optional input rotate is not connected.

## Applicable Products

<!-- npu="950,960" id1 -->
Ascend 950PR&950DT products, Ascend 960DT products
<!-- end id1 -->

## Constraints

- Match only InterleaveRope operators with 3 inputs (x, cos, and sin are all required inputs).
- After fusion, the replacement subgraph re-derives the output shape based on the shape/dtype/format of the original inputs. If derivation fails, fusion is abandoned.
