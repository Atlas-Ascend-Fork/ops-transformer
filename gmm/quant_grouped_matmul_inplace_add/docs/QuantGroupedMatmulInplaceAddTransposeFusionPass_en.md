# QuantGroupedMatmulInplaceAddTransposeFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:31:55.744Z pushedAt=2026-11-25T07:56:02.107Z nl=2 -->

## Fusion Pattern

This fusion pass provides two modes for fusing Transpose and Reshape nodes, as shown in the following figure. The Transpose in the figure can also be TransposeD.

Fusion mode 1: In TT/TC quantization scenarios, eliminate the transpose-type nodes preceding x1. If there is a Bitcast, retain it; otherwise, directly connect the source node to the operator input.

![TT/TC quantized x1 transpose fusion](../../../docs/en/figures/QuantGroupedMatmulInplaceAddTransposeFusionPass_1.png)

Fusion mode 2: In MX quantization scenarios, eliminate the transpose-type nodes preceding x1 and scale1 together. If there is a Bitcast on either side, retain it; otherwise, directly connect the source node to the corresponding operator input.

![MX quantized x1 and scale1 supporting transpose fusion](../../../docs/en/figures/QuantGroupedMatmulInplaceAddTransposeFusionPass_2.png)

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT products
<!-- end id1 -->
