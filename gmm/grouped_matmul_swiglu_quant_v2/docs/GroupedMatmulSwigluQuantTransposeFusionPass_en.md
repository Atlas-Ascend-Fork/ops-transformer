# GroupedMatmulSwigluQuantTransposeFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:31:22.607Z pushedAt=2026-11-25T07:56:02.104Z nl=2 -->

## Fusion Pattern

In the figure below, `[Bitcast]` indicates an optional node. It is retained when present and is not eliminated by this pass. When absent, the corresponding source node is connected directly. The Transpose in the figure can also be TransposeD.

All patterns leave other inputs such as x and x_scale unchanged. After successful fusion, the operator's `transpose_weight` is set from `false` to `true`, and the operator takes over the transpose semantics of weight.

### Non-MX Quantization

In non-MX cases, only the transpose chain on the weight side is fused. The connections and nodes on the weight_scale side are not modified.

Fusion pattern 1: weight passes through a single Transpose or a transpose-equivalent Reshape. The transpose-type node is eliminated, and the optional Bitcast is retained.

![Non-MX: fusion of a single transpose-type node on weight](../../../docs/en/figures/GroupedMatmulSwigluQuantTransposeFusionPass_1.png)

Fusion pattern 2: weight passes through Reshape → Transpose → Reshape. When the entire chain is equivalent to an axis swap of weight, these three nodes are eliminated, and the optional Bitcast is retained.

![Non-MX: fusion of a two-segment Reshape transpose chain on weight](../../../docs/en/figures/GroupedMatmulSwigluQuantTransposeFusionPass_2.png)

### MX Quantization

#### Fusable Transpose Chain

In MX cases, both the weight side and the weight_scale side must match a fusable transpose chain for corresponding fusion to occur. There are two types of fusable transpose chains.

First type: a single Transpose/TransposeD, or a single transpose-equivalent Reshape.

A "single transpose-equivalent Reshape" means that at least one of the two dimensions to be swapped is 1. Only the shape is changed without rearranging data, producing the same result as a transpose. For example, weight reshaped from `[2, 128, 1]` to `[2, 1, 128]` is equivalent to swapping the last two dimensions.

![Fusable transpose chain: single transpose-type node](../../../docs/en/figures/GroupedMatmulSwigluQuantTransposeFusionPass_3.png)

Second type: Reshape → Transpose/TransposeD → Reshape. The entire chain must satisfy the shape and permutation checks for the specified axis swap. An arbitrary three-node chain cannot be treated as a fusable structure.

![Fusable transpose chain: two-segment Reshape with a middle Transpose](../../../docs/en/figures/GroupedMatmulSwigluQuantTransposeFusionPass_4.png)

For example, weight `[1, 128, 256] → [128, 256] → [256, 128] → [1, 256, 128]`, and MX scale `[1, 128, 4, 2] → [128, 4, 2] → [4, 128, 2] → [1, 4, 128, 2]`, respectively represent first removing the unit group axis, then completing the transpose, and finally restoring the group axis.

The two sides can each choose a different structure: both of the first type, both of the second type, or one side of the first type and the other of the second type. In the following text, "fusable transpose chain" is used to refer to both types uniformly, without enumerating the combinations one by one.

#### MXFP8

In the figure below, the weight side has no Bitcast. The weight_scale uses a byte carrier and is interpreted as E8M0 through Bitcast.

During fusion, the fusable transpose chains on both sides are eliminated correspondingly. After fusion, weight connects directly to the operator, while weight_scale still connects to the operator through Bitcast.

![MXFP8: corresponding elimination of transpose chains, retaining the scale Bitcast](../../../docs/en/figures/GroupedMatmulSwigluQuantTransposeFusionPass_5.png)

## Constraints

- The operator's `transpose_weight` attribute must be `false`. It is set to `true` after fusion. When it is already `true`, no fusion is performed.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
