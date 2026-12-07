# GroupedMatmulFinalizeRoutingTransposeFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:31:09.462Z pushedAt=2026-11-25T07:56:02.101Z nl=2 -->

## Fusion Pattern

In the figure below, `[Bitcast]` represents an optional node. It is preserved when present and is not eliminated by this Pass. When absent, the corresponding source node is connected directly. The Transpose in the figure can also be TransposeD.

No pattern modifies other inputs such as x and x_scale. After successful fusion, the operator's `transpose_w` is set from `false` to `true`, and the operator takes over the transpose semantics of weight.

### Non-MX Quantization

The non-MX scenario requires corresponding match of weight and weight_scale on both sides. weight_scale supports only the Reshape → Transpose → Reshape structure. The following are supported special graph structures. They do not mean that a non-MX quantization call necessarily generates this scale chain.

Fusion pattern 1: weight passes through a single Transpose or a transpose-equivalent Reshape, and weight_scale passes through Reshape → Transpose → Reshape. The transpose chains on both sides are eliminated correspondingly, and the existing Bitcast is preserved.

![Non-MX: corresponding fusion of weight single node and scale two-segment Reshape chain](../../../docs/en/figures/GroupedMatmulFinalizeRoutingTransposeFusionPass_1.png)

Fusion pattern 2: both weight and weight_scale pass through Reshape → Transpose → Reshape. The three-node transpose chains on both sides are eliminated correspondingly, and the existing Bitcast is preserved.

![Non-MX: corresponding fusion of two-segment Reshape transpose chains on both sides](../../../docs/en/figures/GroupedMatmulFinalizeRoutingTransposeFusionPass_2.png)

### MX Quantization

#### Fusible Transpose Chain

The MX scenario requires both weight and weight_scale to match a fusible transpose chain on both sides before corresponding fusion. There are two types of fusible transpose chains.

First type: a single Transpose/TransposeD, or a transpose-equivalent single Reshape.

"Transpose-equivalent single Reshape" means that at least one of the two dimensions to be swapped is 1. Only the shape is changed without rearranging data, producing the same result as a transpose. For example, weight is reshaped from `[2, 128, 1]` to `[2, 1, 128]`, which is equivalent to swapping the last two dimensions.

![Fusible transpose chain: single transpose-type node](../../../docs/en/figures/GroupedMatmulFinalizeRoutingTransposeFusionPass_3.png)

Second type: Reshape → Transpose/TransposeD → Reshape. The entire chain must satisfy the shape and permutation checks for the specified axis swap. An arbitrary three-node chain cannot be treated as a fusible structure.

![Fusible transpose chain: two-segment Reshape and intermediate Transpose](../../../docs/en/figures/GroupedMatmulFinalizeRoutingTransposeFusionPass_4.png)

For example, weight's `[1, 128, 256] → [128, 256] → [256, 128] → [1, 256, 128]`, and MX scale's `[1, 128, 4, 2] → [128, 4, 2] → [4, 128, 2] → [1, 4, 128, 2]`, respectively represent removing the unit group axis first, completing the transpose, and then restoring the group axis.

The two sides can select different structures: both first type, both second type, or one side first type and the other side second type. The term "fusible transpose chain" is used below to uniformly represent these two types of structures, without expanding each combination.

#### MXFP8

In the figure below, the weight side has no Bitcast. weight_scale uses a byte carrier and is interpreted as E8M0 through Bitcast.

During fusion, the fusible transpose chains on both sides are eliminated correspondingly. After fusion, weight connects directly to the operator, and weight_scale still connects to the operator through Bitcast.

![MXFP8: corresponding elimination of transpose chain, preserving scale's Bitcast](../../../docs/en/figures/GroupedMatmulFinalizeRoutingTransposeFusionPass_5.png)

#### MXFP4

The figure below represents the call path where weight uses a byte carrier, restores the logical FP4 shape through Bitcast and tail Reshape, and weight_scale is interpreted as E8M0 through Bitcast.

During fusion, the fusible transpose chains of weight and weight_scale are eliminated correspondingly. The Bitcast and tail packing Reshape of weight, and the Bitcast of weight_scale, are preserved. The shape, input description, and related Shape dependencies of the packing chain are updated.

![MXFP4: corresponding elimination of transpose chain, preserving Bitcast on both sides and weight packing Reshape](../../../docs/en/figures/GroupedMatmulFinalizeRoutingTransposeFusionPass_6.png)

The tail packing Reshape of weight does not belong to the "fusible transpose chain" and cannot be deleted together with the transpose chain.

## Constraints

- The operator's `transpose_w` attribute must be `false`, and is set to `true` after fusion. When it is already `true`, fusion is no longer performed.

### Handling Behavior of MXFP4 and MXFP8 Unit Axis Transpose

In the following, K and N refer to logical dimensions. For MXFP4 and MXFP8, the K axis of weight and the quantized block axis of weight_scale are not the same axis. `ceil(K/64)=1` means there is only one quantized block, and does not require `K=1`. Whether this GE Pass is triggered depends on whether the optimized transpose chains on both sides can match correspondingly.

#### MXFP4

When using a version that includes MXFP4 unit axis adaptation (TorchAir PR #4001), after the ND byte carrier transpose path satisfies its view and layout checks, the following scenarios are pre-handled by TorchAir:

- Dynamic graph: `N=1` or Scale block count `ceil(K/64)=1`, and the Scale transpose is reduced to an equivalent Reshape or the transpose between two unit axes has been omitted.
- Static graph: `N=1` and `ceil(K/64)=1`, the Weight transpose is reduced to an equivalent Reshape, and the transpose between two unit axes of Scale has been omitted.

After TorchAir processing, `transpose_w=true` has been set, and this node no longer triggers this GE Pass. Paths not taken over must still satisfy the aforementioned GE fusion patterns. The above conditions do not relax the operator's own shape constraints.

#### MXFP8

MXFP8 is not taken over by the above TorchAir MXFP4-specific logic. weight swaps the logical N and K axes, and weight_scale swaps the N axis and the quantized block axis. The unit axes are checked respectively:

- Dynamic graph: when weight's `K=1` or `N=1`, or weight_scale's `N=1` or `ceil(K/64)=1`, the corresponding unit axis transpose may be rewritten as Reshape or omitted. If the optimized transpose chains on both sides cannot match correspondingly, this GE Pass is not triggered.
- Static graph: when `K=N=1` and the identity transposes on both sides have been omitted, this GE Pass is not triggered. If a correspondingly matchable transpose chain (including equivalent Reshape) is still preserved, fusion can still be triggered.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
