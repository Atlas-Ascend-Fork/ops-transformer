# GroupedMatmulTransFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:26:41.777Z pushedAt=2026-11-25T07:56:02.059Z nl=2 -->

## Fusion Pattern

### Fusion Mode 1

Remove Transpose or TransposeD from the graph, and add the x/weight transpose information to the operator attributes. See the following figure.

The products supported by this fusion mode are as follows:
<!-- npu="950" id4 -->
Ascend 950PR&950DT products
<!-- end id4 -->
**Scenario 1**:

![](../../../docs/en/figures/GroupedMatmulTransFusionPass_1.png)

**Use case 2**:

![](../../../docs/en/figures/GroupedMatmulTransFusionPass_2.png)

<!-- npu="950,A3,910b" id1 -->
### Fusion Mode 2

Remove the Reshape+Transpose/TransposeD+Reshape before x/weight from the graph, and carry the x/weight transpose information as operator attributes. See the following figure.

The products supported by this fusion mode are as follows:

<!-- npu="910b" id2 -->
Atlas A2 products
<!-- end id2 -->

<!-- npu="A3" id3 -->
Atlas A3 products
<!-- end id3 -->

<!-- npu="950" id6 -->
Ascend 950PR&950DT products
<!-- end id6 -->

**Scenario 1**:

![](../../../docs/en/figures/GroupedMatmulTransFusionPass_3.png)

**Use case 2**:

![](../../../docs/en/figures/GroupedMatmulTransFusionPass_4.png)

<!-- end id1 -->
<!-- npu="950" id5 -->
### Fusion Mode 3

In the pseudo-quantization scenario of Ascend 950PR&950DT products, remove the Reshape+Transpose/TransposeD+Reshape before weight/antiquantScale from the graph, and carry the weight transpose information as operator attributes. See the following figure.

The products supported by this fusion mode are as follows:
<!-- npu="950" id7 -->
Ascend 950PR&950DT products
<!-- end id7 -->

![](../../../docs/en/figures/GroupedMatmulTransFusionPass_5.png)

### Fusion Mode 4

In the MX/GB quantization scenario of Ascend 950PR&950DT products, the fusion mode removes Transpose or TransposeD from the graph, and carries the transpose information of x and weight as operator attributes. See the following figure:

The products supported by this fusion mode are as follows:
<!-- npu="950" id8 -->
Ascend 950PR&950DT products
<!-- end id8 -->

![](../../../docs/en/figures/GroupedMatmulTransFusionPass_6.png)

>[!NOTE]Note
>In the MX/GB quantization scenario of Ascend 950PR&950DT products, scale follows the transpose information of weight, and pertokenScale follows the transpose information of x.
<!-- end id5 -->

## Constraints

- Only the scenario where input x is a single tensor, weight is a single tensor, and y is a single tensor is supported (a single tensor means the tensorList input contains only one tensor).
- Transpose/TransposeD supports the transpose of the second and third axes.
