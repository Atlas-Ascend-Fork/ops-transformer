# BlockSparseAttentionGrad

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:34:50.034Z pushedAt=2026-11-25T07:56:01.716Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 inference products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310b" id6 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="310p" id7 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id7 -->
<!-- npu="910" id8 -->
- <term>Atlas training products</term>: Not supported
<!-- end id8 -->

## Function

- **Description**: Computes the backward gradients dq, dk, and dv of block sparse attention. blockSparseMaskOptional specifies the KV blocks participating in computation for each Q block. The Q and KV directions are blocked independently.

  Compared with [aclnnBlockSparseAttentionGrad](aclnnBlockSparseAttentionGrad_en.md), this API adds six Tensor parameters: qDequantScaleOptional, kDequantScaleOptional, vDequantScaleOptional, doDequantScaleOptional, pQuantScaleOptional, and dsQuantScaleOptional, and the quantMode mode parameter. The parameter list of the original API remains unchanged and supports only FP16/BF16. All HiF8 quantization functions are provided through V2.

  quantMode=0 uses FP16/BF16, and all six scales are passed as nullptr. quantMode=5 uses HiF8 per-tensor, and all six scales must be passed. The mode must be consistent with the input dtype. quantMode is passed through V2 ACLNN and L0 to the attribute of the same name in the underlying BlockSparseAttentionGrad (default value 0). Tiling verifies that the mode is consistent with the dtype and selects the HiF8 or non-quantized kernel accordingly. The six scales are passed in as Tensor inputs. The original ACLNN internally passes quantMode=0, and the original parameter list remains unchanged. HiF8 is supported only on <term>Ascend 950PR&950DT products</term>.

- **Formula**: Let $Q$, $K$, and $V$ denote query, key, and value, $O$ denote the forward output attentionOut, $dO$ denote the upstream gradient dout, and $\alpha$ denote scaleValue. At the positions reserved by the mask, the attention probability $P$ is reconstructed using the forward output softmaxLse.

  $$
  S = \alpha Q K^{T}, \quad P_{ij} = \exp(S_{ij} - \mathrm{softmaxLse}_i)
  $$

  At masked positions, $P_{ij}=0$. For each Q token, sum along headDim to obtain $\delta_i$, and then compute the input gradient $dS$ of softmax.

  $$
  \delta_i = \sum_{h} dO_{ih} O_{ih}, \quad dP = dO V^{T}, \quad dS_{ij} = P_{ij}(dP_{ij} - \delta_i)
  $$

  $$
  dQ = \alpha dS K, \quad dK = \alpha dS^{T}Q, \quad dV = P^{T}dO
  $$

In GQA and MQA use cases, multiple Q heads share the same KV head. dK and dV are accumulated across the Q heads that share the KV head.

### HiF8 Quantization Computation

This section applies only to `quantMode=5` of V2. The original API cannot pass in HiF8 or quantization parameters.

In the following, Q8, K8, V8, and dO8 represent the values corresponding to the HiF8 encoding (not yet multiplied by the dequantization factor), and O represents the BF16 attentionOut. qDequantScaleOptional, kDequantScaleOptional, vDequantScaleOptional, and doDequantScaleOptional are input dequantization factors that satisfy:

```text
Q = Q8 * qDequantScaleOptional
K = K8 * kDequantScaleOptional
V = V8 * vDequantScaleOptional
dOut = dO8 * doDequantScaleOptional
```

At the valid positions reserved by blockSparseMask, P is reconstructed using the softmaxLse corresponding to this input and sparse mode, and the softmax gradient is computed in FP32:

```text
S = (Q8 @ K8^T) * (scaleValue * qDequantScaleOptional * kDequantScaleOptional)
P = exp(S - softmaxLse)
delta = rowsum((dO8 * doDequantScaleOptional) * O)
dP = (dO8 @ V8^T) * (doDequantScaleOptional * vDequantScaleOptional)
dS = (dP - delta) * P
```

where `@` denotes matrix multiplication, `*` denotes element-wise multiplication or scalar multiplication, and rowsum performs reduction along HeadDim. P and dS are converted to HiF8 before being fed into the subsequent matrix multiplication. The P used to compute dS retains FP32 values:

```text
P8 = HiF8(P * pQuantScaleOptional)
dS8 = HiF8(dS * dsScaleUsed)
dV = (P8^T @ dO8) * (doDequantScaleOptional / pQuantScaleOptional)
dQ = (dS8 @ K8) * (scaleValue * kDequantScaleOptional / dsScaleUsed)
dK = (dS8^T @ Q8) * (scaleValue * qDequantScaleOptional / dsScaleUsed)
```

`pQuantScaleOptional` is a quantization multiplier, not a dequantization factor. When `dsQuantScaleOptional > 0`, `dsScaleUsed = dsQuantScaleOptional`. When `dsQuantScaleOptional == 0`, the kernel independently reduces dS for each valid sparse task. The current dynamic scaling rule is:

```text
amax = max(abs(dS_task))
dsScaleUsed = 16384 / amax    # amax > 1e-12
dsScaleUsed = 1              # amax <= 1e-12
```

Dynamic reduction contains only the valid elements of the task, not the tail block padding region. The valid elements of the same task share one quantization multiplier, and the scaling granularity is the sparse task. The dQ/dK/dV contributions of each task restore the scale and are accumulated, and the final output is BF16.

### Data Layout

qInputLayout specifies the axis order of query, dout, attentionOut, and dq. kvInputLayout specifies the axis order of key, value, dk, and dv. B denotes the batch size, N denotes the number of attention heads, S denotes the sequence length, D denotes the dimension of each head, and T denotes the total number of tokens after concatenating each sample along the token axis.

| Product | Supported Q/KV layouts |
| --- | --- |
| <term>Ascend 950PR&950DT products</term> | BNSD, BSND, TND |
| <term>Atlas A2 training products</term>, <term>Atlas A3 training products</term> | BNSD, TND |

qInputLayout and kvInputLayout must be consistent. For the axis order of softmaxLse, see the parameter table.

## Prototype

This API adopts a [two-phase call](../../../docs/en/context/two_phase_api.md). Include the header file `aclnnop/aclnn_block_sparse_attention_grad_v2.h`. First call aclnnBlockSparseAttentionGradV2GetWorkspaceSize to obtain the Device-side workspace size and executor, and then call aclnnBlockSparseAttentionGradV2 to perform computation.

```c++
aclnnStatus aclnnBlockSparseAttentionGradV2GetWorkspaceSize(
    const aclTensor* dout, const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* attentionOut, const aclTensor* softmaxLse, const aclTensor* blockSparseMaskOptional,
    const aclTensor* attenMaskOptional, const aclIntArray* blockShapeOptional,
    const aclIntArray* actualSeqLengthsOptional, const aclIntArray* actualSeqLengthsKvOptional,
    const aclTensor* qDequantScaleOptional, const aclTensor* kDequantScaleOptional,
    const aclTensor* vDequantScaleOptional, const aclTensor* doDequantScaleOptional,
    const aclTensor* pQuantScaleOptional, const aclTensor* dsQuantScaleOptional,
    char* qInputLayout, char* kvInputLayout, int64_t numKeyValueHeads, int64_t maskType, double scaleValue,
    int64_t preTokens, int64_t nextTokens, int64_t quantMode, aclTensor* dq, aclTensor* dk, aclTensor* dv,
    uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnBlockSparseAttentionGradV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream);
```

## aclnnBlockSparseAttentionGradV2GetWorkspaceSize

The following parameters all belong to V2. The "Optional" in the name does not mean that they can be omitted in all modes: when quantMode=5, all six scales must be passed; when quantMode=0, all six scales are passed as nullptr.

- **Parameters**

  <table>
  <colgroup>
      <col style="width: 170px">
      <col style="width: 120px">
      <col style="width: 271px">
      <col style="width: 330px">
      <col style="width: 223px">
      <col style="width: 101px">
      <col style="width: 190px">
      <col style="width: 145px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
        <th>Instruction</th>
        <th>Data Type</th>
        <th>Data Format</th>
        <th>Dimension (shape)</th>
        <th>Non-contiguous Tensor</th>
      </tr>
  </thead>
  <tbody>
      <tr>
        <td>dout (aclTensor*)</td>
        <td>Input</td>
        <td>Upstream gradient of the forward output attentionOut.</td>
        <td>The shape is consistent with query.</td>
        <td>quantMode=0: FLOAT16, BFLOAT16; quantMode=5: HIFLOAT8</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>query (aclTensor*)</td>
        <td>Input</td>
        <td>Query vector in attention computation, i.e., the one in the formula.</td>
        <td>Empty tensor not supported.<br>Supported shapes: <ul><li>TND: [totalQTokens, headNum, headDim].</li><li>BNSD: [batch, headNum, maxQSeqLength, headDim].</li><li>BSND: [batch, maxQSeqLength, headNum, headDim].</li></ul></td>
        <td>quantMode=0: FLOAT16, BFLOAT16; quantMode=5: HIFLOAT8</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>key (aclTensor*)</td>
        <td>Input</td>
        <td>Key vector in attention computation, i.e., the one in the formula.</td>
        <td>Empty tensor not supported.<br>Supported shapes: <ul><li>TND: [totalKTokens, numKeyValueHeads, headDim].</li><li>BNSD: [batch, numKeyValueHeads, maxKvSeqLength, headDim].</li><li>BSND: [batch, maxKvSeqLength, numKeyValueHeads, headDim].</li></ul></td>
        <td>quantMode=0: FLOAT16, BFLOAT16; quantMode=5: HIFLOAT8</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>value (aclTensor*)</td>
        <td>Input</td>
        <td>Value vector in attention computation, i.e., the one in the formula.</td>
        <td>Empty tensor not supported.<br>Supported shapes: <ul><li>TND: [totalVTokens, numKeyValueHeads, headDim].</li><li>BNSD: [batch, numKeyValueHeads, maxKvSeqLength, headDim].</li><li>BSND: [batch, maxKvSeqLength, numKeyValueHeads, headDim].</li></ul></td>
        <td>quantMode=0: FLOAT16, BFLOAT16; quantMode=5: HIFLOAT8</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>attentionOut (aclTensor*)</td>
        <td>Input</td>
        <td>Output of forward block sparse attention.</td>
        <td>The shape is consistent with query. For the HiF8 path, pass BFLOAT16. For the FP16/BF16 path, the data type is the same as that of query.</td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>softmaxLse (aclTensor*)</td>
        <td>Input</td>
        <td>Softmax log-sum-exp obtained from forward computation. Each Q token and each Q head corresponds to one value.</td>
        <td>TND passes [totalQTokens, headNum], and BNSD passes [batch, headNum, maxQSeqLength]. In BSND, the FP16/BF16 path still passes [batch, headNum, maxQSeqLength], while the HiF8 path passes [batch, maxQSeqLength, headNum] as in the forward pass. A dimension of size 1 can be appended to the end of any of the above shapes.</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>2/3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>blockSparseMaskOptional (aclTensor*)</td>
        <td>Input</td>
        <td>Block sparse mask that specifies the KV blocks participating in computation for each Q block.</td>
        <td>The two APIs share the same specification. Mandatory. The shape is [batch, headNum, qBlockNum, kvBlockNum]. headNum is the number of Q heads, not the number of KV heads in GQA. For TND, batch is the number of samples. The number of blocks is rounded up based on the maximum single-sample length in the corresponding direction. See Constraints. Only 0/1 is used: 1 reserves and 0 skips. Pass all 1s when all blocks participate. It is a block-level boolean mask, not a list of sparse block indices.</td>
        <td>BOOL, UINT8</td>
        <td>ND</td>
        <td>4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>attenMaskOptional (aclTensor*)</td>
        <td>Input</td>
        <td>Valid prefix length of each logical block. Together with blockSparseMaskOptional, it determines the tokens participating in computation.</td>
        <td>When maskType is 0, <code>nullptr</code> must be passed in. When maskType is 1, [batch, headNum, M, 2] must be passed in, where M ≥ max(qBlockNum, kvBlockNum). <code>[b, n, i, 0]</code> and <code>[b, n, i, 1]</code> are the valid prefix lengths of the i-th Q block and the i-th KV block, respectively. The value range is 0 to the block size in the corresponding direction. Only valid tokens are computed for the tail block. Blocks with a prefix length of 0 are skipped.</td>
        <td>INT32</td>
        <td>ND</td>
        <td>4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>blockShapeOptional (aclIntArray*)</td>
        <td>Input</td>
        <td>Sparse block size in the Q and KV directions.</td>
        <td>Mandatory. The array contains at least two elements. The first two elements are blockShapeX and blockShapeY, respectively. Both must be greater than 0. For the FP16/BF16 path on Ascend 950, both must be positive integer multiples of 16, for example [48, 80]. For the HiF8 path, both take 32, 64, 96, or 128, for example [32, 64].</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>actualSeqLengthsOptional (aclIntArray*)</td>
        <td>Input</td>
        <td>Q sequence length information under the TND layout.</td>
        <td>Must be passed when the layout is TND. For A2/A3, pass the actual length of each sample. For 950, pass the cumulative length starting from the first sample. Other layouts can pass <code>nullptr</code>.</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>actualSeqLengthsKvOptional (aclIntArray*)</td>
        <td>Input</td>
        <td>KV sequence length information under the TND layout.</td>
        <td>Must be passed when the layout is TND. The encoding rule is the same as actualSeqLengthsOptional, and the number of array elements must be consistent. Other layouts can pass <code>nullptr</code>.</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>qDequantScaleOptional (aclTensor*)</td>
        <td>Input</td>
        <td>Dequantization factor of query.</td>
        <td>Pass <code>nullptr</code> when quantMode=0. A Device Tensor is mandatory when quantMode=5. It takes a finite positive number and is consistent with the scale used for HiF8 encoding of Q. It can reuse the Q dequantization factor from the same BSA forward pass.</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>kDequantScaleOptional (aclTensor*)</td>
        <td>Input</td>
        <td>Dequantization factor of key.</td>
        <td>Pass in <code>nullptr</code> when quantMode=0. Mandatory Device Tensor when quantMode=5. Take a finite positive number. The scale used for encoding is consistent with that used to generate the HiF8 encoding of K. Can reuse the same K dequantization factor from the same BSA forward pass.</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>vDequantScaleOptional (aclTensor*)</td>
        <td>Input</td>
        <td>Dequantization factor of value.</td>
        <td>Pass in <code>nullptr</code> when quantMode=0. Mandatory Device Tensor when quantMode=5. Take a finite positive number. The scale used for encoding is consistent with that used to generate the HiF8 encoding of V. Can reuse the same V dequantization factor from the same BSA forward pass.</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>doDequantScaleOptional (aclTensor*)</td>
        <td>Input</td>
        <td>Dequantization factor of dout.</td>
        <td>Pass in <code>nullptr</code> when quantMode=0. Mandatory Device Tensor when quantMode=5. Take a finite positive number. The scale used for encoding is consistent with that used to generate the HiF8 encoding of dO.</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>pQuantScaleOptional (aclTensor*)</td>
        <td>Input</td>
        <td>Static quantization multiplier of the backward recomputation probability P.</td>
        <td>Pass in <code>nullptr</code> when quantMode=0. Mandatory Device Tensor when quantMode=5. Take a finite positive number specified by the caller. P is multiplied by this multiplier during quantization.</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>dsQuantScaleOptional (aclTensor*)</td>
        <td>Input</td>
        <td>Quantization mode and static multiplier of the softmax gradient dS.</td>
        <td>Pass in <code>nullptr</code> when quantMode=0. Mandatory Device Tensor when quantMode=5. Take a finite non-negative number. When greater than 0, static quantization is performed with this value. When equal to 0, the kernel computes the multiplier dynamically based on the sparse computation task. In dynamic mode, pass in a Tensor with shape <code>[1]</code> whose only element is <code>0.0f</code>.</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>quantMode (int64_t)</td>
        <td>Input</td>
        <td>Explicit quantization mode parameter, passed through as the quantMode attribute of the underlying operator.</td>
        <td>0: FP16/BF16, the six scales are empty. 5: HiF8 per-tensor, the six scales are mandatory. Report an error for other values or dtype mismatch.</td>
        <td>INT64</td><td>-</td><td>-</td><td>-</td>
      </tr>
      <tr>
        <td>qInputLayout (char*)</td>
        <td>Input</td>
        <td>Data layout format of query. Indicates the specific layout of the input tensor in memory (such as contiguous or merged-axis layout).</td>
        <td>Consistent with kvInputLayout. For supported values of the product, see data layout.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>kvInputLayout (char*)</td>
        <td>Input</td>
        <td>Data layout format of key and value. Indicates the specific layout of the input tensor in memory.</td>
        <td>Same as qInputLayout. For supported values of the product, see data layout.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>numKeyValueHeads (int64_t)</td>
        <td>Input</td>
        <td>Number of attention heads of key and value.</td>
        <td>Pass in a positive integer that is the same as the N-axis size of key and value.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>maskType (int64_t)</td>
        <td>Input</td>
        <td>Mask type within block.</td>
        <td><ul><li>0: Use only the block sparse mask. Pass <code>nullptr</code> for attenMaskOptional.</li><li>1: Compute based on the valid prefix within block on top of the block sparse mask. Supported only by Atlas A2/A3 training products. attenMaskOptional must be passed in.</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scaleValue (double)</td>
        <td>Input</td>
        <td>Scaling factor, corresponding to α in the formula.</td>
        <td>Same as the scaling factor used in forward computation, typically 1 / sqrt(headDim).</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>preTokens (int64_t)</td>
        <td>Input</td>
        <td>Left side range of the sliding window.</td>
        <td>Fixed pass 2147483647.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>nextTokens (int64_t)</td>
        <td>Input</td>
        <td>Right side range of the sliding window.</td>
        <td>Fixed pass 2147483647.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>dq (aclTensor*)</td>
        <td>Output</td>
        <td>Gradient output result of query, i.e., the one in the formula dq.</td>
        <td>The shape is consistent with query, and the data type is consistent with attentionOut.</td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>dk (aclTensor*)</td>
        <td>Output</td>
        <td>Gradient output result of key, i.e., the one in the formula dk.</td>
        <td>The shape is consistent with key, and the data type is consistent with attentionOut.</td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>dv (aclTensor*)</td>
        <td>Output</td>
        <td>Gradient output result of value, i.e., the one in the formula dv.</td>
        <td>The shape is consistent with value, and the data type is consistent with attentionOut.</td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize (uint64_t*)</td>
        <td>Output</td>
        <td>Returns the workspace size to be requested on the Device side.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor (aclOpExecutor**)</td>
        <td>Output</td>
        <td>Returns the op executor, which includes the operator computation flow.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody>
  </table>

- **Return Value**

  Returns the aclnnStatus return code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md). The following table lists the parameter errors directly returned by the ACLNN layer. The layout support range and the block size alignment requirement of Ascend 950 are verified at the ACLNN layer. Conditions such as headDim, the HiF8 block size limit, and the sequence length are also verified at the Tiling phase.

  <table>
    <thead>
      <tr>
        <th>Error Code</th>
        <th>Error Code</th>
        <th>Description</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>dout, query, key, value, attentionOut, softmaxLse, blockSparseMaskOptional, blockShapeOptional, dq, dk, dv, workspaceSize, or executor is a null pointer, or the HiF8 path lacks any scaling tensor.</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>The data type or shape verification of the input/output fails, quantMode is not 0/5, does not match the dtype, a scaling tensor is passed in mode 0, the type/shape of the scaling tensor in mode 5 does not meet requirements, or the product does not support HiF8.</td>
      </tr>
      <tr>
        <td>qInputLayout or kvInputLayout is a null pointer, has an invalid value, or the two are inconsistent, BSND is used on Atlas A2/A3, or the TND layout lacks the corresponding sequence length array.</td>
      </tr>
      <tr>
        <td>The configuration of maskType, attenMaskOptional, preTokens, or nextTokens does not meet requirements.</td>
      </tr>
      <tr>
        <td>blockShapeOptional has fewer than two elements, the array data is empty, the first two elements contain a non-positive value, or any block size on Ascend 950 is not an integer multiple of 16.</td>
      </tr>
    </tbody>
  </table>

## aclnnBlockSparseAttentionGradV2

The second phase must be used together with the GetWorkspaceSize of the same version.

- **Parameters**

  <table>
  <colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address requested on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device side, obtained from the first-phase GetWorkspaceSize API of the same version.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>AscendCL stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  Returns the aclnnStatus return code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

| Data | quantMode=0: FP16/BF16 | quantMode=5: HiF8 |
| --- | --- | --- |
| dout, query, key, value | All are FLOAT16 or all are BFLOAT16 | All are HIFLOAT8 |
| attentionOut, dq, dk, dv | Consistent with query | BFLOAT16 |
| softmaxLse | FLOAT (FP32) | FLOAT (FP32) |
| Six scaling parameters | All passed as nullptr | All are FLOAT (FP32) tensors on the Device side, with shape [1] |

- The data format of the tensors is ND. Each of the six HiF8 scaling parameters is a one-dimensional tensor whose unique dimension has a length of 1. Q/K/V/dO each use one per-tensor dequantization factor, and P uses one static quantization multiplier. dS uses one static multiplier when positive, and only represents the dynamic mode switch when 0, in which case the actual multiplier is computed independently by each sparse task. The 0 value cannot be understood as a quantization multiplier. For the value range, see the parameter table.
- Ascend 950 products require headDim to be 128. The number of heads of query must be a positive integer multiple of the number of KV heads. dq, dk, and dv are allocated by the caller according to the shapes of query, key, and value respectively.
- attentionOut and softmaxLse must come from the same forward pass. The backward pass uses the same Q, K, V, scaling factors, and mask settings.
- On <term>Ascend 950PR&950DT products</term>, the Q, K, and V sequence lengths of BNSD/BSND must be equal, and the total token counts of Q, K, and V of TND must be equal.
- For the TND layout, both length arrays must contain batch elements, and each sample is concatenated along the token axis in batch order. For example, if two samples on one side have 64 and 96 tokens respectively, Atlas A2/A3 training products pass [64, 96], and Ascend 950PR&950DT products pass [64, 160]. The BNSD/BSND layout directly uses the S-axis length in the shape.
- For the block sparse mask, qBlockNum = ceilDiv(maxQSeqLength, blockShapeX), and kvBlockNum = ceilDiv(maxKvSeqLength, blockShapeY). BNSD/BSND uses the S axis of the respective shape as the maximum sequence length, and TND uses the maximum single-sample length in the corresponding direction, where the cumulative length must be differenced first. The sequence length does not need to be an integer multiple of the block size, and the tail block covers only the remaining tokens.

- The original API and V2 have the same block sparse mask shape, 0/1 semantics, and Q head dimension. HiF8 does not require changing the mask specification. Both the original API and V2 accept only BOOL and UINT8, and do not accept INT8. BOOL input is converted to UINT8 in Host scheduling, and the registered type of the underlying operator remains UINT8.
- Input tensors in ND format can be non-contiguous. ACLNN performs contiguous conversion first, which may increase copy overhead. scale must still satisfy FLOAT32 `[1]`. The output is written to the tensor provided by the caller through ViewCopy.
- preTokens and nextTokens are both fixed to 2147483647. Only Atlas A2/A3 training products can configure the valid prefix within block through maskType = 1.
- When used with PyTorch, the versions of CANN and the related PyTorch packages must match.

## Examples

### FP16/BF16 Example

The example uses V2, quantMode=0, BNSD layout, FLOAT16, and an all-ones block sparse mask to demonstrate a two-phase call. In actual computation, pass in the supporting forward attentionOut and softmaxLse. For compile and run steps, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```c++
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "acl/acl.h"
#include "aclnn/opdev/fp16_t.h"
#include "aclnnop/aclnn_block_sparse_attention_grad_v2.h"

using namespace std;

#define CHECK_RET(cond, return_expr) \
    do {                               \
        if (!(cond)) {                   \
            return_expr;                   \
        }                                \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                              \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    // Boilerplate: initialize AscendCL.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    // Check whether the shape is valid.
    if (shape.empty()) {
        LOG_PRINT("CreateAclTensor: ERROR - shape is empty\n");
        return -1;
    }
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) {
            LOG_PRINT("CreateAclTensor: ERROR - shape[%zu]=%ld is invalid\n", i, shape[i]);
            return -1;
        }
    }

    auto size = GetShapeSize(shape) * sizeof(T);

    // Check whether the hostData size matches.
    if (hostData.size() != static_cast<size_t>(GetShapeSize(shape))) {
        LOG_PRINT("CreateAclTensor: ERROR - hostData size mismatch: %zu vs %ld\n",
                  hostData.size(), GetShapeSize(shape));
        return -1;
    }

    // Call aclrtMalloc to request device-side memory.
    *deviceAddr = nullptr;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
              aclrtFree(*deviceAddr); *deviceAddr = nullptr; return ret);

    // Compute the strides of the contiguous tensors.
    std::vector<int64_t> strides(shape.size(), 1);
    if (shape.size() > 1) {
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
            strides[i] = shape[i + 1] * strides[i + 1];
        }
    }

    // Call aclCreateTensor to create aclTensor.
    *tensor = nullptr;
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed - returned nullptr\n");
              aclrtFree(*deviceAddr); *deviceAddr = nullptr; return -1);
    return 0;
}

int main() {
    // 1. Initialize device/stream.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Set core parameters (using BNSD layout as an example).
    int32_t batch = 1;
    int32_t numHeads = 1;
    int32_t numKvHeads = 1;
    int32_t qSeqlen = 161;
    int32_t kvSeqlen = 161;
    int32_t headDim = 128;
    // Use different sparse granularities for the Q and KV directions, both less than 128 and 16-aligned.
    int32_t blockShapeX = 48;
    int32_t blockShapeY = 80;

    // Compute the number of blocks.
    int32_t ceilQ = (qSeqlen + blockShapeX - 1) / blockShapeX;
    int32_t ceilKv = (kvSeqlen + blockShapeY - 1) / blockShapeY;

    // 3. Build tensor shapes.
    std::vector<int64_t> qShape = {batch, numHeads, qSeqlen, headDim};
    std::vector<int64_t> kvShape = {batch, numKvHeads, kvSeqlen, headDim};
    std::vector<int64_t> lseShape = {batch, numHeads, qSeqlen}; // The LSE of BNSD is laid out as [B, N, S].
    std::vector<int64_t> maskShape = {batch, numHeads, ceilQ, ceilKv};

    // 4. Allocate and initialize host data.
    int64_t qSize = GetShapeSize(qShape);
    int64_t kvSize = GetShapeSize(kvShape);

    // Initialize Q, K, and V to a small value such as 0.1f.
    std::vector<op::fp16_t> qData(qSize, 0.1f);
    std::vector<op::fp16_t> kData(kvSize, 0.1f);
    std::vector<op::fp16_t> vData(kvSize, 0.1f);

    // The initial gradient value can be a small positive number.
    std::vector<op::fp16_t> doutData(qSize, 0.01f);
    std::vector<op::fp16_t> outData(qSize, 0.1f);

    // Construct the LSE for demonstration. In actual calls, use the corresponding forward output.
    std::vector<float> lseData(GetShapeSize(lseShape), 5.0f);
    std::vector<uint8_t> maskData(GetShapeSize(maskShape), 1);

    // Create all forward input/output aclTensor objects.
    void *qAddr = nullptr, *kAddr = nullptr, *vAddr = nullptr;
    void *doutAddr = nullptr, *outAddr = nullptr;
    void *lseAddr = nullptr, *maskAddr = nullptr;

    aclTensor *qTensor = nullptr, *kTensor = nullptr, *vTensor = nullptr;
    aclTensor *doutTensor = nullptr, *outTensor = nullptr;
    aclTensor *lseTensor = nullptr, *maskTensor = nullptr;

    CreateAclTensor(qData, qShape, &qAddr, aclDataType::ACL_FLOAT16, &qTensor);
    CreateAclTensor(kData, kvShape, &kAddr, aclDataType::ACL_FLOAT16, &kTensor);
    CreateAclTensor(vData, kvShape, &vAddr, aclDataType::ACL_FLOAT16, &vTensor);
    CreateAclTensor(doutData, qShape, &doutAddr, aclDataType::ACL_FLOAT16, &doutTensor);
    CreateAclTensor(outData, qShape, &outAddr, aclDataType::ACL_FLOAT16, &outTensor);

    CreateAclTensor(lseData, lseShape, &lseAddr, aclDataType::ACL_FLOAT, &lseTensor);     // Strictly use FP32.
    CreateAclTensor(maskData, maskShape, &maskAddr, aclDataType::ACL_UINT8, &maskTensor); // This example uses UINT8.

    // 5. Create backward output gradients (dq, dk, dv).
    std::vector<op::fp16_t> dqData(qSize, 0.0f);
    std::vector<op::fp16_t> dkData(kvSize, 0.0f);
    std::vector<op::fp16_t> dvData(kvSize, 0.0f);

    void *dqAddr = nullptr, *dkAddr = nullptr, *dvAddr = nullptr;
    aclTensor *dqTensor = nullptr, *dkTensor = nullptr, *dvTensor = nullptr;

    CreateAclTensor(dqData, qShape, &dqAddr, aclDataType::ACL_FLOAT16, &dqTensor);
    CreateAclTensor(dkData, kvShape, &dkAddr, aclDataType::ACL_FLOAT16, &dkTensor);
    CreateAclTensor(dvData, kvShape, &dvAddr, aclDataType::ACL_FLOAT16, &dvTensor);

    // 6. Create the block size array.
    std::vector<int64_t> blockShapeVec = {blockShapeX, blockShapeY};
    aclIntArray *blockShapeArr = aclCreateIntArray(blockShapeVec.data(), blockShapeVec.size());

    // 7. Configure scalar and string parameters.
    char qLayoutBuffer[16] = "BNSD";
    char kvLayoutBuffer[16] = "BNSD";
    int64_t maskType = 0;
    double scaleValue = 1.0 / std::sqrt(static_cast<double>(headDim));
    // Enforce the sliding window maximum value.
    int64_t preTokens = 2147483647;
    int64_t nextTokens = 2147483647;

    // 8. Call the first-phase API: GetWorkspaceSize.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Calling aclnnBlockSparseAttentionGradV2GetWorkspaceSize...\n");
    ret = aclnnBlockSparseAttentionGradV2GetWorkspaceSize(
        doutTensor,
        qTensor,
        kTensor,
        vTensor,
        outTensor,
        lseTensor,
        maskTensor,                 // blockSparseMaskOptional
        nullptr,                    // attenMaskOptional must be null.
        blockShapeArr,
        nullptr,                    // BNSD does not require the Q sequence length array.
        nullptr,                    // BNSD does not require the KV sequence length array.
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, // quantMode=0: all six scales are null.
        qLayoutBuffer,
        kvLayoutBuffer,
        static_cast<int64_t>(numKvHeads),
        maskType,
        scaleValue,
        preTokens,
        nextTokens,
        0,                          // quantMode=0: FP16/BF16.
        dqTensor,
        dkTensor,
        dvTensor,
        &workspaceSize,
        &executor
    );

    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    CHECK_RET(executor != nullptr, LOG_PRINT("executor is null after GetWorkspaceSize\n"); return -1);
    LOG_PRINT("Workspace size required: %lu bytes\n", workspaceSize);

    // 9. Allocate workspace.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 10. Call the second-phase API: perform computation.
    LOG_PRINT("Calling aclnnBlockSparseAttentionGrad...\n");
    ret = aclnnBlockSparseAttentionGradV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlockSparseAttentionGrad failed. ERROR: %d\n", ret); return ret);

    // 11. Synchronize the stream and wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 12. Copy the result back to the host and print it.
    ret = aclrtMemcpy(dqData.data(), qSize * sizeof(op::fp16_t), dqAddr, qSize * sizeof(op::fp16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed.\n"); return ret);

    LOG_PRINT("Execution Success! Output results (first 10 elements of dQ):\n");
    for (uint64_t i = 0; i < 10 && i < dqData.size(); i++) {
        LOG_PRINT("  dQ index %lu: %f\n", i, static_cast<float>(dqData[i]));
    }

    // 13. Release all resources.
    LOG_PRINT("Cleaning up resources...\n");
    if (workspaceAddr) aclrtFree(workspaceAddr);

    aclrtFree(qAddr); aclrtFree(kAddr); aclrtFree(vAddr);
    aclrtFree(doutAddr); aclrtFree(outAddr);
    aclrtFree(lseAddr); aclrtFree(maskAddr);
    aclrtFree(dqAddr); aclrtFree(dkAddr); aclrtFree(dvAddr);

    aclDestroyTensor(qTensor); aclDestroyTensor(kTensor); aclDestroyTensor(vTensor);
    aclDestroyTensor(doutTensor); aclDestroyTensor(outTensor);
    aclDestroyTensor(lseTensor); aclDestroyTensor(maskTensor);
    aclDestroyTensor(dqTensor); aclDestroyTensor(dkTensor); aclDestroyTensor(dvTensor);

    aclDestroyIntArray(blockShapeArr);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("BlockSparseAttentionGrad Test completed successfully!\n");
    return 0;
}
```

### HiF8 Example

For the complete data loading, device tensor creation, result comparison, and resource release code, see [HiF8 AscendCL Example](../examples/test_aclnn_block_sparse_attention_grad_hif8.cpp). The example uses the BNSD layout with B=1, Nq=4, Nkv=2, Sq=Skv=128, HeadDim=128, and blockShape=[32, 32].

The following shows the core snippet of the two-phase call. It is assumed that ACL and the stream are initialized, and that HIFLOAT8 dout/query/key/value, BF16 attentionOut/dq/dk/dv, FP32 softmaxLse, and UINT8 or BOOL blockSparseMask are created. All six scaling tensors are created on the device side with data type FLOAT32 and shape [1]. When the only element of dsQuantScaleOptional is positive, a static multiplier is used; writing 0.0f enables dynamic quantization.

```c++
int64_t blockDims[] = {32, 32};
aclIntArray* blockShape = aclCreateIntArray(blockDims, 2);
char qLayout[] = "BNSD";
char kvLayout[] = "BNSD";
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

aclnnStatus ret = aclnnBlockSparseAttentionGradV2GetWorkspaceSize(
    dout, query, key, value, attentionOut, softmaxLse,
    blockSparseMask, nullptr, blockShape, nullptr, nullptr,
    qDequantScaleOptional, kDequantScaleOptional, vDequantScaleOptional, doDequantScaleOptional, pQuantScaleOptional, dsQuantScaleOptional,
    qLayout, kvLayout, 2, 0, 1.0 / std::sqrt(128.0),
    2147483647, 2147483647, 5, dq, dk, dv, &workspaceSize, &executor);
if (ret != ACL_SUCCESS) {
    aclDestroyIntArray(blockShape);
    return ret;
}

void* workspace = nullptr;
if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        aclDestroyIntArray(blockShape);
        return ret;
    }
}
ret = aclnnBlockSparseAttentionGradV2(workspace, workspaceSize, executor, stream);
// Wait for the stream to finish before reading the result and releasing the workspace and input/output tensors.
aclError syncRet = aclrtSynchronizeStream(stream);
if (workspace != nullptr) {
    aclrtFree(workspace);
}
aclDestroyIntArray(blockShape);
if (ret != ACL_SUCCESS) {
    return ret;
}
if (syncRet != ACL_SUCCESS) {
    return syncRet;
}
// At this point, copy the BF16 dq/dk/dv back to the host; their shapes are consistent with query/key/value respectively.
```

When compiling the program containing the above snippet, include `<cmath>`, the ACL header file, and `aclnn_block_sparse_attention_grad_v2.h`. Allocate the output memory by the BF16 element size.

### PyTorch Supporting Call

The Python function remains `cann_ops_transformer.block_sparse_attention_grad`; no new Python function named V2 is added. The currently wrapped FP16/BF16 path calls the original ACLNN, and the HiF8 path calls this V2 API. `quant_mode=5` selects HiF8, and `quant_mode=0` selects non-quantized. When omitted or passed as None, it is inferred from the query dtype; other values or a dtype mismatch report an error. HiF8 requires the supporting operator package that contains the V2 symbols and the updated Torch extension.

The following Q/K/V/dO are already encoded as HiF8 bytes with Python dtype `torch.uint8`; O is `torch.bfloat16`, and LSE is `torch.float32`, all corresponding to this forward pass. The six scales are `torch.float32` on the same device with shape `[1]`. This example uses BSND, with LSE as `[B,Sq,Nq]` or `[B,Sq,Nq,1]`; the three returned gradients are all BF16, with shapes consistent with Q/K/V respectively.

```python
dq, dk, dv = cann_ops_transformer.block_sparse_attention_grad(
    dout_hif8, query_hif8, key_hif8, value_hif8,
    attention_out, softmax_lse, block_sparse_mask,
    block_shape=block_shape,
    q_input_layout="BSND",
    kv_input_layout="BSND",
    num_key_value_heads=num_kv_heads,
    scale_value=softmax_scale,
    q_dequant_scale=bsa_q_scale,
    k_dequant_scale=bsa_k_scale,
    v_dequant_scale=bsa_v_scale,
    do_dequant_scale=dout_scale,
    p_quant_scale=backward_p_scale,
    ds_quant_scale=torch.zeros((1,), dtype=torch.float32, device=query_hif8.device),
    quant_mode=5,
)
```

`ds_quant_scale=[0]` selects task-level dynamic dS quantization; changing it to a finite positive number selects a static multiplier. `p_quant_scale` is always explicitly passed as a finite positive number, without the default 16 behavior of BSA V3. The original [Torch API document](torchapi_block_sparse_attention_grad_en.md) retains the non-quantized API description.
