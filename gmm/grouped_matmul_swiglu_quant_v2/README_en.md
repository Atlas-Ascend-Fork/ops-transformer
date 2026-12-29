# GroupedMatmulSwigluQuantV2

English | [简体中文](./README.md)

## Product Support

| Product | Support |
| :---------------------------- | :-----------: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Description

- Operator function: fuses grouped matrix multiplication, dequantization, SwiGLU activation, and quantization, supporting per-expert smooth scaling and clamp activation. See the computation formula for details.
- Computation formula:
  - For <term>Atlas A3 products</term> and <term>Atlas A2 products</term>:
    <details>
    <summary>Quantization scenario A8W8 (A refers to the activation matrix, W refers to the weight matrix, and 8 refers to the INT8 data type):</summary>
    <a id="quantization-scenario-a8w8"></a>

      - **Definitions**:

        * **⋅** denotes matrix multiplication.
        * **⊙** denotes element-wise multiplication.
        * $\left \lfloor x\right \rceil$ denotes rounding x to the nearest integer.
        * $\mathbb{Z_8} = \{ x \in \mathbb{Z} | −128≤x≤127 \}$
        * $\mathbb{Z_{32}} = \{ x \in \mathbb{Z} | -2147483648≤x≤2147483647 \}$
      - **Inputs**:

        * $X∈\mathbb{Z_8}^{M \times K}$: activation matrix (left matrix), where M is the total number of tokens and K is the feature dimension.
        * $W∈\mathbb{Z_8}^{E \times K \times N}$: grouped weight matrix (right matrix), where E is the number of experts, K is the feature dimension, and N is the output dimension.
        * $w\_scale∈\mathbb{R}^{E \times N}$: per-channel scaling factor of the grouped weight matrix (right matrix), where E is the number of experts and N is the output dimension.
        * $x\_scale∈\mathbb{R}^{M}$: per-token scaling factor of the activation matrix (left matrix), where M is the total number of tokens.
        * $grouplist∈\mathbb{N}^{E}$: grouped index list in cumsum or count mode.
      - **Outputs**:

        * $Q∈\mathbb{Z_8}^{M \times N / 2}$: quantized output matrix.
        * $Q\_scale∈\mathbb{R}^{M}$: quantization scaling factor.

      - **Computation Process**

        - 1. Determine the tokens of the current group based on groupList[i], where $i \in [0,Len(groupList)]$.

          > Example: Assume groupList=[3,4,4,6] with groupListType=cumsum, or groupList=[3,1,0,2] with groupListType=count.
          >
          > Note: The two different grouping methods actually produce the same grouping result.
          >
          > The 0th right matrix `W[0,:,:]` corresponds to the tokens `x[0:3]` at index positions [0,3) (3-0=3 tokens in total), and corresponds to `x_scale[0:3]`, `w_scale[0]`, `Q[0:3]`, and `Q_scale[0:3]`;
          >
          > The 1st right matrix `W[1,:,:]` corresponds to the tokens `x[3:4]` at index positions [3,4) (4-3=1 token in total), and corresponds to `x_scale[3:4]`, `w_scale[1]`, `Q[3:4]`, and `Q_scale[3:4]`;
          >
          > The 2nd right matrix `W[2,:,:]` corresponds to the tokens `x[4:4]` at index positions [4,4) (4-4=0 tokens in total), and corresponds to `x_scale[4:4]`, `w_scale[2]`, `Q[4:4]`, and `Q_scale[4:4]`;
          >
          > The 3rd right matrix `W[3,:,:]` corresponds to the tokens `x[4:6]` at index positions [4,6) (6-4=2 tokens in total), and corresponds to `x_scale[4:6]`, `w_scale[3]`, `Q[4:6]`, and `Q_scale[4:6]`;
          >
          > Note: Parts not specified in grouplist will not participate in the update.
          > For example, when groupList=[12,14,18] with GroupListType=cumsum and the shape of X is [30, :]:
          >
          > The shape of the first output Q is [30, :], where the part Q[18:, :] is neither updated nor initialized, and the data is the original data from when the device memory was allocated.
          >
          > Similarly, the shape of the second output Q is [30], where the part Q\_scale[18:] is neither updated nor initialized, and the data is the original data from when the device memory was allocated.
          >
          > That is, Q[:grouplist[-1],:] and Q\_scale[:grouplist[-1]] of the outputs contain the valid data.

        - 2. Perform the following computation with the input parameters determined by the grouping:

          $C_{i} = (X_{i}\cdot W_{i} )\odot x\_scale_{i\ BroadCast} \odot w\_scale_{i\ BroadCast}$

          $C_{i,act}, gate_{i} = split(C_{i})$

          $S_{i}=Swish(C_{i,act})\odot gate_{i}$  &nbsp;&nbsp;where $Swish(x)=\frac{x}{1+e^{-x}}$

        - 3. Quantize the output result

          $Q\_scale_{i} = \frac{max(|S_{i}|)}{127}$

          $Q_{i} = \left\lfloor \frac{S_{i}}{Q\_scale_{i}} \right\rceil$
    </details>
    <details>
    <summary>MSD scenario A8W4 (A refers to the activation matrix, W refers to the weight matrix, 8 refers to the INT8 data type, and 4 refers to the INT4 data type):</summary>
    <a id="msd-scenario-a8w4"></a>

      - **Definitions**:
        * **⋅** denotes matrix multiplication.
        * **⊙** denotes element-wise multiplication.
        * $\left \lfloor x\right \rceil$ denotes rounding x to the nearest integer.
        * $\mathbb{Z_8} = \{ x \in \mathbb{Z} | −128≤x≤127 \}$
        * $\mathbb{Z_4} = \{ x \in \mathbb{Z} | −8≤x≤7 \}$
        * $\mathbb{Z_{32}} = \{ x \in \mathbb{Z} | -2147483648≤x≤2147483647 \}$
      - **Inputs**:
        * $X∈\mathbb{Z_8}^{M \times K}$: activation matrix (left matrix), where M is the total number of tokens and K is the feature dimension.
        * $W∈\mathbb{Z_4}^{E \times K \times N}$: grouped weight matrix (right matrix), where E is the number of experts, K is the feature dimension, and N is the output dimension.
        * $weightAsistMatrix∈\mathbb{R}^{E \times N}$: auxiliary matrix for the matrix multiplication (for the computation process of generating the auxiliary matrix, see the following text).
        * $w\_scale∈\mathbb{R}^{E \times K\_group\_num \times N}$: per-channel scaling factor of the grouped weight matrix (right matrix), where E is the number of experts, K\_group\_num is the number of groups along the K dimension, and N is the output dimension.
        * $x\_scale∈\mathbb{R}^{M}$: per-token scaling factor of the activation matrix (left matrix), where M is the total number of tokens.
        * $grouplist∈\mathbb{N}^{E}$: grouped index list in cumsum or count mode.
      - **Outputs**:
        * $Q∈\mathbb{Z_8}^{M \times N / 2}$: quantized output matrix.
        * $Q\_scale∈\mathbb{R}^{M}$: quantization scaling factor.
      - **Computation Process**
        - 1. Determine the tokens of the current group based on groupList[i], where $i \in [0,Len(groupList)]$.
          - The grouping logic is the same as that in A8W8.
        - 2. Computation process of generating the auxiliary matrix (weightAsistMatrix). Note that the weightAssistMatrix is computed offline and provided as an input; the operator does not compute it internally:
          - When per-channel quantization is used ($w\_scale$ is 2D):

            $weightAsistMatrix_{i} = 8 × weightScale × Σ_{k=0}^{K-1} weight[:,k,:]$

          - When per-group quantization is used ($w\_scale$ is 3D):

            $weightAsistMatrix_{i} = 8 × Σ_{k=0}^{K-1} (weight[:,k,:] × weightScale[:, ⌊k/num\_per\_group⌋, :])$

            Note: $num\_per\_group = K // K\_group\_num$

        - 3. Perform the following computation with the input parameters determined by the grouping:

          - 3.1. Convert the left matrix $\mathbb{Z}_8$ into two $\mathbb{Z}_4$ parts: the high 4 bits and the low 4 bits
            $X\_high\_4bits_{i} = \lfloor \frac{X_{i}}{16} \rfloor$
            $X\_low\_4bits_{i} = (X_{i} \& 0x0f) - 8$
          - 3.2. Use per-channel or per-group quantization in the matrix multiplication
            per-channel:

            $C\_high_{i} = (X\_high\_4bits_{i} \cdot W_{i}) \odot w\_scale_{i}$

            $C\_low_{i} = (X\_low\_4bits_{i} \cdot W_{i}) \odot w\_scale_{i}$

            per-group:

            $C\_high_{i} = \\ Σ_{k=0}^{K-1}((X\_high\_4bits_{i}[:, k * num\_per\_group : (k+1) * num\_per\_group] \cdot W_{i}[k *   num\_per\_group : (k+1) * num\_per\_group, :]) \odot w\_scale_{i}[k, :] )$

            $C\_low_{i} = \\ Σ_{k=0}^{K-1}((X\_low\_4bits_{i}[:, k * num\_per\_group : (k+1) * num\_per\_group] \cdot W_{i}[k *   num\_per\_group : (k+1) * num\_per\_group, :]) \odot w\_scale_{i}[k, :] )$

          - 3.3. Restore the high-bit and low-bit matrix multiplication results to the complete result

            $C_{i} = (C\_high_{i} * 16 + C\_low_{i} + weightAsistMatrix_{i}) \odot x\_scale_{i}$

            $C_{i,act}, gate_{i} = split(C_{i})$

            $S_{i}=Swish(C_{i,act})\odot gate_{i}$  &nbsp;&nbsp;where $Swish(x)=\frac{x}{1+e^{-x}}$

        - 3. Quantize the output result

          $Q\_scale_{i} = \frac{max(|S_{i}|)}{127}$

          $Q_{i} = \left\lfloor \frac{S_{i}}{Q\_scale_{i}} \right\rceil$
    </details>

  - For <term>Ascend 950PR&950DT products</term>:
    <details>
    <summary>MX quantization scenario:</summary>

      - **Definitions**:

        * **⋅** denotes matrix multiplication.
        * **⊙** denotes element-wise multiplication.
      - **Computation Process**
        - 1. Determine the tokens of the current group based on groupList[i], where $i \in [0,Len(groupList)]$

        - 2. Perform the following computation with the input parameters determined by the grouping:

          $C_i[m,n]=\sum_{k=0}^{K-1}\left(X_i[m,k]\cdot s_i^X[m,\lfloor k/32\rfloor]\right)\left(W_i[k,n]\cdot s_i^W[\lfloor k/32\rfloor,n]\right)$

          Here, $s_i^X$ and $s_i^W$ are decoded MX scales. Each scale is shared by 32 elements along K, and scaling is applied before summation along K.

          $C_{i,act}, gate_{i} = split(C_{i})$

          When swigluMode is 0, $S_i=Swish(C_{i,act})\odot gate_i$, where $Swish(x)=\frac{x}{1+e^{-x}}$.

          When swigluMode is 2, split the result into two halves along N, clamp the two branches, and compute SwiGLU:

          $A_i'=\min(C_{i,act},L),\qquad B_i'=\operatorname{clip}(gate_i,-L,L)$

          $S_i=A_i'\odot\operatorname{sigmoid}(\alpha A_i')\odot(B_i'+\beta)$

          Here, $L$, $\alpha$, and $\beta$ correspond to clampLimit, gluAlpha, and gluBias, respectively.

          In the MX A8W4 scenario, x is FLOAT8_E4M3FN and weight is FLOAT4_E2M1. The optional smoothScale has type FLOAT and shape $(E,N/2)$. Its i-th row is broadcast over the token rows of the corresponding expert; omitting it is equivalent to using all ones. SwiGLU and smoothing use FLOAT arithmetic, followed by conversion to BF16 with round-to-nearest-even:

          $V_i=\operatorname{BF16}_{\mathrm{rint}}(S_i\odot smoothScale_i)$

        - 3. Quantize the output result

          MX A8W4 uses $V_i$ as the quantization input $Z_i$ and produces FLOAT8_E4M3FN output and FLOAT8_E8M0 scales. For other scenarios, $Z_i$ in the following formulas denotes the activation result $S_i$.

          For the nonzero finite maximum absolute value $a=\max_j|Z_{i,j}|$ of each quantization group, the OCP algorithm computes the shared scale from its exponent:

          $shared\_exp = \lfloor\log_2 a\rfloor - emax$

          In MX A8W4, scaleAlg=1 selects the cuBLAS algorithm, using the maximum finite E4M3FN value of 448:

          $shared\_exp = \lceil\log_2(a/448)\rceil$

          $QScale = 2 ^ {shared\_exp}$

          $Q_{i,j} = quantize\_to\_element\_format(Z_{i,j}/QScale), \space j\space from\space 1\space to\space blocksize$
          - $emax$: the exponent of the largest normal number for the corresponding data type.

            |   DataType    | emax |
            | :-----------: | :--: |
            | FLOAT8_E4M3FN |  8   |
            |  FLOAT8_E5M2  |  15  |
            |  FLOAT4_E2M1  |  2   |

          - $blocksize$: the number of elements quantized each time. Only 32 is supported.
    </details>


    <details>
    <summary>Pertoken quantization scenario:</summary>

      - **Definitions**:

        * **⋅** denotes matrix multiplication.
        * **⊙** denotes element-wise multiplication.
      - **Inputs**:

        * $X∈\mathbb{Z_8}^{M \times K}$: activation matrix (left matrix), where M is the total number of tokens and K is the feature dimension.
        * $W∈\mathbb{Z_8}^{E \times K \times N}$: grouped weight matrix (right matrix), where E is the number of experts, K is the feature dimension, and N is the output dimension.
        * $w\_scale∈\mathbb{R}^{E \times N}$: per-channel scaling factor of the grouped weight matrix (right matrix), where E is the number of experts, K is the feature dimension, and N is the output dimension.
        * $x\_scale∈\mathbb{R}^{M}$: per-token scaling factor of the activation matrix (left matrix), where M is the total number of tokens.
        * $grouplist∈\mathbb{N}^{E}$: grouped index list in cumsum or count mode.
      - **Outputs**:

        * $Q∈\mathbb{Z_8}^{M \times N / 2}$: quantized output matrix.
        * $Q\_scale∈\mathbb{R}^{M}$: quantization scaling factor.
      - **Computation Process**
        - 1. Determine the tokens of the current group based on groupList[i], where $i \in [0,Len(groupList)]$

           - 2. Perform the following computation with the input parameters determined by the grouping:

             $C_{i} = (X_{i}\cdot W_{i} )\odot xScale_{i} \odot wScale_{i}$

             $C_{i,act}, gate_{i} = split(C_{i})$

             $S_{i}=Swish(C_{i,act})\odot gate_{i}$, where $Swish(x)=\frac{x}{1+e^{-x}}$

             where $xScale_{i}$ indicates the quantization factor corresponding to the token
           - 3. Quantize the output result

             $Q\_scale_{i} = \frac{max(|S_{i}|)}{max(type)}$

             $Q_{i} = \lfloor \frac{S_{i}}{Q\_scale_{i}} \rceil$
    </details>

  - For <term>Ascend 960DT products</term>:
    <details>
    <summary>MX quantization scenario (MX A8W8, MX A8W4, MX A4W4):</summary>

      - **Definitions**:

        * **⋅** denotes matrix multiplication.
        * **⊙** denotes element-wise multiplication.
      - **Computation Process**
        - **Step 1.** Determine the tokens of the current group based on groupList[i], where $i \in [0,Len(groupList))$.

        - **Step 2.** Perform grouped matrix multiplication with MX dequantization (every 32 elements along K share one FLOAT8_E8M0 scale, and scaling is applied before summation along K):

          $C_i[m,n]=\sum_{k=0}^{K-1}\left(X_i[m,k]\cdot s_i^X[m,\lfloor k/32\rfloor]\right)\left(W_i[k,n]\cdot s_i^W[\lfloor k/32\rfloor,n]\right)$

          Here, $s_i^X$ and $s_i^W$ are the decoded MX scales.

        - **Step 3.** Split the result into two halves along N and apply clamped SwiGLU activation (swigluMode is 2):

          $C_{i,act}, gate_{i} = split(C_{i})$

          $A_i'=\min(C_{i,act},L),\qquad B_i'=\operatorname{clip}(gate_i,-L,L)$

          $S_i=A_i'\odot\operatorname{sigmoid}(\alpha A_i')\odot(B_i'+\beta)$

          Here, $L$, $\alpha$, and $\beta$ correspond to clampLimit, gluAlpha, and gluBias, respectively.

          In the MX A8W4 scenario, an optional FLOAT smoothScale of shape $(E,N/2)$ is supported, with its i-th row broadcast over the token rows of the corresponding expert (omitting it is equivalent to all ones); SwiGLU and smoothing use FLOAT arithmetic followed by round-to-nearest-even conversion to BF16. MX A8W8 and MX A4W4 directly convert $S_i$ to BF16 with round-to-nearest-even:

          $V_i=\operatorname{BF16}_{\mathrm{rint}}(S_i\odot smoothScale_i)$

        - **Step 4.** Perform MX dynamic quantization on the output (every 32 elements along the output N dimension form a quantization group, with nonzero finite maximum absolute value $a=\max_j|V_{i,j}|$):

          When scaleAlg is 0, the OCP algorithm is used:

          $shared\_exp = \lfloor\log_2 a\rfloor - emax$

          When scaleAlg is 1, the cuBLAS algorithm is used with the target maximum finite value $R$:

          $shared\_exp = \lceil\log_2(a/R)\rceil$

          $QScale = 2^{shared\_exp}$

          $Q_{i,j} = quantize\_to\_element\_format(V_{i,j}/QScale), \space j\space from\space 1\space to\space blocksize$

          - Quantization parameters for target output types ($blocksize$ is fixed to 32):

            |   DataType    | Max finite value R | emax |
            | :-----------: | :----------------: | :--: |
            | FLOAT8_E4M3FN |        448         |  8   |
            |  FLOAT4_E2M1  |         6          |  2   |
            |  FLOAT4_E1M2  |        1.75        |  0   |

    </details>

    <details>
    <summary>HIFLOAT4 quantization scenario (A8HIF4, HIF4HIF4):</summary>

      - **Definitions**:

        * **⋅** denotes matrix multiplication.
        * **⊙** denotes element-wise multiplication.
      - **Computation Process**
        - **Step 1.** Determine the tokens of the current group based on groupList[i], where $i \in [0,Len(groupList))$.

        - **Step 2.** Perform grouped matrix multiplication with dequantization (scaling is applied before summation along K):

          - A8HIF4 scenario ($X$ is FLOAT8_E4M3FN and $W$ is HIFLOAT4): every 32 K elements of $X$ share one FLOAT8_E8M0 scale $s_i^X$, and every 64 K elements of $W$ correspond to one composite HIFLOAT4_SCALE (decoded into element-wise scale $\tilde{s}_i^W[k,n]$):

            $C_i[m,n]=\sum_{k=0}^{K-1}\left(X_i[m,k]\cdot s_i^X[m,\lfloor k/32\rfloor]\right)\left(W_i[k,n]\cdot \tilde{s}_i^W[k,n]\right)$

          - HIF4HIF4 scenario (both $X$ and $W$ are HIFLOAT4): every 64 K elements of both $X$ and $W$ correspond to one composite HIFLOAT4_SCALE (decoded into element-wise scales $\tilde{s}_i^X[m,k]$ and $\tilde{s}_i^W[k,n]$):

            $C_i[m,n]=\sum_{k=0}^{K-1}\left(X_i[m,k]\cdot \tilde{s}_i^X[m,k]\right)\left(W_i[k,n]\cdot \tilde{s}_i^W[k,n]\right)$

        - **Step 3.** Split the result into two halves along N, apply clamped SwiGLU activation (swigluMode is 2, without smoothScale), and convert to BF16 with round-to-nearest-even:

          $C_{i,act}, gate_{i} = split(C_{i})$

          $A_i'=\min(C_{i,act},L),\qquad B_i'=\operatorname{clip}(gate_i,-L,L)$

          $S_i=A_i'\odot\operatorname{sigmoid}(\alpha A_i')\odot(B_i'+\beta)$

          $V_i=\operatorname{BF16}_{\mathrm{rint}}(S_i)$

          Here, $L$, $\alpha$, and $\beta$ correspond to clampLimit, gluAlpha, and gluBias, respectively.

        - **Step 4.** Quantize the output result (scaleAlg is fixed to 0):

          - A8HIF4 scenario (quantMode is 2): every 32 elements along the output N dimension are dynamically quantized into FLOAT8_E4M3FN and FLOAT8_E8M0 scales using the OCP algorithm ($emax=8$):

            $shared\_exp = \lfloor\log_2(\max_j|V_{i,j}|)\rfloor - 8,\qquad QScale = 2^{shared\_exp}$

            $Q_{i,j} = quantize\_to\_e4m3fn(V_{i,j}/QScale), \space j\space from\space 1\space to\space 32$

          - HIF4HIF4 scenario (quantMode is 3): every 64 elements along the output N dimension compute a composite HIFLOAT4_SCALE and are quantized into HIFLOAT4 with round-to-nearest-even:

            $Q_{i,j}, QScale_i = DynamicHifloat4Quant(V_{i,j}), \space j\space from\space 1\space to\space 64$
    </details>

## Parameter Description

<table style="undefined;table-layout: fixed;width: 1567px"><colgroup>
<col style="width: 170px">
<col style="width: 120px">
<col style="width: 300px">
<col style="width: 330px">
<col style="width: 212px">
<col style="width: 100px">
<col style="width: 190px">
<col style="width: 145px">
</colgroup>
<thead>
  <tr>
    <th>Parameter Name</th>
    <th style="white-space: nowrap">Input/Output/Attribute</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Data Format</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>x</td>
    <td rowspan="1">Input</td>
    <td>Represents the left matrix, corresponding to X in the formula.</td>
    <td>FLOAT8_E4M3FN<sup>1</sup>, FLOAT8_E5M2<sup>1</sup>, FLOAT4_E2M1<sup>1</sup>, FLOAT4_E1M2<sup>1</sup>, HIFLOAT4<sup>1,2</sup>, INT8, INT4<sup>2,3</sup>, INT32<sup>2,3</sup>, HIFLOAT8<sup>1</sup></td>
    <td>ND</td>
  </tr>
  <tr>
    <td>weight</td>
    <td rowspan="1">Input</td>
    <td>Represents the weight matrix, corresponding to W in the formula.</td>
    <td>FLOAT8_E4M3FN<sup>1</sup>, FLOAT8_E5M2<sup>1</sup>, FLOAT4_E2M1<sup>1</sup>, FLOAT4_E1M2<sup>1</sup>, HIFLOAT4<sup>1,2</sup>, INT8, INT4<sup>3</sup>, INT32<sup>3</sup>, HIFLOAT8<sup>1</sup></td>
    <td>ND, FRACTAL_NZ</td>
  </tr>
  <tr>
    <td>weightScale</td>
    <td rowspan="1">Input</td>
    <td>Represents the quantization factor of the right matrix, corresponding to wScale in the formula.</td>
    <td>FLOAT8_E8M0<sup>1</sup>, HIFLOAT4_SCALE<sup>1,2</sup>, UINT64<sup>3</sup>, INT64<sup>1,3</sup>, FLOAT, FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>weightAssistMatrix</td>
    <td rowspan="1">Optional input</td>
    <td>Represents the auxiliary matrix for the matrix multiplication, corresponding to weightAssistMatrix in the formula.</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>bias</td>
    <td rowspan="1">Optional input</td>
    <td>Reserved input; currently unsupported. A null pointer must be passed.</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>xScale</td>
    <td rowspan="1">Input</td>
    <td>Represents the quantization factor of the left matrix, corresponding to xScale in the formula.</td>
    <td>FLOAT8_E8M0<sup>1</sup>, HIFLOAT4_SCALE<sup>1,2</sup>, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>smoothScale</td>
    <td rowspan="1">Optional input</td>
    <td>Optional expert-specific, per-output-channel smoothing factors. When supplied, they are multiplied element-wise after SwiGLU and before output quantization. The shape is (E,N/2). For supported scenarios, see Constraints.</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>groupList</td>
    <td rowspan="1">Input</td>
    <td>Represents the number of tokens participating in the computation for each group, corresponding to grouplist in the formula.</td>
    <td>INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dequantMode</td>
    <td rowspan="1">Optional attribute</td>
    <td>Dequantization mode. The default value is 0, indicating the pertoken perchannel quantization mode.</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>dequantDtype</td>
    <td rowspan="1">Optional attribute</td>
    <td>Data type of the intermediate GroupedMatmul result. The default value is 0, indicating FLOAT.</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>quantMode</td>
    <td rowspan="1">Optional attribute</td>
    <td>Quantization mode of the SwiGLU result. The default value is 0, indicating pertoken quantization.</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>groupListType</td>
    <td rowspan="1">Optional attribute</td>
    <td>Interpretation mode of groupList. The default value is 0, indicating the cumulative number of tokens (cumsum).</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>tuningConfig</td>
    <td rowspan="1">Optional attribute</td>
    <td>Tiling tuning configuration. The default value is [0], indicating that the expected number of tokens for each expert is not specified.</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>output</td>
    <td rowspan="1">Output</td>
    <td>Represents the quantized output result, corresponding to Q in the formula.</td>
    <td>FLOAT8_E4M3FN<sup>1</sup>, FLOAT8_E5M2<sup>1</sup>, FLOAT4_E2M1<sup>1</sup>, FLOAT4_E1M2<sup>1</sup>, HIFLOAT4<sup>1,2</sup>, INT8, HIFLOAT8<sup>1</sup></td>
    <td>ND</td>
  </tr>
  <tr>
    <td>outputScale</td>
    <td rowspan="1">Output</td>
    <td>Represents the quantization factor of the output, corresponding to QScale in the formula.</td>
    <td>FLOAT8_E8M0<sup>1</sup>, HIFLOAT4_SCALE<sup>1,2</sup>, FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>workspaceSize</td>
    <td rowspan="1">Output</td>
    <td>Returns the size of the workspace that needs to be allocated on the device.</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>executor</td>
    <td rowspan="1">Output</td>
    <td>Returns the operator executor, which contains the operator computation process.</td>
    <td>-</td>
    <td>-</td>
  </tr>
</tbody>
</table>

- For <term>Atlas A3 products</term> and <term>Atlas A2 products</term>:
    - The superscript <sup>1</sup> in the Data Type column of the preceding table indicates data types not supported by this series.
    - x supports the INT8, INT4, and INT32 data types.
    - weight supports the INT8, INT4, and INT32 data types. In ND format, the shape is in the form {(E, K, N)}. In NZ format, when the data type of weight is INT8, the shape is in the form {(E, N / 32, K / 16, 16, 32)}; when the data type is INT4, the shape is in the form {(E, N / 64, K / 16, 16, 64)}; and when the data type is INT32, the shape is in the form {(E, N / 64, K / 16, 16, 8)}.
    - For weightScale, the A8W8 scenario supports the FLOAT, FLOAT16, and BFLOAT16 data types, and the shape supports only 2 dimensions in the form {(E, N)}. The A8W4 scenario supports the UINT64 data type, and the shape supports 2 or 3 dimensions: the per-channel shape is in the form {(E, N)}, and the per-group shape is in the form {(E, KGroupCount, N)}.
    - The dequantMode parameter is supported: 0 indicates that the activation matrix uses per-token and the weight matrix uses per-channel; 1 indicates that the activation matrix uses per-token and the weight matrix uses per-group.
    - The dequantDtype parameter is not supported.
    - The quantMode parameter is not supported.
    - In the A8W8/A8W4 scenarios, an N-axis length greater than 10240 is not supported.
    - In the A8W8 scenario, a tail-axis length of x greater than or equal to 65536 is not supported.
    - In the A8W4 scenario, a tail-axis length of x greater than or equal to 20000 is not supported.
    - output supports only the INT8 data type, and its shape supports 2 dimensions in the form (M, N / 2).
    - outputScale supports only the FLOAT data type, and its shape supports 1 dimension in the form (M,).
- For <term>Ascend 950PR&950DT products</term>:
    - The superscript <sup>2</sup> in the Data Type column of the preceding table indicates data types not supported by this series.
    - Does not support the A8HIF4 and HIF4HIF4 scenarios.
    - `x` does not support INT4 or INT32. INT4 and INT32 weights and UINT64 and INT64 weight scales apply only to integer A8W4 in `aclnnGroupedMatmulSwigluQuantWeightNzV2`.
    - In the MX single-tensor scenario, the non-transposed shape of weightScale is (E, ceil(K / 64), N, 2), and the transposed shape is (E, N, ceil(K / 64), 2). For the shapes in the per-token and WeightNzV2 multi-tensor scenarios, see the corresponding API documents.
    - xScale supports the FLOAT8_E8M0 and FLOAT data types. In the MX quantization scenario, the shape is (M, ceil(K / 64), 2); in the per-token quantization scenario, the shape is (M,).
    - The dequantMode parameter is supported: the value is 2 in the MX quantization scenario and 0 in the per-token quantization scenario.
    - The dequantDtype parameter is supported: only 0 (FLOAT) is supported in the MX quantization scenario; 0 (FLOAT), 1 (FLOAT16), and 27 (BFLOAT16) are supported in the per-token quantization scenario.
    - The quantMode parameter is supported: the value is 2 in the MX quantization scenario and 0 in the per-token quantization scenario.
    - output supports the FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1, FLOAT4_E1M2, HIFLOAT8, and INT8 data types, and its shape supports 2 dimensions in the form (M, N / 2).
    - outputScale supports the FLOAT8_E8M0 and FLOAT data types. In the MX quantization scenario, the shape is (M, ceil((N / 2) / 64), 2); in the per-token quantization scenario, the shape is (M,).
- For <term>Ascend 960DT products</term>:
    - The superscript <sup>3</sup> in the Data Type column of the preceding table indicates data types not supported by this series.
    - `x` and `weight` support INT8, HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1, FLOAT4_E1M2, and HIFLOAT4. The valid combinations depend on the API and weight format.
    - For per-token quantization, `xScale` and `outputScale` use FLOAT, and `weightScale` supports FLOAT, FLOAT16, and BFLOAT16. MX uses FLOAT8_E8M0. A8HIF4 uses HIFLOAT4_SCALE for `weightScale` and FLOAT8_E8M0 for `xScale` and `outputScale`. HIF4HIF4 uses HIFLOAT4_SCALE for all three scales.
    - Set `dequantMode` and `quantMode` to 0 for per-token quantization, 2 for MX and A8HIF4, and 3 for HIF4HIF4.
    - `output` supports INT8, HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1, FLOAT4_E1M2, and HIFLOAT4. Its shape is (M, N / 2).

## Constraints

  - For <term>Atlas A3 products</term> and <term>Atlas A2 products</term>:

    - The following constraints must be met in the A8W8/A8W4 quantization scenarios:
        - The data types must comply with the following table:
        <table style="undefined;table-layout: fixed; width: 1134px"><colgroup>
        <col style="width: 319px">
        <col style="width: 144px">
        <col style="width: 671px">
        </colgroup>
        <thead>
          <tr>
            <th>Quantization scenario</th>
            <th>x</th>
            <th>weight</th>
            <th>weightScale</th>
            <th>xScale</th>
            <th>output</th>
            <th>outputScale</th>
          </tr></thead>
        <tbody>
          <tr>
            <td>A8W8</td>
            <td>INT8</td>
            <td>INT8</td>
            <td>FLOAT, FLOAT16, BFLOAT16</td>
            <td>FLOAT</td>
            <td>INT8</td>
            <td>FLOAT</td>
          </tr>
          <tr>
            <td>A8W4</td>
            <td>INT8</td>
            <td>INT4, INT32</td>
            <td>UINT64</td>
            <td>FLOAT</td>
            <td>INT8</td>
            <td>FLOAT</td>
          </tr>
        </tbody>
        </table>

      - In the A8W8 scenario, an N-axis length greater than 10240 is not supported, and a tail-axis length of x greater than or equal to 65536 is not supported.
      - In the A8W4 scenario, an N-axis length greater than 10240 is not supported, and a tail-axis length of x greater than or equal to 20000 is not supported.

  - For <term>Ascend 950PR&950DT products</term>:
    - The following constraints must be met in the MX quantization scenario:
        - The data types of aclnnGroupedMatmulSwigluQuantV2 must comply with the following table:
        <table style="undefined;table-layout: fixed; width: 1134px"><colgroup>
        <col style="width: 319px">
        <col style="width: 144px">
        <col style="width: 671px">
        </colgroup>
        <thead>
          <tr>
            <th>MX quantization scenario</th>
            <th>x</th>
            <th>weight</th>
            <th>weightScale</th>
            <th>xScale</th>
            <th>output</th>
            <th>outputScale</th>
          </tr></thead>
        <tbody>
          <tr>
            <td>MXFP8</td>
            <td>FLOAT8_E4M3FN, FLOAT8_E5M2</td>
            <td>FLOAT8_E4M3FN, FLOAT8_E5M2</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E4M3FN, FLOAT8_E5M2</td>
            <td>FLOAT8_E8M0</td>
          </tr>
          <tr>
            <td>MXFP4</td>
            <td>FLOAT4_E2M1</td>
            <td>FLOAT4_E2M1</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
            <td>FLOAT8_E8M0</td>
          </tr>
        </tbody>
        </table>

      - In the MXFP8 scenario of aclnnGroupedMatmulSwigluQuantWeightNzV2, x, weight, and output support only FLOAT8_E4M3FN. In the MXFP4 scenario, x and weight support FLOAT4_E2M1, FLOAT4_E1M2, and their cross combinations, and output supports FLOAT8_E4M3FN, FLOAT4_E1M2, and FLOAT4_E2M1. The scale in each scenario is FLOAT8_E8M0. For other scenarios such as MXA8W4, see [WeightNzV2 Constraint Description](docs/aclnnGroupedMatmulSwigluQuantWeightNzV2_en.md#constraints).

      - In the MX quantization scenario with weight in ND format, N must be aligned to 2 when the input is of the fp8 data type, and N must be aligned to 4 when the input is of the fp4 data type.
      - In the MX quantization scenario with weight in NZ format, N must be aligned to 64 when the input is of the fp8 data type, and N must be aligned to 128 when the input is of the fp4 data type.
      - K=2 is not supported in the MXFP4 scenario.
      - K must be an even number in the MXFP4 scenario.

    - For FRACTAL_NZ MX A8W8, MX A8W4, and MX A4W4 quantization scenarios, clamp activation and dynamic quantized output are supported; only MX A8W4 supports optional FLOAT `smoothScale` with shape (E, N / 2). For complete API-level parameter and shape constraints, see the corresponding API documentation.

  - For <term>Ascend 960DT products</term>:
    - The V2 APIs support the following data type combinations for HIFLOAT4 quantization:

      | API | Quantization scenario | Weight format | x | weight | weightScale | xScale | output | outputScale |
      | --- | --- | --- | --- | --- | --- | --- | --- | --- |
      | `aclnnGroupedMatmulSwigluQuantV2` | HIF4HIF4 | ND | HIFLOAT4 | HIFLOAT4 | HIFLOAT4_SCALE | HIFLOAT4_SCALE | HIFLOAT4 | HIFLOAT4_SCALE |
      | `aclnnGroupedMatmulSwigluQuantWeightNzV2` | A8HIF4 | FRACTAL_NZ (transposed) | FLOAT8_E4M3FN | HIFLOAT4 | HIFLOAT4_SCALE | FLOAT8_E8M0 | FLOAT8_E4M3FN | FLOAT8_E8M0 |

    - The following constraints apply to MX and HIFLOAT4 quantization in `aclnnGroupedMatmulSwigluQuantWeightNzV3`:
        - The data types must comply with the following table:
        <table style="undefined;table-layout: fixed; width: 1134px"><colgroup>
        <col style="width: 120px">
        <col style="width: 170px">
        <col style="width: 170px">
        <col style="width: 150px">
        <col style="width: 150px">
        <col style="width: 224px">
        <col style="width: 150px">
        </colgroup>
        <thead>
          <tr>
            <th>Quantization scenario</th>
            <th>x</th>
            <th>weight</th>
            <th>weightScale</th>
            <th>xScale</th>
            <th>output</th>
            <th>outputScale</th>
          </tr></thead>
        <tbody>
          <tr>
            <td>MX A8W8</td>
            <td>FLOAT8_E4M3FN</td>
            <td>FLOAT8_E4M3FN</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E4M3FN</td>
            <td>FLOAT8_E8M0</td>
          </tr>
          <tr>
            <td>MX A8W4</td>
            <td>FLOAT8_E4M3FN</td>
            <td>FLOAT4_E2M1</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E4M3FN</td>
            <td>FLOAT8_E8M0</td>
          </tr>
          <tr>
            <td>MX A4W4</td>
            <td>FLOAT4_E2M1, FLOAT4_E1M2</td>
            <td>FLOAT4_E2M1, FLOAT4_E1M2</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN</td>
            <td>FLOAT8_E8M0</td>
          </tr>
          <tr>
            <td>A8HIF4</td>
            <td>FLOAT8_E4M3FN</td>
            <td>HIFLOAT4</td>
            <td>HIFLOAT4_SCALE</td>
            <td>FLOAT8_E8M0</td>
            <td>FLOAT8_E4M3FN</td>
            <td>FLOAT8_E8M0</td>
          </tr>
          <tr>
            <td>HIF4HIF4</td>
            <td>HIFLOAT4</td>
            <td>HIFLOAT4</td>
            <td>HIFLOAT4_SCALE</td>
            <td>HIFLOAT4_SCALE</td>
            <td>HIFLOAT4</td>
            <td>HIFLOAT4_SCALE</td>
          </tr>
        </tbody>
        </table>

      - MX A8W8 and MX A4W4 support both transposed and non-transposed FRACTAL_NZ weights; MX A8W4, A8HIF4, and HIF4HIF4 support only a single batched transposed FRACTAL_NZ weight tensor.
      - Only MX A8W4 supports optional FLOAT `smoothScale` with shape (E, N / 2).
      - Alignment constraints: MX A8W8 requires N to be aligned to 64; MX A8W4 requires both K and N to be aligned to 128; MX A4W4 requires N to be aligned to 128 and K to be an even number greater than 2; A8HIF4 requires K to be aligned to 32 and N to be aligned to 128; HIF4HIF4 requires K to be an even number greater than 2 and N to be aligned to 128.
      - A8HIF4 and HIF4HIF4 support only `scaleAlg=0`. For complete API-level parameter and shape constraints, see the corresponding ACLNN or PyTorch API documentation.

## Invocation

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| aclnn API | [test_aclnn_quant_grouped_matmul_swiglu_quant_V2](examples/test_aclnn_grouped_matmul_swiglu_quant_v2_a8w8.cpp) | Invokes the GroupedMatmulSwigluQuantV2 operator through [aclnnGroupedMatmulSwigluQuantV2](docs/aclnnGroupedMatmulSwigluQuantV2_en.md). |
| aclnn API | [test_aclnn_grouped_matmul_swiglu_quant_v2_hif4_hif4](examples/arch92/test_aclnn_grouped_matmul_swiglu_quant_v2_hif4_hif4.cpp) | Invokes [aclnnGroupedMatmulSwigluQuantV2](docs/aclnnGroupedMatmulSwigluQuantV2_en.md) for HIFLOAT4 × HIFLOAT4 with ND weights and both `dequantMode` and `quantMode` set to 3. |
| aclnn API | [test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v2_a8_hif4](examples/arch92/test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v2_a8_hif4.cpp) | Invokes [aclnnGroupedMatmulSwigluQuantWeightNzV2](docs/aclnnGroupedMatmulSwigluQuantWeightNzV2_en.md) for FLOAT8_E4M3FN × HIFLOAT4 with FRACTAL_NZ weights and both `dequantMode` and `quantMode` set to 2. |
| aclnn API | [test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3](examples/arch35/test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3.cpp) | Invokes the FRACTAL_NZ MX A8W8 scenario through [aclnnGroupedMatmulSwigluQuantWeightNzV3](docs/aclnnGroupedMatmulSwigluQuantWeightNzV3.md). |
| aclnn API | [test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3_a4w4](examples/arch35/test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3_a4w4.cpp) | Invokes the FRACTAL_NZ MX A4W4 quantized output scenario through [aclnnGroupedMatmulSwigluQuantWeightNzV3](docs/aclnnGroupedMatmulSwigluQuantWeightNzV3.md). |
| aclnn API | [test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3_a8w4](examples/arch35/test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3_a8w4.cpp) | Invokes the FRACTAL_NZ MX A8W4 scenario with optional `smoothScale` through [aclnnGroupedMatmulSwigluQuantWeightNzV3](docs/aclnnGroupedMatmulSwigluQuantWeightNzV3.md); see [Build and Run](examples/arch35/README_v3_a8w4_en.md). |
| aclnn API | [test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3_a8hif4](examples/arch92/test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3_a8hif4.cpp) | Invokes the FRACTAL_NZ E4M3FN × HIFLOAT4 scenario through [aclnnGroupedMatmulSwigluQuantWeightNzV3](docs/aclnnGroupedMatmulSwigluQuantWeightNzV3.md). |
| aclnn API | [test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3_hif4hif4](examples/arch92/test_aclnn_grouped_matmul_swiglu_quant_weight_nz_v3_hif4hif4.cpp) | Invokes the FRACTAL_NZ HIFLOAT4 × HIFLOAT4 scenario through [aclnnGroupedMatmulSwigluQuantWeightNzV3](docs/aclnnGroupedMatmulSwigluQuantWeightNzV3.md). |
| GE Graph Mode | - | Invokes the GroupedMatmulSwigluQuantV2 operator through [Operator IR](op_graph/grouped_matmul_swiglu_quant_v2_proto.h). |
| PyTorch API | [grouped_matmul_swiglu_quant](docs/torchapi_grouped_matmul_swiglu_quant_en.md#calling-instructions) | Invokes the GroupedMatmulSwigluQuantV2 operator through [grouped_matmul_swiglu_quant](docs/torchapi_grouped_matmul_swiglu_quant_en.md). |
