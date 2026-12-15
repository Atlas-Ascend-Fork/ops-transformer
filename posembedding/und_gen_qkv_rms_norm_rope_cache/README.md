# UndGenQkvRmsNormRopeCache

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                 |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                 |    √     |
| <term>Atlas A3系列产品</term> |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term> |      ×     |
| <term>Atlas推理系列产品</term> |      ×     |
| <term>Atlas训练系列产品</term> |      ×     |

## 功能说明

- 算子功能：多模态大模型推理prefill/decode阶段的Q/K/V主干融合算子。把undecoded段（und_qkv）与
  generated段（gen_qkv）按`cat_indices`间接寻址拼成输出序列，逐token完成：

  1. **Split**：按N维把每个token拆成Q[Hq, D] / K[Hk, D] / V[Hv, D]；
  2. **RMSNorm**：Q/K分别用und/gen两套权重（按`src_t < und_len`选择）做归一化；
  3. **MRoPE**：按`positions[3, T]`取三轴（时间/高度/宽度）cos_sin，依`mrope_section`合并成一份后
     对Q/K做标准RoPE；V不参与norm/rope；
  4. **输出**：Q/K的float32计算结果转换为BF16后，Q作为独立输出，K按`slot_mapping`写入分页KV Cache；V保持输入的BF16数据直接写入KV Cache。

- 计算公式（对输出序列中第$t$个token，$src_t$为其在输入中的来源位置，$w$按$src_t < und\_len$取und段或gen段权重）：

  (1) RMSNorm（Q、K分别计算，$n = D$）：

  $$
  \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n}\sum_{i=1}^{n} x_i^2 + \epsilon}, \qquad \operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} \cdot w_i
  $$

  (2) MRoPE（记RMSNorm归一化后的向量为$\hat{x}$（即公式(1)的输出），将$D$维向量按前后各半分为低半$lo$与高半$hi$；对低半下标$l$（$0 \le l < D/2$），按轴映射$\alpha(l)$从`positions`取位置$p_l = p[\alpha(l), t]$，再从`cos_sin_cache`查得$\cos_l = C[p_l, l]$，$\sin_l = C[p_l, l + D/2]$；`mrope_section`为空时全部映射到时间轴，退化为标准RoPE）：

  $$
  \tilde{x}_{lo,l} = \hat{x}_{lo,l} \cdot \cos_l - \hat{x}_{hi,l} \cdot \sin_l, \qquad
  \tilde{x}_{hi,l} = \hat{x}_{hi,l} \cdot \cos_l + \hat{x}_{lo,l} \cdot \sin_l
  $$

  (3) 输出：$q_{out}[t] = \tilde{q}_t$（BF16），$k\_cache[slot\_mapping[t]] = \tilde{k}_t$，$v\_cache[slot\_mapping[t]] = v_t$。


- 输入输出支持以下数据场景：

    ```text
    und_qkv:       [und_len, N, D]           N = Hq + Hk + Hv
    gen_qkv:       [gen_len, N, D]           当前必填，gen_len > 0
    und_weights_q: [D]   und_weights_k: [D]
    gen_weights_q: [D]   gen_weights_k: [D]  可选，与 gen_qkv 同进同出
    cos_sin_cache: [max_pos, D]              前半 cos、后半 sin
    slot_mapping:  [T]                       slot = block_idx * Bs + row_idx
    positions:     [3, T]
    cat_indices:   [T]                       当前必填（不传的恒等映射路径暂不支持）
    k_cache:       [Bn, Bs, Hk, D]           调用方预分配，原地写入
    v_cache:       [Bn, Bs, Hv, D]           调用方预分配，原地写入
    q:             [T, Hq, D]                T = und_len + gen_len
    ```

- **KV Cache布局固定为连续BBND**（K Cache为`[Bn, Bs, Hk, D]`，V Cache为`[Bn, Bs, Hv, D]`），不支持非连续/BNBD物理布局。
- 索引类张量（`slot_mapping` / `positions` / `cat_indices`）统一int64。
- `mrope_section`为空列表时退化为`[D/2, 0, 0]`，此时等价标准RoPE。

## 参数说明

<table style="table-layout: fixed; width: 1920px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 680px">
  <col style="width: 440px">
  <col style="width: 200px">
</colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>und_qkv</td>
      <td>输入</td>
      <td>undecoded段QKV，[und_len, N, D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>und_weights_q</td>
      <td>输入</td>
      <td>und段Q的RMSNorm权重，[D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>und_weights_k</td>
      <td>输入</td>
      <td>und段K的RMSNorm权重，[D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cos_sin_cache</td>
      <td>输入</td>
      <td>cos/sin缓存，[max_pos, D]</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>k_cache</td>
      <td>输入/输出</td>
      <td>K Cache，[Bn, Bs, Hk, D]，原地写入</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v_cache</td>
      <td>输入/输出</td>
      <td>V Cache，[Bn, Bs, Hv, D]，原地写入</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>slot_mapping</td>
      <td>输入</td>
      <td>每个token的cache行偏移，[T]</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>positions</td>
      <td>输入</td>
      <td>MRoPE三轴位置，[3, T]</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gen_qkv</td>
      <td>可选输入（当前必填）</td>
      <td>generated段QKV，[gen_len, N, D]，gen_len > 0</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gen_weights_q</td>
      <td>可选输入（当前必填）</td>
      <td>gen段Q的RMSNorm权重，[D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gen_weights_k</td>
      <td>可选输入（当前必填）</td>
      <td>gen段K的RMSNorm权重，[D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cat_indices</td>
      <td>可选输入（当前必填）</td>
      <td>out_t → src_t映射，[T]</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>q</td>
      <td>输出</td>
      <td>处理后的Q，[T, Hq, D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_heads_q</td>
      <td>属性</td>
      <td>Q头数Hq</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num_heads_k</td>
      <td>属性</td>
      <td>K头数Hk</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num_heads_v</td>
      <td>属性</td>
      <td>V头数Hv</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>norm_eps</td>
      <td>属性</td>
      <td>RMSNorm epsilon，默认1e-6</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mrope_section</td>
      <td>属性</td>
      <td>MRoPE三轴分段，默认[]</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 仅支持<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>（DAV_3510/DAV_9201, arch35）。
- Q/K使用float32计算，V按BF16直接写入，KV Cache以BF16存储，不支持FP8/INT8量化。
- headDim固定为128。
- (Hq, Hk, Hv)支持(8, 1, 1)与(16, 2, 2)两种组合。
- cache block_size不设限：Bs不参与任何寻址与切分（cache强制连续BBND，slot直接当扁平行号用），
  唯一约束是容量。在Ascend 950上板已验证Bs ∈ {16, 64, 100, 128, 256, 512}，含非2的幂。
- T = und_len + gen_len不设上限，只要求为正，真实上限是KV Cache容量（要求`Bn * Bs >= T`）。
  在Ascend 950上板已验证到T = 64K。
- `slot_mapping`的取值必须唯一且落在[0, Bn*Bs)，重复slot在多核下结果不确定。
- `positions`取值须落在[0, max_pos)、`cat_indices`取值须落在[0, T)。这三类取值属运行期数据，
  Host侧看不到tensor内容、无法校验，由调用方保证。
- ACLNN第一段接口检查空指针、可选输入配对、cache连续性、输入rank及输出格式、dtype和shape；其余执行约束由tiling校验。`num_heads_q`/`num_heads_k`/`num_heads_v`
  为非正值（0或负数）属于推导前提错误，在InferShape阶段即返回失败并记录Host侧日志
  （图模式发生在图构建阶段；aclnn单算子路径发生在`aclnnUndGenQkvRmsNormRopeCacheGetWorkspaceSize`第一段接口内）。
- **当前实现要求`gen_qkv`、`gen_weights_q`、`gen_weights_k`、`cat_indices`四个可选输入全部提供，
  且`gen_len > 0`**；缺省的退化路径（纯prefill、单序列恒等映射）暂不支持，tiling会直接拦截。
  IR/OpDef保留OPTIONAL声明，后续放开时删掉`CheckSupportRange`中对应校验即可。
- `k_cache`/`v_cache`必须内存连续。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :------- | :------- | :--- |
| PyTorch API | [test_torch_und_gen_qkv_rms_norm_rope_cache.py](./examples/test_torch_und_gen_qkv_rms_norm_rope_cache.py) | 通过[und_gen_qkv_rms_norm_rope_cache](../../posembedding/und_gen_qkv_rms_norm_rope_cache/docs/torchapi_und_gen_qkv_rms_norm_rope_cache.md)接口方式调用UndGenQkvRmsNormRopeCache算子。 |
| aclnn API | [test_aclnn_und_gen_qkv_rms_norm_rope_cache.cpp](./examples/test_aclnn_und_gen_qkv_rms_norm_rope_cache.cpp) | 通过[aclnnUndGenQkvRmsNormRopeCache](./docs/aclnnUndGenQkvRmsNormRopeCache.md)接口方式调用UndGenQkvRmsNormRopeCache算子。两段式调用，样例含slot_mapping预计算。 |
| GE图模式 | [test_geir_und_gen_qkv_rms_norm_rope_cache.cpp](./examples/test_geir_und_gen_qkv_rms_norm_rope_cache.cpp) | 通过[算子IR](./op_graph/und_gen_qkv_rms_norm_rope_cache_proto.h)构图方式调用UndGenQkvRmsNormRopeCache算子。 |
