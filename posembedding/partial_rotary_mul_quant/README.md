# PartialRotaryMulQuant

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 对最后一维执行部分 RoPE，再将完整结果量化为 HiFloat8 或 HiFloat4。HiFloat4 每 64 个元素生成一个缩放描述，支持通过 `scale_alg` 选择阈值。

以下公式描述 HiFloat8 路径。HiFloat4 仅使用前两种旋转模式，分组量化见 [V2 接口](./docs/aclnnPartialRotaryMulQuantV2.md)。
- **计算公式**：

    记`D = x.shape[-1]`，`L = end - start`。对于非空旋转区间，要求`end = D`，并记：

    $$
    v = x[..., start:end]
    $$

    `cos`、`sin`广播至`v`的形状，`concat`表示沿最后一维拼接。

    half模式（`rotary_mode = 0`）：

    $$
    a = v[..., :L/2],\quad b = v[..., L/2:]
    $$

    $$
    z = v * cos + concat(-b, a) * sin
    $$

    interleave模式（`rotary_mode = 1`）：

    $$
    r[..., 2j] = -v[..., 2j+1],\quad r[..., 2j+1] = v[..., 2j]
    $$

    $$
    z = v * cos + r * sin,\quad 0 \le j < L/2
    $$

    quarter模式（`rotary_mode = 2`）：将`v`分为四个长度为`L/4`的连续分段`a`、`b`、`c`、`d`。

    $$
    z = v * cos + concat(-b, a, -d, c) * sin
    $$

    deepseek_interleave模式（`rotary_mode = 3`）：将偶数、奇数位置分别组成两半，输出按两半拼接。

    $$
    a = v[..., 0::2],\quad b = v[..., 1::2]
    $$

    $$
    z = concat(a, b) * cos + concat(-b, a) * sin
    $$

    拼接非旋转前缀与旋转结果：

    $$
    t = concat(x[..., :start], z)
    $$

    计算使用FLOAT32中间结果，并对完整结果缩放后转换：

    $$
    \alpha = \begin{cases}
    1, & \text{未传入scale} \\
    scale[0], & \text{传入单元素scale张量}
    \end{cases}
    $$

    $$
    y = Cast_{HiFloat8}(\alpha * t, round\_mode)
    $$

    此时`y_scale`为空FLOAT32张量，shape为`[0]`。当`start == end`时跳过旋转，令`t = float32(x)`，仍对完整输入执行缩放和量化。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1200px">
<colgroup>
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 650px">
  <col style="width: 250px">
  <col style="width: 100px">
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
    <td>x</td>
    <td>输入</td>
    <td>待执行部分旋转位置编码和量化的四维张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>cos</td>
    <td>输入</td>
    <td>参与旋转计算的余弦位置编码张量，数据类型与x一致。</td>
    <td>BFLOAT16、FLOAT16、FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>sin</td>
    <td>输入</td>
    <td>参与旋转计算的正弦位置编码张量，shape及数据类型与cos一致。</td>
    <td>BFLOAT16、FLOAT16、FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>scale</td>
    <td>输入</td>
    <td>仅 HiFloat8 使用的单元素乘数，默认值为 1。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>量化结果的逻辑形状与 x 相同。</td>
    <td>HIFLOAT8, HIFLOAT4</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y_scale</td>
    <td>输出</td>
    <td>HiFloat8 为 [0]，HiFloat4 为 (B,S,N,D/64,1)。</td>
    <td>FLOAT32, HIFLOAT4_SCALE</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y_dtype</td>
    <td>属性</td>
    <td>0 为 HiFloat8（默认），1 为 HiFloat4。</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>quant_mode</td>
    <td>属性</td>
    <td>量化模式，默认值为0。保留用于接口兼容，当前忽略此参数。</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>round_mode</td>
    <td>属性</td>
    <td>HiFloat8舍入模式，支持round和hybrid，空字符串按round处理。默认值为round。hybrid对应CAST_HYBRID混合舍入。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>axis</td>
    <td>属性</td>
    <td>量化轴，默认值为-1。保留用于接口兼容，当前忽略此参数。</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>rotary_mode</td>
    <td>属性</td>
    <td>0 为 half（默认），1 为 interleave。仅 HiFloat8 支持 2（quarter）和 3（deepseek_interleave）。</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>partial_slice</td>
    <td>属性</td>
    <td>最后一维旋转区间 [start,end)。HiFloat8 默认 [0,0]，HiFloat4 请指定非空区间。</td>
    <td>INT64数组</td>
    <td>-</td>
  </tr>
  <tr>
    <td>scale_alg</td>
    <td>属性</td>
    <td>HiFloat4缩放算法，默认值为0。0为mse_first（有偏，二三级scale减半阈值为4和2，MSE更优，建议PTQ推理场景），1为unbiased（无偏，阈值为3.75和1.875，建议训练场景）。y_dtype为0（HiFloat8）时此属性必须为0，传1报错。此属性通过aclnnPartialRotaryMulQuantV2接口传入；原aclnnPartialRotaryMulQuant接口不含此属性，固定按0处理。</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
</tbody>
</table>

## 约束说明

- 输入`x`、`cos`、`sin`及输出`y`均为四维ND张量，`x`、`cos`、`sin`的数据类型必须相同，`cos`和`sin`的shape必须相同。
- 记`x`的shape为`(B, S, N, D)`，`x`各维大小必须为正，且`0 < D <= 1024`。`y`的shape与`x`一致。
- `partial_slice`传入非空数组时必须包含两个整数，满足`0 <= start <= end <= D`。非空旋转区间要求`end = D`，且`cos`、`sin`最后一维大小等于`L = end - start`。
- 非空旋转区间要求`cos`、`sin`各维大小为正，前三维与`x`满足广播关系。
- ACLNN接口对非连续输入进行连续化处理。

### HiFloat4（Ascend 960DT）

- 设置 `y_dtype=1`，仅支持 half 和 interleave。`D` 和 `start` 必须是 64 的倍数，`0 <= start < end == D`。
- `cos` 和 `sin` 形状支持 (B,S,N,L)、(1,1,1,L)、(B,1,1,L) 或 (B,S,1,L)。输入 `scale` 和 `round_mode` 不参与分组量化。

### HiFloat8（Ascend 950PR/950DT、Ascend 960DT）

- 设置 `y_dtype=0` 和 `scale_alg=0`，支持四种旋转模式。
- 非空旋转区间下，half、interleave和deepseek_interleave模式要求`D`和`L`均为2的倍数；quarter模式要求`D`和`L`均为4的倍数。不要求`D`或`start`按64对齐。
- 非空旋转区间下，`cos`、`sin`前三维的每一维必须为1或等于`x`对应维度。
- 未传入`partial_slice`或传入空数组时按`[0, 0]`处理。`start == end`时，跳过RoPE及旋转维度整除检查，`cos`、`sin`无须满足广播关系或末维长度约束，但仍须提供shape相同且数据类型与`x`一致的四维张量。
- `scale`非空时必须为单元素FLOAT32张量，不支持按通道或按组传入scale。
- `round_mode = "hybrid"`包含随机舍入行为，相同输入的多次执行结果可能不同。
- `y_scale`为shape为`[0]`的空FLOAT32张量，调用时仍需提供张量描述。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------------|-----------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| aclnn调用 | [test_aclnn_partial_rotary_mul_quant](./examples/test_aclnn_partial_rotary_mul_quant.cpp) | 通过[aclnnPartialRotaryMulQuant](./docs/aclnnPartialRotaryMulQuant.md)接口调用PartialRotaryMulQuant算子。 |
| aclnn调用（V2） | [test_aclnn_partial_rotary_mul_quant_v2](./examples/test_aclnn_partial_rotary_mul_quant_v2.cpp) | 通过[aclnnPartialRotaryMulQuantV2](./docs/aclnnPartialRotaryMulQuantV2.md)接口调用PartialRotaryMulQuant算子，可使用scale_alg。 |
| PyTorch API | [test_torch_partial_rotary_mul_quant](./examples/test_torch_partial_rotary_mul_quant.py) | PyTorch 封装返回 uint8 编码和 FLOAT32 存储的缩放信息。HiFloat4 每字节含两个元素，HiFloat8 缩放输出为空。 |
| 图模式调用 | [算子IR](./op_graph/partial_rotary_mul_quant_proto.h) | 按输出类型设置 y_dtype 和 scale_alg。 |
