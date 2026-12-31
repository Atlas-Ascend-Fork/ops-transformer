# AllGatherMatmulV2

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term>   | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- **算子功能**：
  完成AllGather通信与MatMul计算融合。在支持x1和x2输入类型为FLOAT16/BFLOAT16的基础上，同时也支持低精度数据类型，此时算子在Matmul计算后会做对应的反量化计算，支持的低精度数据类型与量化方式如下：

  - <term>Ascend 960DT系列产品</term>：

    支持HIFLOAT4（HiF4量化），HiF4场景输出仅支持FLOAT16/BFLOAT16，bias仅支持为空。

  - <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：

    支持FLOAT16/BFLOAT16、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT8、FLOAT4_E2M1，支持pertensor、perblock、mx[量化方式](../../docs/zh/context/quant_mode_introduction.md)。

  - <term>Atlas A3系列产品</term>  、<term>Atlas A2系列产品</term>：

    新增了对低精度数据类型INT8/INT4的支持。支持pertoken/perchannel[量化方式](../../docs/zh/context/quant_mode_introduction.md)。

- **计算公式**：
    - 情形1：如果x1和x2数据类型为FLOAT16/BFLOAT16时，入参x1进行AllGather后，对x1、x2进行MatMul计算。

    $$
    output=AllGather(x1)@x2 + bias
    $$

    $$
    gatherOut=AllGather(x1)
    $$

    - 情形2：如果x1和x2数据类型为FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8的pertensor场景，或者x1和x2数据类型为INT8/INT4的perchannel、pertoken场景，且不输出amaxOut，入参x1进行AllGather后，对x1、x2进行MatMul计算，然后进行dequant操作。

    $$
    output=(x1Scale*x2Scale)*(AllGather(x1)@x2 + bias)
    $$

    $$
    gatherOut=AllGather(x1)
    $$

    - 情形3：如果x1和x2数据类型为FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8的perblock场景，且不输出amaxOut,当x1为(m, k)、x2为(k, n)时， x1Scale为(ceildiv(m, 128)， ceildiv(k, 128))、x2Scale为(ceildiv(k, 128), ceildiv(n, 128))时，入参x1和x1Scale进行AllGather后，对x1、x2进行perblock量化MatMul计算，然后进行dequant操作。

        $$
        output=\sum_{0}^{\left \lfloor \frac{k}{blockSize=128} \right \rfloor} (AllGather(x1)_{pr}@x2_{rq}*(AllGather(x1Scale)_{pr}*x2Scale_{rq}))
        $$

        $$
        gatherOut=AllGather(x1)
        $$

    - 情形4：如果x1和x2数据类型为FLOAT8_E4M3FN/FLOAT8_E5M2/FLOAT4_E2M1的mx量化场景，x1为(m, k)、x2为(k, n)，转置场景下x2通过存储(n, k)连续、视图shape仍为(k, n)的两轴转置非连续Tensor表达，且x1Scale为(m, ceilDiv(k, 64), 2)、x2Scale非转置场景时(ceilDiv(k, 64), n, 2)，转置场景为(n, ceilDiv(k, 64), 2)，入参x1和x1Scale进行AllGather后，对x1、x2进行MatMul计算，然后进行dequant操作；

        $$
        output=\sum_{0}^{\left \lfloor \frac{k}{blockSize=32} \right \rfloor} (AllGather(x1)_{pr}@x2_{rq}*(AllGather(x1Scale)_{pr}*x2Scale_{rq}))
        $$

        $$
        gatherOut=AllGather(x1)
        $$

    <!-- npu="960" id1 -->
    - 情形5：如果x1和x2数据类型为HIFLOAT4的HiF4量化场景（仅<term>Ascend 960DT系列产品</term>），x1为(m, k)、x2为(k, n)，x1Scale为(m, ceilDiv(k, 64), 1)、x2Scale非转置场景为(ceilDiv(k, 64), n, 1)、转置场景为(n, ceilDiv(k, 64), 1)，x1Scale和x2Scale数据类型均为HIFLOAT4_SCALE且不能为空。入参x1和x1Scale进行AllGather后，按64元素组对x1、x2进行HiF4反量化MatMul计算，bias仅支持为空，输出仅支持FLOAT16/BFLOAT16。

        $$
        output=\sum_{0}^{\left \lfloor \frac{k}{blockSize=64} \right \rfloor} (AllGather(x1)_{pr}@x2_{rq}*(AllGather(x1Scale)_{pr}*x2Scale_{rq}))
        $$

        $$
        gatherOut=AllGather(x1)
        $$
    <!-- end id1 -->

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
    <col style="width: 170px">
    <col style="width: 170px">
    <col style="width: 200px">
    <col style="width: 200px">
    <col style="width: 170px">
    </colgroup>
    <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
        <th>描述</th>
        <th>数据类型</th>
        <th>数据格式</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>x1 </td>
        <td>输入</td>
        <td>MM左矩阵，即计算公式中的x1。</td>
        <td>FLOAT16、BFLOAT16、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT8、FLOAT4_E2M1、HIFLOAT4、INT8、INT4</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>x2 </td>
        <td>输入</td>
        <td>MM右矩阵，即计算公式中的x2。</td>
        <td>FLOAT16、BFLOAT16、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT8、FLOAT4_E2M1、HIFLOAT4、INT8、INT4</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>bias </td>
        <td>可选输入</td>
        <td>即计算公式中的bias。</td>
        <td>FLOAT16、BFLOAT16、FLOAT</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>x1Scale </td>
        <td>可选输入</td>
        <td>mm左矩阵反量化参数。</td>
        <td>FLOAT、FLOAT8_E8M0、HIFLOAT4_SCALE</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>x2Scale </td>
        <td>可选输入</td>
        <td>mm右矩阵反量化参数。</td>
        <td>FLOAT、INT64、FLOAT8_E8M0、HIFLOAT4_SCALE</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>quantScale </td>
        <td>可选输入</td>
        <td>即计算公式中的bias。</td>
        <td>FLOAT</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>output </td>
        <td>输出</td>
        <td>AllGather通信与MatMul计算的结果，即计算公式中的output。</td>
        <td>FLOAT16、BFLOAT16、FLOAT</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>gatherOut </td>
        <td>输出</td>
        <td>仅输出all_gather通信后的结果。即公式中的gatherOut。</td>
        <td>FLOAT16、BFLOAT16、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT8、FLOAT4_E2M1、HIFLOAT4、INT8、INT4</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>amaxOut </td>
        <td>可选输出</td>
        <td>MM计算的最大值结果，即公式中的amaxOut。当前版本不返回实际amax值；x1为FLOAT16/BFLOAT16时仅支持传入nullptr，其余输入类型（FP8/HIFLOAT8/FLOAT4等量化场景）支持传入nullptr或空Tensor。</td>
        <td>FLOAT</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>blockSize</td>
        <td>属性</td>
        <td>用于表示mm输出矩阵在M轴方向上和N轴方向上可以用于对应方向上的多少个数的量化。</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>group</td>
        <td>属性</td>
        <td>通信域名称。</td>
        <td>STRING</td>
        <td>-</td>
    </tr>
    <tr>
        <td>gatherIndex</td>
        <td>属性</td>
        <td>标识gather目标。</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>commTurn</td>
        <td>属性</td>
        <td>通信数据切分数，即总数据量/单次通信量。</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>streamMode</td>
        <td>属性</td>
        <td>流模式的枚举。</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>groupSize</td>
        <td>可选属性</td>
        <td>用于表示反量化中x1Scale/x2Scale输入的一个数在其所在的对应维度方向上可以用于该方向x1/x2输入的多少个数的反量化。</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>commMode</td>
        <td>属性</td>
        <td>通信模式。</td>
        <td>STRING</td>
        <td>-</td>
    </tr>
    </tbody></table>

- HIFLOAT4、HIFLOAT4_SCALE仅<term>Ascend 960DT系列产品</term>支持；HiF4场景输出仅支持FLOAT16/BFLOAT16。

## 约束说明

- 确定性计算：
  - 该算子默认确定性实现。
- <term>Ascend 960DT系列产品</term>：
    - 当x1、x2为HIFLOAT4时，output仅支持FLOAT16、BFLOAT16。
    - 当x1、x2为HIFLOAT4时，x1和x2数据类型需要保持一致，x2支持转置/不转置，x1只支持不转置。
    - 使用CCU通信引擎时，HiF4量化场景下，x1Scale集合通信数据量不能超过256MB（x1Scale为一次性全量传输，超限时请减小m）；使用AICPU通信引擎时无单轮通信数据量限制。
    - HiF4场景：x1、x2、gatherOut数据类型必须均为HIFLOAT4，x1Scale、x2Scale数据类型必须均为3维HIFLOAT4_SCALE且不能为空，禁止数据与scale混搭；x1仅支持不转置，x2支持转置/不转置；x2转置时k轴需为偶数，x2非转置时k轴和n轴均需为偶数，不要求k为64的倍数；x1Scale shape为(m, ceilDiv(k, 64), 1)，x2Scale转置场景为(n, ceilDiv(k, 64), 1)、非转置场景为(ceilDiv(k, 64), n, 1)，x2非转置时需连续；bias仅支持为空；groupSize按字段拆分后仅支持M/N取0或1、K取0或64（补齐后为[1, 1, 64]，完整值4295032896，全0亦可）；支持2、4、8、16卡。

- <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：
    - 输入x1为2维，其维度为(m, k)。x2必须是2维，其维度为(k, n)，轴满足mm算子入参要求，k轴相等，且k轴取值范围为[256, 65535)。
    - 当bias不为空时，bias为1维，shape为(n,)。
    - 输出output为2维，其维度为(m × rank_size, n)；输出gatherOut为2维，其维度为(m × rank_size, k)，rank\_size为卡数。
    - 当x1、x2为FLOAT16/BFLOAT16时，output数据类型与x1、x2保持一致；当x1、x2为FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8时，output支持FLOAT16、BFLOAT16、FLOAT；当x1、x2为FLOAT4_E2M1时，output支持FLOAT16、BFLOAT16、FLOAT。
    - 当x1、x2为FLOAT16/BFLOAT16/HIFLOAT8/FLOAT4_E2M1时，x1和x2数据类型需要保持一致；当x1、x2为FLOAT8_E4M3FN/FLOAT8_E5M2时，x1和x2数据类型可以为其中一种。
    - 当x1、x2为FLOAT16/BFLOAT16/HIFLOAT8/FLOAT8_E4M3FN/FLOAT8_E5M2时，x2支持转置/不转置，x1只支持不转置；当x1、x2为FLOAT4_E2M1时，x2支持转置/不转置，x1只支持不转置，k轴需为偶数，x2非转置时n轴也需为偶数。
    - 当groupSize取值为549764202624，bias必须为空。
    - 支持2、4、8、16、32、64卡。
    - MX量化场景仅支持2、4、8、16卡。
    - 支持CCU通信引擎和AICPU通信引擎，CCU仅支持单机UB域内互联，AICPU可支持跨机UB域内互联。
    - 使用CCU通信引擎时，任意两卡之间单轮AllGather(x1)传输数据量不能超过256MB，单轮传输数据量为tileM \* k \* sizeof(x1_dtype)（tileM为算子按该约束自动切分的块大小）；等价地，单卡x1数据量m \* k \* sizeof(x1_dtype)不能超过62 \* 256MB，集合通信总轮次不超过62（63个通信任务上限，MX量化等场景预留1个任务给x1Scale）。使用AICPU通信引擎时无单轮通信数据量限制。MX量化、PerBlock量化场景下，x1Scale集合通信数据量同样不能超过256MB（x1Scale为一次性全量传输，超限时请减小m）。由于shape不同，算子内部实现可能存在差异，实际支持的约束边界可能与上述值存在细微差异。

- <term>Atlas A3系列产品</term>  、<term>Atlas A2系列产品</term>：
    - 只支持x2矩阵转置/不转置，x1矩阵仅支持不转置场景。
    - 输入x1必须是2维，其shape为(m, k)。
    - 输入x2必须是2维，其shape为(k, n)，轴满足mm算子入参要求，k轴相等，且k轴取值范围为[256, 65535)。
    - bias仅支持输入nullptr。
    - 输出为2维，其shape为(m × rank_size, n), rank\_size为卡数。
    - 不支持空tensor。
    - x1和x2的数据类型需要保持一致。
    - x1和x2数据类型为INT4（A4W4）时，k与n必须为偶数；x2仅支持ND格式，不支持FRACTAL_NZ（NZ）格式。
    - 支持2、4、8卡。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_all_gather_matmul_v2](./examples/test_aclnn_all_gather_matmul_v2.cpp) | 通过[aclnnAllGatherMatmulV2](./docs/aclnnAllGatherMatmulV2.md)接口方式调用AllGatherMatmulV2算子。 |
