# AlltoAllMatmul

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>       |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：完成AlltoAll通信、Permute（保证通信后地址连续）和Matmul计算的融合，**先通信后计算**，支持非量化、K-C量化、K-C动态量化和mx[量化模式](../../docs/zh/context/quant_mode_introduction.md)。<term>Ascend 960DT系列产品</term>还支持HiF4量化。
- 计算公式：假设x1输入shape为(BS, H)，mx量化场景下x1Scale输入shape为(BS, ceil(H/64), 2)，rankSize为NPU卡数。HiF4量化时，x1Scale的shape为(BS, H/64, 1)。

    - <term>Atlas A2系列产品</term>：
      - 非量化场景：

        $$
        commOut = AlltoAll(x1.view(rankSize, BS/rankSize, H)) \\
        permutedOut = commOut.permute(1, 0, 2).view(BS/rankSize, rankSize*H) \\
        output = permutedOut @ x2 + bias \\
        $$

      - K-C量化场景：

        $$
        commOut = AlltoAll(x1.view(rankSize, BS/rankSize, H)) \\
        permutedOut = commOut.permute(1, 0, 2).view(BS/rankSize, rankSize*H) \\
        output_{quant} = permutedOut @ x2 \\
        output = output_{quant} \times x1_{scale} \times x2_{scale} \\
        output = output + bias
        $$

      - K-C动态量化场景：

        $$
        commOut = AlltoAll(x1.view(rankSize, BS/rankSize, H)) \\
        permutedOut = commOut.permute(1, 0, 2).view(BS/rankSize, rankSize*H) \\
        x1_{quant}, x1_{scale} = Quant(permutedOut) \\
        output_{quant} = x1_{quant} @ x2 \\
        output = output_{quant} \times x1_{scale} \times x2_{scale} \\
        output = output + bias
        $$

    - <term>Atlas A3系列产品</term>：
      - 非量化场景：

        $$
        commOut = AlltoAll(x1.view(rankSize, BS/rankSize, H)) \\
        permutedOut = commOut.permute(1, 0, 2).view(BS/rankSize, rankSize*H) \\
        output = permutedOut @ x2 + bias \\
        $$

    - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：
      - 非量化场景：

        $$
        commOut = AlltoAll(x1.view(rankSize, BS/rankSize, H)) \\
        permutedOut = commOut.permute(1, 0, 2).view(BS/rankSize, rankSize*H) \\
        output = permutedOut @ x2 + bias \\
        $$

      - K-C动态量化场景：

        $$
        commOut = AlltoAll(x1.view(rankSize, BS/rankSize, H)) \\
        permutedOut = commOut.permute(1, 0, 2).view(BS/rankSize, rankSize*H) \\
        dynQuantX1, dynQuantX1Scale = dynamicQuant(permutedOut) \\
        output = (dynQuantX1@x2 + bias) \times dynQuantX1Scale \times x2Scale
        $$

      - mx量化场景：

        $$
        commOut = AlltoAll(x1.view(rankSize, BS/rankSize, H)) \\
        permutedOut = commOut.permute(1, 0, 2).view(BS/rankSize, rankSize*H) \\
        commScale = AlltoAll(x1Scale.view(rankSize, BS/rankSize, ceil(H/64), 2)) \\
        permutedScale = commScale.permute(1, 0, 2, 3).view(BS/rankSize, ceil(H/64)*rankSize, 2) \\
        output = \sum_{g=0}^{K/32-1} (permutedOut_g @ x2_g^{\mathsf{T}}) \odot (permutedScale_g \otimes x2Scale_g) + bias
        $$

        其中，K = H × rankSize，g表示沿K维每32个元素划分的分组编号。每组矩阵乘的结果与该组左右Scale的外积逐元素相乘。未传入bias时省略偏置项。

    - <term>Ascend 960DT系列产品</term>的HiF4量化每组包含64个元素，不叠加bias。

      $$
      commOut = AlltoAll(x1.view(rankSize, BS/rankSize, H)) \\
      permutedOut = commOut.permute(1, 0, 2).view(BS/rankSize, K) \\
      commScale = AlltoAll(x1Scale.view(rankSize, BS/rankSize, H/64, 1)) \\
      permutedScale = commScale.permute(1, 0, 2, 3).view(BS/rankSize, K/64, 1) \\
      A = \operatorname{DequantHiF4}(permutedOut, permutedScale) \\
      B = \operatorname{DequantHiF4}(x2, x2Scale) \\
      output = A @ \operatorname{op}(B)
      $$

      其中，K = H × rankSize。DequantHiF4使用每组64个元素对应的4字节Scale对组内元素反量化。右矩阵按转置布局存储时，op(B)为B的转置，否则为B。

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
    <td>x1</td>
    <td>输入</td>
    <td>融合算子的左矩阵，即公式中的输入x1。</td>
    <td>FLOAT16、BFLOAT16、INT4、FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1、HIFLOAT4</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>x2</td>
    <td>输入</td>
    <td>融合算子的右矩阵，也是Matmul的右矩阵，即公式中的输入x2。</td>
    <td>FLOAT16、BFLOAT16、INT8、INT4、FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1、HIFLOAT4</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>bias</td>
    <td>可选输入</td>
    <td>可选输入，矩阵乘运算后累加的偏置，对应公式中的bias。默认不传，不叠加偏置。HiF4量化时必须为空。</td>
    <td>FLOAT16、BFLOAT16、FLOAT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>x1_scale</td>
    <td>可选输入</td>
    <td>左矩阵的量化系数，对应公式中的x1Scale。非量化时不传。A4W4、MX量化和HiF4量化时必传。K-C动态量化时默认不传，仅在支持平滑量化且x1_quant_mode为7时可传入与x1同类型的平滑系数。</td>
    <td>FLOAT32、FLOAT16、BFLOAT16、FLOAT8_E8M0、HIFLOAT4_SCALE</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>x2_scale</td>
    <td>可选输入</td>
    <td>右矩阵的量化系数，对应公式中的x2Scale。非量化时不传，量化时必传。</td>
    <td>FLOAT32、FLOAT8_E8M0、HIFLOAT4_SCALE</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>comm_scale</td>
    <td>可选输入</td>
    <td>预留参数，低比特通信的量化系数。</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>x1_offset</td>
    <td>可选输入</td>
    <td>预留参数，左矩阵的量化偏置。</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>x2_offset</td>
    <td>可选输入</td>
    <td>预留参数，右矩阵的量化偏置。</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>y</td>
    <td>输出</td>
    <td>计算+通信的结果，即公式中的输出output。</td>
    <td>FLOAT16、BFLOAT16、FLOAT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>all2all_out</td>
    <td>可选输出</td>
    <td>alltoall_out_flag为true时，保留AlltoAll和Permute后的结果，即公式中的permutedOut；为false时不保留该可选输出，主计算仍执行AlltoAll和Permute。</td>
    <td>与输入x1保持一致</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>group</td>
    <td>必选属性</td>
    <td>Host侧标识列组的字符串，即通信域名称，通过Hccl接口HcclGetCommName获取commName作为该参数，字符串长度要求(0, 128)。</td>
    <td>STRING</td>
    <td>-</td>
    </tr>
    <tr>
    <td>world_size</td>
    <td>必选属性</td>
    <td>使用的NPU卡数，即公式中的rankSize，须与group对应通信域的实际卡数一致。</td>
    <td>INT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>all2all_axes</td>
    <td>可选属性</td>
    <td>AlltoAll和Permute数据交换的方向，支持配置空或者[-2, -1]，传入空时默认按[-2, -1]处理，表示将输入由(BS, H)转为(BS/rankSize, H*rankSize)。</td>
    <td>aclIntArray*(元素类型INT64)</td>
    <td>-</td>
    </tr>
    <tr>
    <td>y_dtype</td>
    <td>可选属性</td>
    <td>输出y的数据类型，IR默认值为DT_UNDEFINED。当前类型推导不接受DT_UNDEFINED，调用时须设置为对应平台和计算场景支持的输出类型。</td>
    <td>INT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>x1_quant_mode</td>
    <td>可选属性</td>
    <td>左矩阵的量化方式，按照实际场景配置。</td>
    <td>INT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>x2_quant_mode</td>
    <td>可选属性</td>
    <td>右矩阵的量化方式，按照实际场景配置。</td>
    <td>INT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>comm_quant_mode</td>
    <td>可选属性</td>
    <td>低比特通信的量化方式，预留参数，当前仅支持配置为0，表示不量化。</td>
    <td>INT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>x1_quant_dtype</td>
    <td>可选属性</td>
    <td>量化Matmul左矩阵的量化类型，AlltoAll通信与Permute后的结果，按照该参数配置量化后作为Matmul计算的左矩阵输入，按照实际场景配置。</td>
    <td>INT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>comm_quant_dtype</td>
    <td>可选属性</td>
    <td>低比特通信的量化类型，预留参数，当前仅支持配置为-1，表示ACL_DT_UNDEFINED。</td>
    <td>INT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>transpose_x1</td>
    <td>可选属性</td>
    <td>标识左矩阵是否转置过，暂不支持配置为True。</td>
    <td>BOOL</td>
    <td>-</td>
    </tr>
    <tr>
    <td>transpose_x2</td>
    <td>可选属性</td>
    <td>标识右矩阵是否转置过，配置为True时右矩阵Shape为(N，H*rankSize)。</td>
    <td>BOOL</td>
    <td>-</td>
    </tr>
    <tr>
    <td>group_size</td>
    <td>可选属性</td>
    <td>用于Matmul计算三个方向上的量化分组大小，仅在scale输入都是2维及以上数据时取值有效，其他场景默认传入0即可。</td>
    <td>INT</td>
    <td>-</td>
    </tr>
    <tr>
    <td>comm_mode</td>
    <td>可选属性</td>
    <td>通信模式，IR默认值为"ai_cpu"。可选值为"aiv"、"ai_cpu"和"ccu"。</td>
    <td>STRING</td>
    <td>-</td>
    </tr>
    <tr>
    <td>alltoall_out_flag</td>
    <td>可选属性</td>
    <td>用于标识是否需要保留AlltoAll和Permute后的结果，默认值为true，控制可选输出all2all_out。</td>
    <td>BOOL</td>
    <td>-</td>
    </tr>
    </tbody></table>

comm_mode的取值约束如下。

- <term>Atlas A2系列产品</term>：须设置为"aiv"。
- <term>Atlas A3系列产品</term>：支持"ai_cpu"。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：支持"ai_cpu"或"ccu"。

x1QuantMode、x2QuantMode、commQuantMode的枚举值与[量化模式](../../docs/zh/context/quant_mode_introduction.md)关系如下:

* 0: 不量化
* 1: pertensor
* 2: perchannel
* 3: pertoken
* 4: pergroup
* 5: perblock
* 6: mx量化
* 7: pertoken动态量化
* 8: HiF4量化

## 约束说明

* 默认支持确定性计算。
* NPU卡数（rankSize），根据设备型号有不同限制：
    - <term>Atlas A2系列产品</term>：支持2、4、8卡。
    - <term>Atlas A3系列产品</term>：支持2、4、8、16卡。
    - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：支持2、4、8、16卡。
* 空tensor和非连续tensor的支持度根据不同设备型号有不同的限制：
    - <term>Atlas A2系列产品</term>：不支持任何空tensor；不支持任何非连续tensor。
    - <term>Atlas A3系列产品</term>：不支持任何空tensor；仅支持输入x2的转置非连续tensor，其它非连续tensor均不支持。
    - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：仅支持非量化场景下输入x1的第一维度（BS）为0的空tensor，其它空tensor均不支持；仅支持输入x2的转置非连续tensor，其它非连续tensor均不支持。
* 输入x1必须是2维，其shape为(BS, H)，BS必须被NPU卡数整除，BS和N的值不得超过2147483647(INT32_MAX)，不支持转置。
* 输入x2必须是2维，未转置时shape为(H\*rankSize, N)，转置时shape为(N, H\*rankSize)，H*rankSize范围根据芯片型号和场景不同有不同约束，详见[量化aclnn约束说明](./docs/aclnnAlltoAllQuantMatmul.md#约束说明)
  和[非量化aclnn约束说明](./docs/aclnnAlltoAllMatmul.md#约束说明)。当处于mx量化场景时，x2必须转置，其shape为(N, H\*rankSize)，transpose_x2配置为True。HiF4量化时，x2的shape为(N, H × rankSize)（transpose_x2=True）或(H × rankSize, N)（transpose_x2=False）。
* bias若非空，其维度必须为1维，shape为(N)。
* x1_scale若非空，在mx量化场景时，其维度为3维，shape为(BS, ceil(H/64), 2)；在HiF4量化场景时，shape为(BS, H/64, 1)；在K-C量化场景时，其维度为1维，shape为(BS)；在K-C动态量化场景时，其维度为1维，shape为(H*rankSize)。
* x2_scale若非空，在mx量化场景时，其维度为3维，shape为(N, ceil(H\*rankSize/64), 2)；在HiF4量化场景下，shape为(N, H × rankSize/64, 1)（transpose_x2=True）或(H × rankSize/64, N, 1)（transpose_x2=False）；其它场景中其维度为1维，shape为(N)。
* all2all_axes为1维数组，shape必须为(2)。
* 目前支持的量化模式，根据设备型号有不同限制：
    - <term>Atlas A2系列产品</term>：支持K-C量化和K-C动态量化模式，x1QuantMode=3或7，x2QuantMode=2。
    - <term>Atlas A3系列产品</term>：目前不支持量化场景。
    - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：支持K-C动态量化模式，x1QuantMode=7，x2QuantMode=2；mx量化模式，x1QuantMode=6，x2QuantMode=6。
    - <term>Ascend 960DT系列产品</term>：还支持HiF4量化，x1QuantMode和x2QuantMode均为8，分组大小为[1, 1, 64]。
* 非量化场景x1、x2计算输入的数据类型要和output、alltoAllOutOptional计算输出的数据类型一致，传入的x1、x2与output均不为空指针。
* 量化场景x1和alltoAllOutOptional的数据类型一致，传入的x1、x2、x2Scale与output均不为空指针。
* x1、x2和bias计算输入的数据类型根据不同设备型号有不同的限制：
    - <term>Atlas A2系列产品</term>：
        - 非量化场景下，output计算输出的数据类型为FLOAT16时，bias计算输入的数据类型支持FLOAT16；output计算输出的数据类型为BFLOAT16时，bias计算输入的数据类型支持FLOAT32。
        - 量化场景下，数据类型组合详见[量化aclnn约束说明](./docs/aclnnAlltoAllQuantMatmul.md#约束说明)。
    - <term>Atlas A3系列产品</term>：
        - 非量化场景下，output计算输出的数据类型为FLOAT16时，bias计算输入的数据类型支持FLOAT16；output计算输出的数据类型为BFLOAT16时，bias计算输入的数据类型支持FLOAT32。
        - A3目前不支持量化场景。
    - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：
        - 非量化场景下，x1/x2计算输入的数据类型为FLOAT16时，bias计算输入的数据类型支持FLOAT16和FLOAT32；x1/x2计算输入的数据类型为BFLOAT16时，bias计算输入的数据类型支持BFLOAT16和FLOAT32。
        - 量化场景下，支持K-C动态量化模式和mx量化模式，x1计算输入的数据类型为FLOAT16、BFLOAT16、FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1，x2计算输入的数据类型为FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1，bias的数据类型为FLOAT32或者bias为空，具体类型组合详见[量化aclnn约束说明](./docs/aclnnAlltoAllQuantMatmul.md#约束说明)。
        - mx量化模式下，若x1或x2的数据类型为FLOAT4_E2M1，则另一输入也必须为FLOAT4_E2M1。
    - <term>Ascend 960DT系列产品</term>：HiF4量化时，x1和x2均为HIFLOAT4，x1_scale和x2_scale必填且均为HIFLOAT4_SCALE。bias必须为空，output仅支持FLOAT16和BFLOAT16。H必须能被64整除，H × rankSize不能超过65535。transpose_x2支持True和False，为False时N必须为偶数。
* 通算融合算子不支持并发调用，不同的通算融合算子也不支持并发调用。
* 不支持跨超节点通信，只支持超节点内。
* 通信引擎约束：
   - <term>Atlas A2系列产品</term>：支持MTE通信。
   - <term>Atlas A3系列产品</term>：支持AI\_CPU通信。
   - <term>Ascend 950PR&950DT系列产品</term>：支持CCU通信和AI\_CPU通信，CCU通信仅支持单机UB域内互联，AI_CPU可支持跨机UB域内互联。
     - 使用CCU通信引擎时，alltoall(x1)集合通信数据总量不能超过63*256MB，集合通信数据总量计算方式为：(BS / 卡数) * H * sizeof(x1_dtype)。由于shape不同，算子内部实现可能存在差异，实际支持的总通信量可能略小于该值。
     - 使用CCU通信引擎时，mx量化场景下x1Scale还会额外执行一次AlltoAll，需为x1Scale通信预留1个任务，因此alltoall(x1)集合通信数据总量上限为62*256MB；x1Scale单次AlltoAll数据总量不能超过256MB，计算方式为：(BS / 卡数) * ceil(H / 64) * 2字节。
   - <term>Ascend 960DT系列产品</term>：支持CCU通信和AI CPU通信。CCU通信支持超节点内的FullMesh、CLOS、Mesh+CLOS混联及多层组网，每个CCU通信域最多支持16卡。
     - 除HiF4量化外，CCU通信数据量限制与<term>Ascend 950PR&950DT系列产品</term>相同。当x1为FLOAT4_E2M1时，每两个元素占1字节，每个对端的x1通信量为(BS / rankSize) × (H / 2)字节。
     - HiF4量化使用CCU时，每个对端的x1Scale通信量为(BS / rankSize) × (H / 64) × 4字节，不能超过256 MiB。

## 调用说明

| 调用方式   | 样例代码                                                                                      | 说明                                                                                           |
| ---------------- |-------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| aclnn接口  | [test_aclnn_allto_all_matmul.cpp](./examples/test_aclnn_allto_all_matmul.cpp)             | 通过[aclnnAlltoAllMatmul](./docs/aclnnAlltoAllMatmul.md)接口方式调用非量化场景的AlltoAllMatmul算子。          |
| aclnn接口  | [test_aclnn_allto_all_quant_matmul.cpp](./examples/test_aclnn_allto_all_quant_matmul.cpp) | 通过[aclnnAlltoAllQuantMatmul](./docs/aclnnAlltoAllQuantMatmul.md)接口方式调用量化场景的AlltoAllMatmul算子。 |
