# GroupedMatMulAlltoAllv

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：完成路由专家GroupedMatMul、Unpermute、AlltoAllv融合并实现与共享专家MatMul并行融合，**先计算后通信**。

- 计算公式：
  - 路由专家：

    $$
    gmmY = gmmX \times gmmWeight \\
    unpermuteOut = Unpermute(gmmY) \\
    y = AlltoAllv(unpermuteOut)
    $$

  - 共享专家：

    $$
    mmY = mmX \times mmWeight
    $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1392px"> <colgroup>
 <col style="width: 120px">
 <col style="width: 120px">
 <col style="width: 160px">
 <col style="width: 150px">
 <col style="width: 80px">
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
   <td>gmm_x</td>
   <td>输入</td>
   <td>该输入进行AlltoAllv通信，通信后结果作为GroupedMatMul计算的左矩阵，支持2维，shape为(A, H1)。</td>
   <td>FLOAT16、BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>gmm_weight</td>
   <td>输入</td>
   <td>GroupedMatMul计算的右矩阵，数据类型与gmm_x保持一致，支持3维，shape为(e, H1, N1)。</td>
   <td>FLOAT16、BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>send_counts_tensor</td>
   <td>可选输入</td>
   <td>可选输入，shape为(e * ep_world_size,)，当前版本暂不支持，默认传nullptr。</td>
   <td>INT32、INT64</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>recv_counts_tensor</td>
   <td>可选输入</td>
   <td>可选输入，shape为(e * ep_world_size,)，当前版本暂不支持，默认传nullptr。</td>
   <td>INT32、INT64</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>mm_x</td>
   <td>可选输入</td>
   <td>可选输入，共享专家MatMul计算中的左矩阵，需与mm_weight同时传入或同为nullptr（默认不传），数据类型与gmm_x保持一致，支持2维，shape为(BS, H2)。</td>
   <td>FLOAT16、BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>mm_weight</td>
   <td>可选输入</td>
   <td>可选输入，共享专家MatMul计算中的右矩阵，需与mm_x同时传入或同为nullptr（默认不传），数据类型与gmm_x保持一致，支持2维，shape为(H2, N2)。</td>
   <td>FLOAT16、BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>y</td>
   <td>输出</td>
   <td>最终计算结果，数据类型与输入gmm_x保持一致，支持2维，shape为(BSK, N1)。</td>
   <td>FLOAT16、BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>mm_y</td>
   <td>可选输出</td>
   <td>共享专家MatMul的输出，数据类型与mm_x保持一致，支持2维，shape为(BS, N2)，仅当传入mm_x与mm_weight才输出。</td>
   <td>FLOAT16、BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>group</td>
   <td>属性</td>
   <td>专家并行的通信域，字符串长度要求(0, 128)。</td>
   <td>STRING</td>
   <td>-</td>
  </tr>
  <tr>
   <td>ep_world_size</td>
   <td>属性</td>
   <td>ep通信域size。</td>
   <td>INT64</td>
   <td>-</td>
  </tr>
  <tr>
   <td>send_counts</td>
   <td>属性</td>
   <td>表示发送给其他卡的token数，数据类型支持INT64，取值大小为e * ep_world_size，AIV通信最大为1024，其他通信引擎最大为256。</td>
   <td>aclIntArray*（元素类型INT64）</td>
   <td>-</td>
  </tr>
  <tr>
   <td>recv_counts</td>
   <td>属性</td>
   <td>表示接收其他卡的token数，数据类型支持INT64，取值大小为e * ep_world_size，AIV通信最大为1024，其他通信引擎最大为256。</td>
   <td>aclIntArray*（元素类型INT64）</td>
   <td>-</td>
  </tr>
  <tr>
   <td>trans_gmm_weight</td>
   <td>可选属性</td>
   <td>gmm_weight是否需要转置，true表示需要转置，false表示不转置，默认值为false（不转置）。</td>
   <td>BOOL</td>
   <td>-</td>
  </tr>
  <tr>
   <td>trans_mm_weight</td>
   <td>可选属性</td>
   <td>共享专家mm_weight是否需要转置，true表示需要转置，false表示不转置，默认值为false（不转置）。</td>
   <td>BOOL</td>
   <td>-</td>
  </tr>
  <tr>
   <td>comm_mode</td>
   <td>可选属性</td>
   <td>通信引擎类型，默认值为"ai_cpu"。</td>
   <td>STRING</td>
   <td>-</td>
  </tr>
 </tbody></table>

## 约束说明

- 通信引擎约束：
  - <term>Atlas A2系列产品</term>：仅支持AIV通信
  - <term>Atlas A3系列产品</term>：支持AI CPU通信和AIV通信。
  - <term>Ascend 950DT系列产品</term>：支持CCU通信和AI_CPU通信，CCU仅支持单机UB域内互联，AI_CPU可支持跨机UB域内互联。
  - <term>Ascend 960DT系列产品</term>：支持CCU通信和AI_CPU通信，CCU仅支持单机UB域内互联，AI_CPU可支持跨机UB域内互联。

- CCU通信数据量约束（<term>Ascend 950DT系列产品</term>、<term>Ascend 960DT系列产品</term>）：
  - 使用CCU通信引擎时，算子内部按专家数尽量均分、固定最多8轮通信（每批专家数为CeilDiv(e, 8)的均分份额，尾批吸收余数）。每轮AlltoAllv通信中，本卡与对端卡之间通信的发送数据量和接收数据量均不能超过256MB，超过时算子报错。单卡AlltoAllv(y)通信数据总量计算方式为：max(A, BSK) * N1 * sizeof(y_dtype)，不能超过 通信轮数 * epWorldSize * 256MB（通信轮数最多8轮）。由于token在各专家间分布不均，实际支持的总通信量可能小于该上限。

- ep_world_size产品差异化约束：
  - <term>Atlas A2系列产品</term>：支持2、4、8。
  - <term>Atlas A3系列产品</term>：支持8、16、32、64、128。
  - <term>Ascend 950DT系列产品</term>：支持2、4、8、16、32、64、128、256。
  - <term>Ascend 960DT系列产品</term>：支持2、4、8、16、32、64、128、256。

- 参数说明里shape使用的变量：
  - BSK：本卡接收的token数，是recvCounts参数累加之和，取值范围(0, 52428800)。
  - H1：表示路由专家hidden size隐藏层大小，取值范围(0, 65536)。
  - H2：表示共享专家hidden size隐藏层大小，取值范围(0, 12288]。
  - e：表示单卡上专家个数，AIV通信要求e > 0且e * epWorldSize最大支持1024；其他通信引擎要求e<=32且e * epWorldSize最大支持256。
  - N1：表示路由专家的head_num，取值范围(0, 65536)。
  - N2：表示共享专家的head_num，取值范围(0, 65536)。
  - BS：batch sequence size。
  - K：表示选取TopK个专家，Atlas A3系列产品的AIV通信支持[2, 16]，其他场景支持[2, 8]。
  - A：本卡发送的token数，是sendCounts参数累加之和。
  - ep通信域内所有卡的A参数的累加和等于所有卡上的BSK参数的累加和。

- <term>Atlas A3系列产品</term>  : 单卡通信量在2MB以下可能存在性能劣化。

- <term>Atlas A2系列产品</term>：A和BSK均需在[1, 5000000]范围内，N1不超过32768。通信域内各卡的`HCCL_BUFFSIZE`需按最大发送量设置，满足`HCCL_BUFFSIZE >= max(200, ceil(A * N1 * 2 / 1048576) + 21)`，单位为MiB；FLOAT16和BFLOAT16每个元素均占2字节。

## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| aclnn接口 | [test_aclnn_grouped_mat_mul_allto_allv.cpp](./examples/test_aclnn_grouped_mat_mul_allto_allv.cpp) | 通过[aclnnGroupedMatMulAlltoAllv](./docs/aclnnGroupedMatMulAlltoAllv.md)接口方式调用GroupedMatMulAlltoAllv算子。 |
