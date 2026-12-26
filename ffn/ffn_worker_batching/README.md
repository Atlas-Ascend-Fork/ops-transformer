# FfnWorkerBatching

## 产品支持情况

| 产品 | 是否支持 |
| :---------------------------- | :-----------: |
|<term>Ascend 960DT系列产品</term>| √ |
|<term>Ascend 950PR&950DT系列产品</term>| √ |
|<term>Atlas A3系列产品</term>| √ |
|<term>Atlas A2系列产品</term>| √ |
|<term>Atlas 200I/500 A2推理产品</term>| × |
|<term>Atlas推理系列产品</term>| × |
|<term>Atlas训练系列产品</term>| × |

## 功能说明

- 算子功能：`FfnWorkerBatching`在Attention与FFN分离部署场景下，完成FFN worker上的token重排操作。Attention将token按专家路由发送到对应FFN worker的预分配数据区，FfnWorkerBatching从该数据区中扫描调度信息，按专家维度聚合并重排token，产出各专家对应的连续token数据块。

- 版本演进：aclnnFfnWorkerBatchingV2在aclnnFfnWorkerBatching基础上新增属性`sync_flag`（开启异步接收模式：循环扫描micro batch，首次发现ready session即处理）及跨层专家号排序（要求`layer_num>0`且整除`expert_num`），仅<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>支持；不使用异步接收模式时可选用aclnnFfnWorkerBatching。

- 计算步骤：

    1. 对`expert_ids_in`中所有token的专家ID进行排序（被mask的token初始化为大值），生成gather索引。
    2. 多核并行按gather索引从`token_data`中提取token的hidden states和dynamic scale，同时查表得到对应的`session_id`、`micro_batch_id`、`token_id`。
    3. 根据排序后的专家ID序列统计各专家的token数，生成`group_list`（每行包含专家ID和该专家的token数）。

    其中 $Y = A \times BS \times (topK+1)$，$A$ 为Attention worker数量，$BS$ 为micro batch size，$topK+1$ 为topK加共享专家数。

## 参数说明

  <table style="undefined;table-layout: fixed; width: 1080px"><colgroup>
  <col style="width: 200px">
  <col style="width: 150px">
  <col style="width: 480px">
  <col style="width: 150px">
  <col style="width: 100px">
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
      <td>schedule_context</td>
      <td>输入</td>
      <td>调度上下文数据结构，内含CommonArea、ControlArea、AttentionArea、FfnArea。算子读取`schedule_context.ffn.token_info_buf`和`schedule_context.ffn.token_data_buf`获取待重排的token数据与描述信息，并获取layer_id、session_id、micro_batch_id、expert_ids等路由信息。为连续一维INT8 Tensor，长度至少为1024字节，仅前1024字节有效，不支持空Tensor。</td>
      <td>INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>重排后的token hidden states，按专家ID排序后连续存放。逻辑shape为 [Y, H]。数据类型由token_dtype决定：0为FLOAT16、1为BF16、2为INT8、3为FLOAT8_E5M2、4为FLOAT8_E4M3FN、5为FLOAT4_E2M1。</td>
      <td>FLOAT16、BF16、INT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_list</td>
      <td>输出</td>
      <td>各非空专家的token数，shape为[expert_num, 2]。按专家ID升序紧凑存放，每行为[expert_id, expert_token_num]。未使用行的填充规则见<a href="#约束说明">约束说明</a>。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>session_ids</td>
      <td>输出</td>
      <td>每个输出token对应的Attention session ID，shape为 [Y]。need_schedule=0时，session_ids取自schedule_context.ffn.session_ids_buf的查表值；need_schedule=1时，session_ids取自已就绪token所属的session下标。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>micro_batch_ids</td>
      <td>输出</td>
      <td>每个输出token对应的micro batch ID，shape为 [Y]。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>token_ids</td>
      <td>输出</td>
      <td>每个输出token在原始输入中的位置索引，shape为 [Y]。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expert_offsets</td>
      <td>输出</td>
      <td>每个输出token在原始topK加共享专家选择中的位置索引，shape为 [Y]。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dynamic_scale</td>
      <td>输出</td>
      <td>随token重排的scale值。token_dtype=2时为FLOAT，shape为 [Y]；token_dtype=3、4、5时为FLOAT8_E8M0，shape为 [Y, ceil(H/32)]；token_dtype=0、1时该输出无有效数据。</td>
      <td>FLOAT、FLOAT8_E8M0</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>actual_token_num</td>
      <td>输出</td>
      <td>所有专家有效token数之和，单元素输出，shape为 [1]。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expert_num</td>
      <td>属性</td>
      <td>本次调用的本卡专家总数；仅异步混层RECV按“每层本卡专家数 × layer_num”解释。用于推导group_list输出大小。取值范围为 (0, 8192]。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max_out_shape</td>
      <td>属性</td>
      <td>输出shape上限，格式为 {A, BS, topK+1, H}。用于推导y输出的shape上限Y = A × BS × (topK+1)，以及H值。长度必须为4。其中A（Attention worker数量）≤ 1024；第3维topK+1（topK加共享专家数）≤ 64；BS（micro batch size）> 0且无独立硬上限（受内存限制）；H（hidden size）> 0，支持泛化。输出token数上限约束见<a href="#约束说明">约束说明</a>。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>token_dtype</td>
      <td>可选属性</td>
      <td>输入token的数据类型，默认值为0。取值范围为 [0, 5]（不同产品的取值范围差异见<a href="#约束说明">约束说明</a>）。决定每个hidden state元素的存储宽度及输出y的数据类型：<br>0：FLOAT16，每元素2字节；<br>1：BF16，每元素2字节；<br>2：INT8动态量化，每元素1字节，每行一个FLOAT scale；<br>3：FLOAT8_E5M2，每元素1字节；<br>4：FLOAT8_E4M3FN（float8_e4m3），每元素1字节；<br>5：FLOAT4_E2M1，每两个元素打包为1字节。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>need_schedule</td>
      <td>可选属性</td>
      <td>调度模式。0表示仅做batching不扫描数据；1表示先扫描数据再做batching。默认值为0。取值范围为 [0, 1]。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layer_num</td>
      <td>可选属性</td>
      <td>层数，每层专家独立索引。默认值为0。取值范围为 [0, expert_num]；异步接收时必须大于0且整除expert_num。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sync_flag</td>
      <td>可选属性</td>
      <td>默认false，取值false/true。当need_schedule=1时解释该属性：false等待当前micro batch的全部session就绪；true循环扫描micro batch，首次发现ready session即处理该micro batch。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

## 约束说明

> 各参数（属性/输入/输出）自身的取值范围、shape与格式约束见上文[参数说明](#参数说明)表；本节仅列出跨参数的全局约束。

- 该接口支持图模式（GEIR）和单算子模式（aclnn）。
- 参数M（micro batch数量，取自schedule_context.common.micro_batch_num），在<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上支持 ≤ 64。
- NORM模式（`need_schedule=0`）下，有效session数由schedule_context.ffn.out_num指定，取值范围为[0, `schedule_context.common.session_num`]：算子仅处理前out_num个session的数据，out_num为0时输出为空且`actual_token_num`为0；接收模式（`need_schedule=1`）不使用该字段。
- 输出token数上限Y = A × BS × (topK+1)，其中A、BS、topK+1分别为max_out_shape的第1、2、3维；BS无独立硬上限（受内存限制）。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>的索引与计数使用int32，在tiling阶段强制：Y = A × BS × (topK+1) ≤ 2147483647；接收模式（`need_schedule=1`）另强制A × ⌈BS × (topK+1) / 8⌉ × 8 ≤ 2147483647。
- 通过aclnn接口调用时，所有支持的产品均校验各出参shape，与[参数说明](#参数说明)表声明的shape不一致时接口返回参数错误；<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>在tiling阶段同样强制各出参shape与[参数说明](#参数说明)表一致，不一致时算子拒绝执行。
- 精度口径为二进制一致（非计算类算子：整数索引排序 + 原样字节搬运，无浮点运算）。
- `y`、索引输出及有效的`dynamic_scale`仅保证前`actual_token_num`行有效，剩余容量不参与结果比较。
- 在<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上，`group_list`仅在第一个未使用行写`[0, 0]`作为结束标记；结束标记之后各行的内容未定义，调用方不得依赖其取值。若所有专家均非空（非空专家数等于expert_num），则所有行均有效，不写结束标记，调用方读取的行数不得超过expert_num。在<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>上，未使用行全部填`[0, 0]`。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：`token_dtype`仅支持取值[0, 2]，y不支持FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1，dynamic_scale不支持FLOAT8_E8M0。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>的`token_dtype`取值范围为[0, 5]，y支持FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1，dynamic_scale支持FLOAT8_E8M0。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>上的`token_dtype=3、4、5`均支持`need_schedule=0、1`。每32个逻辑hidden state元素对应一个E8M0 scale，尾部不足32个元素时仍占一个scale；全部scale紧跟整行token数据。
- `sync_flag`仅<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>支持，其他产品不解释该属性。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>上令`S=ceil(H/32)`，FP8行的有效数据为`H`字节token加`S`字节scale，FP4行为`H/2`字节token加`S`字节scale。FP4要求H为偶数，每字节低半字节存放前一个元素，高半字节存放后一个元素。`schedule_context.common.attn_to_ffn_token_size`记录源行的字节步长，可包含行尾padding。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>异步接收（`need_schedule=1、sync_flag=true`）要求`layer_num>0`且整除`expert_num`，按`layer_id * (expert_num / layer_num) + expert_id`生成跨层专家号进行排序、token重排和`group_list`统计；其中expert_id必须小于expert_num/layer_num，超出范围的token被视为无效并不计入actual_token_num。同步接收与NORM仍使用原专家号。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>接收模式（`need_schedule=1`）下，`schedule_context.ffn.token_info_buf`中每个session的每个micro batch对应一个描述符，按int32依次为flags[8]、layer_id、expert_ids[BS×(topK+1)]。flags的8个字为就绪标志，行和为8表示该描述符已发布完成；消费后算子清零已消费描述符的flags，并将expert_ids覆写为掩码值（INT32_MAX），复用前须重新发布。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>接收模式（`need_schedule=1`）下，`schedule_context.ffn.token_info_buf`中每个session的每个micro batch对应一个描述符，按int32依次为flag、layer_id、expert_ids[BS×(topK+1)]。flag为1表示该描述符已就绪；消费后算子清零已消费描述符的flag，并将expert_ids覆写为掩码值（INT_MAX），复用前须重新发布。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：sync_flag不生效，无论取值均按false处理。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| ---- | ---- | ---- |
| 图模式调用 | [test_geir_ffn_worker_batching.cpp](examples/test_geir_ffn_worker_batching.cpp) | 通过[算子IR](op_graph/ffn_worker_batching_proto.h)构图方式调用FfnWorkerBatching算子。 |
| aclnn接口 | [test_aclnn_ffn_worker_batching.cpp](examples/test_aclnn_ffn_worker_batching.cpp) | 通过[aclnnFfnWorkerBatching](docs/aclnnFfnWorkerBatching.md)接口方式调用FfnWorkerBatching算子。 |
| aclnn接口（V2） | [test_aclnn_ffn_worker_batching_v2.cpp](examples/test_aclnn_ffn_worker_batching_v2.cpp) | 通过[aclnnFfnWorkerBatchingV2](docs/aclnnFfnWorkerBatchingV2.md)接口方式调用FfnWorkerBatching算子，支持异步接收模式。 |
| PyTorch API | - | 通过[ffn_worker_batching](docs/torchapi_ffn_worker_batching.md)接口调用FfnWorkerBatching算子。 |

## 调度上下文数据结构

```cpp
struct ScheduleContext {
  struct CommonArea {
    uint32_t session_num;           // Attention节点数
    uint32_t micro_batch_num;       // micro batch拆分数量
    uint32_t micro_batch_size;      // batch_size / micro_batch_num
    uint32_t selected_expert_num;   // topK个数 + 1（含共享专家）
    uint32_t expert_num;            // 每层专家个数
    uint32_t attn_to_ffn_token_size;// 每个token在FFN window数据区占用大小，对齐到512
    uint32_t ffn_to_attn_token_size;// 每个token在Attention window数据区占用大小，对齐到512
    int32_t  schedule_mode;         // 0:只调度FFN, 1:只调度Attention, 2:同时调度
    uint32_t world_size;
    int8_t   reserve0[92];          // padding to 128 bytes
  };
  struct ControlArea {
    int32_t run_flag;               // 控制循环退出
    int8_t  reserve1[124];
  };
  struct AttentionArea {
    uint64_t token_info_buf;        // [M, DataDesc]，DataDesc含flags[batch_size][topK+1]
    uint64_t token_info_buf_size;
    uint64_t token_data_buf;        // [M, BS, topK+1, HS]
    uint64_t token_data_buf_size;
    uint32_t micro_batch_id;        // 轮询用，初始值micro_batch_num-1
    int8_t   reserve7[4];           // 保证ffn_worker_flag_buf按8字节对齐
    uint64_t ffn_worker_flag_buf;   // 指向device内存
    uint64_t ffn_worker_flag_buf_size;
    int8_t   reserve5[72];
  };
  struct FfnArea {
    // FFN输入区
    uint64_t token_info_buf;        // [A, M, F]，DataDesc含flag/layer_id/expert_ids
    uint64_t token_info_buf_size;
    uint64_t token_data_buf;        // [A, M, BS, topK+1, HS]
    uint64_t token_data_buf_size;
    uint64_t polling_index;
    int8_t   reserve3[88];
    // FFN输出区
    uint64_t layer_ids_buf;         // [session_num]
    uint64_t layer_ids_buf_size;
    uint64_t session_ids_buf;       // [session_num]
    uint64_t session_ids_buf_size;
    uint64_t micro_batch_ids_buf;   // [session_num]
    uint64_t micro_batch_ids_buf_size;
    uint64_t expert_ids_buf;        // [session_num, BS, topK+1]
    uint64_t expert_ids_buf_size;
    uint32_t out_num;               // 实际收齐的session个数
    int8_t   reserve4[60];
  };
  CommonArea    common;
  ControlArea   control;
  AttentionArea attention;
  FfnArea       ffn;
  int8_t        reserve6[384];      // padding to 1024 bytes
}; // 总大小1024字节
```
