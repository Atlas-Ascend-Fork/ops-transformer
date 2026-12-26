# FfnWorkerBatching

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :---------------------------- | :-----------: |
|<term>Ascend 960DT products</term>| √ |
|<term>Ascend 950PR&950DT products</term>| √ |
|<term>Atlas A3 products</term>| √ |
|<term>Atlas A2 products</term>| √ |
|<term>Atlas 200I/500 A2 inference products</term>| × |
|<term>Atlas inference products</term>| × |
|<term>Atlas training products</term>| × |

## Function Description

- Operator function: `FfnWorkerBatching` performs token reordering on the FFN worker in scenarios where Attention and FFN are deployed separately. Attention sends tokens to the pre-allocated data area of the corresponding FFN worker based on expert routing. FfnWorkerBatching scans the scheduling information from this data area, aggregates and reorders tokens by expert dimension, and produces the contiguous token data blocks corresponding to each expert.

- Version evolution: aclnnFfnWorkerBatchingV2 adds the attribute `sync_flag` (enables asynchronous receiving mode: micro batches are scanned in a loop and processed as soon as a ready session is found) and cross-layer expert ID sorting (requiring `layer_num>0` and `expert_num` to be divisible by `layer_num`) on top of aclnnFfnWorkerBatching, and is supported only on <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>; use aclnnFfnWorkerBatching when asynchronous receiving mode is not needed.

- Computation steps:

    1. Sort the expert IDs of all tokens in `expert_ids_in` (tokens that are masked are initialized to a large value) and generate the gather index.
    2. Multiple cores extract the hidden states and dynamic scale of tokens from `token_data` in parallel based on the gather index, and look up the corresponding `session_id`, `micro_batch_id`, and `token_id`.
    3. Count the number of tokens of each expert based on the sorted expert ID sequence and generate `group_list` (each row contains the expert ID and the number of tokens of that expert).

    Here $Y = A \times BS \times (topK+1)$, where $A$ is the number of Attention workers, $BS$ is the micro batch size, and $topK+1$ is topK plus the number of shared experts.

## Parameter Description

  <table style="undefined;table-layout: fixed; width: 1080px"><colgroup>
  <col style="width: 200px">
  <col style="width: 150px">
  <col style="width: 480px">
  <col style="width: 150px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>schedule_context</td>
      <td>Input</td>
      <td>Scheduling context data structure, which contains CommonArea, ControlArea, AttentionArea, and FfnArea. The operator reads `schedule_context.ffn.token_info_buf` and `schedule_context.ffn.token_data_buf` to obtain the token data to be reordered and the description information, and obtains routing information such as layer_id, session_id, micro_batch_id, and expert_ids. It is a contiguous one-dimensional INT8 tensor of at least 1024 bytes, and only the first 1024 bytes are used. It does not support an empty tensor.</td>
      <td>INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Reordered token hidden states, stored contiguously in ascending order of expert ID. The logical shape is [Y, H]. The data type is determined by token_dtype: 0 is FLOAT16, 1 is BF16, 2 is INT8, 3 is FLOAT8_E5M2, 4 is FLOAT8_E4M3FN, and 5 is FLOAT4_E2M1.</td>
      <td>FLOAT16, BF16, INT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_list</td>
      <td>Output</td>
      <td>Number of tokens of each non-empty expert, with shape [expert_num, 2]. Stored compactly in ascending order of expert ID, with each row being [expert_id, expert_token_num]. For unused-row filling rules, see <a href="#constraints">Constraints</a>.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>session_ids</td>
      <td>Output</td>
      <td>Attention session ID corresponding to each output token, with shape [Y]. When need_schedule=0, session_ids is the lookup value from schedule_context.ffn.session_ids_buf; when need_schedule=1, session_ids is the session index of the token that is already ready.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>micro_batch_ids</td>
      <td>Output</td>
      <td>Micro batch ID corresponding to each output token, with shape [Y].</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>token_ids</td>
      <td>Output</td>
      <td>Position index of each output token in the original input, with shape [Y].</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expert_offsets</td>
      <td>Output</td>
      <td>Position index of each output token in the original topK plus shared expert selection, with shape [Y].</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dynamic_scale</td>
      <td>Output</td>
      <td>Scale values reordered together with the tokens. When token_dtype=2, the value is FLOAT with shape [Y]; when token_dtype is 3, 4, or 5, the value is FLOAT8_E8M0 with shape [Y, ceil(H/32)]; when token_dtype is 0 or 1, this output contains no valid data.</td>
      <td>FLOAT, FLOAT8_E8M0</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>actual_token_num</td>
      <td>Output</td>
      <td>Sum of the numbers of valid tokens of all experts. It is a single-element output with shape [1].</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expert_num</td>
      <td>Attribute</td>
      <td>Total number of experts of this card for this call; only asynchronous mixed-layer RECV interprets it as "number of experts of this card per layer × layer_num". Used to derive the size of the group_list output. The value range is (0, 8192].</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max_out_shape</td>
      <td>Attribute</td>
      <td>Upper limit of the output shape, in the format of {A, BS, topK+1, H}. Used to derive the shape upper limit of output y, Y = A × BS × (topK+1), and the value of H. The length must be 4. A (number of Attention workers) ≤ 1024; the third dimension topK+1 (topK plus the number of shared experts) ≤ 64; BS (micro batch size) > 0 and has no independent hard upper limit (limited by memory); H (hidden size) > 0 and supports generalization. For output token upper limit constraints, see <a href="#constraints">Constraints</a>.</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>token_dtype</td>
      <td>Optional attribute</td>
      <td>Data type of the input tokens. The default value is 0. The value range is [0, 5] (product-specific value ranges are described in <a href="#constraints">Constraints</a>). It determines the storage width of each hidden state element and the data type of output y:<br>0: FLOAT16, 2 bytes per element;<br>1: BF16, 2 bytes per element;<br>2: INT8 dynamic quantization, 1 byte per element with one FLOAT scale per row;<br>3: FLOAT8_E5M2, 1 byte per element;<br>4: FLOAT8_E4M3FN (float8_e4m3), 1 byte per element;<br>5: FLOAT4_E2M1, every two elements packed into 1 byte.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>need_schedule</td>
      <td>Optional attribute</td>
      <td>Scheduling mode. 0 means batching only without scanning data; 1 means scanning data first and then batching. The default value is 0. The value range is [0, 1].</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layer_num</td>
      <td>Optional attribute</td>
      <td>Number of layers, with experts indexed independently per layer. The default value is 0. The value range is [0, expert_num]; for asynchronous receiving, it must be greater than 0 and divide expert_num.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sync_flag</td>
      <td>Optional attribute</td>
      <td>The default value is false, and the value is false/true. This attribute is interpreted only when need_schedule=1: false waits for all sessions of the current micro batch to be ready; true scans micro batches in a loop and processes a micro batch as soon as a ready session is found.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

## Constraints

> For the value range, shape, and format constraints of each parameter (attribute/input/output), see the preceding [Parameter Description](#parameter-description) table. This section lists only global constraints across parameters.

- This API supports graph mode (GEIR) and single-operator mode (aclnn).
- The value of parameter M (number of micro batches, taken from schedule_context.common.micro_batch_num) must be ≤ 64 on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>.
- In NORM mode (`need_schedule=0`), the number of valid sessions is specified by schedule_context.ffn.out_num, whose value range is [0, `schedule_context.common.session_num`]: the operator processes only the data of the first out_num sessions, and when out_num is 0 the output is empty and `actual_token_num` is 0; receiving mode (`need_schedule=1`) does not use this field.
- The upper limit of the number of output tokens is Y = A × BS × (topK+1), where A, BS, and topK+1 are the first, second, and third dimensions of max_out_shape respectively. BS has no independent hard upper limit (limited by memory).
- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, indices and counts use int32, enforced at the tiling stage: Y = A × BS × (topK+1) ≤ 2147483647; receiving mode (`need_schedule=1`) additionally enforces A × ⌈BS × (topK+1) / 8⌉ × 8 ≤ 2147483647.
- When the operator is called through the aclnn API, output shapes are checked on all supported products, and the API returns a parameter error if they differ from the shapes declared in the [Parameter Description](#parameter-description) table. On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, output shapes must also match the shapes declared in the [Parameter Description](#parameter-description) table; mismatches are rejected at the tiling stage.
- The precision standard is binary consistency (a non-computation operator: integer index sorting plus byte-for-byte data movement, with no floating-point operations).
- Only the first `actual_token_num` rows of `y`, the index outputs, and the valid `dynamic_scale` are guaranteed to be valid. The remaining capacity does not participate in result comparison.
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, `group_list` writes `[0, 0]` only in the first unused row as the terminator. The contents of rows after the terminator are undefined and callers must not rely on them. If all experts are non-empty (the number of non-empty experts equals expert_num), all rows are valid and no terminator is written; callers must not read more than expert_num rows. On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, all unused rows are filled with `[0, 0]`.
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, the `token_dtype` value range is [0, 2]; y does not support FLOAT8_E5M2, FLOAT8_E4M3FN, or FLOAT4_E2M1, and dynamic_scale does not support FLOAT8_E8M0.
- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, the `token_dtype` value range is [0, 5]; y supports FLOAT8_E5M2, FLOAT8_E4M3FN, and FLOAT4_E2M1, and dynamic_scale supports FLOAT8_E8M0.
- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, `token_dtype=3, 4, 5` all support `need_schedule=0, 1`. Every 32 logical hidden state elements correspond to one E8M0 scale, and a tail with fewer than 32 elements still occupies one scale. All scales immediately follow the entire row of token data.
- `sync_flag` is supported only on <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>; other products do not interpret this attribute.
- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, let S=ceil(H/32). The valid data of an FP8 row is the `H`-byte token plus the `S`-byte scale, and that of an FP4 row is the `H/2`-byte token plus the `S`-byte scale. FP4 requires H to be an even number. The low nibble of each byte stores the preceding element, and the high nibble stores the following element. `schedule_context.common.attn_to_ffn_token_size` records the byte stride of the source row, which may include row-end padding.
- Asynchronous receiving on <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> (`need_schedule=1, sync_flag=true`) requires `layer_num>0` and `layer_num` to divide `expert_num`. Cross-layer expert IDs are generated as `layer_id * (expert_num / layer_num) + expert_id` for sorting, token reordering, and `group_list` statistics; expert_id must be less than expert_num / layer_num, and tokens out of range are treated as invalid and are not counted in actual_token_num. Synchronous receiving and NORM still use the original expert IDs.
- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, in receiving mode (`need_schedule=1`), each session and micro batch in `schedule_context.ffn.token_info_buf` has one descriptor laid out as int32 words: flags[8], layer_id, and expert_ids[BS×(topK+1)]. The 8 flag words are ready flags, and a row sum of 8 means the descriptor has been fully published. After consumption, the operator clears the flags and overwrites expert_ids of the consumed descriptors with the mask value INT32_MAX; the descriptors must be published again before reuse.
- On <term>Atlas A3 products</term> and <term>Atlas A2 products</term>, in receiving mode (`need_schedule=1`), each session and micro batch in `schedule_context.ffn.token_info_buf` has one descriptor laid out as int32 words: flag, layer_id, and expert_ids[BS×(topK+1)]. A flag of 1 means the descriptor is ready. After consumption, the operator clears the flag and overwrites expert_ids of the consumed descriptors with the mask value INT_MAX; the descriptors must be published again before reuse.
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, sync_flag has no effect and is treated as false regardless of its value.

## Invocation Instructions

| Invocation Method | Sample Code | Description |
| ---- | ---- | ---- |
| Graph mode invocation | [test_geir_ffn_worker_batching.cpp](examples/test_geir_ffn_worker_batching.cpp) | Calls the FfnWorkerBatching operator by constructing the graph through [operator IR](op_graph/ffn_worker_batching_proto.h). |
| aclnn API | [test_aclnn_ffn_worker_batching.cpp](examples/test_aclnn_ffn_worker_batching.cpp) | Calls the FfnWorkerBatching operator through the [aclnnFfnWorkerBatching](docs/aclnnFfnWorkerBatching_en.md) API. |
| aclnn API (V2) | [test_aclnn_ffn_worker_batching_v2.cpp](examples/test_aclnn_ffn_worker_batching_v2.cpp) | Calls the FfnWorkerBatching operator through the [aclnnFfnWorkerBatchingV2](docs/aclnnFfnWorkerBatchingV2_en.md) API, which supports asynchronous receiving mode. |
| PyTorch API | - | Calls the FfnWorkerBatching operator through the [ffn_worker_batching](docs/torchapi_ffn_worker_batching_en.md) interface. |

## Schedule Context Data Structure

```cpp
struct ScheduleContext {
  struct CommonArea {
    uint32_t session_num;           // Number of Attention nodes
    uint32_t micro_batch_num;       // Number of micro batch splits
    uint32_t micro_batch_size;      // batch_size / micro_batch_num
    uint32_t selected_expert_num;   // topK + 1 (including shared experts)
    uint32_t expert_num;            // Number of experts per layer
    uint32_t attn_to_ffn_token_size;// Size occupied by each token in the FFN window data area, aligned to 512
    uint32_t ffn_to_attn_token_size;// Size occupied by each token in the Attention window data area, aligned to 512
    int32_t  schedule_mode;         // 0: schedule FFN only, 1: schedule Attention only, 2: schedule both
    uint32_t world_size;
    int8_t   reserve0[92];          // padding to 128 bytes
  };
  struct ControlArea {
    int32_t run_flag;               // Controls loop exit
    int8_t  reserve1[124];
  };
  struct AttentionArea {
    uint64_t token_info_buf;        // [M, DataDesc], where DataDesc contains flags[batch_size][topK+1]
    uint64_t token_info_buf_size;
    uint64_t token_data_buf;        // [M, BS, topK+1, HS]
    uint64_t token_data_buf_size;
    uint32_t micro_batch_id;        // Used for polling, initial value micro_batch_num-1
    int8_t   reserve7[4];           // Keep ffn_worker_flag_buf 8-byte aligned.
    uint64_t ffn_worker_flag_buf;   // Points to device memory.
    uint64_t ffn_worker_flag_buf_size;
    int8_t   reserve5[72];
  };
  struct FfnArea {
    // FFN input area
    uint64_t token_info_buf;        // [A, M, F], where DataDesc contains flag/layer_id/expert_ids
    uint64_t token_info_buf_size;
    uint64_t token_data_buf;        // [A, M, BS, topK+1, HS]
    uint64_t token_data_buf_size;
    uint64_t polling_index;
    int8_t   reserve3[88];
    // FFN output area
    uint64_t layer_ids_buf;         // [session_num]
    uint64_t layer_ids_buf_size;
    uint64_t session_ids_buf;       // [session_num]
    uint64_t session_ids_buf_size;
    uint64_t micro_batch_ids_buf;   // [session_num]
    uint64_t micro_batch_ids_buf_size;
    uint64_t expert_ids_buf;        // [session_num, BS, topK+1]
    uint64_t expert_ids_buf_size;
    uint32_t out_num;               // Number of sessions actually fully received
    int8_t   reserve4[60];
  };
  CommonArea    common;
  ControlArea   control;
  AttentionArea attention;
  FfnArea       ffn;
  int8_t        reserve6[384];      // padding to 1024 bytes
}; // Total size: 1024 bytes
```
