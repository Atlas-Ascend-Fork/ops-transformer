# attention_worker_combine

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:31:35.201Z pushedAt=2026-11-25T07:56:01.683Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

In the scenario where Attention and FFN are deployed separately, performs weighted fusion on the expert token data returned from the FFN side and outputs the next layer ID.

## Prototype

```python
cann_ops_transformer.attention_worker_combine(schedule_context, expert_scales, layer_id, hidden_size, *, token_dtype=0, need_schedule=0) -> (Tensor, Tensor)
```

## Parameters

Let R be the number of tokens, K be the number of routed experts (excluding shared experts), and H be hidden_size, where R > 0, 1 ≤ K ≤ 64, and H > 0. S is Ceil(H/32) rounded up to an even number.

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- | --- |
| schedule_context | Tensor | Required | Scheduling context that stores a valid ScheduleContext structure. It must be created by the upstream scheduling process through `torch_npu._afd.create_schedule_context_holder`. This parameter receives the int8 Tensor returned by that call, with shape (1024,); the associated token and ready flag buffers must remain valid until the call completes. | int8 | (1024,) |
| expert_scales | Tensor | Required | Expert weights in the non-quantized scenario; E8M0 scale factors in the MXFP dequantization scenario, where every 32 elements in the H direction share one scale factor. uint8 carries the raw E8M0 encoding. | Non-quantized: float32; MXFP dequantization: uint8, float8_e8m0fnu | Non-quantized: (R, K); MXFP dequantization: (R, K+1, S), where the last entry in the expert dimension corresponds to the shared expert |
| layer_id | Tensor | Required | Current layer ID. | int32 | (1,) |
| hidden_size | int | Required | Number of elements H per token row. Must be greater than 0. | int | - |
| token_dtype | int | Optional | Default value is 0. 0 indicates FP16, 1 indicates BF16, 2 indicates MXFP8_E5M2, 3 indicates MXFP8_E4M3FN, and 4 indicates MXFP4_E2M1. | int | - |
| need_schedule | int | Optional | Default value is 0. Takes the value 0 or 1. 0 indicates not waiting for token data to be ready, and 1 indicates waiting for token data to be ready. | int | - |

## Return Values

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | Fusion result. float16 when token_dtype is 0, and bfloat16 otherwise. | float16, bfloat16 | (R, H) |
| next_layer_id | Tensor | Required | Next layer ID. The value is layer_id+1. | int32 | (1,) |

## Constraints

- This API supports use in inference scenarios.
- This API supports single operator mode and TorchAir graph mode calls. Graph mode supports static shape and dynamic shape.
- All inputs must be contiguous tensors on the same NPU device, with ND data format.
- All input and output tensors must not be empty tensors.
- `R` and `H` must be positive integers, and `K` must be within the range [1, 64].
- `schedule_context` and its associated tokens and ready flags must be prepared by the upstream scheduling process. The associated buffers must remain valid until execution completes. When scheduling is enabled, the ready flag is consumed. Prepare the next batch of data before a repeated call.

<!-- npu="A3,910b" id7 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: `token_dtype` supports only 0 and 1. MXFP dequantization is not supported.
<!-- end id7 -->
<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT products</term>: `token_dtype` supports 0-4. When the value is 2, 3, or 4, it indicates the MXFP dequantization scenario.
<!-- end id8 -->

## Deterministic Computation

- Deterministic computation: Deterministic computation is supported by default.

## Examples

In the example, the scheduling context is created through `torch_npu._afd.create_schedule_context_holder`: `session_num` is the number of scheduling sessions, `micro_batch_num` is the number of micro-batches, `micro_batch_size` is the number of tokens `R` per batch, `selected_expert_num` is the number of experts selected for each token (`K+1`, including the shared expert), `expert_num` is the total number of experts in the model, and `attn_to_ffn_token_size`/`ffn_to_attn_token_size` is the number of bytes transferred bidirectionally for a single token (`2*H` under BF16). In the window layout, each expert token ready flag occupies 4 bytes, the information area is aligned to 512 bytes, and the entire window is aligned to 2 MB.

- Single-operator mode call:

    ```python
    import torch
    import torch_npu
    import cann_ops_transformer


    def align_up(value, alignment):
        return (value + alignment - 1) // alignment * alignment


    torch.npu.set_device(0)
    R, K, H = 256, 6, 4096

    # The Attention window contains the ready flags and K+1 rows of expert data. Each BF16 element occupies 2 bytes.
    INFO_BYTE_PER_TOKEN = 4  # Each expert token ready flag occupies 4 bytes
    INFO_ALIGN = 512  # The information area is aligned to 512 bytes
    WINDOW_ALIGN = 2 * 1024 * 1024  # The entire window is aligned to 2 MB
    info_bytes = align_up(INFO_BYTE_PER_TOKEN * R * (K + 1), INFO_ALIGN)
    data_bytes = 2 * R * (K + 1) * H
    window_bytes = align_up(info_bytes + data_bytes, WINDOW_ALIGN)
    window = torch.zeros(window_bytes, dtype=torch.uint8, device="npu")

    # Create the scheduling context. See the description above for the meaning of the parameters.
    holder = torch_npu._afd.create_schedule_context_holder(
        schedule_mode=1,
        session_num=4,
        micro_batch_num=1,
        micro_batch_size=R,
        selected_expert_num=K + 1,
        expert_num=257,
        attn_to_ffn_token_size=2 * H,
        ffn_to_attn_token_size=2 * H,
        attention_window=window.data_ptr(),
        attention_window_size=window.numel(),
    )

    try:
        expert_scales = torch.ones((R, K), dtype=torch.float32, device="npu")
        layer_id = torch.zeros((1,), dtype=torch.int32, device="npu")
        y, next_layer_id = cann_ops_transformer.attention_worker_combine(
            holder.get_schedule_context_tensor(),
            expert_scales,
            layer_id,
            H,
            token_dtype=1,
            need_schedule=0,
        )
        torch.npu.synchronize()
        # In this example window, all token data is 0, so the fusion result is 0 and the next layer ID is 1.
        print(y.shape, y.dtype)  # torch.Size([256, 4096]) torch.bfloat16
        print(torch.count_nonzero(y).item(), next_layer_id.item())  # 0 1
    finally:
        holder.stop_schedule()
    ```

- TorchAir graph mode call:

    ```python
    import torch
    import torch_npu
    import torchair
    from torchair.configs.compiler_config import CompilerConfig
    import cann_ops_transformer


    def align_up(value, alignment):
        return (value + alignment - 1) // alignment * alignment


    torch.npu.set_device(0)
    R, K, H = 256, 6, 4096

    # The Attention window contains the ready flags and K+1 rows of expert data. Each BF16 element occupies 2 bytes.
    INFO_BYTE_PER_TOKEN = 4  # Each expert token ready flag occupies 4 bytes
    INFO_ALIGN = 512  # The information area is aligned to 512 bytes
    WINDOW_ALIGN = 2 * 1024 * 1024  # The entire window is aligned to 2 MB
    info_bytes = align_up(INFO_BYTE_PER_TOKEN * R * (K + 1), INFO_ALIGN)
    data_bytes = 2 * R * (K + 1) * H
    window_bytes = align_up(info_bytes + data_bytes, WINDOW_ALIGN)
    window = torch.zeros(window_bytes, dtype=torch.uint8, device="npu")

    # Create the scheduling context. See the description above for the meaning of the parameters.
    holder = torch_npu._afd.create_schedule_context_holder(
        schedule_mode=1,
        session_num=4,
        micro_batch_num=1,
        micro_batch_size=R,
        selected_expert_num=K + 1,
        expert_num=257,
        attn_to_ffn_token_size=2 * H,
        ffn_to_attn_token_size=2 * H,
        attention_window=window.data_ptr(),
        attention_window_size=window.numel(),
    )

    def combine(schedule_context, expert_scales, layer_id):
        return cann_ops_transformer.attention_worker_combine(
            schedule_context, expert_scales, layer_id, H,
            token_dtype=1, need_schedule=0,
        )


    backend = torchair.get_npu_backend(compiler_config=CompilerConfig())
    # dynamic=True indicates a dynamic graph. Change it to dynamic=False for a static graph.
    compiled_combine = torch.compile(
        combine, backend=backend, fullgraph=True, dynamic=True,
    )

    try:
        expert_scales = torch.ones((R, K), dtype=torch.float32, device="npu")
        layer_id = torch.zeros((1,), dtype=torch.int32, device="npu")
        y, next_layer_id = compiled_combine(
            holder.get_schedule_context_tensor(), expert_scales, layer_id,
        )
        torch.npu.synchronize()
        # In this example window, all token data is 0, so the fusion result is 0 and the next layer ID is 1.
        print(y.shape, y.dtype)  # torch.Size([256, 4096]) torch.bfloat16
        print(torch.count_nonzero(y).item(), next_layer_id.item())  # 0 1
    finally:
        holder.stop_schedule()
    ```
