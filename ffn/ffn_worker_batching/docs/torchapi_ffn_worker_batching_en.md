# ffn_worker_batching

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:24:18.495Z pushedAt=2026-11-25T07:56:02.045Z nl=2 -->

## Applicable Products

The asynchronous mixed-layer example on this page supports Ascend 950PR&950DT products.

## Function

Sorts tokens, scales, and source indices according to the expert ID sorting in the schedule context, and counts the number of tokens for each expert. The operator only moves data and does not execute FFN matrix computation or quantization computation.

Asynchronous reception (`need_schedule=1, sync_flag=True`) allows different ready sessions in the same micro batch to belong to different layers, using cross-layer expert IDs:

```text
experts_per_layer = expert_num / layer_num
new_expert_id = layer_id * experts_per_layer + expert_id
```

`expert_num` is the total number of experts of the layers that this card participates in; `expert_id` is the intra-layer expert ID of this card. `layer_id` is in the `FfnDataDesc` descriptor of each session.

## Prototype

```python
cann_ops_transformer.ffn_worker_batching(
    schedule_context: torch.Tensor,
    expert_num: int,
    max_out_shape: List[int],
    *,
    token_dtype: int = 0,
    need_schedule: int = 0,
    layer_num: int = 0,
    sync_flag: bool = False,
    mx_output_uint8: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

## Parameters

| Parameter | Type | Required/Optional | Description |
| --- | --- | --- | --- |
| schedule_context | Tensor | Required | A contiguous one-dimensional NPU int8 tensor of at least 1 kilobyte (1KB), storing dimensions and valid Device addresses in the `ScheduleContext` layout. |
| expert_num | int | Required | Number of experts, range [1,8192]. In asynchronous mixed-layer mode, it is the total number of experts of all layers that this card participates in. |
| max_out_shape | List[int] | Required | `[A, BS, K, H]`, which are session capacity, micro batch size, number of expert selections per token, and logical hidden dimension. |
| token_dtype | int | Optional | 0: FP16; 1: BF16; 2: INT8; 3: FLOAT8_E5M2; 4: FLOAT8_E4M3FN; 5: FLOAT4_E2M1. The example uses 0. The output dtype and shape change with token_dtype. For full information, see [return value description](#return-values). |
| need_schedule | int | Optional | 0: NORM; 1: RECV. The example uses 1, directly consuming the received descriptor. |
| layer_num | int | Optional | Number of participating layers. For asynchronous RECV, it must be greater than 0 and divide `expert_num`; the example uses 2. |
| sync_flag | bool | Optional | False: synchronous reception, waiting for all sessions; True: asynchronous reception, processing sessions selected by the ready snapshot. Only RECV parses this attribute. |
| mx_output_uint8 | bool | Optional | Defaults to False. When True, `dynamic_scale` with token_dtype≥3 is returned as uint8 (raw exponent byte of E8M0), and `y` with token_dtype=5 is also returned as uint8 (actually storing data of type float4_e2m1fn_x2), with no numeric conversion. `y` of FP8 preserves the native dtype. In aclgraph (`npugraph_ex`) graph mode, MX (token_dtype≥3) must be set to True, because native float8_e8m0fnu/float4_e2m1fn_x2 output cannot pass aclgraph graph compilation. In GE graph mode, FP4 must be set to True, or use TorchAir that supports float4_e2m1fn_x2 mapping. |

## Return Values

Let `Y=A*BS*K`, and `H` be `max_out_shape[3]` (logical hidden dimension). Eight outputs are returned. **The dtype and shape of `y` and `dynamic_scale` change with `token_dtype` and `mx_output_uint8`**, described per use case as follows (the remaining outputs are the same under all `token_dtype` values):

| Return Value | dtype | shape | Description |
| --- | --- | --- | --- |
| y | float16 when token_dtype is 0; bfloat16 when 1; int8 when 2; float8_e5m2 when 3; float8_e4m3fn when 4; float4_e2m1fn_x2 when 5 and `mx_output_uint8=False` (H must be even); uint8 when 5 and `mx_output_uint8=True` (actually storing data of type float4_e2m1fn_x2, H must be even) | `[Y,H]` when token_dtype is 0-4; `[Y,H/2]` when 5 | Tokens sorted by cross-layer expert ID. |
| group_list | int64 | `[expert_num,2]` | Each non-empty expert occupies one row, with content `[cross-layer expert ID, number of tokens]`; the remaining rows are zero-padded. |
| session_ids | int32 | `[Y]` | Raw session number. |
| micro_batch_ids | int32 | `[Y]` | Raw micro batch number. |
| token_ids | int32 | `[Y]` | Token number within the raw micro batch. |
| expert_offsets | int32 | `[Y]` | Expert selection position of the token, range [0,K). |
| dynamic_scale | float32 when token_dtype is 0/1/2; float8_e8m0fnu when 3/4/5 and `mx_output_uint8=False`; uint8 when 3/4/5 and `mx_output_uint8=True` (storing the raw exponent byte of float8_e8m0fnu) | `[Y]` when token_dtype is 0/1/2; `[Y,⌈H/32⌉]` when 3/4/5 | Has no valid meaning (placeholder) when token_dtype is 0/1; is the dynamic quantization scale per token when 2; is one scale per 32 elements when 3/4/5. |
| actual_token_num | int64 | `[1]` | Number of valid output rows this time. |

Only the first `actual_token_num` rows of `y`, source indices, and meaningful scales are read; unused output capacity is not read.

## Constraints

- The number of experts of each layer on this card is the same. `layer_id` is a contiguous number within [0,layer_num). The input expert ID must be an intra-layer local number and cannot be pre-offset by layer.
- An invalid layer number masks all tokens of the selected descriptor; an expert ID outside [0,experts_per_layer) is masked, preserving the original mask value.
- Addresses in the context must come from Device allocation and cannot be filled directly with CPU pointers. The context and the token and descriptor buffers it references must remain alive until execution completes.
- The reception process cleans up the flag and expert_ids of the selected descriptor and advances the polling cursor. Data must be re-released before repeated calls or graph replay; when there is no ready data, the operator keeps waiting.
- The example prepares data and then calls the consumer on the same stream to demonstrate asynchronous selection semantics. In practice, cross-stream or cross-device producers must follow the reception protocol of "complete data write first, then release ready".
- Synchronous RECV and NORM preserve the original expert numbering rule and do not use this cross-layer formula.

## Examples

Install the whl according to [Torch extension build instructions](../../../torch_extension/README_en.md), load the matching custom OPP environment, and then run from the repository root directory:

The example sets `expert_num=8, layer_num=2`, with 4 experts per layer. Session 0 belongs to layer 1, and session 1 belongs to layer 0; both use the same intra-layer expert IDs `[[1,0],[3,1]]`. Micro batch 0 is not ready, only these two sessions of micro batch 1 are ready, and session 2 must not be consumed.

The core call is:

```python
y, group_list, session_ids, micro_batch_ids, token_ids, expert_offsets, dynamic_scale, actual_token_num = (
    ffn_worker_batching(
        schedule_context, 8, [3, 2, 2, 256],
        token_dtype=0, need_schedule=1, layer_num=2, sync_flag=True,
    )
)
```

The expected number of valid tokens is 8, and the sorted cross-layer expert IDs are `[0,1,1,3,4,5,5,7]`; the non-empty rows of `group_list` are:

```text
[[0,1], [1,2], [3,1], [4,1], [5,2], [7,1]]
```

The script also verifies token movement, source indices, group_list, cleanup of consumed descriptors, and that unselected descriptors remain unchanged; it raises an exception on failure and does not skip.

### Torch eager call mode

```python
import importlib
import math
import os
import struct

import torch
import torch_npu  # noqa: F401: registers NPU and npugraph_ex

# ScheduleContext ABI: common/include/op_kernel/attention_ffn_schedule.h.
# The first 6 uint32 words describe dimensions and the byte stride of token data.
CONTEXT_BYTES = 1024
FFN_AREA_OFFSET = 384
POLLING_INDEX_OFFSET = FFN_AREA_OFFSET + 4 * 8
MASK_ID = torch.iinfo(torch.int32).max


class AsyncLayerExample:
    """Keep all device allocations alive while context contains their pointers."""

    def __init__(self, device):
        self.sessions, self.batches, self.bs, self.k, self.h = 3, 2, 2, 2, 256
        self.layers, self.experts = 2, 8
        self.selected_batch = 1
        self.selected_sessions = (0, 1)
        # Both sessions use the SAME layer-local expert IDs, but different layers.
        self.local_ids = torch.tensor([[1, 0], [3, 1]], dtype=torch.int32)
        self.layer_ids = (1, 0, 1)
        shape = (self.sessions, self.batches, self.bs, self.k, self.h)
        self.tokens_cpu = (torch.arange(math.prod(shape)) % 97).half().reshape(shape)
        self.tokens = self.tokens_cpu.to(device)
        self.descriptors_cpu = torch.zeros(
            (self.sessions, self.batches, 2 + self.bs * self.k), dtype=torch.int32
        )
        for session, layer in enumerate(self.layer_ids):
            # FfnDataDesc = [flag, layer_id, expert_ids[BS*K]].
            self.descriptors_cpu[session, :, 1] = layer
            self.descriptors_cpu[session, :, 2:] = self.local_ids.flatten()
        # Batch 0 is empty. Only two of three sessions are ready in batch 1.
        # The async receiver must skip batch 0 and must not wait for session 2.
        self.descriptors_cpu[list(self.selected_sessions), self.selected_batch, 0] = 1
        self.descriptors = self.descriptors_cpu.to(device)
        context = bytearray(CONTEXT_BYTES)
        struct.pack_into(
            "<6I",
            context,
            0,
            self.sessions,
            self.batches,
            self.bs,
            self.k,
            self.experts // self.layers,
            self.h * self.tokens.element_size(),
        )
        struct.pack_into(
            "<4Q",
            context,
            FFN_AREA_OFFSET,
            self.descriptors.data_ptr(),
            self.descriptors.numel() * self.descriptors.element_size(),
            self.tokens.data_ptr(),
            self.tokens.numel() * self.tokens.element_size(),
        )
        # common.expert_num is per-layer; the operator attribute expert_num is
        # the total across layers. RECV does not use the NORM layer_ids_buf.
        self.context_cpu = torch.frombuffer(context, dtype=torch.int8).clone()
        self.context = self.context_cpu.to(device)

    def publish(self):
        # RECV consumes flag/IDs and advances polling_index. Restore IN PLACE
        # before each replay, preserving every address captured by the graph.
        # Copies and the consumer run on the same stream, so publication is ordered.
        self.descriptors.copy_(self.descriptors_cpu)
        self.context.copy_(self.context_cpu)

    def check(self, outputs):
        y, groups, sessions, batches, tokens, offsets, _, count = [
            t.cpu() for t in outputs
        ]
        count = int(count.item())
        expected = {}
        for session in self.selected_sessions:
            for token in range(self.bs):
                for choice in range(self.k):
                    expert = int(self.local_ids[token, choice])
                    expected[(session, self.selected_batch, token, choice)] = (
                        self.layer_ids[session] * (self.experts // self.layers) + expert
                    )
        indices = list(
            zip(
                sessions[:count].tolist(),
                batches[:count].tolist(),
                tokens[:count].tolist(),
                offsets[:count].tolist(),
            )
        )
        assert count == len(expected) and len(set(indices)) == count
        assert set(indices) == set(expected), indices
        keys = [expected[index] for index in indices]
        assert keys == sorted(keys), keys
        # Do not assume a particular order among tokens with equal expert IDs.
        torch.testing.assert_close(
            y[:count],
            torch.stack([self.tokens_cpu[i] for i in indices]),
            rtol=0,
            atol=0,
        )
        expected_groups = torch.zeros((self.experts, 2), dtype=torch.int64)
        for row, expert in enumerate(sorted(set(expected.values()))):
            expected_groups[row] = torch.tensor(
                [expert, list(expected.values()).count(expert)]
            )
        torch.testing.assert_close(groups, expected_groups, rtol=0, atol=0)
        after = self.descriptors_cpu.clone()
        for session in self.selected_sessions:
            after[session, self.selected_batch, 0] = 0
            after[session, self.selected_batch, 2:] = MASK_ID
        torch.testing.assert_close(self.descriptors.cpu(), after, rtol=0, atol=0)
        context_bytes = self.context.cpu().numpy().tobytes()
        assert struct.unpack_from("<Q", context_bytes, POLLING_INDEX_OFFSET)[0] == 0
        print("actual_token_num:", count)
        print("sorted cross-layer expert IDs:", keys)
        print("group_list [expert_id, token_count]:", groups[groups[:, 1] > 0].tolist())
        print(
            "PASS: token reorder, group_list, descriptor consumption and unselected sessions"
        )


def main():
    torch.npu.set_device(0)
    # Explicit loading also works for selectively packaged vendor wheels.
    op = importlib.import_module(
        f"cann_ops_transformer.ops.ffn.ffn_worker_batching"
    ).ffn_worker_batching
    case = AsyncLayerExample("npu:0")

    def call(context):
        return op(
            context,
            case.experts,
            [case.sessions, case.bs, case.k, case.h],
            token_dtype=0,
            need_schedule=1,
            layer_num=case.layers,
            sync_flag=True,
        )

    with torch.inference_mode():
        # Publish fresh descriptors before the consuming call.
        case.publish()
        outputs = call(case.context)
        torch.npu.synchronize()
        case.check(outputs)


if __name__ == "__main__":
    main()
```

### TorchAir GE call mode

```python
import importlib
import math
import os
import struct

import torch
import torch_npu  # noqa: F401: registers NPU and npugraph_ex

# ScheduleContext ABI: common/include/op_kernel/attention_ffn_schedule.h.
# The first 6 uint32 words describe dimensions and the byte stride of token data.
CONTEXT_BYTES = 1024
FFN_AREA_OFFSET = 384
POLLING_INDEX_OFFSET = FFN_AREA_OFFSET + 4 * 8
MASK_ID = torch.iinfo(torch.int32).max


class AsyncLayerExample:
    """Keep all device allocations alive while context contains their pointers."""

    def __init__(self, device):
        self.sessions, self.batches, self.bs, self.k, self.h = 3, 2, 2, 2, 256
        self.layers, self.experts = 2, 8
        self.selected_batch = 1
        self.selected_sessions = (0, 1)
        # Both sessions use the SAME layer-local expert IDs, but different layers.
        self.local_ids = torch.tensor([[1, 0], [3, 1]], dtype=torch.int32)
        self.layer_ids = (1, 0, 1)
        shape = (self.sessions, self.batches, self.bs, self.k, self.h)
        self.tokens_cpu = (torch.arange(math.prod(shape)) % 97).half().reshape(shape)
        self.tokens = self.tokens_cpu.to(device)
        self.descriptors_cpu = torch.zeros(
            (self.sessions, self.batches, 2 + self.bs * self.k), dtype=torch.int32
        )
        for session, layer in enumerate(self.layer_ids):
            # FfnDataDesc = [flag, layer_id, expert_ids[BS*K]].
            self.descriptors_cpu[session, :, 1] = layer
            self.descriptors_cpu[session, :, 2:] = self.local_ids.flatten()
        # Batch 0 is empty. Only two of three sessions are ready in batch 1.
        # The async receiver must skip batch 0 and must not wait for session 2.
        self.descriptors_cpu[list(self.selected_sessions), self.selected_batch, 0] = 1
        self.descriptors = self.descriptors_cpu.to(device)
        context = bytearray(CONTEXT_BYTES)
        struct.pack_into(
            "<6I",
            context,
            0,
            self.sessions,
            self.batches,
            self.bs,
            self.k,
            self.experts // self.layers,
            self.h * self.tokens.element_size(),
        )
        struct.pack_into(
            "<4Q",
            context,
            FFN_AREA_OFFSET,
            self.descriptors.data_ptr(),
            self.descriptors.numel() * self.descriptors.element_size(),
            self.tokens.data_ptr(),
            self.tokens.numel() * self.tokens.element_size(),
        )
        # common.expert_num is per-layer; the operator attribute expert_num is
        # the total across layers. RECV does not use the NORM layer_ids_buf.
        self.context_cpu = torch.frombuffer(context, dtype=torch.int8).clone()
        self.context = self.context_cpu.to(device)

    def publish(self):
        # RECV consumes flag/IDs and advances polling_index. Restore IN PLACE
        # before each replay, preserving every address captured by the graph.
        # Copies and the consumer run on the same stream, so publication is ordered.
        self.descriptors.copy_(self.descriptors_cpu)
        self.context.copy_(self.context_cpu)

    def check(self, outputs):
        y, groups, sessions, batches, tokens, offsets, _, count = [
            t.cpu() for t in outputs
        ]
        count = int(count.item())
        expected = {}
        for session in self.selected_sessions:
            for token in range(self.bs):
                for choice in range(self.k):
                    expert = int(self.local_ids[token, choice])
                    expected[(session, self.selected_batch, token, choice)] = (
                        self.layer_ids[session] * (self.experts // self.layers) + expert
                    )
        indices = list(
            zip(
                sessions[:count].tolist(),
                batches[:count].tolist(),
                tokens[:count].tolist(),
                offsets[:count].tolist(),
            )
        )
        assert count == len(expected) and len(set(indices)) == count
        assert set(indices) == set(expected), indices
        keys = [expected[index] for index in indices]
        assert keys == sorted(keys), keys
        # Do not assume a particular order among tokens with equal expert IDs.
        torch.testing.assert_close(
            y[:count],
            torch.stack([self.tokens_cpu[i] for i in indices]),
            rtol=0,
            atol=0,
        )
        expected_groups = torch.zeros((self.experts, 2), dtype=torch.int64)
        for row, expert in enumerate(sorted(set(expected.values()))):
            expected_groups[row] = torch.tensor(
                [expert, list(expected.values()).count(expert)]
            )
        torch.testing.assert_close(groups, expected_groups, rtol=0, atol=0)
        after = self.descriptors_cpu.clone()
        for session in self.selected_sessions:
            after[session, self.selected_batch, 0] = 0
            after[session, self.selected_batch, 2:] = MASK_ID
        torch.testing.assert_close(self.descriptors.cpu(), after, rtol=0, atol=0)
        context_bytes = self.context.cpu().numpy().tobytes()
        assert struct.unpack_from("<Q", context_bytes, POLLING_INDEX_OFFSET)[0] == 0
        print("actual_token_num:", count)
        print("sorted cross-layer expert IDs:", keys)
        print("group_list [expert_id, token_count]:", groups[groups[:, 1] > 0].tolist())
        print(
            "PASS: token reorder, group_list, descriptor consumption and unselected sessions"
        )


def main():
    torch.npu.set_device(0)
    # Explicit loading also works for selectively packaged vendor wheels.
    op = importlib.import_module(
        f"cann_ops_transformer.ops.ffn.ffn_worker_batching"
    ).ffn_worker_batching
    case = AsyncLayerExample("npu:0")

    def call(context):
        return op(
            context,
            case.experts,
            [case.sessions, case.bs, case.k, case.h],
            token_dtype=0,
            need_schedule=1,
            layer_num=case.layers,
            sync_flag=True,
        )

    import torchair
    from torchair.configs.compiler_config import CompilerConfig

    # Import the converter explicitly: optional package discovery must not
    # silently leave this custom operator without GE lowering.
    importlib.import_module(
        f"cann_ops_transformer.ops.ffn.ffn_worker_batching.graph_convert_ffn_worker_batching"
    )
    backend = torchair.get_npu_backend(compiler_config=CompilerConfig())
    call = torch.compile(call, backend=backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        # The second graph call exercises replay. Never replay consumed input
        # without publishing descriptors again: the receiver would keep polling.
        for iteration in range(2):
            case.publish()
            outputs = call(case.context)
            torch.npu.synchronize()
            print(f"iteration {iteration + 1}")
            case.check(outputs)


if __name__ == "__main__":
    main()
```
