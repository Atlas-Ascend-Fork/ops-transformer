# ElasticBuffer

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T13:23:35.143Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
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

The ElasticBuffer class provides unified distributed communication buffer management:

- The Engram storage API is used for distributed Engram storage management. It supports registering the table of the local rank as communication-reachable storage (in inference mode, data is written to the internal host pinned shared memory segment, or the caller's memory is explicitly registered as zero-copy; in training mode, the upper-layer pinned table memory is directly mapped), and fetching Engram data from remote ranks via URMA. `group=None` indicates full-vocab local inference without initializing HCCL.
- The Engram training API is built on the inference API and enables training mode via `with_grad=True`. The forward [engram_fetch](#engram_fetch) saves the communication metadata required for backward propagation (encapsulated as [EngramFetchCtx](#engramfetchctx)) while fetching data. The backward [engram_fetch_grad](#engram_fetch_grad) exchanges gradients in reverse along the forward path based on this metadata, performs sparse accumulation by local entry, and produces sparse gradients for optimizer updates.
- The Dispatch/Combine APIs are used for MoE Expert Parallelism (EP) deployment. Token data is dispatched to the corresponding expert devices via [dispatch](#dispatch), and the expert outputs are then aggregated back into the original sequence along the original routing via [combine](#combine). The required CCL communication buffers are automatically calculated and allocated by ElasticBuffer internally based on operator parameters, with no manual configuration required.

## Function Prototype

```python
class ElasticBuffer:
    def __init__(
        self,
        group: Optional[torch.distributed.ProcessGroup],
        *,
        num_cpu_bytes: int = 0,
        num_max_tokens_per_rank: Optional[int] = None,
        hidden: Optional[int] = None,
        num_topk: Optional[int] = None,
        with_grad: bool = False,
        explicitly_destroy: bool = False,
        netlayer: str = "auto",
        comm_alg: str = "auto",
        allow_hybrid_mode: int = 0,
    )

    def engram_write(
        self,
        storage: torch.Tensor,
        sf: Optional[torch.Tensor] = None,
        *,
        zero_copy: Optional[bool] = None,
    ) -> None

    def engram_fetch(self, indices: torch.Tensor) -> Callable

    def engram_fetch_grad(
        self,
        grad_fetched: torch.Tensor,
        fetch_ctx: EngramFetchCtx,
    ) -> Tuple[torch.Tensor, torch.Tensor]

    def barrier(self, use_comm_stream: bool = True, with_cpu_sync: bool = False) -> None

    @staticmethod
    def get_engram_storage_size_hint(
        num_entries: int,
        hidden: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> int

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *,
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        handle: Optional[EPHandle] = None,
        num_experts: Optional[int] = None,
        num_max_tokens_per_rank: Optional[int] = None,
        expert_alignment: Optional[int] = None,
        do_cpu_sync: Optional[bool] = None,
        async_with_compute_stream: bool = False,
    ) -> Union[Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                     Optional[torch.Tensor], Optional[torch.Tensor], EPHandle],
               object]

    def combine(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        *,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], None] = None,
        async_with_compute_stream: bool = False,
        allow_multiple_reduction: bool = False,
    ) -> Union[Tuple[torch.Tensor, Optional[torch.Tensor]], object]

    @staticmethod
    def get_moe_ep_ccl_buffer_size(
        world_size: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_experts: int,
        topk: int,
    ) -> int

    def destroy(self) -> None
```

## EngramFetchCtx

The save-for-backward context returned by the forward [engram_fetch](#engram_fetch) call when `with_grad=True`. It must be passed as-is to the backward [engram_fetch_grad](#engram_fetch_grad). This object is automatically constructed internally; no manual intervention is required.

| Attribute | Type | shape | Description |
|------|------|-------|------|
| `perm` | `Tensor` | `(num_tokens,)` int32 | Bucket permutation index used to rearrange gradients in backward propagation. |
| `send_counts` | `Tensor` | `(world_size*8,)` int32 | Number of indices sent to each rank (padded to 32-byte alignment, with the first `world_size` elements valid). Send counts for the backward a2a. |
| `recv_counts` | `Tensor` | `(world_size,)` int32 | Number of indices received from each rank. Recv counts for the backward a2a. |
| `recv_local_entry` | `Tensor` | `(R_max,)` int32 | Global indices received through the forward a2a exchange. The first `num_recv` elements are valid, where `R_max = num_max_tokens_per_rank × world_size`. |
| `num_recv` | `Tensor` | `(1,)` int32 | Actual number of received global indices `num_recv`, where `num_recv ≤ R_max`. |

## Member Function Description

### **init**

**Function**: Constructs an ElasticBuffer instance and records the configuration required by Engram and Dispatch/Combine. Engram runtime resources are initialized upon the first call to [engram_write](#engram_write); the Dispatch/Combine communication context is initialized upon the first call to [dispatch](#dispatch) or [combine](#combine).

**Parameters**:

- **group** (`Optional[torch.distributed.ProcessGroup]`): required parameter. When not `None`, it is an HCCL distributed process group; `None` indicates full-vocab local inference with a fixed `world_size=1`, without initializing HCCL and without training support.
- <strong>*</strong>: Variables before it are positional; variables after it are optional parameters that must be assigned using key-value pairs. If not assigned, default values are used.
- **num_cpu_bytes** (`int`): optional parameter, size of the CPU buffer in bytes, used for host pinned storage allocation (takes effect only in inference mode; in training mode, no internal storage is allocated and this parameter takes no effect). The default value is 0, and it must be 2MB-aligned.
- **num_max_tokens_per_rank** (`int`): optional parameter, indicates the maximum quantity of tokens on each device. When using [dispatch](#dispatch) and [combine](#combine), it must be specified together with `hidden` and `num_topk`; in training mode with `with_grad=True`, it must be specified and must be greater than 0.
- **hidden** (`int`): optional parameter, hidden layer size.
- **num_topk** (`int`): optional parameter, indicates the number of topK experts to select.
- **with_grad** (`bool`): optional parameter, indicates whether training is enabled. The default value is `False` (inference). If set to `True`, the forward [engram_fetch](#engram_fetch) additionally saves the communication metadata required for backward propagation (encapsulated as [EngramFetchCtx](#engramfetchctx)), and backward can be performed via [engram_fetch_grad](#engram_fetch_grad).
- **explicitly_destroy** (`bool`): optional parameter, indicates whether to explicitly call [destroy](#destroy) to release resources. The default value is `False`, and `destroy` is automatically called to release resources when the instance is garbage collected. If set to `True`, the caller must explicitly call `destroy` to release resources. It is recommended to set this parameter to `True` and manually call `destroy` to release resources after use, ensuring that resources are released at a deterministic time.
- **netlayer** (`str`): optional parameter, HCCL network layer (netlayer) selection, applies only to Engram link establishment. Values: `"auto"` (default) probes and attempts link establishment layer by layer starting from netlayer 0; a non-negative integer string (e.g. `"1"`) indicates a netlayer ID, and links are established only within that layer; failures are reported as errors. It is recommended to select the layer for link establishment based on the principle that d2d and h2d are on the same die: the d2d link used by a peer to access the local host-mapped memory and the h2d path used by the local NPU to access that memory should be on the same die, avoiding cross-die forwarding for better communication bandwidth and latency.
- **comm_alg** (`str`): optional parameter, specifies the communication port policy used by Dispatch/Combine. Only `"auto"` and `"clos_only"` are supported, and the default value is `"auto"`. `"auto"` means that both FullMesh and Clos ports in the network are used; `"clos_only"` means that only Clos ports are used and FullMesh ports are not used. In clos_only mode, UBG (UB_RTP) protocol links are not supported. <!-- codespell:ignore -->
- **allow_hybrid_mode** (`int`): optional parameter, rail-aligned link establishment switch. The default value `0` indicates that Engram uses the default link establishment and communication path; the value `1` indicates rail-aligned communication: fullmesh direct connection for ranks within a supernode, and only same-card-ID (rail) links across supernodes (see [Constraints](#constraints)). Inference and training are supported in slice mode (`group != None`); rail-aligned inference requires an explicitly passed `num_cpu_bytes` that is 2MB-aligned and greater than 0. All ranks in the same communicator must use the same value.

**Output**: No return value. Constructs an ElasticBuffer instance.

### engram_write

**Function**: Registers the Engram table of the local rank as a communication-accessible Engram storage so that other ranks can read the data. The behavior depends on `with_grad` and `zero_copy` specified at construction:

- **Inference** (`with_grad=False`): The behavior depends on `zero_copy`. When `zero_copy=False`, the `storage` data is copied to the internal host pinned shared memory segment; if `group=None` and no capacity is explicitly specified, the internal capacity is aligned up to 2MB based on `storage.nbytes()`. When `zero_copy=True`, the host memory of `storage` is registered in place; registration or mapping failures are reported as errors directly, without implicitly falling back to copying. When `storage` is an FP8 quantized type, the SF (scale factor) table `sf` must be passed in as well.
- **Training** (`with_grad=True`): The pinned memory of `storage` is directly mapped as the Engram storage (zero-copy, no data movement). In-place updates to `storage` are visible to subsequent [engram_fetch](#engram_fetch) calls. When `storage` is an FP8 quantized type, the SF table `sf` must be passed in as well.
- **Rail-aligned inference** (`allow_hybrid_mode=1`, `with_grad=False`): The `storage` data is copied to the internal host pinned shared memory segment (in rail-aligned mode, this shared segment is the shard of the local rank in the intra-machine shared memory, which can be directly accessed by the NPU of this device and the NPUs of all ranks on the same machine). Rail-aligned mode does not support `zero_copy=True` zero-copy external storage (an error is reported if it is passed). When `storage` is an FP8 quantized type, the SF table `sf` must be passed in as well.
- **Rail-aligned training** (`allow_hybrid_mode=1`, `with_grad=True`): The storage behavior is the same as that in training mode. The pinned memory of `storage` and `sf` is directly mapped as the Engram storage (zero-copy, no data movement), and the `num_cpu_bytes` specified at construction takes no effect; link establishment uses the rail-aligned topology, and in-place updates to `storage` are visible to subsequent [engram_fetch](#engram_fetch) calls. When `storage` is an FP8 quantized type, the SF table `sf` must be passed in as well.

After the write is complete, the communication context tensor, local storage address, and number of ranks are automatically obtained internally for use by subsequent [engram_fetch](#engram_fetch) calls.

> **Inference mode memory description**: The memory form of the Engram storage is determined by the `zero_copy` parameter. When `zero_copy=False`, the internal host pinned shared memory segment is used, that is, the pinned host memory allocated through `aclrtMallocHost` and mapped through `aclrtHostRegisterV2` to obtain a device-accessible address, with the `storage` data copied into it; its size is specified by the `num_cpu_bytes` parameter of the constructor. When `zero_copy=True`, no internal copy is performed; the caller-provided `storage` host memory is registered through `aclrtHostRegisterV2` and mapped to a device address, that is, the caller's memory becomes the Engram storage of the local rank in place. Registration or mapping failures are reported as errors directly, without implicitly falling back to the copy path. After registration, in-place updates to `storage` are visible to subsequent [engram_fetch](#engram_fetch) calls, and `storage` must remain alive with an unchanged address throughout the lifetime of this ElasticBuffer. The memory in both modes can be directly accessed by the NPU of this device and read by the NPUs of remote ranks through URMA, enabling cross-rank zero-copy data sharing.
> **Training mode memory mapping**: The pinned host memory of `storage` is registered through `aclrtHostRegisterV2` and mapped to a device address, and then registered to the HCCL communicator so that remote ranks can access it. Requirements: `storage` must be pinned memory (e.g., allocated by `pin_memory()` or `torch.empty(..., pin_memory=True)`); plain (non-pinned) CPU memory is not supported under the host registration path of the current driver, and `aclrtHostGetDevicePointer` fails on the first invocation; `storage` must remain alive with an unchanged address throughout the lifetime of this ElasticBuffer. Repeated calls to this API must pass the same `storage` (it can serve as a cross-rank synchronization point after in-place table updates); passing any other address raises an error.

**Formula**:

In inference mode (`zero_copy=False`), the data of `storage` is copied to the starting position of the internal host pinned shared memory segment through `memcpy_s`:

$$HostPinnedBuf[0 : storage.nbytes()] \leftarrow storage.data()$$

In inference mode (`zero_copy=True`), no copy is performed; the caller's host memory becomes the Engram table of the local rank after host registration mapping:

$$EngramTable[rank\_id] \equiv storage$$

In training mode, no copy is performed; the pinned memory of `storage` becomes the Engram table of the local rank after host registration mapping:

$$EngramTable[rank\_id] \equiv storage$$

In distributed mode, one `Barrier` is performed before and after the write; local mode (`group=None`) has no communicator and does not perform `Barrier`:

$$Barrier \rightarrow write(storage) \rightarrow Barrier$$

Here, `storage.nbytes() = num_entries × hidden × dtype_size`, and when `zero_copy=False`, `storage.nbytes() ≤ num_cpu_bytes` must be satisfied.

**Function Prototype**:

```python
ElasticBuffer.engram_write(storage, sf=None, *, zero_copy=None) -> None
```

**Input parameters**:

- **storage** (`Tensor`): Required parameter. CPU tensor to be written, with shape `(num_entries, hidden)`, indicating `num_entries` entries, each of dimension `hidden`. Must be 2D and contiguous, and `hidden` must be greater than 0. Supported data types are `bfloat16`, `float16`, and `float32` (without SF), and `float8_e4m3fn` and `float8_e5m2` (with SF).
- **sf** (`Optional[Tensor]`): Optional parameter, the scale factor (SF) table for FP8 quantization, passed in only when `storage` is `float8_e4m3fn` or `float8_e5m2` (required in this case). It must be a 2D tensor with shape `(rows, num_sf_packs)`, where the number of columns `num_sf_packs = ceil(hidden / group_size)` and `group_size` is the group size of MX quantization (one SF per group), that is, the `hidden` elements of each entry are grouped with the number of groups rounded up, and `0 < num_sf_packs ≤ hidden` must be satisfied. The number of rows depends on the mode: in training mode, it is the SF table shard of the local rank with `num_entries_per_rank` rows and must be a CPU pinned tensor; in inference mode, it is the full SF table with `num_entries_per_rank × rank_size` rows and must be an NPU tensor. Supported data types are `float32` and `float8_e8m0`, and the data format is $ND$.
- **zero_copy** (`Optional[bool]`): keyword-only parameter. If not passed, the default value is taken by mode: `False` for inference and `True` for training. In inference, `False` indicates copying to the internal host pinned window, and `True` indicates registering the caller's memory in place, with failures reported as errors; in training, the pinned storage is always registered in place, and explicitly passing `False` is rejected.

**Output description**: No return value. In inference mode with `zero_copy=False`, data is copied into the internal host pinned shared memory segment; in inference mode with `zero_copy=True`, the caller's memory of `storage` is registered in place as the Engram storage (no data movement); in training mode, the pinned memory of `storage` is registered as the Engram storage.

### engram_fetch

**Function**: Fetches Engram data from the corresponding rank based on the input global indices. The behavior in inference and training modes is determined by `with_grad` specified at construction:

- **Inference** (`with_grad=False`): Fetches data from the Engram storage of remote ranks through URMA one-sided read. It can read data written by remote ranks to the internal host pinned shared memory segment via [engram_write](#engram_write), as well as the caller's memory registered in place by remote ranks with `zero_copy=True`; both registration methods are transparent to the fetching side. The API adopts an asynchronous design: it returns a callable immediately after the call. When the callable is executed, it blocks until the URMA transfer is complete and returns the result tensor. If `sf` has been passed to [engram_write](#engram_write), the callable additionally returns the per-token SF data `fetched_sf`, that is, `(fetched, fetched_sf)`.
- **Rail-aligned inference** (`allow_hybrid_mode=1`, `with_grad=False`): Data is fetched after link establishment over the rail-aligned topology: data of ranks on the same machine (including this rank) is read directly from the shared memory without URMA; data of remote ranks across machines is fetched from the remote shared memory through URMA one-sided read, where each remote rank within this supernode uses an independent link and each remote machine across supernodes uses one shared link. The API adopts an asynchronous design, and the index mapping and return value specifications are the same as those in inference mode.
- **Training** (`with_grad=True`): Fetches data from remote ranks through all-to-all communication (bucket sort → a2a exchange of indices → local gather → a2a exchange of data → restore). It returns a callable. When the callable is executed, it waits for the transfer to complete and returns the `(fetched, fetch_ctx)` tuple, where `fetch_ctx` is the save-for-backward context [EngramFetchCtx](#engramfetchctx). If `sf` has been passed to [engram_write](#engram_write), the callable additionally returns the per-token SF data `fetched_sf`, that is, `(fetched, fetched_sf, fetch_ctx)`; SF data is stored in the same rows as the hidden data and exchanged together with tokens, and there is no SF gradient in backward.
- **Rail-aligned training** (`allow_hybrid_mode=1`, `with_grad=True`): Link establishment uses the rail-aligned topology, and a2a exchanges are performed over rail-aligned links (direct connection for peers within a supernode, and only same-card-ID rail links across supernodes). Bucket sorting, index mapping, SF co-row storage, and return value specifications are the same as those in training mode. Training on a single-supernode topology automatically falls back to the training-mode path.

**Formula**:

Each global index is mapped to a target rank and a local entry index as follows:

$$rank\_id = \lfloor global\_idx / num\_entries \rfloor$$

$$local\_idx = global\_idx \bmod num\_entries$$

$$fetched[i] = EngramTable[rank\_id][local\_idx]$$

The variables are described as follows:

- $global\_idx$: Element value of the input index tensor `indices`, with the value range $[0, world\_size \times num\_entries)$.
- $num\_entries$: Number of entries written by each rank during [engram_write](#engram_write), that is, `storage.size(0)`.
- $world\_size$: Total number of ranks in the communicator.
- $rank\_id$: target rank ID that $global\_idx$ is mapped to, with the value range $[0, world\_size)$. When $rank\_id$ is this rank, data is read directly from the local host pinned memory; when $rank\_id$ is a remote rank, data is read across devices via URMA.
- $local\_idx$: local entry index within the target rank, with the value range $[0, num\_entries)$.
- $EngramTable[rank\_id]$: Engram table data provided by the target rank via [engram_write](#engram_write) (host pinned shared memory in inference mode, directly mapped upper-layer table memory in training mode), with the shape `(num_entries, hidden)`,
where $EngramTable[rank\_id][local\_idx]$ indicates the $local\_idx$-th entry in it.
- $fetched[i]$: Engram data corresponding to the $i$-th token in the output tensor, where $i \in [0, num\_tokens)$ and $num\_tokens$ is the length of `indices`.

The index mapping in **training** (`with_grad=True`) is the same as that in inference (see formulas $rank\_id$ and $local\_idx$ above). The difference is that cross-rank data fetching is performed through all-to-all communication, and the backward context [EngramFetchCtx](#engramfetchctx) is saved. The forward process is:

1. Bucket sorting: bucket `indices` by $rank\_id_i = \lfloor indices[i] / num\_entries \rfloor$, and record the bucket permutation order $perm$ and the per-rank send volume $send\_counts$:

$$send\_counts[r] = |\{\,i \mid rank\_id_i = r\,\}|, \quad r \in [0, world\_size)$$

2. a2a exchange of indices: each rank sends the sorted indices (global indices) to the target rank and receives the global indices requested by other ranks, obtaining $recv\_local\_entry$ (all of which are global indices mapped to this rank, i.e., `global_idx / num_entries == rank_id`), $recv\_counts$, and the total received volume $num\_recv = \sum_{r=0}^{world\_size-1} recv\_counts[r]$.

3. Local gather: convert the global indices in $recv\_local\_entry$ according to $local\_idx = recv\_local\_entry[j] \bmod num\_entries$, and then read from the local $EngramTable[rank\_id]$:

$$local\_data[j] = EngramTable[rank\_id][recv\_local\_entry[j] \bmod num\_entries], \quad j \in [0, num\_recv)$$

4. a2a exchange of data: send $local\_data$ back along the original request path to obtain $recv\_data[i]$, where $i \in [0, num\_tokens)$.

5. Restore: reorder the tokens back to the original order according to $perm$:

$$fetched[perm[i]] = recv\_data[i], \quad i \in [0, num\_tokens)$$

6. Save the backward context $fetch\_ctx$ (i.e., [EngramFetchCtx](#engramfetchctx)), which contains five fields: $perm$, $send\_counts$, $recv\_counts$, $recv\_local\_entry$, and $num\_recv$, for use by the backward [engram_fetch_grad](#engram_fetch_grad).

**Function Prototype**:

```python
ElasticBuffer.engram_fetch(indices) -> Callable
```

**Input Parameters**:

- **indices** (`Tensor`): Required parameter. NPU tensor of query indices with shape `(num_tokens,)`, indicating the global indices of the entries to fetch (`len(indices)` must be the same on all devices in training use cases and can differ in inference use cases). The supported data type is `int32`, and the data format is $ND$. The value range of elements must be within `[0, world_size × num_entries)`; out-of-range indices are caller errors and no result is guaranteed; the rail-aligned distributed training path may trigger a device assertion.

**Output Description**:

- **wait_callable** (`Callable`): Returns a callable that returns different results depending on the mode when called.

**Inference mode**: calling `wait_callable()` returns:

- **fetched** (`Tensor`): NPU tensor with shape `(num_tokens, hidden)`. Its data type is the same as `storage.dtype` of [engram_write](#engram_write), and its data format is $ND$.
- **fetched_sf** (`Tensor`): Optional return value, returned when SF quantization is enabled. NPU tensor with shape `(num_tokens, num_sf_packs)`. Its data type is the same as `sf.dtype` of [engram_write](#engram_write), and its data format is $ND$.

**Training** call to `wait_callable()` returns:

- **fetched** (`Tensor`): NPU tensor with shape `(num_tokens, hidden)`. The data type is the same as `storage.dtype`. The data format is $ND$.
- **fetched_sf** (`Tensor`): Optional return value, returned when SF quantization is enabled; same specifications as those in inference mode.
- **fetch_ctx** (`EngramFetchCtx`): save-for-backward context that contains 5 communication metadata tensors required for backward propagation (see [EngramFetchCtx](#engramfetchctx)). Must be passed as is to [engram_fetch_grad](#engram_fetch_grad).

### engram_fetch_grad

**Function**: Training backward API. Must be used in conjunction with [engram_fetch](#engram_fetch) in training mode. Based on the [EngramFetchCtx](#engramfetchctx) saved in the forward pass, it reversely exchanges `grad_fetched` along the forward path and performs sparse accumulation by local entry, producing sparse gradients for optimizer updates.

**Formula**:

The backward pass is executed in reverse order along the forward path, $fetch\_ctx$ where all fields ($perm$, $send\_counts$, $recv\_counts$, $recv\_local\_entry$, $num\_recv$) come from the [EngramFetchCtx](#engramfetchctx) returned by the forward [engram_fetch](#engram_fetch) in training mode. The steps are as follows:

1. Unsort: rearrange $grad\_fetched$ back to the bucket sort order according to $perm$:

$$grad\_sorted[i] = grad\_fetched[perm[i]], \quad i \in [0, num\_tokens)$$

2. Reverse a2a exchange: exchange $grad\_sorted$ via reverse a2a ($send\_counts$ is the send size, $recv\_counts$ is the recv size), and each rank receives the gradients of the corresponding $recv\_local\_entry$:

$$grad\_recv[j] \leftrightarrow recv\_local\_entry[j], \quad j \in [0, num\_recv)$$

3. Unique: convert $recv\_local\_entry$ according to $local\_idx = recv\_local\_entry[j] \bmod num\_entries$ and deduplicate it to obtain the local entry index set of this rank:

$$unique\_local\_entry = \text{unique}(\{\,recv\_local\_entry[j] \bmod num\_entries \mid j \in [0, num\_recv)\,\})$$

4. ScatterAdd: for each unique entry, accumulate all gradients mapped to the entry in FP32, and then convert back to the output dtype:

$$grad\_unique[k] = \text{Cast}_{dtype}\!\left(\sum_{\substack{j \in [0,num\_recv) \\ recv\_local\_entry[j] \bmod num\_entries = unique\_local\_entry[k]}} \text{Cast}_{fp32}(grad\_recv[j])\right)$$

Here, $K$ is the number of local entries after deduplication (determined at runtime; only the first $K$ rows of the output are valid), $num\_tokens$ is the length of `indices`, and $num\_entries$ is the number of entries written by each rank during [engram_write](#engram_write). `grad_unique` and `unique_local_entry` can be directly used for sparse optimizer updates.

**Function Prototype**:

```python
ElasticBuffer.engram_fetch_grad(grad_fetched, fetch_ctx) -> (Tensor, Tensor)
```

**Input parameters**:

- **grad_fetched** (`Tensor`): required parameter, the gradient of the forward `fetched`. NPU tensor with shape `(num_tokens, hidden)`. Supported data types: `bfloat16`, `float16`, `float32`. Data format: $ND$.
- **fetch_ctx** (`EngramFetchCtx`): required parameter, the context object returned by the forward [engram_fetch](#engram_fetch) in training mode, containing five fields: `perm`, `send_counts`, `recv_counts`, `recv_local_entry`, and `num_recv`.

**Output description**:

- **grad_unique** (`Tensor`): NPU tensor with shape `(K, hidden)`. The data type is the same as `grad_fetched` (accumulated internally in FP32 and then converted back to the output dtype). Data format: $ND$. Here `K` is the number of local entries after deduplication (determined at runtime), and the first `K` rows are valid.
- **unique_local_entry** (`Tensor`): NPU tensor with shape `(K,)`. Data type: `int32`. Data format: $ND$. Indicates the local entry index corresponding to each row of `grad_unique`.

### barrier

**Function**: Cross-device synchronization.

**Function Prototype**:

```python
ElasticBuffer.barrier(use_comm_stream=True, with_cpu_sync=False) -> None
```

**Input parameters**:

- **use_comm_stream** (`bool`): optional parameter. Indicates whether to use a dedicated communication stream to execute the barrier. The default value is `True`, which uses the dedicated communication stream and synchronizes the computation stream and the communication stream through events before and after the barrier; if set to `False`, the current computation stream is used.
- **with_cpu_sync** (`bool`): optional parameter. Indicates whether to synchronize the device before and after the barrier. The default value is `False`. If set to `True`, `aclrtSynchronizeDevice` is called once before and once after the barrier to ensure that device-side operations are completed.

**Output description**: No return value.

### get_engram_storage_size_hint (static method)

**Function**: Calculates the CPU buffer size required for Engram storage.

**Formula**:

```text
dtype_size = elementSize(dtype)              # e.g., bfloat16=2, float16=2, float32=4
hidden_size_bytes = hidden × dtype_size
num_bytes_per_entry = Align32(hidden_size_bytes)
num_cpu_bytes = Align2MB(num_bytes_per_entry × num_entries)
```

Where `AlignX(value) = ((value + X - 1) / X) × X`, and `/` indicates integer division. `num_bytes_per_entry` is aligned to 32 bytes, and the final result is aligned to 2MB.

**Function Prototype**:

```python
ElasticBuffer.get_engram_storage_size_hint(
    num_entries, hidden, dtype=torch.bfloat16
) -> int
```

**Input Parameters**:

- **num_entries** (`int`): Required parameter, number of entries in the Engram storage, which must be non-negative.
- **hidden** (`int`): Required parameter, hidden layer size of each entry, which must be greater than 0.
- **dtype** (`torch.dtype`): Optional parameter, data type, default value is `torch.bfloat16`. Used only here to calculate the number of bytes by dtype.

**Output Description**:

- **num_cpu_bytes** (`int`): CPU buffer size (bytes), used as the local storage area for engram_write (inference mode only), aligned to 2MB.

### dispatch

**Function**: Must be used in conjunction with [combine](#combine) to implement token dispatch in the Expert Parallelism (EP) deployment of MoE. Based on the topK expert index of each token, this API dispatches token data to the corresponding expert device through alltoallv communication in the EP domain.

- Cached dispatch reuses the previous routing information, including the expert indices and receive counts, skips the slot allocation phase, and achieves lower latency.
- Supports specifying `num_max_tokens_per_rank` to control the upper limit of the receive buffer size.
- Graph mode is not supported in the current version.

**Formula**:

$$alltoall\_x\_out = alltoallv(x)$$

$$dst\_buffer\_slot\_idx = SlotAssignment(topk\_idx)$$

$$recv\_src\_metadata = MetadataAssignment(alltoall\_x\_out, topk\_idx)$$

**Function Prototype**:

```python
ElasticBuffer.dispatch(
    x,
    *,
    topk_idx=None,
    topk_weights=None,
    handle=None,
    num_experts=None,
    num_max_tokens_per_rank=None,
    expert_alignment=None,
    do_cpu_sync=None,
    async_with_compute_stream=False,
) -> (Tensor | Tuple[Tensor, Tensor], Tensor | None, Tensor | None, EPHandle) | object
```

**Input Parameters**:

- **x** (`Tensor` or `Tuple[Tensor, Tensor]`): Required parameter. Token data that this device distributes to other devices according to `topk_idx`, with shape `(BS, H)` and format $ND$.
  - For `bfloat16` or `float16` token data, pass the token tensor directly; for `float8_e5m2` or `float8_e4m3fn`, you must pass `(tokens, scales)`, with the `scales` tensor passed together.
  - The `scales` tensor has shape `(BS, H1)` and format $ND$, and supports two data types: `float32` and `float8_e8m0`. When `scales` is `float32`, `H1 = ceil(H / 128)`; when `scales` is `float8_e8m0`, `H1` is `ceil(H / 32)` rounded up to an even number.
- <strong>*</strong>: Pass the arguments after `*` by keyword. The parameter descriptions specify which arguments are required in each mode.
- **topk_idx** (`Tensor`): Required in non-cached mode. This `int32` tensor has shape `(BS, K)` and format $ND$. Each entry is an expert index in `[0, num_experts)` or `-1`. Within each row, expert indices must be distinct except for `-1`, which may appear more than once. A `-1` masks that route for the token. The masked route produces no expert row and does not contribute to `num_recv_tokens_per_expert`. In cached mode, omit this argument or pass `None`.
- **topk_weights** (`Tensor`): Optional topK weights for this dispatch. The tensor has shape `(BS, K)`, dtype `float32`, and format $ND$.
- **handle** (`EPHandle`): To reuse a dispatch's routes, pass the complete handle it returned, unchanged. The default is `None`, which selects non-cached mode.
- **num_experts** (`int`): optional parameter, the total number of MoE experts. The value range is `[2, 2048]`, and `num_experts % ep_world_size = 0` must be satisfied. It is a required parameter in non-cached mode; in cached mode, the value in `handle` is reused, so you can use the default value and omit it, and any explicitly passed value is ignored.
- **num_max_tokens_per_rank** (`int`): Optional maximum number of tokens per device. In non-cached mode it can override the constructor value. Once the MoE communication window is allocated, the required size in bytes must fit that window. In cached mode, the value in `handle` is reused, so you can use the default value and omit it, and any explicitly passed value is ignored.
- **expert_alignment** (`int`): optional parameter, indicates the expert alignment value. Currently, only the value 1 is supported; in cached mode, the value in `handle` is used.
- **do_cpu_sync** (`bool`): Optional flag for CPU synchronization, enabled by default in non-cached mode. When enabled, the calling thread polls the device for the receive count after submitting the main stage, then uses the count to allocate the outputs. Cached dispatch accepts `None` (the default) or `False`, both of which disable CPU synchronization.
- **async_with_compute_stream** (`bool`): Optional flag for asynchronous dispatch. Defaults to `False`. When enabled, the call returns an event. Call `event.current_stream_wait()` on the launch stream to obtain the result.

**Output description**:

- With `async_with_compute_stream=False`, the call returns the result tuple directly.
- With `async_with_compute_stream=True`, the call returns an event after submitting the main stage and allocating the outputs. Call `event.current_stream_wait()` to obtain the result tuple.

Both modes produce the same result tuple. The number of rows allocated for the output tensors, `A_alloc`, depends on the dispatch mode:

- Non-cached with `do_cpu_sync=True` (default): `A_alloc = sum(num_recv_tokens_per_expert)`, the total number of rows received by the local experts. Even in asynchronous mode, the calling thread polls for the count and allocates the outputs before returning the event.
- Non-cached with `do_cpu_sync=False`: the outputs are allocated at the receive limit, `A_alloc = A`.
- Cached: the outputs have the same allocated row count as the dispatch that established the routes.

The tuple contains the following items:

- **recv_x** (`Tensor` or `Tuple[Tensor, Tensor]`): Token data received by this rank, with shape `(A_alloc, H)`, the same dtype as the input tokens, and format $ND$. Valid rows are grouped by local expert in expert index order. `num_recv_tokens_per_expert` gives the size of each group. Pass the expert network's output to [combine](#combine) as `x`. If the input includes scales, dispatch returns `(recv_x, recv_scales)` in this position. `recv_scales` has shape `(A_alloc, H1)`, has the same dtype as the input scales, and follows the row order of `recv_x`.
- **recv_topk_idx** (`None`): always `None` in the current version. This is a reserved parameter.
- **recv_topk_weights** (`Tensor | None`): If `topk_weights` is supplied, this is a 1D `float32` tensor of shape `(A_alloc,)` in $ND$ format. Each weight corresponds to the same row in `recv_x`. If `topk_weights` is `None`, the result is `None`.
- **handle** (`EPHandle`): Handle object generated in the dispatch phase, containing slot indices, metadata, and other information. It must be passed to [combine](#combine). The attributes of handle are as follows:
  - **dst_buffer_slot_idx** (`Tensor`): Sender-side index, with data type `int32`.
  - **recv_src_metadata** (`Tensor`): Received metadata, with shape `(A_alloc, 4)` and data type `int32`; only the first `sum(num_recv_tokens_per_expert)` rows are valid.
  - **recv_rank_offsets** (`Tensor`): Exclusive prefix sum of the number of metadata rows corresponding to each source EP rank, with shape `(ep_world_size + 1,)` and data type `int32`; the metadata range of rank `r` is `[recv_rank_offsets[r], recv_rank_offsets[r + 1])`, and the last element equals the number of valid metadata rows.
  - **recv_metadata_buffer** (`Tensor`): Internal buffer for received metadata, with data type `int32`, generated by dispatch and maintained as part of the handle. The base address must be 512-byte aligned. Callers should pass the complete handle unchanged and should not split or replace this buffer separately. Upgrade the operator package and the Torch extension/wheel together and refresh the JIT cache; re-dispatch or explicitly repack legacy handles. When copying to another device, copy the complete buffer first and then rebuild the views from the capacity.
  - **num_recv_tokens_per_rank** (`Tensor`): Number of tokens received by each device, with shape `(ep_world_size,)` and data type `int32`.
  - **num_recv_tokens_per_expert** (`Tensor`): Number of tokens received by each local expert, with shape `(num_local_experts,)` and data type `int64`.
  - **num_experts** (`int`): Total number of experts.
  - **expert_alignment** (`int`): Expert alignment value.
  - **num_max_tokens_per_rank** (`int`): Maximum quantity of tokens per device.
  - **topk_idx** (`Tensor`): Original topK indices used by dispatch, with dtype `int32`; cached dispatch and combine reuse this routing information.

### combine

**Function**: Must be used in conjunction with [dispatch](#dispatch). It returns data along the path used by the dispatch operator for data collection. Based on the metadata recorded in the dispatch phase, this API combines the token data processed by experts into the original sequence order through reverse routing and pure accumulation aggregation.

- Only pure accumulation mode is supported in the current version.
- The bias parameter is not supported in the current version.
- Graph mode is not supported in the current version.

**Formula**:

$$combined\_x_i = \sum_{\substack{0 \le k < K \\ topk\_idx_{i,k} \ge 0}} x_{slot(i,k)}$$

Here `slot(i,k)` is the expert output row for valid route `k` of token `i`. If all routes for that token are `-1`, `combined_x[i]` is a zero vector.

**Function Prototype**:

```python
ElasticBuffer.combine(
    x, handle, *, topk_weights=None, bias=None, async_with_compute_stream=False,
    allow_multiple_reduction=False
) -> (Tensor, Tensor?) | object
```

**Input parameters**:

- **x** (`Tensor`): Required parameter, indicates the token data after expert computation, that is, the result of processing the `recv_x` output of [dispatch](#dispatch) through the expert network. Must be a 2-dimensional tensor with shape `(A_alloc, H)`. The supported data types are `bfloat16` and `float16`, and the data format is $ND$. Keep the row count allocated by the corresponding dispatch, even when the experts process only the valid rows.
- **handle** (`EPHandle`): Required parameter. Pass the handle object returned by the corresponding [dispatch](#dispatch) call directly. For handle attributes, see the output description of [dispatch](#dispatch).
- <strong>*</strong>: Pass the optional arguments after `*` by keyword.
- **topk_weights** (`Tensor`): Optional `float32` tensor of shape `(A_alloc,)` in $ND$ format. In the backward pass, it holds one expert weight gradient per expert output row. Combine returns the values in `combined_topk_weights` in the order of the `topk_idx` supplied to [dispatch](#dispatch). If the argument is omitted, `combined_topk_weights` is `None`.
- **bias** (`Tensor` or `Tuple[Tensor, Tensor]`): Optional parameter. bias is not supported in the current version; pass `None`. Reserved for supporting a single bias tensor or the dual-tensor mode with `bias_0` and `bias_1`.
- **async_with_compute_stream** (`bool`): Optional flag for asynchronous combine. Defaults to `False`. When enabled, the call returns an event. Call `event.current_stream_wait()` on the launch stream to obtain the result.
- **allow_multiple_reduction** (`bool`) defaults to `False`. When set to `True`, each rank uses the original dispatch handle to reduce its expert outputs to one partial per contributing token. Both DIRECT and HYBRID topologies are supported with `comm_alg="auto"` and sufficient unified buffer (UB) space. `comm_alg="clos_only"` is unsupported. Unsupported configurations raise an error without falling back to the default path.
  - Local sums use the input dtype (FP16 or BF16). The partials from different ranks are accumulated in FP32. The changed addition order and intermediate rounding can change results. A local sum can overflow even when the final sum would be representable.

**Output description**:

With `async_with_compute_stream=False`, the call returns the result tuple directly. With `async_with_compute_stream=True`, it returns an event after submitting the main stage. Call `event.current_stream_wait()` to obtain the same result tuple.

- **combined_x** (`Tensor`): Indicates the token data after combine, restored to the original sequence order. Must be a 2-dimensional tensor with shape `(BS, H)`, with the same data type as `x` (`bfloat16` or `float16`) and the $ND$ data format. Non-contiguous tensors are not supported.
- **combined_topk_weights** (`Tensor | None`): If `topk_weights` is supplied, Combine returns a `float32` tensor of shape `(BS, K)` in $ND$ format. Only positions with `topk_idx[i,k] >= 0` have defined values. Mask out the `-1` positions when reading the tensor. If `topk_weights` is `None`, the result is `None`.

### get_moe_ep_ccl_buffer_size (static method)

**Function**: Returns the default CCL communication buffer size (unit: MB). Currently, the communication buffer required by dispatch and combine no longer needs to be manually configured through the `HCCL_BUFFSIZE` environment variable; therefore, this API does not need to be called.

**Function Prototype**:

```python
ElasticBuffer.get_moe_ep_ccl_buffer_size(world_size, num_max_tokens_per_rank, hidden, num_experts, topk) -> int
```

**Input Parameters**:

- **world_size** (`int`): Required parameter. Indicates the size of the EP communicator (that is, the number of devices participating in EP communication). Value range: `[2, 1024]`.
- **num_max_tokens_per_rank** (`int`): Required parameter. Indicates the maximum quantity of tokens on each device.
- **hidden** (`int`): Required parameter. Indicates the hidden layer size. Value range: `(0, 8192]`.
- **num_experts** (`int`): Required parameter. Total number of MoE experts. Value range: `[2, 2048]`, and `num_experts % ep_world_size = 0` must be satisfied.
- **topk** (`int`): Required parameter. Indicates that topK experts are selected. Value range: `[1, 32]`.

**Output Description**:

- **ccl_buffer_size** (`int`): Default CCL communication buffer size, fixed at 200, in MB. The communication buffer is currently automatically calculated and allocated inside ElasticBuffer based on operator parameters, so this value has no reference significance.

### destroy

**Function**: Releases the resources held by the ElasticBuffer instance, including the Dispatch/Combine communication context.

If an asynchronous dispatch or combine on this instance has not yet submitted its epilogue, `destroy()` raises an error. First call `event.current_stream_wait()` on that operation's launch stream. `destroy()` waits for the instance's submitted epilogues to finish on the device before releasing resources.

After an `ElasticBuffer` is destroyed, recreating an instance on the same communication group reuses the memory already registered in the shared pool. The required capacity of the MoE communication window and the Engram self-created buffer must not exceed the capacity allocated when they were first created. Use a new communication group if a larger capacity is required. For external Engram zero-copy buffers, the address and size at recreation must match those registered at first creation; otherwise, the API reports an error. Use a new communication group to change the address or size.

Note: The host pinned memory for Engram communication (including the self-created host pinned memory in inference mode and the registered mapping of the caller's zero-copy storage in training mode) is registered into the HCCL engine context at creation, and no deregistration API is available. After destroy, this part of memory is retained by the process-level shared pool by communication group and released uniformly when the process exits; destroy does not release this part of memory (the caller's storage memory itself is never released). In training mode, the default HCCL communication buffer is managed by the framework and no manual release is required. When constructed with `explicitly_destroy=False` (default), this method is automatically called when the instance is garbage collected; when `explicitly_destroy=True`, it must be explicitly called by the caller.

**Input parameters**: None.

**Output**: No return value. The resources of the instance are released.

## Constraints

- **Parameter alignment constraints**:
  - `num_cpu_bytes` must be 2MB-aligned (that is, divisible by `2 × 1024 × 1024`).
  - `hidden` must be greater than 0.
  - The return value of [get_engram_storage_size_hint](#get_engram_storage_size_hint-static-method) is automatically 2MB-aligned.

- **Engram dimension constraints**:
  - `storage` must be a 2D tensor.
  - `indices` must be a 1D tensor.

- **Engram dtype constraints**:
  - `storage.dtype` supports only `bfloat16`, `float16`, `float32` (without SF), and `float8_e4m3fn`/`float8_e5m2` (with SF).
  - `indices.dtype` must be `int32`.

- **Engram SF quantization constraints**:
  - `sf` must match `storage.dtype`: `sf` is required when `storage` is `float8_e4m3fn`/`float8_e5m2`, and `sf` must not be passed when `storage` is `bfloat16`/`float16`/`float32`.
  - `sf` must be a 2D tensor, and `sf.dtype` supports only `float32` and `float8_e8m0`.
  - Training mode: `sf` has shape `(storage.size(0), num_sf_packs)`, with the number of columns `num_sf_packs = ceil(hidden / group_size)`, where `group_size` is the group size of MX quantization, and `0 < num_sf_packs ≤ hidden` must be satisfied; `sf` must be CPU pinned memory (directly mapped together with `storage`, zero-copy); `sf` must remain alive with an unchanged address throughout the ElasticBuffer lifecycle.
  - Inference mode: `sf` has shape `(world_size × num_entries, num_sf_packs)` (full SF table, one SF group per entry), is an NPU tensor, and is addressed by global indices; in local mode (`group=None`), `world_size=1` and the number of rows is `num_entries`.
  - [engram_fetch_grad](#engram_fetch_grad) does not produce SF gradients: `fetched_sf` is regarded as a non-differentiable tensor, and backward propagates gradients only for the hidden data.

- **Engram device constraints**:
  - `storage` must be on the CPU.
  - `indices` must be on the NPU.

- **Engram call order constraints**:
  - [engram_write](#engram_write) must be called at least once before [engram_fetch](#engram_fetch) is called.
  - Concurrent [engram_fetch](#engram_fetch) calls are not allowed on the same ElasticBuffer instance (the callable of the previous fetch must complete execution).
  - In training mode, call [engram_fetch](#engram_fetch) (training mode) first to obtain `fetch_ctx` before calling [engram_fetch_grad](#engram_fetch_grad).

- **full-vocab local constraints**:
  - `group=None` supports inference only; `with_grad=True`, MoE parameters, and [barrier](#barrier) are all rejected.
  - The caller should call `torch.npu.set_device(local_rank)` before creating the instance and keep the current NPU device unchanged during the first [engram_write](#engram_write), subsequent [engram_fetch](#engram_fetch), and [destroy](#destroy); local runtime resources are bound to the current NPU device at the first `engram_write`.
  - `storage` is the complete global vocabulary, `indices` are global row numbers, and `num_entries_per_rank` equals `storage.size(0)`.
  - With `zero_copy=True`, the Python instance keeps a reference to `storage`; the underlying owner of mmap/SharedMemory views must still be retained by the caller until all fetch calls are complete and `destroy()` succeeds.
  - For multi-process sharing of the same vocabulary, `/dev/shm`, `mmap`, or `SharedMemory` is recommended; do not use a private copy of `pin_memory()` as a cross-process sharing solution.
  - `indices` must all fall within the valid global index range; out-of-range or negative indices are caller errors, and the output behavior is undefined.

- **Engram inference mode constraints**:
  - In slice mode (`group` is not `None`, cross-rank distributed inference), only offload memory created through URMA communication is supported; communication currently does not support accessing offload memory through PCIE, only through UB.
  - In local mode (`group=None`, full-vocab local inference), the offload memory is the full Engram table and does not go through distributed communication.

- **Engram Training Mode Constraints**:
  - If `with_grad=True`, `num_max_tokens_per_rank` must be a positive integer.
  - If `with_grad=True`, the `fetch_ctx` returned by [engram_fetch](#engram_fetch) is a local variable; multiple fetches do not overwrite each other (each call returns an independent ctx).
  - The `grad_fetched` shape of [engram_fetch_grad](#engram_fetch_grad) must match the forward `fetched`.
  - In training mode, the communication buffer uses the HCCL default buffer (size controlled by the `HCCL_BUFFSIZE` environment variable; default value is 200 MB) and is managed by the framework; no manual intervention required for allocation or release.
  - In training mode, [engram_write](#engram_write) directly maps the `storage` pinned memory (zero-copy): `storage` must be **pinned memory** (allocated by `pin_memory()`); ordinary (non-pinned) CPU memory is not supported. `storage` must be non-empty and remain alive with an unchanged address throughout the ElasticBuffer lifecycle; repeated calls must pass the same `storage`.

- **Engram Numerical Constraints**:
  - `num_cpu_bytes` and `num_entries` must be non-negative.
  - `hidden` must be greater than 0.
  - When `zero_copy=False` (data is written to the internal host pinned shared memory segment), `storage.nbytes() ≤ num_cpu_bytes` must be satisfied. `storage.nbytes()` indicates the actual number of bytes occupied by the tensor, that is, `num_entries × hidden × dtype_size` (where
  `dtype_size` is the byte size of a single element, for example, 2 bytes for `bfloat16` and 4 bytes for `float32`).
  - The total number of global entries `world_size × num_entries` must be less than 2^31 (the maximum value of int32) to ensure the indices do not overflow.
  - When `group=None`, `num_entries < 2^31` must be satisfied.

- **Engram netlayer constraints**:
  - `netlayer` applies only to Engram link layer selection (link probing and channel creation triggered by [engram_write](#engram_write)); the Dispatch/Combine path does not use this parameter.
  - `netlayer` must be `"auto"` or a non-negative integer string, and must exist in the HCCL netlayer list; otherwise, link establishment fails.
  - Layer selection rule: with `"auto"`, link establishment with peer devices is attempted layer by layer starting from netlayer 0; with a numeric string, links are established only within that layer. All peers in that layer must be reachable. If the specified layer ID does not exist, or any peer in that layer has no reachable link, link establishment fails.

- **Engram rail-aligned (rail) mode constraints**:
  - When `allow_hybrid_mode=1`, only slice mode (`group != None`) is supported, and `group=None` is rejected; inference and training (`with_grad=True`) are supported.
  - Rail-aligned inference requires an explicitly passed `num_cpu_bytes` that is 2MB-aligned and greater than 0; rail-aligned training does not require `num_cpu_bytes`.
  - The communicator must be a uniform rail-aligned topology: each supernode has the same number of devices, and same-card-ID links across supernodes are reachable; otherwise, link establishment is reported as an error. Training on a single-supernode topology automatically falls back to the default link establishment.
  - Rail-aligned and default link establishment cannot share the same communicator: using rail-aligned after default link establishment on the same communicator (or vice versa) is reported as an error, and a new communicator is required.
  - Rail-aligned inference does not support zero-copy external storage: passing `zero_copy=True` to [engram_write](#engram_write) is reported as an error; rail-aligned training inherits the storage constraints of training mode (`storage` and `sf` pinned memory directly mapped, zero-copy).
  - All ranks in the same communicator must use the same `allow_hybrid_mode` value; otherwise, link establishment behavior is inconsistent.
  - The rail-aligned shared memory file name is generated by extracting letters, digits, and `_`/`-` characters from the group name; other characters in the group name (such as `/`) are removed.
  - Peers on the same machine do not require link establishment, and data is read directly from the intra-machine shared memory; cross-machine links are probed for establishment starting from the layer specified by the `netlayer` parameter of [init](#init) (`auto` starts from the first network layer). If the specified layer does not exist, link establishment is reported as an error.

- **Dispatch/Combine constraints**:
  - [dispatch](#dispatch) and [combine](#combine) must be used in conjunction.
  - The values of the `num_experts` and `num_max_tokens_per_rank` parameters used when calling the APIs must be consistent across all devices, and the corresponding parameters of [dispatch](#dispatch) and [combine](#combine) must also be consistent.
  - `comm_alg` is determined when the ElasticBuffer instance is constructed. All ranks in the same EP communicator must use the same value; the dispatch, dispatch epilogue, combine, and combine epilogue of the same instance use the same communication algorithm.
  - All ranks in the same EP communicator must use the same `allow_multiple_reduction` value for each combine call.
  - When `comm_alg="auto"`, both FullMesh and Clos ports in the network are used.
  - When `comm_alg="clos_only"`, only Clos ports are used and FullMesh ports are not used. In clos_only mode, UBG (UB_RTP) protocol links are not supported.
  - The bias parameter is not supported in the current version. `bias` must be set to `None`.
  - For cached dispatch, pass the complete `handle` unchanged and omit `topk_idx` and `do_cpu_sync`. Non-cached dispatch requires `topk_idx`.
  - When reusing a `handle`, do not modify any of its attributes; the input token count must match that of the dispatch that produced that handle.

- **Dispatch/Combine asynchronous call constraints**:
  - All ranks in the same communication group must call dispatch and combine in the same order.
  - With `async_with_compute_stream=True`, the operation retains references to its input tensors and to the `EPHandle` if one was supplied. Independent computation may run after the call returns. Keep those inputs unchanged until you call `event.current_stream_wait()` on the launch stream to submit the epilogue.
  - Calling `current_stream_wait()` on the event from another stream raises an error. Repeated calls on the launch stream return the result of the first call.
  - Before starting another dispatch or combine on the same communication group, submit the previous asynchronous operation's epilogue. The next call can then start immediately on the launch stream. To use a different stream, wait until the epilogue has finished on the device. This rule also applies across ElasticBuffer instances in the same group.
  - On the launch stream, queue operations that reuse the inputs after `current_stream_wait()`. Before overwriting inputs or reading outputs on another stream, make that stream wait for the epilogue to finish. For example, record an NPU event on the launch stream immediately after `current_stream_wait()` and make the other stream wait for that event.

- **Dispatch/Combine shape variable descriptions**:
  - `A`: indicates the upper limit on the number of expert rows this rank can receive. `A = ep_world_size * num_max_tokens_per_rank * MIN(K, num_local_experts)`.
  - `H` is the hidden dimension of each token. It must equal the configured `hidden` and lie in `(0, 8192]`.
  - `BS` is the local input token count. It must satisfy `1 ≤ BS ≤ num_max_tokens_per_rank`.
  - `K` is the number of routing positions per token, including masked positions. It must equal the configured `num_topk` and satisfy `1 ≤ K ≤ min(32, num_experts)`.
  - `num_local_experts`: indicates the number of experts on this card, `num_local_experts = num_experts / ep_world_size`, where the value range of `num_experts` is `[2, 2048]` and `num_experts` must be divisible by `ep_world_size`, that is, `0 < num_local_experts * ep_world_size ≤ 2048`.

- **HCCL communicator buffer size**:
  - The first call to [dispatch](#dispatch) or [combine](#combine) initializes the MoE communication window. ElasticBuffer calculates its capacity from the operator parameters. `HCCL_BUFFSIZE` requires no configuration. A subsequent call fails if it requires more bytes than the allocated capacity. Use a new communication group if a larger window is required.
  - a2a send and receive in Engram training mode (`with_grad=True`) still uses the default HCCL communication buffer. The `HCCL_BUFFSIZE` environment variable only takes effect for this path (the default value is 200MB if the variable is not configured).

- **Communicator constraints**:
  - The `world_size` of the Engram communicator ranges from `[2, 1024]`, supporting multi-card distributed use cases.
  - The [dispatch](#dispatch) and [combine](#combine) operators in a model only support the same EP communicator, and no other operators are allowed in the communicator.

- **Special Case Handling**:
  - Supports `num_entries = 0`.
  - Supports `num_tokens = 0`.
  - Binary consistency: engram_write and engram_fetch perform pure data movement throughout. The output must be byte-for-byte identical to the source, with no tolerance.

## Examples

### Engram Single-Operator Mode Invocation (Multi-Card Distributed)

```python
import os
import torch
import torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.multiprocessing import Process, Manager
from cann_ops_transformer import ElasticBuffer

num_entries = 10000
hidden = 4096
dtype = torch.bfloat16
world_size = 2


def set_device(rank):
    torch_npu.npu.set_device(rank)
    print(f"current device set: {torch_npu.npu.current_device()}")


def init_hccl_comm(rank, world_size):
    print(f"[INFO] device_{rank} create HCCL communication link")
    master_ip = "127.0.0.1"
    dist.init_process_group(
        backend="hccl",
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://{master_ip}:50001",
    )
    print(f"device_{rank} init_process_group success")

    group = dist.new_group(backend="hccl", ranks=list(range(world_size)))
    return group


def run_elastic_buffer(queue, rank, world_size, storage, indices):
    print(f"{os.getpid()=}{rank=}")
    set_device(rank)
    group = init_hccl_comm(rank, world_size)

    num_cpu_bytes = ElasticBuffer.get_engram_storage_size_hint(
        num_entries, hidden, dtype
    )
    print(f"[INFO] device_{rank} num_cpu_bytes={num_cpu_bytes}")

    buffer = ElasticBuffer(
        group,
        num_cpu_bytes=num_cpu_bytes,
        explicitly_destroy=True,
        netlayer="auto",
    )

    print(f"[INFO] device_{rank} run engram_write")
    buffer.engram_write(storage)
    # SF quantization (optional): when storage is fp8, the scale factor table must be passed in as well (NPU tensor, full SF table):
    #   num_sf_packs = (hidden + 31) // 32  # MX quantization group_size=32, i.e., ceil(hidden/group_size)
    #   sf = torch.rand(num_entries * world_size, num_sf_packs, dtype=torch.float32, device="npu")
    #   buffer.engram_write(storage_fp8, sf)
    #   fetched, fetched_sf = buffer.engram_fetch(indices_npu)()

    print(f"[INFO] device_{rank} run engram_fetch")
    indices_npu = indices.npu()
    wait_callable = buffer.engram_fetch(indices_npu)
    fetched = wait_callable()

    torch.npu.synchronize()
    print(f"[INFO] device_{rank} fetched shape: {fetched.shape}")
    buffer.destroy()
    dist.destroy_process_group()

    queue.put([rank, fetched.cpu()])


if __name__ == "__main__":
    storage = torch.randn(num_entries, hidden, dtype=dtype)
    indices = torch.randint(
        0,
        num_entries * world_size,
        (1000,),
        dtype=torch.int32,
    )

    manager = Manager()
    result_queue = manager.Queue()
    mp.set_start_method("forkserver", force=True)

    proc_list = []
    for rank in range(world_size):
        p = Process(
            target=run_elastic_buffer,
            args=(result_queue, rank, world_size, storage.clone(), indices.clone()),
        )
        p.start()
        proc_list.append(p)

    results = [None] * world_size
    for _ in range(world_size):
        rank_id, fetched = result_queue.get()
        results[rank_id] = fetched
        print(f"[INFO] rank_{rank_id} result collected")

    for p in proc_list:
        p.join()

    if all(result is not None for result in results):
        print("All ranks finished successfully")
        for rank, result in enumerate(results):
            print(f"Rank {rank} fetched shape: {result.shape}")
    else:
        print("[ERROR] Task failed. Please check the detailed error logs.")
        exit(1)
```

### Engram Training Mode Invocation (Multi-Card Distributed)

```python
import os
import torch
import torch_npu
import torch.distributed as dist
from torch.multiprocessing import Process
from cann_ops_transformer import ElasticBuffer

num_entries = 4
hidden = 128
dtype = torch.bfloat16
world_size = 2
num_tokens = 6


def set_device(rank):
    torch_npu.npu.set_device(rank)


def init_hccl_comm(rank, world_size):
    dist.init_process_group(
        backend="hccl",
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://127.0.0.1:50003",
    )
    return dist.new_group(backend="hccl", ranks=list(range(world_size)))


def train_worker(rank):
    set_device(rank)
    group = init_hccl_comm(rank, world_size)
    device = f"npu:{rank}"

    # ==================== Generate embedding and indices ====================
    torch.manual_seed(42 + rank)
    storage = torch.randn(num_entries, hidden, dtype=dtype, pin_memory=True)
    total_entries = num_entries * world_size

    torch.manual_seed(100 + rank)
    indices = torch.randint(0, total_entries, (num_tokens,), dtype=torch.int32)

    # ==================== Create ElasticBuffer (with_grad=True) ====================
    num_cpu_bytes = ElasticBuffer.get_engram_storage_size_hint(
        num_entries, hidden, dtype
    )
    buffer = ElasticBuffer(
        group=group,
        num_cpu_bytes=num_cpu_bytes,
        num_max_tokens_per_rank=num_tokens,
        with_grad=True,
        explicitly_destroy=True,
        netlayer="auto",
    )

    # ==================== Write to the storage ====================
    buffer.engram_write(storage)
    # SF quantization (optional): when storage is fp8, the scale factor table must be passed in as well (per-rank table, pinned):
    #   num_sf_packs = (hidden + 31) // 32  # MX quantization group_size=32, i.e., ceil(hidden/group_size)
    #   sf = torch.rand(num_entries, num_sf_packs, dtype=torch.float32).pin_memory()
    #   buffer.engram_write(storage_fp8, sf)
    #   fetched, fetched_sf, fetch_ctx = buffer.engram_fetch(indices_npu)()
    # fetched_sf has no backward gradient; backward still only needs grad_fetched and fetch_ctx
    dist.barrier()
    torch.npu.synchronize()

    # ==================== Training forward pass ====================
    indices_npu = indices.to(device)
    fetched, fetch_ctx = buffer.engram_fetch(indices_npu)()
    print(f"[rank {rank}] forward: fetched shape={fetched.shape}")

    # ==================== Training backward pass ====================
    # Assume grad_fetched is obtained from loss.backward().
    grad_fetched = fetched.clone()
    grad_unique, unique_local_entry = buffer.engram_fetch_grad(grad_fetched, fetch_ctx)
    print(f"[rank {rank}] backward: grad_unique shape={grad_unique.shape}, dtype={grad_unique.dtype}")
    print(f"[rank {rank}] backward: unique_local_entry={unique_local_entry.cpu().tolist()}")

    # ==================== Optimizer update (sparse) ====================
    # storage[unique_local_entry] -= lr * grad_unique
    # Note: grad_unique and grad_fetched have the same dtype; perform type conversion before updating the storage.

    # ==================== Cleanup ====================
    dist.barrier()
    torch.npu.synchronize()
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("forkserver", force=True)
    proc_list = []
    for rank in range(world_size):
        proc = Process(target=train_worker, args=(rank,))
        proc.start()
        proc_list.append(proc)
    for proc in proc_list:
        proc.join()
    print("All processes finished.")
```

### Dispatch/Combine Single-Operator Mode Invocation (Multi-Card Distributed)

```python
import os
import torch
import torch_npu
import torch.distributed as dist
from torch.multiprocessing import Process
from cann_ops_transformer import ElasticBuffer

master_ip = "127.0.0.1"
world_size = 2
num_experts = world_size * 4
num_max_tokens_per_rank = 128
hidden = 4096
top_k = 4


def run_dispatch_combine(rank):
    torch_npu.npu.set_device(rank)
    dist.init_process_group(
        backend="hccl",
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://{master_ip}:50002",
    )

    group = dist.new_group(backend="hccl")
    buffer = ElasticBuffer(
        group,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        hidden=hidden,
        num_topk=top_k,
        explicitly_destroy=True,
    )

    num_tokens = 64
    x = torch.randn(
        num_tokens,
        hidden,
        dtype=torch.bfloat16,
        device=f"npu:{rank}",
    )
    route_ids = torch.arange(num_tokens * top_k, dtype=torch.int32, device=x.device)
    topk_idx = (route_ids % num_experts).reshape(num_tokens, top_k)
    topk_weights = torch.rand(
        num_tokens,
        top_k,
        dtype=torch.float32,
        device=f"npu:{rank}",
    )

    a = torch.randn((1024, 1024), dtype=torch.float16, device=x.device)
    b = torch.randn_like(a)
    c = torch.empty_like(a)

    dispatch_event = buffer.dispatch(
        x,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=num_experts,
        do_cpu_sync=False,
        async_with_compute_stream=True,
    )
    # Perform independent computation
    torch.mm(a, b, out=c)
    recv_x, _, recv_topk_weights, handle = dispatch_event.current_stream_wait()

    expert_output = recv_x
    combine_event = buffer.combine(
        expert_output,
        handle,
        async_with_compute_stream=True,
    )
    # Perform independent computation
    torch.mm(a, b, out=c)
    combined_x, _ = combine_event.current_stream_wait()

    torch.npu.synchronize()
    print(f"[rank {rank}] combined_x shape={combined_x.shape}, expected ({num_tokens}, {hidden})")
    assert combined_x.shape == (num_tokens, hidden)
    print(f"[rank {rank}] dispatch_combine PASS")

    buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    os.environ["HCCL_WHITELIST_DISABLE"] = "1"

    processes = []
    for rank in range(world_size):
        p = Process(target=run_dispatch_combine, args=(rank,))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("All processes finished.")
```
