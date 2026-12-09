# MLA Prologue MXFP8

MLA Prologue MXFP8 is an Ascend 950PR MIX kernel for the DeepSeek-V4 MLA
decode prologue. It combines input MX quantization, WqA/Wkv projection,
Q-side projection and normalization, WqB projection, Q/KV post-processing,
RoPE, and the in-place KV-cache update in one device launch.

The implementation is migrated from the `M=4/8`, `TP=4/8` kernel in
[infer PR #923](https://gitcode.com/cann/cann-recipes-infer/pull/923), commit
`df0146e892a7beabb9e106b34289d44d101fecb2`. `TP` changes
the WqB output width; it does not change the KV-cache row format. The kernel
keeps the validated numerical contract: the established RMSNorm reduction and
rounding order, FP32 `cos`/`sin`, BF16 KV scales, 608-byte KV rows, and INT32
`slotMapping`.

## Supported contract

| Tensor | dtype | shape / format |
| --- | --- | --- |
| `x` | BF16 | `[M, 4096]`, ND |
| `wqa` / `wkv` / `wqb` | UINT8 | `[4096,1024]` / `[4096,512]` / `[1024,Q]`, FRACTAL_NZ |
| `wqaScale` / `wkvScale` / `wqbScale` | UINT8 | `[64,1024,2]` / `[64,512,2]` / `[16,Q,2]`, ND |
| `qGamma` / `qbGamma` / `kvGamma` | BF16 | `[1024]` / `[512]` / `[512]`, ND |
| `cos` / `sin` | FP32 | `[M,1,1,64]`, ND |
| `slotMapping` | INT32 | `[M]`, ND |
| `kvCache` | UINT8 | `[blocks,128,1,608]`, ND, input/output |

Here `Q=(64/TP)*512`, `M` and `TP` are attributes, and `M` is 4 or 8. A
negative slot skips the cache write; nonnegative slots must be smaller than
`blocks*128` and distinct within a call. Inputs must satisfy the shapes above;
no transpose, quantization, or format conversion is performed by this API.
The caller must make `kvCacheOut` alias `kvCache`; the
kernel writes the selected rows in place and does not allocate a second cache.

The OpDef is `MlaPrologueMxfp8Tp4`, so the standard ops-transformer build
generates `aclnnMlaPrologueMxfp8Tp4GetWorkspaceSize` and
`aclnnMlaPrologueMxfp8Tp4`. The generated ACLNN interface has this logical
signature (the generated header is the source of truth):

```cpp
aclnnMlaPrologueMxfp8Tp4GetWorkspaceSize(
    x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale,
    qGamma, qbGamma, kvGamma, cos, sin, slotMapping, kvCache,
    m, tp, q, qr, qrScale, kvCacheOut, &workspaceSize, &executor);
aclnnMlaPrologueMxfp8Tp4(workspace, workspaceSize, executor, stream);
```

## Build

With CMake 3.19 or newer, from the repository root, build only this experimental
operator for Ascend 950PR:

```bash
bash build.sh --pkg --experimental --soc=ascend950 \
    --ops=mla_prologue_mxfp8_tp4
```

To make one run package with other Ascend 950 operators in this repository's
experimental tree, pass their directory names as a comma-separated `--ops`
list. This PR does not migrate SwiGLU or any other infer-only operator; a name
must actually exist in the selected repository tree before adding it to the list.

The package installs the generated host implementation, tiling library,
relocatable Ascend C kernel source and device binary under the repository's
normal `custom_transformer` vendor layout. Tensor API and Blaze are supplied
by the repository's shared `ops-tensor` dependency and installed by the common
package rules. The operator does not fetch third-party sources, copy shared
headers into its own directory, or rewrite generated dynamic wrappers.

`DSV4_MLA_M8TP4_MODE` is fixed at build time: `1` (default) is direct UB,
`0` is GM, and `2` adds WqB prefetch to the UB path. All three use 16 AIC for
M8TP4. The installed wrapper preserves the selected mode and all compiler flags.

## Kernel mapping

M=8, TP=4 uses 16 AIC + 32 AIV to leave resources for concurrent model work.
The other supported combinations use the 28 AIC + 56 AIV launch. The device
entry declares `KERNEL_TYPE_MIX_AIC_1_2`; host tiling supplies the block count,
M, TP, local head count, Q width, and workspace size. Workspace intermediates
are ordered by the kernel's existing `SyncAll` points, so no host-side copy or
cache update is added.

## Validation

Run the CPU workspace contract test without CANN:

```bash
python3 -m unittest discover \
    -s experimental/attention/mla_prologue_mxfp8_tp4/tests -p test_workspace_contract.py -v
```

The host infer-shape UT covers all four supported M/TP combinations, unsupported
M/TP, and an incorrect KV row length. The device example calls ACLNN with real
tensors, checks zero projections against an analytic result, selected/untouched
KV rows including a negative slot, and repeatability of all output bytes:

```bash
bash build.sh --experimental --soc=ascend950 --run_example mla_prologue_mxfp8_tp4 eager
```

The device example requires a built and installed package on Ascend 950PR.
It is a functional smoke test, not a substitute for nonzero-weight bitwise
comparison with the previous package, graph/multistream testing, or profiling.
This migration has not yet been built or executed on an NPU: the available
950PR SSH endpoint timed out. Source equivalence and CPU checks alone do not
establish device precision, deadlock freedom, or performance on the new package.

The infer repository's Torch adapter is intentionally not
duplicated here: this repository owns the experimental Ascend operator and
generated ACLNN API, while the model integration keeps its adapter and graph
compatibility module in the infer package. The adapter must expose
`torch.ops.custom.npu_mla_prologue_mxfp8` as a functional four-result schema
`(q, qr, qrScale, kvCacheOut)` without `Tensor(a!)`; `kvCacheOut` must share
the input cache storage. This avoids AOT functionalization creating a
per-layer temporary cache during torch 2.13 npugraph_ex multi-stream capture.
The adapter still owns storage-offset handling, graph-private workspace
allocation, and static-kernel exclusion. The current adapter has no GE
converter; this PR adds none.

Only one installed package may register `MlaPrologueMxfp8Tp4`. Remove the old
MLA vendor path from the process environment before using this package; keep
the Torch adapter. Cross-stream consumers must still wait for MLA completion.
