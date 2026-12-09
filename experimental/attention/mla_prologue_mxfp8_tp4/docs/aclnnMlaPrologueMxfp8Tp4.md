# aclnnMlaPrologueMxfp8Tp4

This API is generated from `MlaPrologueMxfp8Tp4` by the standard
ops-transformer build. Use the generated header
`aclnnop/aclnn_mla_prologue_mxfp8_tp4.h` and follow the normal two-step ACLNN
pattern: call `GetWorkspaceSize`, allocate the returned workspace, then call
the execution function on the target stream.

The 14 inputs are, in order:

```text
x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale,
qGamma, qbGamma, kvGamma, cos, sin, slotMapping, kvCache
```

The attributes are `m` and `tp`. The four outputs are `q`, `qr`, `qrScale`,
and `kvCacheOut`; the caller must pass the same backing allocation for it and
the input `kvCache`. This is a requirement, not an allocation performed by
`GetWorkspaceSize`. The output
shapes are `[M,Q]`, `[M,1024]`, `[M,16,2]`, and `[blocks,128,1,608]`, where
`Q=(64/TP)*512`.

`slotMapping` is INT32. `cos` and `sin` are FP32. The KV cache is UINT8 with a
608-byte row. These are part of the operator contract and must not be changed
implicitly by this API. See the [executable example](../examples/test_aclnn_mla_prologue_mxfp8_tp4.cpp)
for tensor creation, workspace allocation, launch, and cache aliasing.
