# Generate FlashAttnMetadata on the host for simulation

When running `flash_attn` in the simulator, the forward TTK tests and the FlashAttn test harness can run `FlashAttnMetadataCpuKernel::Compute` from the current checkout on the Linux host. They pass the resulting one-dimensional `torch.int32` tensor to the operator.

## Enable host generation in existing tests

Use a host with CMake 3.16 or later, a C++17 compiler, Python development headers, PyTorch, NumPy, and a CANN Toolkit installation that includes the host AICPU development headers and static libraries. From the repository root, run these commands in the shell where you will launch the tests.

```bash
source /path/to/cann/set_env.sh
export PYTHONPATH="$PWD/attention/flash_attn_metadata/tests/host:${PYTHONPATH:-}"
export FLASH_ATTN_METADATA_TARGET=Ascend950:36:72
```

Set `FLASH_ATTN_METADATA_TARGET` to the simulator's SoC, effective AIC core count, and effective AIV core count, in that order. The example selects Ascend950 with 36 AIC cores and 72 AIV cores. If the execution stream limits either count, use the effective count for that stream.

Run your usual test command. For example, in an existing FlashAttn functional test environment, run the following from the repository root.

```bash
cd attention/flash_attn/tests/pytests
python3 -m pytest -q --cases=cases/functional_dn_full.json --case-id=8e16373b
```

Run `unset FLASH_ATTN_METADATA_TARGET` to switch back to device AICPU execution. A test that supplies its own metadata continues to use that tensor.

## Use the generator in a custom script

After setting the environment above, keep your existing `meta_kwargs` and replace the metadata import and call. The generator returns a CPU tensor. Move it to the target device before passing it to the operator.

```python
from flash_attn_metadata_host import flash_attn_metadata
metadata = flash_attn_metadata(**meta_kwargs).to(q.device)
```

## Generate a standalone metadata.bin file

Run the following example in the configured shell. It generates metadata for a TND forward case with sequence lengths of 128 and 256, then reads the file back to verify its contents.

```bash
python3 - <<'PY'
import numpy as np
import torch
from flash_attn_metadata_host import flash_attn_metadata

cu = torch.tensor([0, 128, 384], dtype=torch.int32)
metadata = flash_attn_metadata(
    8, 2, 128, batch_size=2,
    cu_seqlens_q=cu, cu_seqlens_kv=cu,
    max_seqlen_q=256, max_seqlen_kv=256,
    layout_q="TND", layout_kv="TND", layout_out="TND",
    mask_mode=3,
)
metadata.numpy().astype("<i4", copy=False).tofile("metadata.bin")
restored = np.fromfile("metadata.bin", dtype="<i4")
np.testing.assert_array_equal(restored, metadata.numpy())
print(f"{metadata.numel()} int32 words, {restored.nbytes} bytes")
PY
```

The file contains contiguous little-endian int32 values. Load it as a one-dimensional int32 input in a file-based simulator, or use `torch.from_numpy(restored).to(q.device)` in Python. Each of the four optional sequence inputs accepts `None` or a one-dimensional int32 tensor. The generator copies the supplied tensors to the host.

## Pick up changes to the scheduling code

The first metadata request in each new test process runs an incremental CMake build under `build/flash_attn_metadata_host/`. The build compiles the kernel from the current checkout and tracks the scheduling headers it includes. Restart the test process after editing these files. Each case generates metadata from its own inputs. A file lock serializes builds when multiple workers start together. [AICPU kernel source](../../op_kernel_aicpu/flash_attn_metadata_aicpu.cpp)

The host generator and the Torch wrapper use the same function to calculate the output length. If the operator interface changes, update the host argument mapping to match, for example when adding an input tensor. [Shared output sizing code](../../../flash_attn/torch_extension/metadata_shape.py)
