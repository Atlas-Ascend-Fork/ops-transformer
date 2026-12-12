# 仿真时在 Host 生成 FlashAttnMetadata

仿真运行 `flash_attn` 时，正向 TTK 和 FlashAttn 测试 harness 可以在 Linux Host 上执行当前工作区的 `FlashAttnMetadataCpuKernel::Compute`，再把生成的一维 `torch.int32` 张量传给主算子。

## 在已有测试中切换

在仓库根目录、运行测试的同一个 shell 中执行。Host 需要 CMake 3.16+、C++17 编译器、Python 开发头文件、PyTorch、NumPy，以及带 Host AICPU 开发头文件和静态库的 CANN Toolkit。

```bash
source /path/to/cann/set_env.sh
export PYTHONPATH="$PWD/attention/flash_attn_metadata/tests/host:${PYTHONPATH:-}"
export FLASH_ATTN_METADATA_TARGET=Ascend950:36:72
```

最后一行依次指定目标 SoC、有效 AIC 核数和有效 AIV 核数。示例用于 Ascend950 的 36/72 配置，请按仿真器实际配置填写。如果运行流限制了核数，填限制后的值。然后按原来的命令跑用例。例如，使用现有的 FlashAttn functional 测试环境时：

```bash
cd attention/flash_attn/tests/pytests
python3 -m pytest -q --cases=cases/functional_dn_full.json --case-id=8e16373b
```

切回设备上的 AICPU 执行时，运行 `unset FLASH_ATTN_METADATA_TARGET`。测试已显式提供 metadata 时继续使用传入值。

## 自己的脚本改哪两行

启用上面的环境后，保留原来的 `meta_kwargs`，替换导入和调用。生成器返回 CPU 张量；将其传给主算子时使用本用例的目标设备。

```python
from flash_attn_metadata_host import flash_attn_metadata
metadata = flash_attn_metadata(**meta_kwargs).to(q.device)
```

## 单独生成 metadata.bin

下面的脚本可直接从上面配置好的 shell 运行。示例为 TND 正向用例，两条序列的实际长度分别为 128 和 256。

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

文件内容是连续的小端 int32 数据。文件型仿真工具可直接加载为一维 int32 输入；Python 可用 `torch.from_numpy(restored).to(q.device)` 回传。四个可选序列输入支持 `None` 或一维 int32 张量，生成器会把用到的序列拷到 Host。

## 修改调度逻辑后怎样生效

每个新测试进程首次生成 metadata 时，会在仓库的 `build/flash_attn_metadata_host/` 下运行 CMake 增量构建。编译目标直接引用 [AICPU kernel](../../op_kernel_aicpu/flash_attn_metadata_aicpu.cpp)，CMake 也跟踪它包含的调度头文件。修改算法后重新启动测试进程即可。每个用例按当前输入重新计算，多个 worker 的构建会通过文件锁串行执行。

输出长度由 [Torch 和 Host 共用的计算函数](../../../flash_attn/torch_extension/metadata_shape.py) 决定。若以后变动的是算子接口本身，例如新增输入张量，则相应更新 Host 入口的参数映射。
