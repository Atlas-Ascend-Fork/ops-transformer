# DualLevelGroupedMatmul示例

两个示例执行同一组双级量化GMM。M=32、K=640、N=128，两个专家各处理16行，`weight`使用非转置FRACTAL_NZ布局，`out`的类型为BF16。

- `x`和`weight`的每个FP4元素均为1，每字节为`0x22`。ACLNN的`perTokenScaleOptional`和`scaleOptional`（PyTorch的`x_level1_scale`和`weight_level1_scale`）分别填入E8M0编码127和128，对应数值1和2。
- ACLNN的`xLevel0Scale`和`weightLevel0Scale`（PyTorch的`x_level0_scale`和`weight_level0_scale`）对前512个K元素均取1，对余下128个K元素均取2。`biasOptional`（PyTorch的`bias`）对两个专家分别取16和32。
- `out`的形状为`(32,128)`，按行检查每个元素。矩阵乘结果为`2 × (512 + 128 × 4) = 2048`，加上`biasOptional`（PyTorch的`bias`）后前16行为2064，后16行为2080。校验失败时程序返回非零状态。

## 构建并安装算子包

准备Ascend 950的CANN开发环境。构建前，将包含双级量化Blaze组件的配套`ops-tensor`源码放在`ops-transformer`同级目录，并在`ops-tensor`根目录运行`git submodule update --init include/tensor_api`。

在`ops-transformer`根目录运行以下命令。将安装路径替换为实际目录，并按环境填写CANN路径和安装包文件名。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --experimental --soc=ascend950 \
  --ops=dual_level_grouped_matmul --vendor_name=dual_level_gmm -j4
bash build_out/cann-ops-transformer-dual_level_gmm_linux-x86_64.run \
  --quiet --nox11 --install-path=/absolute/install/path
source /absolute/install/path/vendors/dual_level_gmm_transformer/bin/set_env.bash
```

## 运行ACLNN示例

在加载上述环境后，从`ops-transformer`根目录执行仓库的[标准示例命令](../../../../docs/zh/invocation/quick_op_invocation.md)。

```bash
bash build.sh --experimental --run_example dual_level_grouped_matmul eager cust \
  --example_name=dual_level_grouped_matmul_weight_nz --vendor_name=dual_level_gmm --soc=ascend950
```

程序使用设备0，在内存中构造张量，通过已安装算子包执行两段式ACLNN接口并同步Stream。

## 运行PyTorch示例

在同一环境安装与CANN配套的PyTorch、TorchNPU，以及编译Torch扩展所需的C++ 编译器和Ninja。从`ops-transformer`根目录执行以下命令。其中`dlgmm`为Python扩展的包名后缀。

```bash
TORCH_EXTENSION_EXPERIMENTAL=TRUE TORCH_EXTENSION_OPS=dual_level_grouped_matmul \
  TORCH_EXTENSION_VENDOR=dlgmm python3 -m pip install ./torch_extension --no-build-isolation
CANN_TRANSFORMER_PACKAGE=cann_ops_transformer_dlgmm \
  python3 experimental/gmm/dual_level_grouped_matmul/examples/test_torch_dual_level_grouped_matmul.py
```

首次在NPU上调用时，Torch扩展会编译C++ 适配层。`weight`转置、`out`为FP16、省略`bias`和`group_list_type=2`的场景见 [ST测试说明](../tests/README.md)。
