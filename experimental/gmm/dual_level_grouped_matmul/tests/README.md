# DualLevelGroupedMatmul测试

## 精度

`assets/dlgmm_reference.py`为共享CPU reference；ACLNN和E2E适配器分别处理TensorList、NZ allocation和Torch打包数据。Kernel适配模块供两者复用，不再单独交付重复Kernel ST。

数值顺序：每32个K元素应用`perTokenScaleOptional`和`scaleOptional`（PyTorch的`x_level1_scale`和`weight_level1_scale`），在每个512 K段内以FP32累加。每段结果乘以`xLevel0Scale`和`weightLevel0Scale`（PyTorch的`x_level0_scale`和`weight_level0_scale`）后跨段累加。最后加入`biasOptional`（PyTorch的`bias`），并按`out`的类型转换为FP16或BF16。比较使用CSV中的isclose阈值，不放宽容差。

ACLNN和Torch E2E各有11条ST，两条通路使用不同的shape。每条通路独立覆盖`weight`转置与非转置、`out`为FP16或BF16、传入或省略`biasOptional`（PyTorch的`bias`） 的全部组合，以及三种分组列表类型（ACLNN使用`groupListType`，PyTorch使用`group_list_type`），以及两种拆分配置取值（ACLNN使用`splitItem`，PyTorch使用`split_item`）。用例还覆盖单行输入、多基本块、空专家、M/N/K尾块，以及`xLevel0Scale`、`weightLevel0Scale`、`perTokenScaleOptional`和`scaleOptional`的分组切换（PyTorch分别对应`x_level0_scale`、`weight_level0_scale`、`x_level1_scale`和`weight_level1_scale`）。Torch E2E同时覆盖`torch.int8`和`torch.uint8`打包输入。

加载CANN、已安装算子vendor和Torch扩展后，在ops-test-kit根目录运行：

```bash
OP=/absolute/ops-transformer/experimental/gmm/dual_level_grouped_matmul
python3 -m ttk aclnn -i "$OP/tests/st/arch35/ttk_aclnn_dual_level_grouped_matmul_weight_nz_basic_st.csv" \
  --plugin "$OP/tests/assets" --devices 0 --pc 1 --seed 20261116 -o aclnn_results.csv
python3 "$OP/tests/st/run_e2e.py" e2e -i "$OP/tests/st/arch35/ttk_e2e_dual_level_grouped_matmul_basic_st.csv" \
  --plugin "$OP/tests/assets" --devices 0 --pc 1 --seed 20261116 -o e2e_results.csv
```

vendor Torch包通过`CANN_TRANSFORMER_PACKAGE`指定；标准包默认为cann_ops_transformer。TTK须支持TensorList的嵌套stride。CPU reference依赖NumPy，BF16需要ml_dtypes，E2E需要Torch/TorchNPU。

E2E预处理显式将四维`weight_level1_scale`转成实际ND存储，再对调第1轴和第2轴（从0开始编号）；不能仅凭CSV的ND标签或逻辑连续性判断设备格式。

## 核心UT

Host/API UT采用CSV批量驱动：用例全部定义在测试文件旁的同名CSV中（表头键值列，新增用例只需追加行，无需改动测试代码）。tiling校验tilingKey与tilingData字段，infershape按`case_type=shape/dtype_only`分别覆盖shape推导与dtype推导，op_api按行调用生产checker校验null/offset/stride/storage及属性非法路径。通过仓库build.sh的`--ophost --opapi -u --experimental --ops=dual_level_grouped_matmul`运行：

- `ut/op_host/test_dual_level_grouped_matmul_tiling.csv`（tiling用例）
- `ut/op_host/test_dual_level_grouped_matmul_infershape.csv`（shape/dtype用例）
- `ut/op_host/op_api/test_aclnn_dual_level_grouped_matmul_weight_nz.csv`（checker用例）

`ut/generate_ut_csv.py`可按几何规则重新生成上述三张表（NZ存储、level0/level1分组数等均由M/K/E/N推导）；手工改CSV或改脚本后重跑均可。

Torch测试覆盖Meta返回值`out`的形状推导、`group_list_type=2`，以及设备侧的`x_level0_scale`、`weight_level0_scale`、`x_level1_scale`和`weight_level1_scale`的形状、存储dtype、底层存储中的起始位置、ND/NZ格式和默认确定性。在安装该扩展的环境运行：

```bash
python3 -m unittest discover -s "$OP/tests/torch" -v
```
