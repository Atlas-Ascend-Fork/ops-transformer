# DualLevelGroupedMatmul 测试

## ST

ACLNN 和 Torch E2E 各有 11 条 ST，覆盖权重转置、FP16/BF16 输出、可选 bias、分组列表类型、`splitItem` 取值，以及空专家、尾块和两级 scale 分组边界。两条通路共用 `assets/dlgmm_reference.py` 的 CPU 参考实现，按 CSV 声明的阈值进行精度比对。

ACLNN 用例在 `tensor_view_strides` 中声明 TensorList 的嵌套 stride，在 `tensor_storage_shapes` 中声明底层存储。Torch E2E 用例通过 `attributes.ttk_view_strides` 指定权重和一级 scale 的视图步长。算子根据权重的实际 stride 识别转置。

加载 CANN 和已安装的算子包后，从 `ops-test-kit` 根目录运行。CPU 参考实现依赖 NumPy，BF16 需要 `ml_dtypes`。Torch E2E 需要 Torch、TorchNPU 和本算子的 Torch 扩展。使用带 vendor 后缀的扩展时，通过 `CANN_TRANSFORMER_PACKAGE` 指定包名，默认包名为 `cann_ops_transformer`。

```bash
OP=/absolute/ops-transformer/experimental/gmm/dual_level_grouped_matmul
python3 -m ttk aclnn -i "$OP/tests/st/arch35/ttk_aclnn_dual_level_grouped_matmul_weight_nz_basic_st.csv" \
  --plugin "$OP/tests/assets" --devices 0 --pc 1 --seed 20261116 -o aclnn_results.csv
python3 "$OP/tests/st/run_e2e.py" e2e -i "$OP/tests/st/arch35/ttk_e2e_dual_level_grouped_matmul_basic_st.csv" \
  --plugin "$OP/tests/assets" --devices 0 --pc 1 --seed 20261116 -o e2e_results.csv
```

## UT

Host/API UT 使用 `ut/op_host` 下与测试源码同名的 CSV，覆盖 tiling、shape/dtype 推导和 ACLNN 参数校验。从 `ops-transformer` 根目录运行：

```bash
bash build.sh --ophost --opapi -u --experimental --ops=dual_level_grouped_matmul
```

Torch UT 覆盖 Meta 形状推导、稀疏分组、scale 存储与布局，以及默认确定性。安装 Torch 扩展后运行：

```bash
python3 -m unittest discover -s "$OP/tests/torch" -v
```
