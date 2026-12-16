# GroupedMatmul HiFloat8 精度测试

在 `tests/st/arch35` 目录下执行以下命令。ACLNN 和 Torch 用例共用
HiFloat8 精度比较规则，每个输出元素与 CPU 参考值的误差最多为 1 ULP。
比较器按解码后的数值排序。

```sh
python3 -m ttk aclnn -i ttk_aclnn_grouped_matmul_basic_st.csv \
  -t gmm_hif8_y_aclnn_tail,gmm_hif8_y_aclnn_empty,gmm_hif8_y_aclnn_longk,gmm_hif8_y_aclnn_tail_ncl_weight,gmm_hif8_y_aclnn_transposed_weight \
  --plugin ./hifloat8/gmm_hifloat8_ulp.py
python3 -m ttk e2e -i ttk_e2e_grouped_matmul_basic_st.csv \
  -t gmm_hif8_y_e2e_tail,gmm_hif8_y_e2e_empty,gmm_hif8_y_e2e_longk,gmm_hif8_y_e2e_transposed_weight \
  --plugin ./hifloat8/gmm_hifloat8_ulp.py
```
