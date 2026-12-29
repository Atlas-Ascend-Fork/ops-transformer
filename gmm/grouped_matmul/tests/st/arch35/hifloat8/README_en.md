# GroupedMatmul HiFloat8 precision

Run these cases from the `tests/st/arch35` directory with the HiFloat8 TestSpec.
The ACLNN and Torch runs use the same comparison policy. Every output element
must be within one adjacent HiFloat8 value of the CPU reference. The comparator
orders decoded values because the byte encodings are not numerically ordered.

TTK skips underscore-prefixed files during recursive directory discovery.
Regular GMM runs use the standard comparator. To run the HiFloat8 ULP check,
pass the file explicitly with `--plugin` and select the HiFloat8 output cases with `-t`.

```sh
python3 -m ttk aclnn -i ttk_aclnn_grouped_matmul_basic_st.csv \
  -t gmm_hif8_y_aclnn_tail,gmm_hif8_y_aclnn_empty,gmm_hif8_y_aclnn_longk,gmm_hif8_y_aclnn_tail_ncl_weight,gmm_hif8_y_aclnn_transposed_weight \
  --plugin ./hifloat8/_gmm_hifloat8_ulp.py
python3 -m ttk e2e -i ttk_e2e_grouped_matmul_basic_st.csv \
  -t gmm_hif8_y_e2e_tail,gmm_hif8_y_e2e_empty,gmm_hif8_y_e2e_longk,gmm_hif8_y_e2e_transposed_weight \
  --plugin ./hifloat8/_gmm_hifloat8_ulp.py
```
