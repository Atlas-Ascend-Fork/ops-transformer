# flash_gdn_grad × TTK

[English](README_en.md) · [算子说明](../../README.md)

## 1. 文件与入口

从仓库根目录运行以下命令。Host UT检查参数拦截和调用约定，TTK在设备上检查数值，Torch UT单独覆盖安装包入口与图重放。

| 文件 | 条目数 | 覆盖范围 |
| --- | --- | --- |
| [`flash_gdn_grad_stc.csv`](cases/flash_gdn_grad_stc.csv) | 112 | 74条保存模式，38条重算模式，覆盖三种布局、融合开关、空序列和尾块。 |
| [`flash_gdn_grad_exception.csv`](cases/flash_gdn_grad_exception.csv) | 307 | 260条启用TTK，另47条由Host UT直接调用Python接口。 |
| [`flash_gdn_grad_perf_profiling.csv`](cases/flash_gdn_grad_perf_profiling.csv) | 30 | 15组规格。原编号为保存模式，带 `-RECOMPUTE` 后缀为重算模式。 |

| 实现文件 | 职责 |
| --- | --- |
| [`flash_gdn_grad_ttk.py`](impl/flash_gdn_grad_ttk.py) | 准备前向数据和缓存，Eager入口 `npu` 调用 `flash_gdn_grad_npu`。 |
| [`flash_gdn_grad_ttk_spec.py`](impl/flash_gdn_grad_ttk_spec.py) | 注册 `FlashGdnGradTestSpec`、判据和框架图入口 `FlashGdnGradAclGraph`。 |
| [`flash_gdn_grad_ttk_golden.py`](impl/flash_gdn_grad_ttk_golden.py) | FP64逐token递推和autograd反向，以及分块参考计算。 |
| [`flash_gdn_grad_ttk_fla.py`](impl/flash_gdn_grad_ttk_fla.py) | `third_party` 提供独立对比结果，默认走CPU分块模拟。 |

## 2. 输入、输出与缓存

CSV按 `_TENSOR_NAMES` 排列23个张量槽。新增用例时保持 `tensor_view_shapes`、`tensor_dtypes` 和输入范围的顺序一致。未提供的张量保留 `None` 槽。CSV中 `testcase_name` 必须跨文件唯一，测试插件按名称读取 `remark` 中的构造信息。

```text
q, k, v, g, beta, do, Akk, metadata, dht, Aqk, initial_state,
chunk_states, w, u, v_new, g_cumsum, q_rstd, k_rstd,
beta_sigmoid, A_log, dt_bias, cu_seqlens, seqused
```

- `_prepare_inputs` 只填充已分配的槽。测试插件可构造 `Akk`，实际调用算子时两种模式都须传入 `Akk`。
- `disable_recompute=False` 时，`Aqk, chunk_states, w, u, v_new, g_cumsum` 必须均为 `None`。`True` 时必须提供全部六项。归一化与激活所需的辅助缓存由各自开关决定。
- `strategy` 是测试适配器兼容字段，未透传给公开反向接口。切换保存和重算不能指定调度模板。
- 输出依次为 `dq, dk, dv, dh0, dg, dbeta, dA, dBias`。先核对可选输出是否应为 `None`，再按名称定位误差。

### 异常用例

`is_enabled` 控制TTK批跑。`test_exception_csv_host_contract` 还读取标记为 `direct_public_call` 的行，覆盖CSV反序列化或Torch分派可能改变的参数类型。`_npu_preprocess` 为异常用例安装监测，保留原异常。核对 `GDNG_PUBLIC_EXCEPTION` 中的类型、消息和 `main_backward_launches`，拦截成功时主反向下发次数为0。

## 3. Golden、peer与判据

FP64 Golden用有效token的输出和终态构造标量损失并求导。默认CPU peer模拟分块反向的BF16舍入和FP32累加。`FlashGdnGradTestSpec.tolerance` 对BF16、FP32输出均使用 `cross_check` 的L2级别。保留插件判据，避免传入 `--compare` 覆盖配置。日志的最大绝对误差和差异样本用于定位，最终以TTK各输出的判定为准。

## 4. 环境准备

加载CANN环境并激活装有PyTorch、torch_npu、CANNBot DSL和ops-test-kit的Python环境。图模式和Torch接口测试还需要与源码匹配的扩展包。构建说明见 [PyTorch扩展](../../../../torch_extension/README.md)。

```bash
bash build.sh --torch_extension --ops=flash_gdn_grad --vendor_name=custom
python3 -m pip install --no-deps --force-reinstall build_out/cann_ops_transformer_custom-*.whl
```

下面使用Bash。将 `TTK_CONFIG` 改成已配置peer服务的TTK配置文件。若从源码使用TTK，将ops-test-kit根目录加入 `PYTHONPATH`。默认peer后端为CPU，配置中的torch peer环境需与之对应。

```bash
export ASSETS="$PWD/attention/flash_gdn_grad/tests/assets"
export TTK_CONFIG=/path/to/ttk.conf.yaml
export DEVICE=0
export RESULTS="$PWD/gdng_results"
mkdir -p "$RESULTS"

gdng_e2e() {
    python3 -m ttk e2e --plugin "$ASSETS/impl" --config "$TTK_CONFIG" \
        --devices "$DEVICE" --pc 1 --proc-timeout 3000 "$@"
}
```

## 5. 运行测试

### 单条验证与全量STC

在同一个Bash会话中执行。第一条命令只跑一个用例，第二条跑全部启用的STC。

```bash
gdng_e2e -i "$ASSETS/cases/flash_gdn_grad_stc.csv" \
    -t gdn_stc_001_b100_saved_bsnd_boundary0 --run 1 --task-prof=false \
    -o "$RESULTS/smoke.csv"

gdng_e2e -i "$ASSETS/cases/flash_gdn_grad_stc.csv" \
    --run 1 --task-prof=false -o "$RESULTS/stc.csv"
```

### ACL Graph

追加 `--aclgraph` 启用框架图路径。模块在图外准备metadata和预热，在图内调用注册的Torch反向算子。检查结果中的图模式精度列，避免只查看Eager结果。

```bash
gdng_e2e -i "$ASSETS/cases/flash_gdn_grad_stc.csv" \
    --aclgraph --run 1 --task-prof=false -o "$RESULTS/stc_graph.csv"
```

### 性能用例

用 `-t` 对同一规格的保存和重算模式做对照。去掉整个 `-t` 选项可跑全部30条。

```bash
gdng_e2e -i "$ASSETS/cases/flash_gdn_grad_perf_profiling.csv" \
    -t GDN-GRAD-PERF-012,GDN-GRAD-PERF-012-RECOMPUTE \
    --run 10 --task-prof=true -o "$RESULTS/perf_012.csv"
```

### Host与Torch单元测试

第一条命令运行 [Host UT](../ut/test_flash_gdn_grad_ut.py) 并打印行覆盖率和函数覆盖率，需要 `pytest` 和 `coverage`。第二条运行 [Torch UT](../ut/test_torch_extension.py) 中需要NPU的安装包和图重放用例。

```bash
python3 attention/flash_gdn_grad/tests/ut/test_flash_gdn_grad_ut.py
python3 -m pytest -q attention/flash_gdn_grad/tests/ut/test_torch_extension.py \
    -k 'installed_package_end_to_end or npugraph_ex_backward'
```

## 6. 结果解读与排障

| 现象 | 检查项 |
| --- | --- |
| 找不到测试入口 | 确认 `--plugin` 指向整个 `impl` 目录，CSV的 `api_name` 为 `flash_gdn_grad_ttk.npu`。 |
| BNSD形状错误 | 检查do是否为BSND，g和beta是否为BSN。 |
| TND调度不匹配 | 检查首末边界、总token数和metadata是否来自同一输入。改变边界后重新生成metadata。 |
| 缺少三方结果 | 核对peer服务及 `GDN_GRAD_CROSS_CHECK_BACKEND`。默认 `cpu`，显式选择 `fla` 需要匹配的设备和FLA环境。 |
| 图模式无精度结果 | 先看图编译和预热日志，确认已安装扩展，metadata在图外生成且捕获时未被替换。 |
