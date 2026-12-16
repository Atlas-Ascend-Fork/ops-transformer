# FlashMla TTK精度测试

在NPU客户端准备CANN、匹配的Python、PyTorch和torch_npu，并安装与待测
ops-transformer代码对应的算子包。先确认`python -c 'import cann_ops_transformer'`
和`python -m ttk e2e --help`可用。客户端和worker使用相同版本的TTK。
本适配验证使用ops-test-kit `001e22911f5d6057563cf8df123f7428737279ce`，
三方依赖该版本的E2E golden插件Promote支持。NPU测试环境为Ascend950DT、
CANN 9.3.0、Python 3.10、PyTorch 2.7.1和torch_npu 2.7.1.post11。
GPU worker另需CUDA、SM90a设备和以下源码版本的DeepSeek FlashMLA。

```bash
git clone --recurse-submodules https://github.com/deepseek-ai/FlashMLA.git
git -C FlashMLA checkout ba89a3466e9470ad08ab39738d4e7bb66989e1e7
git -C FlashMLA submodule update --init --recursive
python -m pip install --no-build-isolation ./FlashMLA
```

GPU参考调用该版本的`get_mla_metadata()`和`flash_mla_with_kvcache` dense
decode，支持FP16/BF16，输入Q布局为BSND、BNSD或TND，输出可恢复为输入布局
或TND对应的NTD。PA_BBND、PA_BNBD和PA_NZ的KV按64 token重分页，实际序列
长度和有效token保持原样。GPU可比较无掩码（mode 0）和右对齐因果（mode 3），
以及分别与两者等价的mode 4窗口`(-1,-1)`、`(-1,0)`。其它窗口组合及
非空sink不进入GPU比较。GPU仅重排原生输出，关闭LSE时不比较该输出。

mode 4的窗口参数为`(win_left, win_right)`，以每行右对齐位置为中心。
`(-1,-1)`两侧都不限，等价于mode 0。`(-1,0)`左侧不限，右侧截至对齐位置，
等价于mode 3。两种情况仍需提供mode 4的标准压缩掩码。

GPU支持各序列长度不同的紧凑TND输入。提供`seqused_q`时，每个值必须等于
对应的`cu_seqlens_q`相邻差值，BSND/BNSD则必须等于Q的S维长度。
若存在未使用的物理Q行，GPU三方会报不支持，因为原生接口不返回这些行的结果。
这类用例可单独使用CPU worker。

## 运行

从ops-transformer根目录运行。冒烟表前16条覆盖FP16/BF16、变长TND到NTD、
PA_BBND/PA_NZ、mode 0/3和LSE开关。末尾4条增加逐头sink，供CPU worker
三方及两方比较。coverage表覆盖更多布局、窗口和stride，metadata_viewshape
表用于参数行为检查。三个表由`gen_cases.py`生成。

```bash
assets=attention/flash_mla/tests/assets
cases="$assets/testcase/flash_mla_e2e_smoke.csv"
python -m ttk e2e -i "$cases" --plugin "$assets" --backend npu --seed 42 \
  --compare close -o flash_mla_close.csv
python -m ttk e2e -i "$cases" --plugin "$assets" --backend npu --seed 42 \
  --compare close --eager=false --aclgraph -o flash_mla_aclgraph.csv
```

两方将NPU输出与CPU混合精度golden比较，`close`使用CSV的attention和
LSE容差。动态metadata在H2D后由`inputs.py`的`npu_preprocess`生成。Eager与TTK通用
ACLGraph路径都在执行前回填同名动态槽，关闭LSE时只比较attention。
客户端与worker均使用完整的`spec.py`和`impl/`目录结构，三方入口在
`impl/third_party.py`。

三方由TTK原生L2判定，比较NPU与worker输出各自相对CPU FP32 golden的误差。
`--compare cross_check`让TTK将golden的浮点输入升精度。CPU worker直接运行
两方混合精度golden，无GPU时也能跑CPU三方。
在对应worker启动下列一条命令，本机运行时可使用`127.0.0.1`，结束时按Ctrl+C。

```bash
# CPU
python -m ttk.remote.server.xpu_server --devices cpu --port 9090
# GPU，跨机运行时替换为worker上客户端可达的监听地址
WORKER_BIND=127.0.0.1
python -m ttk.remote.server.xpu_server --devices 0 --bind "$WORKER_BIND" --port 9090
```

将`ttk-worker.yaml`的`host`指向所选worker，`hardware`填`cpu`或`gpu`。

```yaml
remote:
  endpoints:
    - host: 127.0.0.1
      port: 9090
      providers: [torch]
      hardware: cpu
```

```bash
# CPU worker，全表
python -m ttk e2e -i "$cases" --plugin "$assets" --backend npu --seed 42 \
  --compare cross_check --config ttk-worker.yaml \
  --provider torch -o flash_mla_cpu_cross_check.csv
# GPU worker，仅选择无sink的16条
python -m ttk e2e -i "$cases" --plugin "$assets" --backend npu --seed 42 \
  --compare cross_check --config ttk-worker.yaml \
  --provider torch --ti=0-15 -o flash_mla_gpu_cross_check.csv
```
