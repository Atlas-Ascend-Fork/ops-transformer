# QuantFlashMla：三方 cross_check 比对

FP8 / HiFP8 全量化主算子会在 softmax 与 PV 之间量化 P，高精度 CPU bench 不模拟这些量化舍入。三方对比同时评估主算子和量化参考相对 bench 的误差，避免仅凭与高精度真值的差异判断量化实现。

三方比对以一份高精度 CPU golden 为共同基准，判据是"NPU 相对基准的误差 /
XPU 参考相对基准的误差"，即 NPU 的误差不超过 XPU 参考噪声的若干倍。

| 角色 | 来源 | TTK 参数位 |
| --- | --- | --- |
| target | 被测 quant_flash_mla 算子输出 | `output` |
| bench | `--golden-mode promote` 的 CPU golden（fp32 输出） | `golden`（共同基准） |
| third_party | XPU（原生精度、不升档的**分段量化** golden） | `third_party` |

## 调用链

```text
customize_inputs → inputs.generate_qfmla_inputs()   固定种子生成算子输入
        │
        ├─ 算子执行                     → outputs = [atten(bf16), lse(fp32)?]
        │
golden  → impl/golden.cpu_qfmla()     → CPU 参考，按 TTK golden_mode 决定是否升档
        │
xpu     → spec._xpu_reference()       → 远端 xpu_server 调用分段量化 golden
        │                             （CPU 固定块或 NPU metadata 分段，原生精度不升档）
        │
compare → spec.compare()
             ├─ --compare cross_check：返回 None，由框架原生 CrossCheckComparison 三方比对
             └─ 默认两方：impl/compare.compare() 按 CSV 精度阈值逐输出判定
```

`spec.third_party = {"torch": _xpu_reference}` 声明 XPU 参考实现（函数体内
懒加载 `impl/golden.py`，避免主进程提前拉起 torch_npu）；远端执行时 spec 文件
与 `impl/` 目录由 TTK 同步到 xpu_server。

third_party 使用量化参考，为三方误差比值提供独立于高精度 bench 的量化误差基准。它可以选择 CPU 固定块或 NPU 小算子实现；升档 bench 不随该后端配置改变。

## XPU 参考后端

默认使用 CPU 固定 256 列量化参考；可选择 NPU 小算子参考。两种后端均用于 third-party，CPU 升档 bench 仍独立计算，普通两方不因该配置切换为三方。

支持 `quant_mode=0`（HiFP8）和 `quant_mode=1`（FP8 E4M3FN）。小算子参考使用实际 TTK 输入，在 XPU server 可访问的 NPU 上生成 metadata，读取 m_base、s2_base 和分段边界。QK、PV 使用 `torch_npu.npu_quant_matmul`，Exp 在 NPU 执行；其余 online softmax 和 FD 合并复用 CPU 分段数值代码。它是混合参考，不保证与融合 kernel 逐位一致。

### 在 CSV 中选择

在 CSV 的 `attributes` 中设置：

```python
'xpu_reference_backend': 'npu_smallop'
```

设置为 `'cpu'` 可显式使用 CPU 固定块参考。

### 通过环境变量选择

可在 XPU server 所在终端设置：

```bash
export QFMLA_XPU_REFERENCE_BACKEND=npu_smallop
python3 -m ttk.remote.server.xpu_server --port 9100
```

这样 CSV 无需增加后端属性。优先级为 CSV attributes 显式 `xpu_reference_backend` > XPU server 的 `QFMLA_XPU_REFERENCE_BACKEND` > 默认 `cpu`。允许值为 `cpu`、`npu_smallop`，忽略字符串首尾空格及大小写；空环境变量视为未配置，其他非法值明确报错。

仅在 XPU 第三方参考入口解析该配置。CPU 升档 bench、普通两方不读取该环境变量，不会因为设置它而改变计算方式。CSV 显式设为 `cpu` 时，可以覆盖环境变量中的 `npu_smallop`。

日志示例：

```text
[XPU_REFERENCE] backend=npu_smallop source=environment
```

修改环境变量后需重启 XPU server；客户端上的环境变量不会自动传给另一台服务器。要恢复默认，在服务器终端 `unset QFMLA_XPU_REFERENCE_BACKEND` 并重启，同时移除 CSV 的显式后端配置。离线回放已保存的 XPU 输出时，此开关不会重新计算或替换已有文件，切换参考实现应重新生成对应产物。

### 数值计算与设备要求

- Q/K/V 都来自真实输入恢复后的 FP8 数值。
- FP8 小算子使用 group32 的单位 E8M0 scale，字节 127 表示 1，取得未反量化的 FP32 乘积。
- HiFP8 输入按原有 codec 解码进入共享分段引擎，矩阵乘法前将已可表示的 HiFP8 数值编码为 uint8，通过 `x1_dtype/x2_dtype=torch_npu.hifloat8` 和单位 FP32 scale 计算。不会把 HiFP8 转成 E4M3。HiFP8 的 P 仍按原有 `hif8_cast_p` 量化，不乘/除 448。
- Q 的 per-token-head descale、K/V 共享 per-tensor descale 不重复缩放；按主算子顺序先以 FP32 计算 `(q_descale * softmax_scale) * k_descale`，再乘 QK。CPU 固定块量化参考也采用相同顺序，FP64 bench 保持高精度计算。
- 分母使用 P 量化前的指数和，PV 使用 `P * 448` 转 FP8 的结果；输出保留原有 `/448` 和 V descale。
- 临时矩阵将 M/K 向 64、N 向 32 补零，仅为了小算子操作数对齐，返回前裁掉补齐部分；不会改写 CSV tensor 或有效序列长度。
- 小算子路径的 Exp 在 NPU 执行，避免 CPU Exp 的微小舍入差异在 P 转 FP8/HiFP8 时跨过量化边界；CPU 参考缺省仍使用 CPU Exp。其余 softmax、mask、LSE、FD 合并复用现有分段数值代码。零 KV 和无有效行遵循原有初始化语义。
- 小算子结果与 CPU matmul 存在实际累加差异，不保证与融合 kernel 逐位一致，也没有修改比较阈值来保证通过。

metadata 由 XPU server 所在设备生成，主算子的 metadata 由执行主算子的目标设备生成。二者可以在同一机器运行；若分开运行，应核对设备能力、有效核数、输入参数和分段。核数及分段变化可能改变 P 的量化误差，不承诺已保存 reference 在不同设备上逐位相同。

选择 NPU 小算子时，XPU server 必须安装匹配的 torch_npu 和算子包并能访问 NPU。纯 CPU 环境只能使用 CPU 后端。环境变量须在启动 server 前设置，修改后重启；回放已保存的 XPU 文件不会因配置变化而重新计算。

## 生成与回放

### 0. 约定

| 名称 | 取值 |
|------|------|
| ASSETS | `ops-transformer/attention/quant_flash_mla/tests/assets` |
| RUN | `qfmla_run/`（工作目录，保存生成和回放产物） |
| XPU 端口 | `127.0.0.1:9100` |

`--plugin` 传的是 **ASSETS 目录**（内含 `spec.py`），不是 .py 文件。

### 1. 环境准备（每个新终端都要做）

在两个终端中，先激活已安装 TTK 和 PyTorch 扩展的 Python 环境，并进入 `ops-transformer` 的上一级目录。将 `CANN_INSTALL_DIR` 设为本机 CANN 安装目录，将 `QFMLA_OPP_DIR` 设为已安装的 QFMLA 自定义算子包的 vendor 目录，然后执行：

```bash
source "${CANN_INSTALL_DIR}/set_env.sh"
export ASCEND_CUSTOM_OPP_PATH="${QFMLA_OPP_DIR}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

ASSETS="$PWD/ops-transformer/attention/quant_flash_mla/tests/assets"
RUN="$PWD/qfmla_run"
mkdir -p "$RUN"
```

### 2. 终端 A：启动 XPU 三方服务（常驻，不要退出）

```bash
python3 -m ttk.remote.server.xpu_server --port 9100
```

校验：

```bash
ss -lntp | grep 9100      # 应看到 LISTEN 127.0.0.1:9100
```

说明：XPU 是 TTK 的第三方参考执行端。默认在 CPU 运行固定块参考；选择 `npu_smallop` 时会访问该服务所在环境的 NPU。使用该后端时，在上述启动命令之前执行 `export QFMLA_XPU_REFERENCE_BACKEND=npu_smallop`，或在 CSV 中显式指定。

### 3. 配置文件

`$RUN/ttk_remote_demo.yaml`：

```yaml
remote:
  endpoints:
    - host: 127.0.0.1
      port: 9100
```

若使用 TTK 包内的 `default.yaml`，需要确认 `remote.endpoints` 已启用且端口与 server 一致；默认注释的端点不会建立三方连接。
`--config` 会与 `default.yaml` 做深合并，所以这份最小 yaml 等价于「默认配置 + 三方端点」。

### 4. 生成用例 CSV

```bash
cd "$ASSETS/../pytest"
python3 pytest_paramset_to_csv.py --paramset qfmla_paramset_func_rdv \
  --output "$RUN/qfmla_func_rdv_dyn.csv"
```

输入配置需与算子接口一致：

- 动态 metadata 可用 `(-1, -1)` 占位，由插件在主算子调用前生成；使用显式 metadata 时，应确认内容有效并选择相应预处理策略，不能仅分配 shape 后使用随机内容。
- TND 的实际 `cu_seqlens_q` 表示物理偏移，`seqused_q` 表示有效长度；二者需满足接口约束。参考从真实输入恢复数据，不要求用有效长度前缀和替代合法的物理 padding。
- BSND/BNSD 使用对应四维 Q 物理布局；有效长度与可选长度输入按接口文档配置。

### 5. 终端 B：生成阶段（input + 升档 golden + XPU 一次产出）

```bash
cd "$RUN"
ttk e2e -i qfmla_func_rdv_dyn.csv -o fp8_xpu_gen.csv \
  --plugin "$ASSETS" \
  --config "$RUN/ttk_remote_demo.yaml" \
  --compare cross_check --no-prof --golden-mode Promote \
  --dump in,golden,xpu --dump-format bin \
  --manual-data-dirs "$RUN/manual_fp8"
```

`--no-prof` 下，`--manual-data-dirs` 是生成数据的保存目录；回放时去掉 `--no-prof`，该参数改为读取目录。建议一次保存 in、golden、xpu，避免分轮随机生成导致输入不一致。切换后端应使用新的产物目录。

只跑某个用例可加 `-t "用例名"`，或 `--ti=0`（从 0 开始的用例索引，不是设备号）。

成功后每个 case 目录下的文件：

| 文件 | 含义 |
|------|------|
| `input_0..8_*.bin` | 9 个静态输入 |
| `input_9_none.bin` | 动态 metadata（0 字节，由 preprocess 现场生成） |
| `golden_0_float32_*.bin` | 升档 CPU golden（FP32，三方真值） |
| `golden_1_*.bin` | LSE golden，LSE 关闭时为 0 字节 |
| `xpu_torch_0_bfloat16_*.bin` | XPU 分段参考主输出（按 bf16 落盘） |
| `xpu_torch_1_*.bin` | XPU 分段参考 LSE |

### 6. 终端 B：回放阶段（跑 NPU 并做三方比对）

```bash
cd "$RUN"
ttk e2e -i qfmla_func_rdv_dyn.csv -o fp8_cross.csv \
  --plugin "$ASSETS" \
  --manual-data-dirs "$RUN/manual_fp8" \
  --compare cross_check
```

注意：**回放时去掉 `--no-prof`**。该开关会把流程切换为生成保存方向；它本身可以与 `--manual-data-dirs` 组合，但不会执行本节需要的主算子比较。

### 7. 看结果

- `precision_status`：整体判定 PASS / FAIL
- `precision_metrics`：每个输出的 `standard` / `level` / `config` / `result` / `pass`
- `xpu_metrics`：三方数据来源（应为 `manual_xpu_binaries` / PASS）

判定档位为 **L2**（在 `spec.py` 的 `tolerance` 里显式声明；TTK 代码默认是 L1）：

```
mare_ratio <= 2.0, mere_ratio <= 1.2, rmse_ratio <= 1.2
```

## 判定方法

走框架 `CrossCheckComparison`，逐输出通道处理（atten bf16 + lse fp32）：

1. 三方统一升精度，形状必须一致；
2. 大值域 `|bench| >= small_value`：
   - `mare = max|target-bench| / max|third-bench|`
   - `mere = mean|target-bench| / mean|third-bench|`
   - `rmse = sqrt(mean((target-bench)^2)) / sqrt(mean((third-bench)^2))`
3. 小值域 `|bench| < small_value`：统计 `|x-bench| > small_value_atol` 的点数，
   `count_target / count_third <= small_value_ratio`；
4. NaN/Inf 走框架内置的三方一致性判定；
5. 除法分母保护、分子分母下限由 TTK 内部实现。

## 阈值

标准 `cross_check`、等级 **L2**、`mare/mere/rmse = 2.0/1.2/1.2`（在
`spec.py` 的 `tolerance` 中以 `"level": "L2"` 声明）：

| 输出 dtype | small_value | small_value_atol | small_value_ratio |
| --- | --- | --- | --- |
| float16 | `2^-10` | `2^-16` | 2 |
| bfloat16 | `2^-10` | `2^-16` | 2 |
| float32（lse） | `2^-14` | `2^-30` | 2 |

默认两方比较仍走 `impl/compare.py` 的 CSV 阈值，不受 `level` 影响。
