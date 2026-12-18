# Mega TTK 用例

所有套件统一使用 `torch.ops.cann_ops_transformer.mega_recurrent_kda`，直接执行正式 CSV。插件在测试进程中为该算子注册一个仅供 TTK 使用的重载，接收用例配置和显式 None，再调用安装包的默认算子并校验结果。

[English](README_en.md)

TTK 使用各架构的 CSV 清单。下表列出默认 [arch35](cases/arch35/) 的五份清单，各清单的用例 ID 互不重叠。

| 清单 | 条数 |
|---|---:|
| ttk_cases_interception.csv | 182 |
| ttk_cases_redline.csv | 7 |
| ttk_cases_generalization.csv | 398 |
| ttk_cases_stc.csv | 43 |
| ttk_cases_performance.csv | 202 |

设计配置保留 S ≤ 8。两个架构的五张表均使用 `cores=0`，按当前流可用的 AIC 和 AIV 自动取核。历史 ID 中的 C64 仅用于标识用例。arch35 在形状和核数满足条件时使用固定长度专用调度，其他情况走通用路径。
泛化清单沿用原「其他」清单的范围。H7168 性能清单使用 BSH，覆盖 S4/S8、TP4/8/16、
模型 batch 1～16 和 32，算子实际 B 为 TP × 模型 batch。
H4096 性能清单使用 TH、S6 和低秩 Gate，N64 对应 TP1，N16 对应 TP4，模型 batch 均为 1～50。实际 B = 模型 batch × TP，Token 数 = 实际 B × 6。低秩用例在原有 19 个张量槽后追加两级 Gate 权重，共 21 个槽。
性能采集需单独配置 profiling，清单校验与精度执行均不代表性能结果。

`testcase_name` 是唯一用例 ID。TTK 按 `tensor_view_shapes`、`tensor_storage_shapes` 和 `tensor_view_strides` 分配张量。插件通过 describe 返回表中声明的 `input_dtypes`。BSH 的 `cu_seqlens` 槽填 `None`。
各张量的 `tensor_formats` 明确标注 ND 或 FRACTAL_NZ，TTK 在上板前转换权重格式。
`input_data_ranges` 声明真实数值输入的允许上下界，输入钩子读取 `attributes.case_config.input_specs` 中的分布和参数生成输入，并校验范围。
`attributes.case_config` 保存该行的 seed、标量、PA 映射及设计信息，
其中 `aliases` 仅用于通过历史编号选择用例。用例形状变化时应同步更新张量声明和配置。
数值入口使用 TTK 按表分配的真实张量，输入钩子按配置填入原 seed 的数据并验证视图。
拦截、图捕获和数值用例共用输入插件。显式 None 直接保留；设备、别名等无法用静态列表示的条件在调用前构造。
PASS_NUMERIC 表示预期通过精度比较，PASS_CAPTURE 验证捕获及重放契约，
REJECT_ATOMIC 要求异常匹配且状态和记录保持不变。执行结果以日志为准。

## 接口覆盖

- BSH/TH 输出形状、可选 cu_seqlens（int32/int64）、正长度与分块边界，S4/S8 优化与变长分支。
- checkpoint、Conv 和三个 replay 池共用 PA 块数，各自支持独立的第 0 轴步长，并统一使用 `state_indices[b]` 寻址。
- replay shape 为 `[block_num,N,S,D]`。覆盖槽 0、末槽、稀疏映射、Conv 历史接受计数、未选块、PA 间隙和记录尾部。
- Mega 的 checkpoint 只读，Conv 与记录原位返回。
- FP32 U、FP16 K、FP32 decay；PA 块数量与记录容量边界；三种 Conv 权重形状。
- 张量 dtype/shape/连续性、ND/NZ、控制值、标量、别名、Parameter、可写梯度与图捕获契约。
- 旧 `max_batch` 仅出现在移除参数的拒绝用例中。

有限设计集覆盖代表值和边界，不穷举所有正长度、张量数值和地址排列。
无法合理分配的极大 token 总数等资源上限不作为已覆盖项。配置校验不等同于设备编译、STC 或精度通过。

### arch92 清单

进入 `tests/assets/cases/arch92` 选择 [arch92](cases/arch92/) 的 Mega-only 清单。共有 7 条红线、182 条拦截、45 条 STC、398 条泛化和 102 条性能形状。arch92 使用 AIC:AIV 1:1，根据当前流的 AIC/AIV 配额计算启动核数，等长 S4/S8 根据输入形状、卷积权重布局和核数配额选择执行路径。

## 执行

在已加载配套 CANN 环境并安装 TTK 的终端，从仓库根目录编译安装。以下使用默认 vendor `custom` 和默认安装位置。arch35 使用 `ascend950`，arch92 按实际设备将其替换为 `ascend960dt` 或 `ascend960pr`。使用自定义安装路径时加载该安装目录中 `vendors/custom_transformer/bin/set_env.bash`。

```bash
python3 -m pip install build
bash build.sh --pkg --experimental --soc=ascend950 --ops=mega_recurrent_kda -j4
bash build_out/cann-ops-transformer-custom_linux-$(uname -m).run --quiet
bash build.sh --torch_extension --experimental --ops=mega_recurrent_kda
python3 -m pip install --no-deps --force-reinstall build_out/cann_ops_transformer_custom-*.whl
```

```bash
# 在 tests/assets/cases/arch35 中执行
python3 -m ttk e2e -i ttk_cases_redline.csv --plugin ../.. -t Decode_MegaKDA_4_24_24_8_8_128_L0_01 -a /tmp/m_test.csv
python3 -m ttk e2e -i ttk_cases_redline.csv --plugin ../.. -t Decode_MegaKDA_4_24_24_8_8_128_L0_01

# 在 tests/assets/cases/arch92 中执行
python3 -m ttk e2e -i ttk_cases_redline.csv --plugin ../.. -t arch92-Decode_MegaKDA_4_24_24_8_8_128_L0_01 -a /tmp/m_test.csv
python3 -m ttk e2e -i ttk_cases_redline.csv --plugin ../.. -t arch92-Decode_MegaKDA_4_24_24_8_8_128_L0_01
```

省略 `-t` 执行全表。`-a` 追加结果，省略后 TTK 默认在当前目录生成结果表，勿提交结果文件。已配置 XPU 服务时复用已有端点，未配置时自动启动本地服务并在正常退出时清理。`--validate` 仅校验用例，不启动服务。

数值精度只保留三方：安装包的算子输出、`assets/impl/golden.py` 的 CPU FP32 golden、`assets/impl/npu_peer.py` 的 NPU `torch_npu` 小算子参考。
第三方服务必须配置 NPU 后端和可用设备；参考结果显式检查 NPU 设备，不允许 CPU 替代。
比较沿用 `cross_check/L2` 原有阈值，覆盖五个输出；FP32 累加、Fa/Fb 的 BF16 舍入和 replay 的原有 dtype 均保留。
算子不执行额外的补偿点积重算或 Conv/SiLU 残差修正。精度运行使用 `--seed 3 --warmup=false --task-prof=false`，不采集性能。
UT 入口保留在 `tests/ut/test_mega_recurrent_kda_ut.py`，按 CSV 的 `pytest_smoke` 标签选择全部原有用例，并复用 CPU FP32 golden。

```bash
python -B -m pytest -q experimental/attention/mega_recurrent_kda/tests/ut/test_mega_recurrent_kda_ut.py
```

执行子集时使用 `-t` 选择原始表中的唯一 ID。下列导出功能仅用于另行交付子清单，不是执行前置步骤：

```bash
python -B experimental/attention/mega_recurrent_kda/tests/assets/impl/inputs.py --suite interception --output /tmp/mega_kda_interception.csv
python -B experimental/attention/mega_recurrent_kda/tests/assets/impl/inputs.py --ids I-015 F-012 --output /tmp/mega_kda_selected.csv
```

`--ids` 能解析旧编号，导出其对应唯一新 ID。独立导出工具默认使用 `arch35`，导出 arch92 子集时设置 `KDA_ARCH=arch92`。
建议把日志、结果、输入清单、dump 和导出子集写到仓库外。

## CSV 输入范围与存储

CSV 同时声明数值范围和分布参数，输入辅助代码读取这些配置。`clipped_normal` 表示先按 `mean/std` 生成正态样本，再限制到 `low/high`；它不是均匀分布，也不是重新抽样的截断正态。

| 输入 | 标准差 | 允许范围 |
|---|---:|---|
| hidden_states、投影权重、Conv 权重和 Conv 状态 | 0.02 | [-0.25, 0.25] |
| checkpoint_state | 0.002 | [-0.03125, 0.03125] |
| output_norm_weight | 0.2 | [-2, 2] |
| A_log、dt_bias | 0.1 | [-1, 1] |

零输入用例使用各自声明的常量范围；replay 三池按 `records_fill` 填充，索引和接受长度由该行显式配置确定。TH 的 cu_seqlens 由 lengths 的前缀和构造。

例如 PERF-S4-TP4-MB01 的三池逻辑形状均为 `[6,24,4,128]`，storage 分别为 `[12,24,4,128]`、`[18,24,4,128]` 和 `[24,24,4,128]`。第0轴步长分别跨2、3、4个连续槽位。CPU 和 NPU 都分配声明的完整 backing，再建立非连续逻辑视图；未选块、块间空隙及最后一个逻辑块之后的 backing 尾部均纳入状态保护。

TTK 根据每条用例的 `case_config` 选择 CPU FP32 和 torch_npu 参考计算的架构。原始 arch35 用例省略 `architecture` 字段，arch92 用例显式指定 `arch92`。XPU 服务无需设置 `KDA_ARCH`。两份参考均独立计算，不读取算子输出或中间值。Fa 使用完整 K 归约，不使用四段部分和合并或精度补偿。

- arch35 保留原有对齐路径：QKV/Fa/Fb/Beta 的输出 tile、padding、BF16 转换及显式 Conv/激活步骤与其调度对应。这些 NPU 投影 tile 使用1 AIC/2 AIV的完整 K mm，其他小算子使用当前流可用配额。
- arch92 对齐实际入口统一使用的变长阶段：所有投影使用128×128输出 tile，全局 M 维补齐到128，Beta 的输出列也按128补齐；各 tile 完整累加 K 维后才执行该阶段的存储类型转换。NPU 参考每个 tile 使用1 AIC/1 AIV。
- arch92 的 Vector 步骤对齐两组 Conv 乘加及显式 SiLU/门控、两个64元素半段的归约、归约前的 Q 缩放、`decay*K` 后的状态点积与状态更新乘加，以及输出 RMSNorm 的计算顺序。输出门控和输出投影同样按全局 M tile 计算，不按每条序列重新起一个矩阵乘。

上述串行参考只用于精度比较，不作为并行性能基线。CPU 与 NPU 仍各自执行浮点归约和超越函数；步骤对齐不保证逐位一致，不能替代对应架构上的实际精度验证。

数值行的上下界以 `input_data_ranges` 为唯一来源，`input_specs` 保存分布参数。输入插件从 TTK 的 input_ranges 读取范围，确保输入钩子实际消费同一份声明。

## 显式 None 拦截

I-182～I-200 在对应张量槽中直接写 None，覆盖 18 个必选张量和 TH 的 cu_seqlens。I-021/I-022 保持缺参语义。仅当实际调用算子、异常类型及消息匹配且保护区域未被修改时，拦截用例才通过。
