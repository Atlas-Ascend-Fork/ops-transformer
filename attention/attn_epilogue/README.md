# AttnEpilogue

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :------: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：Ascend 950PR/950DT（ARCH 3510）上的本地 attention 输出投影，将 inverse RoPE、两次 MXFP8 激活量化和两级 Matmul 融合为一个设备 kernel。实现位于 [attn_epilogue.py](op_dsl/attn_epilogue.py)，不包含通信或 AllReduce。

- 计算公式：

    记 $A$ 为完成 inverse RoPE 的 BF16 激活，$Q_{32}(\cdot)$ 为沿 K 轴每 32 个元素一个 E8M0 scale 的 MXFP8 量化，$W_{oA,g}$、$W_{oB}$ 为两级权重，则：

    $$
    A = \operatorname{BF16}\left(\operatorname{inverse\_rope}(x)\right)
    $$

    $$
    Y_g = \operatorname{BF16}\left(\operatorname{MXMatmul}\left(Q_{32}(A_g), W_{oA,g}^{T}\right)\right)
    $$

    $$
    out = \operatorname{BF16}\left(\operatorname{MXMatmul}\left(Q_{32}\left(\operatorname{concat}_{g}(Y_g)\right), W_{oB}^{T}\right)\right)
    $$

    inverse RoPE 仅处理每个 head 的最后 64 维，前 448 维保持原值；尾部按相邻元素配对，在 FP32 中计算 `even' = even * cos + odd * sin`、`odd' = odd * cos - even * sin`，再舍入为 BF16。sin/cos 表按 `[s0,s0,s1,s1,...]` 重复。NG 表示本算子处理的本地分组数，算子只计算这些分组的输出投影，不执行跨卡通信或结果聚合。

    支持任意 $T \ge 1$，受设备内存限制。普通执行返回BF16 `[T,5120]`输出，它是按完整tile对齐的内部输出缓冲的切片（`out[:T]`），不是独立的T行存储。

- 实现说明：

    MM1 在 FP32 中累加，并在 QuantY 前先舍入为 BF16。FP32 tile 通过 Fixpipe 直接交付配对 AIV，省去 BF16 中间 Y 的 GM 缓冲。内部只保留 Aq、A-scale、Yq、Y-scale 四个字节工作区。

    实现使用DSL 0.8的显式layout、RingBuffer和copy_options，并显式开启MX Matmul。编译产物和tiling按(t, ng, layout, m, block_num)缓存一次，后续调用直接复用。Fixpipe按完整tile的两个半帧交付AIV，每个AIV独立裁剪有效行；空分片仍消费接收槽，完成所有权交接，但不写入GM。尾块不依赖按T或平台枚举的配置。

    MM2 经 Fixpipe 按完整 `(base_m, base_n)` tile 写出 `out`，因此输出缓冲和四个工作区的行数按 `ceil(T/base_m)*base_m` 对齐；T 为 base_m 整数倍时与 16 行对齐一致，额外开销不足一个 tile。

    M/N/K tiling 根据 T、矩阵维度、当前 stream 核配额及 ARCH 3510 的 L0/L1/UB 容量推导，没有按 T 或设备名称列举配置。MM1 的 N 分块对齐完整 MX scale 字节对；满足生产者覆盖条件时，QuantA 和 MM1 按 K slab 流水。Cube 缓冲复用和 QuantY → MM2 的数据/scale 就绪依赖保留显式同步。

    编译缓存命中后直接复用 handle，不再重复计算 tiling。普通执行的工作区按设备、stream、T、NG 和行 pad 缓存，图捕获使用图内存池；跨 stream 的依赖由调用方建立。首次调用包含编译开销，应先预热。当前提供前向实现，不提供反向。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 待投影的 attention 输出激活，shape 为 `[T,NG*8,512]`。inverse RoPE 仅作用于每个 head 的后 64 维。 | BFLOAT16 | ND |
| woa | 输入 | 第一级 WoA 权重，ND 逻辑 shape 为 `[NG,1024,4096]`，NZ 逻辑 shape 为 `[NG,4096,1024]`。 | FLOAT8_E4M3FN | ND、私有NZ |
| wob | 输入 | 第二级 WoB 权重，ND 逻辑 shape 为 `[5120,NG*1024]`，NZ 逻辑 shape 为 `[NG*1024,5120]`。 | FLOAT8_E4M3FN | ND、私有NZ |
| descale_woa | 输入 | 第一级权重MX scale，始终为ND；ND权重时为`[NG,1024,64,2]`，NZ权重时为`[NG,64,1024,2]`。轴序必须与对应权重的布局一致，详见[约束说明](#约束说明)。 | FLOAT8_E8M0FNU | ND |
| descale_wob | 输入 | 第二级权重MX scale，始终为ND；ND权重时为`[5120,NG*16,2]`，NZ权重时为`[NG*16,5120,2]`。轴序必须与对应权重的布局一致，详见[约束说明](#约束说明)。 | FLOAT8_E8M0FNU | ND |
| rope_sin | 输入 | inverse RoPE 的 sin 表，shape 为 `[T,64]`，按 `[s0,s0,s1,s1,...]` 重复。 | FLOAT32 | ND |
| rope_cos | 输入 | inverse RoPE 的 cos 表，shape 为 `[T,64]`，按 `[c0,c0,c1,c1,...]` 重复。 | FLOAT32 | ND |
| out | 输出 | 输出投影结果，shape 为 `[T,5120]`。 | BFLOAT16 | ND |

每组含 8 个 head，固定 `F=4096`、`O_LORA=1024`、`DIM=5120`。三种分组场景如下：

| 场景 | 输入 x | 第二级 K |
| :--- | :--- | ---: |
| NG=8 | `[T,64,512]` | 8192 |
| NG=2 | `[T,16,512]` | 2048 |
| NG=1 | `[T,8,512]` | 1024 |

## 约束说明

- `T >= 1`，`NG` 仅支持 1、2、8，`x` 的 shape 必须为 `[T,NG*8,512]`。
- `T` 不是 `base_m` 整数倍时，输出缓冲和工作区按完整 Cube tile 对齐，多占不足一个 tile 的行（最多 255 行）；返回值仍为 `[T,5120]`。
- 所有输入须连续、位于同一 NPU，并符合参数表中的 shape、dtype；两级权重可以分别选择 ND/NZ，scale 始终为 ND。
- NZ 指通过 `torch_npu.npu_format_cast(weight_kn,29)` 生成的私有张量，保留逻辑 `(K,N)` 轴；不是显式增加打包维度的普通 ND 张量。
- 入口校验三类内容：激活的有效维度，权重与scale的dtype、秩、shape，以及按权重逻辑轴识别的ND或NZ布局（规则见[入口校验](#入口校验)）。
- 入口不逐项检查device、stride、连续性和私有格式；`x`、`woa`、`wob`的dtype、stride和格式由kernel侧的参数校验拦截，非法输入会抛错。
- scale在入口之后按uint8字节重解释，入口和kernel都不检查其字节内容。
- 若从 uint8 文件加载 scale，使用 `.view(torch.float8_e8m0fnu)` 恢复位模式，不能做数值转换。
- `x`须为有限值且不能过大。`|x|`过大时两级Matmul的结果会超出BF16表示范围，`x`接近BF16最大值时inverse RoPE的中间结果还会溢出；这些情况下输出为未定义行为，不保证正确性，且输出可能是有限值或全0而不是NaN/Inf，不能依赖NaN/Inf检查来发现。实测权重在`[-2, 2]`、scale为1时，`|x| <= 1e34`与原生链路逐bit一致，`|x| = 1e35`起出现偏差。
- 当前提供前向实现，不提供反向。

### 入口校验

入口在每次调用时校验权重与scale的dtype、维数，以及按权重布局确定的完整shape，只比较张量元数据，不逐元素扫描、不做设备同步。这几项必须显式校验，因为错误输入与合法输入在位宽或numel上无法区分：

| 输入 | 校验项 | 被拦截的静默错读 |
| :--- | :--- | :--- |
| woa | 必须为FLOAT8_E4M3FN、3维，shape为`[NG,1024,4096]`(ND)或`[NG,4096,1024]`(NZ) | 2维的`[1024,4096]`(NG=1)能通过ND的numel view |
| wob | 必须为FLOAT8_E4M3FN、2维，shape为`[5120,NG*1024]`(ND)或`[NG*1024,5120]`(NZ) | 维数/布局不符 |
| descale_woa | 必须为FLOAT8_E8M0FNU、4维，ND权重时为`[NG,1024,64,2]`，NZ权重时为`[NG,64,1024,2]` | dtype=bool/int8与E8M0同为1字节，会被`.view(uint8)`静默接受；NZ轴序的scale配ND权重时shape相同、字节顺序不同 |
| descale_wob | 必须为FLOAT8_E8M0FNU、3维，ND权重时为`[5120,NG*16,2]`，NZ权重时为`[NG*16,5120,2]` | 同上 |

dtype不符抛`TypeError`，维数或shape不符抛`ValueError`，错误信息带参数名与期望/实际shape。ND与NZ两种轴序的scale numel相同，只做`.view`不会报错。若绕过本接口直接调用kernel实现，kernel会按错误的字节序读取scale且不会拒绝，可能触发507018（aicpu abnormal）或core dump。Meta与PrivateUse1共用同一校验函数，因此`torch.compile`追踪阶段同样会拒绝这些输入。

```python
# 合法：NZ权重配NZ轴序的scale；非法：NZ权重配ND轴序的scale
sa_kn = sa_nd.view(torch.uint8).cpu().permute(0, 2, 1, 3).contiguous().npu().view(torch.float8_e8m0fnu)
attn_epilogue(x, wa_nz, wb_nz, sa_kn, sb_kn, sin, cos)          # 通过
attn_epilogue(x, wa_nz, wb_nz, sa_nd, sb_kn, sin, cos)          # ValueError: descale_woa must be ...
```

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| PyTorch API | - | 通过[torchapi_attn_epilogue.md](docs/torchapi_attn_epilogue.md)接口调用AttnEpilogue算子，支持单算子与`torch.compile`（`npugraph_ex`）图模式，含完整接口原型、参数、返回值与调用示例。 |
| DSL直接调用 | [torch_extension/attn_epilogue.py](torch_extension/attn_epilogue.py) | 不安装Torch扩展包时，按 [test_attn_epilogue_dsl.py](tests/pytest/test_attn_epilogue_dsl.py)中`_torch_extension_module()`的方式按路径加载仓内适配器，得到`attn_epilogue`入口。[op_dsl/attn_epilogue.py](op_dsl/attn_epilogue.py)中的`AttnEpilogueKernel`是kernel实现，需要调用方准备scratch buffer，不提供可直接调用的Python函数。 |

### ND 权重预转换为私有 NZ

转换只在初始化时执行，不能放进被测 forward。按字节转换可避免部分 CANN 版本对 FP8/E8M0 设备转置的限制，且不会改变量化值。

```python
import torch
import torch_npu


def weight_to_nz(weight):
    """Preserve quantized bytes while converting logical (N,K) to private NZ (K,N)."""
    kn = weight.view(torch.uint8).cpu().transpose(-2, -1).contiguous()
    return torch_npu.npu_format_cast(kn.npu().view(torch.float8_e4m3fn), 29)


wa_nz = weight_to_nz(wa_nd)
wb_nz = weight_to_nz(wb_nd)
sa_kn = sa_nd.view(torch.uint8).cpu().permute(0, 2, 1, 3).contiguous().npu()
sb_kn = sb_nd.view(torch.uint8).cpu().permute(1, 0, 2).contiguous().npu()
out = attn_epilogue(x, wa_nz, wb_nz,
    sa_kn.view(torch.float8_e8m0fnu), sb_kn.view(torch.float8_e8m0fnu), sin, cos)
```

### 图模式调用

支持`torch.npu.NPUGraph`，也支持`torch.compile`的`npugraph_ex`后端。入口`attn_epilogue`经`torch.ops.cann_ops_transformer.attn_epilogue`分发，可以直接写在被编译的`forward`中，`torch.compile`将其作为自定义算子处理。模型中建议将量化权重及scale注册为固定的buffer，保留其私有NZ存储：

下面的示例共用同一组输入，构造方式与单算子模式相同：

```python
import torch
import torch_npu
from cann_ops_transformer.ops import attn_epilogue

# 构造激活、两级量化权重和inverse RoPE表
torch.npu.set_device(0)
device = torch.device("npu:0")
t, ng = 72, 8

x = (torch.randn(t, ng * 8, 512, device=device) * 0.3).bfloat16()
wa = (torch.randn(ng, 1024, 4096, device=device) * 0.3).bfloat16()
wb = (torch.randn(5120, ng * 1024, device=device) * 0.2).bfloat16()
woa, descale_woa = torch_npu.npu_dynamic_mx_quant(
    wa.reshape(-1, 4096), dst_type=292
)
wob, descale_wob = torch_npu.npu_dynamic_mx_quant(wb, dst_type=292)
e8 = torch.float8_e8m0fnu
woa = woa.reshape(ng, 1024, 4096)
descale_woa = descale_woa.view(e8).reshape(ng, 1024, 64, 2)
descale_wob = descale_wob.view(e8)
angles = torch.outer(
    torch.arange(t).float() + 3,
    10000.0 ** (-torch.arange(0, 64, 2).float() / 64),
)
rope_sin = angles.sin().repeat_interleave(2, -1).to(device)
rope_cos = angles.cos().repeat_interleave(2, -1).to(device)

```

把量化权重及scale注册为固定的buffer，保留其私有NZ存储：

```python
class Projection(torch.nn.Module):
    """Keep quantized weights as fixed graph parameters."""

    def __init__(self, woa, wob, sa, sb):
        """Retain the initialized NPU tensors without converting their formats."""
        super().__init__()
        for name, value in zip(("woa", "wob", "sa", "sb"), (woa, wob, sa, sb)):
            self.register_buffer(name, value)

    def forward(self, x, sin, cos):
        """Project the current activations with the fixed quantized weights."""
        return attn_epilogue(x, self.woa, self.wob, self.sa, self.sb, sin, cos)


model = torch.compile(
    Projection(woa, wob, descale_woa, descale_wob).eval(),
    backend="npugraph_ex", fullgraph=True, dynamic=False,
)
out = model(x, rope_sin, rope_cos)
```

同一模型跨 T 使用时可设 `dynamic=True`；已验证 T=3、7、16、17 之间的切换。图回放的输出缓冲遵循后端的静态复用语义；跨回放保留结果时，先用 `out.clone()` 保存。

若直接编译七参数函数，并把私有 NZ 权重作为调用实参，使用后端的 `clone_input=False`：

```python
compiled_op = torch.compile(
    attn_epilogue, backend="npugraph_ex", fullgraph=True, dynamic=False,
    options={"clone_input": False},
)
out = compiled_op(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos)
```

此时使用固定输入缓冲区更新数据，保持 NZ 权重的存储地址不变；替换权重存储后重新建图。当前 torch_npu 后端默认克隆用户输入时可能把私有 NZ 转为 ND，随后尝试不支持的 FP8 私有格式复制。该过程位于算子外部；上述 buffer 参数方式和禁用输入克隆方式均已验证。ND 实参可使用后端默认配置。算子不修改全局格式开关，也不在 forward 中重新打包权重。

### 测试

仓内测试为[test_attn_epilogue_dsl.py](tests/pytest/test_attn_epilogue_dsl.py)：15个NPU精度用例覆盖三种NG、ND/NZ与混合布局、小尾块、大T（T=257~6953）下的MM2 M尾块、NPUGraph和一个npugraph_ex回归；另有host侧的输出行pad检查（MM2 Fixpipe整tile写出不越界，含tiling扫描）和2个Meta用例。入口校验另由[test_attn_epilogue_validation.py](tests/pytest/test_attn_epilogue_validation.py)覆盖：只用元数据、不依赖NPU，拒绝用例包括bool/int8 scale、2维权重、ND权重配NZ轴序scale，并包含ND/NZ/混合布局的放行用例。不包含性能采集、大T精度扫描、外部`cann_ops_*`依赖或全量编译任务，不修改公共CI配置。

```bash
# 使用仓库公共 marker 选择 CPU / NPU 阶段。
python3 -m pytest -q attention/attn_epilogue/tests/pytest -m 'not npu'
ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
  python3 -m pytest -q attention/attn_epilogue/tests/pytest -m npu
```

TTK E2E用例位于[tests/assets](tests/assets)：`spec.py`注册`torch.ops.cann_ops_transformer.attn_epilogue`，golden为上板执行的原生五算子链路，共18条用例，覆盖T=1/17/257、NG=1/2/8和ND/NZ。

```bash
python3 -m ttk e2e -i attention/attn_epilogue/tests/assets/testcase/attn_epilogue_stc.csv \
    --plugin attention/attn_epilogue/tests/assets
```

运行前需安装ops-test-kit的e2e依赖和`en-dtypes`（TTK生成`float8_e8m0`类型的scale时需要）。

要求匹配的 CANN、torch_npu 及 DSL 0.8.0；NZ 路径使用 `TensorSpec(storage_format="nz")`。本次 0.8.0 适配在 950DT 上验证，使用 CANN 9.3.0、torch 2.12.0+cpu、torch_npu 2.12.0.post2。950PR 的历史验证记录使用 DSL 0.7.1。完整精度、压力、性能和原始 profiling 由仓外开发验证脚本维护，线上 CI 不收集这些脚本。

## 参考资源

- [PyTorch API 文档（中文）](docs/torchapi_attn_epilogue.md)
- [PyTorch API Document (English)](docs/torchapi_attn_epilogue_en.md)
- [算子单元测试](tests/pytest/test_attn_epilogue_dsl.py)

## 性能对比（DSL 0.8.0）

2026-11-02 在 Ascend950DT 上完成 16 个代表点复测，使用包含片上容量约束修正的实现、CANN 9.3.0、DSL 0.8.0、torch 2.12.0+cpu、torch_npu 2.12.0.post2，设备为 32 AIC / 64 AIV、128 MiB L2。本次为 16 个代表点复测，未重新执行 576 点全量扫描。

表中耗时为设备 kernel 时长中位数，单位为微秒；原生链路取五个 kernel 的时长之和。

| 场景 | 权重布局 | T | 原生链路（µs） | 融合算子（µs） | 加速比 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| NG=8 | ND | 1 | 48.178 | 29.924 | 1.610× |
| NG=8 | ND | 72 | 56.465 | 41.449 | 1.362× |
| NG=8 | ND | 128 | 66.463 | 49.918 | 1.331× |
| NG=8 | ND | 256 | 87.355 | 73.464 | 1.189× |
| NG=8 | NZ | 1 | 45.078 | 28.239 | 1.596× |
| NG=8 | NZ | 72 | 55.338 | 40.445 | 1.368× |
| NG=8 | NZ | 128 | 63.409 | 49.397 | 1.284× |
| NG=8 | NZ | 256 | 96.873 | 73.363 | 1.320× |
| NG=2 | ND | 1 | 35.511 | 19.578 | 1.814× |
| NG=2 | ND | 16 | 37.096 | 21.400 | 1.733× |
| NG=2 | NZ | 1 | 29.942 | 18.431 | 1.625× |
| NG=2 | NZ | 16 | 31.898 | 21.635 | 1.474× |
| NG=1 | ND | 1 | 30.793 | 14.036 | 2.194× |
| NG=1 | ND | 16 | 34.368 | 17.791 | 1.932× |
| NG=1 | NZ | 1 | 26.480 | 13.266 | 1.996× |
| NG=1 | NZ | 16 | 30.030 | 16.925 | 1.774× |

原生五 kernel 链路与融合单 kernel 使用相同输入、相同 ND/NZ 权重，交错进行图回放；每点每侧 48 个样本，调用前在同流读取 256 MiB 缓冲区进行软件 L2 驱逐。计时排除驱逐、编译、输入恢复和主机调度；加速比为原生中位数 / 融合中位数。该口径不表示端到端请求时延。16 点全部获得收益，加速比为 1.189–2.194×，普通执行及每点 16 个图捕获输出均与原生参考逐位一致。
