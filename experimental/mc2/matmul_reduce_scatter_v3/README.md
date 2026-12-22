# MatmulReduceScatterV3

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>       |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 接口功能：完成 MX 量化 `Matmul` 计算和 `ReduceScatter` 通信的融合，先计算后通信。融合算子内部实现计算和通信（基于ubmem 窗口 -- MTE window）流水并行。

- 计算公式：

    $$
    output_j=ReduceScatter\left(\sum_{i}\ \mathrm{dequant}(x1_i)\cdot\mathrm{dequant}(x2_i)\right)[j\cdot M/R : (j+1)\cdot M/R]
    $$

    - x1 指 Matmul 计算的左矩阵。
    - x2 指 Matmul 计算的右矩阵。
    - x1_scale / x2_scale 指对应矩阵的逐块缩放因子（每 32 个元素一组）。
    - M 为 x1 的行数（总行数），R 为 rank_size，N 为 x2 的列数。
    - 每个 rank 输出 `ReduceScatter` 后自身的行分片 `[M/R, N]`。

## 方案概览

- **融合语义**：各卡持有自己的左矩阵 `x1[M, K]`、右矩阵 `x2` 及对应 MX scale，先在本地完成 MX 量化矩阵乘，再对结果做 ReduceScatter；各 rank 输出自己负责的 `[M/R, N]` 行分片。**先计算后通信（compute-first）**。

  $$
  y_j = ReduceScatter\left(\sum_{i}\ \mathrm{dequant}(x1_i)\cdot\mathrm{dequant}(x2_i)\right)[j\cdot M/R : (j+1)\cdot M/R]
  $$

  scale 按 K 轴每 32 个元素一个 float8_e8m0fnu 值（group size = 32）；scale 张量尾维为 2，对应同一 64 元素组的前、后两个 32 元素组。

- **执行形态**：

  ```
  rank i（每卡）：
    x1[M,K] / x2[N,K]|[K,N]（本地）──▶ AIC: MX Matmul（L0C 结果 FP32）
                                          │ fixpipe（DualDst SplitM，M 对半）
                                          ▼
                           两个 AIV 核的 UB（FP32 槽）──cast──▶ y dtype(bfloat16/float16)
                                          │ AllToAll（UB → 各 peer 的 ubmem 窗口）
                                          ▼
                    SyncAll + status flag barrier ──▶ ReduceAdd（读各 peer 窗口本 rank 的 M/R 行）
                                          │ FP32 累加
                                          ▼
                                       y[M/R, N]
  ```

  1. Host 侧创建通信上下文（各 rank 内置 HCCL buffer 地址表）；
  2. AIC：`BlockMmad` 完成 MX 量化矩阵乘，L0C 结果经 fixpipe **直写两个 AIV 核的 UB**（不落本卡 GM）；
  3. AIV：把 UB 中的 FP32 结果 cast 到 y dtype 后 **AllToAll** 发送到各 peer 的 ubmem 窗口；
  4. AIV：全 V 核同步 + 卡间软同步 + 全 V 核同步后，各 rank 从 peer 窗口读取本 rank 的 `[M/R, N]` 行分片并 **ReduceAdd**（FP32 累加）写 y。

- **主要收益**：
  - 通信（AllToAll）被矩阵乘结果产出掩盖，无独立 ReduceScatter 算子；
  - 计算与通信粒度按 block 级细粒度切分，在 M 较小的场景下提升通算掩盖率；
  - L0C→UB 直通 + DualDst 按 M 对半分摊到 2 个 AIV 核，Matmul 输出结果无需落盘GM后再搬入核内，提升通信带宽利用率；
  - ReduceAdd 阶段以 FP32 累加，避免低精度输出 dtype 累加误差。

## 函数原型

### torch extension API

```python
def quant_matmul_reduce_scatter(
    x1: torch.Tensor,
    x2: torch.Tensor,
    group,
    *,
    bias: Optional[torch.Tensor] = None,
    x1_scale: Optional[torch.Tensor] = None,
    x2_scale: Optional[torch.Tensor] = None,
    group_sizes: Optional[List[int]] = None,
    x1_dtype: Optional[int] = None,
    x2_dtype: Optional[int] = None,
    x1_scale_dtype: Optional[int] = None,
    x2_scale_dtype: Optional[int] = None,
    y_dtype: Optional[int] = None,
    comm_mode: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
```

## 参数说明

> 函数原型中 `*` 之前的参数为位置参数，`*` 之后的参数为关键字参数。当前支持的输入组合为：x1、x2 使用 float8_e4m3fn，x2 使用 FRACTAL_NZ 格式，y 使用 bfloat16 或 float16。

### 参数列表

| 参数名 | 类型 | 必选 | 说明 | 数据类型 | 格式 / Shape |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `x1` | Tensor | 是 | Matmul 左矩阵（计算公式中的 x1），M 为总行数；M 须为 `rank_size` 的整数倍，不支持转置输入 | float8_e4m3fn | ND，`(M, K)`；M∈[1, 8192]，K∈[256, 10240] |
| `x2` | Tensor | 是 | Matmul 右矩阵（计算公式中的 x2），2D view 恒为 `(K, N)`；非转置 B 传经 `torch_npu.npu_format_cast` 处理的 `(K, N)`，转置 B 传经 `torch_npu.npu_format_cast` 处理的 `(N, K)` 再 `.t()`；另支持 4D FRACTAL_NZ storage view（直接调用兼容形态） | float8_e4m3fn | FRACTAL_NZ，2D view `(K, N)`；N∈[256, 10240]，K 与 x1 一致 |
| `group` | ProcessGroup | 是 | `torch.distributed` 通信组，用于获取 rank 信息、HCCL 通信名并创建 ubmem 通信上下文 | - | - |
| `bias` | Tensor | 否 | 暂不支持 bias，必须为 `None` | - | - |
| `x1_scale` | Tensor | 否（MX 量化场景必传） | x1 的 MX 量化缩放因子，接口声明为可选但 MX 路径必须传入 | float8_e8m0fnu | ND，`(M, ceil(K/64), 2)` |
| `x2_scale` | Tensor | 否（MX 量化场景必传） | x2 的 MX 量化缩放因子，接口声明为可选但 MX 路径必须传入；shape 随 x2 转置/非转置方向变化，转置时也可传入对应转置 view（勿物化） | float8_e8m0fnu | ND；转置：`(N, ceil(K/64), 2)`；非转置：`(ceil(K/64), N, 2)` |
| `group_sizes` | List[int] | 否 | 量化分组大小，顺序为 `[groupSizeM, groupSizeN, groupSizeK]`，长度 3，每个元素范围 [0, 65535]；传 `None`/`[]`/全 0 时按 x1/x2/scale 形状自动推导，字段为 0 时该维自动推导；最终必须收敛为 `[1, 1, 32]`；K 非 64 的整数倍时须显式传入 `[1, 1, 32]`（自动推导为整除语义） | int | - |
| `x1_dtype` | int | 否 | x1 数据类型枚举；当前仅支持 float8_e4m3fn；`None` 表示按 Tensor 自身 dtype | int | - |
| `x2_dtype` | int | 否 | x2 数据类型枚举；当前仅支持 float8_e4m3fn；`None` 表示按 Tensor 自身 dtype | int | - |
| `x1_scale_dtype` | int | 否 | x1_scale 数据类型枚举；当前仅支持 float8_e8m0fnu；`None` 表示按 Tensor 自身 dtype | int | - |
| `x2_scale_dtype` | int | 否 | x2_scale 数据类型枚举；当前仅支持 float8_e8m0fnu；`None` 表示按 Tensor 自身 dtype | int | - |
| `y_dtype` | int | 否 | 输出数据类型，可选 bfloat16（默认）或 float16；`None` 时默认 bfloat16 | int | - |
| `comm_mode` | str | 否 | 通信模式；当前仅支持 `"aiv"`；`None` 时按 `"aiv"` 处理 | str | - |

### 返回值说明

| 返回值 | 类型 | 说明 | 数据类型 | 格式 / Shape |
| :--- | :--- | :--- | :--- | :--- |
| `y` | Tensor | ReduceScatter 与 Matmul 融合计算的结果，各 rank 输出本卡负责的行分片 | 由 `y_dtype` 指定：bfloat16（默认）或 float16 | ND，`(M / rank_size, N)` |
| `amax_out` | Tensor | 暂不支持 | float32 | `(0,)` |

接口返回 `(y, amax_out)` 二元组；只使用结果时建议写成 `y, _ = quant_matmul_reduce_scatter(...)`。

## 约束说明

- 产品与通信引擎约束：
  - 仅 <term>Ascend 950PR&950DT系列产品</term>
- 参数说明中 shape 涉及的变量说明：
  - M 支持范围 [1, 8192] 且为卡数 rank_size 的整数倍，rank_size 支持 2、4、8。
  - K 支持范围 [256, 10240]。
  - N 支持范围 [256, 10240]。
- 性能优势区间：**M ≤ 512**。
- dtype 配对约束：
  - x1、x2 均仅支持 float8_e4m3fn（`torch.float8_e4m3fn`）。
  - x1_scale、x2_scale 固定为 float8_e8m0fnu（`torch.float8_e8m0fnu`）；MX 量化场景为必传。
  - y 支持 bfloat16 或 float16。
- format / 布局约束：
  - x1 恒为 ND，且不支持转置输入。
  - x2 仅支持 FRACTAL_NZ。
  - 2D 输入 x2 的 view shape 必须为 `(K, N)`，K 轴与 x1 一致；`(N, K)` 连续直传不支持。
  - x2 转置时，x2_scale 的 shape 为 `(N, ceil(K/64), 2)`；x2 不转置时，x2_scale 的 shape 为 `(ceil(K/64), N, 2)`。
- 通信模式约束：
  - comm_mode 当前仅支持 `"aiv"`。

## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| torch_extension | [quant_matmul_reduce_scatter.py](./torch_extension/quant_matmul_reduce_scatter.py) | Python 直调接口（含 x1_dtype/x2_dtype/y_dtype 等枚举），内部经 torch_extension csrc 调用算子。 |
| 测试脚本 | [matmul_reduce_scatter_v3_test.py](./test/matmul_reduce_scatter_v3_test.py) | 覆盖当前支持的组合：x1、x2 为 float8_e4m3fn，x2 为 FRACTAL_NZ，y 为 bfloat16 或 float16，支持转置/非转置，用于精度与性能测试。 |

## 编译与安装

以下命令均在仓库根目录执行。先激活已安装 `torch`、`torch_npu` 的 Python 环境，并加载 CANN 环境：

```bash
source "${CANN_HOME}/set_env.sh"
```

### 编译与安装 custom ops 包

```bash
# 1. 编译自定义算子包（experimental 算子需带 --experimental）
bash build.sh --pkg --experimental --soc=ascend950 --ops=matmul_reduce_scatter_v3

# 2. 安装算子包到默认 custom_transformer vendor 目录
bash build_out/cann-ops-transformer-custom_linux-x86_64.run --quiet

# 3. 激活自定义算子包环境（设置 ASCEND_CUSTOM_OPP_PATH 与 LD_LIBRARY_PATH）
source "${ASCEND_OPP_PATH}/vendors/custom_transformer/bin/set_env.bash"
```

- 编译产物为 `build_out/cann-ops-transformer-custom_linux-x86_64.run`，默认安装到 `${ASCEND_OPP_PATH}/vendors/custom_transformer`。
- 可通过 `--vendor_name=<name>` 自定义 vendor 名，通过 `--install-path=<path>` 指定隔离安装目录；指定 `--install-path` 后需 source `<path>/vendors/custom_transformer/bin/set_env.bash`。
- 仅修改 `torch_extension/` 或测试脚本时，不需要重新编译和安装自定义算子包。

### 编译与安装 torch extension whl 包

```bash
# 1. 编译 cann_ops_transformer_custom torch extension whl 包（需已安装 build、wheel）
bash build.sh --torch_extension_only --experimental --ops=matmul_reduce_scatter_v3

# 2. 安装 whl 包
python3 -m pip install --force-reinstall --no-deps build_out/cann_ops_transformer_custom-*.whl
```

- 编译产物为 `build_out/cann_ops_transformer_custom-1.0.0-py3-none-any.whl`，安装后的 Python 包名为 `cann_ops_transformer_custom`。
- 该 wheel 包含 Python 包装与 C++ 源码，首次调用算子时由 `OpBuilder` 通过 `torch.utils.cpp_extension.load` 进行 JIT 编译并缓存到 `~/.cache/torch_extensions`（依赖 gcc/g++、torch/torch_npu 头文件与 CANN include）；可通过 `MAX_JOBS` 限制编译并发度，通过 `TORCH_EXTENSIONS_DIR` 指定缓存目录。
- 修改 `torch_extension/csrc` 后需要重新编译安装 whl，并在下次调用前清理或等待 JIT 扩展重新编译。

## 测试与验证

### 测试脚本

| 文件 | 功能 |
| :--- | :--- |
| [matmul_reduce_scatter_v3_test.py](./test/matmul_reduce_scatter_v3_test.py) | 精度（precision）/ 性能（perf）测试脚本：多卡（torch.distributed）执行，CPU 侧生成量化数据与 golden 参考，覆盖当前支持的 dtype 和转置方向组合，输出精度比对或性能统计；内置 `DEFAULT_CASES` 用例表。 |
| [run_test.sh](./test/run_test.sh) | 一键入口：不带 dtype/format/orient 参数时，按当前支持的 4 组组合（x1、x2 均为 float8_e4m3fn，y 为 bfloat16/float16 × 转置/非转置，x2 固定 FRACTAL_NZ）批跑；其他参数原样透传给测试脚本。 |

### 使用示例

> 直接运行测试脚本前，请先 source CANN 环境并确认算子包与 `cann_ops_transformer_custom` 包已安装；`run_test.sh` 会额外设置算子 API 库路径和 `HCCL_BUFFSIZE`。

```bash
# 四卡精度（默认组合：x1、x2 均为 float8_e4m3fn，bfloat16 输出，FRACTAL_NZ 非转置）
python3 matmul_reduce_scatter_v3_test.py --mode precision --x2-format nz --world-size 4

# 指定内置用例（含边界回归用例）
python3 matmul_reduce_scatter_v3_test.py --mode precision --cases testcase1,trycase1 --world-size 4

# 自定义形状（--m 为每卡输出行数，输入 M = m * world-size）
python3 matmul_reduce_scatter_v3_test.py --mode precision --m 64 --k 2048 --n 3584 --world-size 4

# float16 输出、转置 B（x2 默认 float8_e4m3fn、FRACTAL_NZ）
python3 matmul_reduce_scatter_v3_test.py --mode precision --y-dtype fp16 --x2-orient trans --world-size 4

# 小 M 边界（每卡 2 行）
python3 matmul_reduce_scatter_v3_test.py --mode precision --m 2 --k 2048 --n 3584 --world-size 4

# 单用例性能（fused-only，不跑 baseline）
python3 matmul_reduce_scatter_v3_test.py --mode perf --m 56 --k 4096 --n 6144 --x2-format nz --world-size 4

# 查看内置用例
python3 matmul_reduce_scatter_v3_test.py --list-cases

# 性能模式 + 小算子对照（批量入口，自动补充运行环境）
bash run_test.sh --mode perf --world-size 8 --with-baseline
```
