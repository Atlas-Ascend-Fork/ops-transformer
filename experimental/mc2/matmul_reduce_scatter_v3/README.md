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

  scale 按 K 轴每 32 个元素一个 e8m0 值（group size = 32）；scale 张量尾维为 2，对应同一 64 元素组的前、后两个 32 元素组。

- **执行形态**：

  ```
  rank i（每卡）：
    x1[M,K] / x2[N,K]|[K,N]（本地）──▶ AIC: MX Matmul（L0C 结果 FP32）
                                          │ fixpipe（DualDst SplitM，M 对半）
                                          ▼
                           两个 AIV 核的 UB（FP32 槽）──cast──▶ y dtype(bf16/fp16)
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

## 约束说明

- 产品与通信引擎约束：
  - 仅 <term>Ascend 950PR&950DT系列产品</term>
- 参数说明中 shape 涉及的变量说明：
  - m 支持范围 [1, 8192] 且为卡数 rank_size 的整数倍，rank_size 支持 2、4、8。
  - k 支持范围 [256, 10240]。
  - n 支持范围 [256, 10240]。
- 性能优势区间：**total m ≤ 512**。
- dtype 配对约束：
  - x1，x2 均仅支持 e4m3。
  - x1_scale / x2_scale 固定为 e8m0；MX 量化场景为必传。
  - y 支持 bf16 / fp16。
- format / 布局约束：
  - x1 恒为 ND，且不支持转置输入。
  - x2 仅支持 FRACTAL_NZ。
  - 2D 输入 x2 的 viewshape 必须为（k，n），k 轴与 x1 一致；（n，k）连续直传不支持。
  - x2 转置时，x2_scale 的 shape 为（n，ceil(k/64)，2）；x2 不转置时，x2_scale 的 shape 为（ceil(k/64)，n，2）。
- 通信模式约束：
  - comm_mode 当前仅支持 "aiv"。

## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| torch_extension | [quant_matmul_reduce_scatter.py](./torch_extension/quant_matmul_reduce_scatter.py) | Python 直调接口（含 x1_dtype/x2_dtype/y_dtype 等枚举），内部经 torch_extension csrc 调用算子。 |
| 测试脚本 | [matmul_reduce_scatter_v3_test.py](./test/matmul_reduce_scatter_v3_test.py) | 覆盖当前支持的组合：x1 e4m3、x2 e4m3 + FRACTAL_NZ、y bf16/fp16、转置/非转置，用于精度与性能测试。 |

## 测试与验证

### 测试脚本

| 文件 | 功能 |
| :--- | :--- |
| [matmul_reduce_scatter_v3_test.py](./test/matmul_reduce_scatter_v3_test.py) | 精度（precision）/ 性能（perf）测试脚本：多卡（torch.distributed）执行，CPU 侧生成量化数据与 golden 参考，覆盖当前支持的 dtype 和转置方向组合，输出精度比对或性能统计；内置 `DEFAULT_CASES` 用例表。 |
| [run_test.sh](./test/run_test.sh) | 一键入口：不带 dtype/format/orient 参数时，按当前支持的 4 组组合（e4m3 × bf16/fp16 × 转置/非转置，x2 固定 e4m3 + NZ）批跑；其他参数原样透传给测试脚本。 |

### 使用示例

> 直接运行测试脚本前，请先 source CANN 环境并确认算子包与 torch_extension_custom 包已安装；`run_test.sh` 会额外设置算子 API 库路径和 `HCCL_BUFFSIZE`。

```bash
# 四卡精度（默认组合：e4m3 × e4m3，bf16，NZ 非转置）
python3 matmul_reduce_scatter_v3_test.py --mode precision --x2-format nz --world-size 4

# 指定内置用例（含边界回归用例）
python3 matmul_reduce_scatter_v3_test.py --mode precision --cases testcase1,trycase1 --world-size 4

# 自定义形状（--m 为每卡输出行数，输入 M = m * world-size）
python3 matmul_reduce_scatter_v3_test.py --mode precision --m 64 --k 2048 --n 3584 --world-size 4

# fp16 输出、转置 B
python3 matmul_reduce_scatter_v3_test.py --mode precision --x2-dtype e4m3 --y-dtype fp16 --x2-orient trans --world-size 4

# 小 M 边界（每卡 2 行）
python3 matmul_reduce_scatter_v3_test.py --mode precision --m 2 --k 2048 --n 3584 --world-size 4

# 单用例性能（fused-only，不跑 baseline）
python3 matmul_reduce_scatter_v3_test.py --mode perf --m 56 --k 4096 --n 6144 --x2-format nz --world-size 4

# 查看内置用例
python3 matmul_reduce_scatter_v3_test.py --list-cases

# 性能模式 + 小算子对照（批量入口，自动补充运行环境）
bash run_test.sh --mode perf --world-size 8 --with-baseline
```
