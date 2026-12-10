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
  - m 为卡数 rank_size 的整数倍，rank_size 支持 2、4、8。
  - k 支持范围 [256, 10240]。
  - n 支持范围 [256, 10240]。
  - total m 支持范围 [1, 8192]（整除 rank_size 后即 per-rank m ≥ 1）。
- 性能优势区间：**total m ≤ 512**。
- dtype 配对约束：
  - x1 支持 e4m3 / e5m2，x2 仅支持 e4m3。
  - x1_scale / x2_scale 固定为 e8m0；MX 量化场景为必传。
  - y 支持 bf16 / fp16。
- format / 布局约束：
  - x1 恒为 ND，且不支持转置输入。
  - x2 仅支持 FRACTAL_NZ。
  - 2D 输入 x2 的 viewshape 必须为（k，n），k 轴与 x1 一致；（n，k）连续直传不支持。
  - x2/x2Scale 支持转置/不转置输入：x2 转置以（n，k）物理存储的转置视图表达（非连续 Tensor），转置与否按 x2 2D 逻辑 view 的 stride 布局判定（方阵 k==n 无歧义）；4D FRACTAL_NZ storage view 按分形维度推断方向，k==n 时由 x2Scale 方向消歧；x2Scale 在 x2 转置场景可传连续 Tensor 或转置视图。
  - x2 的两种组合均合法：ZN（FRACTAL_NZ + 转置）/ NZ（FRACTAL_NZ + 非转置）。

## 详细设计

### 4.1 总体数据流

1. **Host**
   - 根据 `group` 取得 HCCL comm，创建/复用 ubmem 通信上下文；
   - 按 (dtype, format, transpose) 推断 N 并分配 `y[M/R, N]`；
   - 进入 tiling，最后启动 kernel。
2. **AIC**
   - `BlockMmad` 完成 MX 量化矩阵乘，L0C 结果为 FP32；
   - fixpipe 把 L0C 按 M 对半**直写两个 AIV 核的 UB FP32 槽**；
   - 每 tile 完成后通过CV核间同步通知对应 AIV；下一 tile fixpipe 前等 AIV 的Cast运算结束后反向同步通知。
3. **AIV**
   - 通过CV核间同步，等本 tile 数据就绪 → cast FP32→y dtype → CV核间反向同步通知Cube → AllToAll 到各 peer 窗口；
   - 全部 tile 发送完成后全V核同步 + 卡间软同步 + 全V核同步 → ReduceAdd：从各 peer 窗口读本 rank 行分片并使用 FP32 累加、把最终的sum结果 cast 回 y。

### 4.2 ubmem 通信窗口

- **上下文**：`CommUbmemContext` 由 HCCL 建链生成，包含 `rankId`、`rankSize`、`commBufferAddrs[rankSize]`用户传入 group 通信域名称避免重复建链。
- **每个 rank 内置 buffer 的布局**（host/kernel 同源常量）：
  - 状态区： `[0, APACE_MTE_STATE_WIN_SIZE)`（1MB）；
  - 数据区：各 peer 的 AllToAll 落点按 `dstRank * APACE_EP_RANK_OFFSET_STEP`（1024B）步进错开。
- **数据/元数据分离**：kernel 侧数据区地址 = `commBufferAddrs[dstRank] + APACE_MTE_STATE_WIN_SIZE + dstRank * APACE_EP_RANK_OFFSET_STEP`，不覆盖 status / 元数据区。

### 4.3 分核策略

- 核配比 **AIC:AIV = 1:2**；
- **DualDst SplitM**：一个 AIC 核的Matmul计算结果 L0C 结果按 M 对半交给两个 AIV 核并行 cast/发送至 peer 窗口；
- AIV 侧 ReduceAdd 按 `tpRankM = M/rankSize` 行在全部 AIV 上 `SplitToCore` 均分，**多核并行归约**（避免单核归约写竞争）。

### 4.4 通算流水与同步

- **AIC 核与 AIV 核之间的 INTRA 同步**（两条 flag 通道：fwd=0、ack=1；第二个 AIV 核的域 = id+16）：
  - **fwd（正向，AIC→AIV，flag 0）**：一个 tile 的 L0C 结果经 fixpipe 写进 AIV 的 UB FP32 槽后，AIC 发 fwd，表示“本 tile 的 FP32 数据已就绪，可以 cast 并发送”；AIV 用 `Sync::WaitForCube(0)` 等这个信号。
  - **ack（回执，AIV→AIC，flag 1）**：AIV 把 FP32 结果 cast 成 y dtype、FP32 槽用完以后发 ack，表示“槽位已空，可以复用”；AIC 在下一个 tile 开始计算前用 `Sync::WaitForVector(1)` 等 ack。首 tile 不等 ack，之后每 tile 先等上一 tile 的 ack，因此 AIC 最多领先 AIV 一个 tile。
  - **第二个 AIV 核的域（id+16）**：DualDst 会把 L0C 结果对半分给两个 AIV 核，每个 AIV 核有独立的 flag 域；AIC 侧 `isMixCV1V2=true` 时同时在 id 和 id+16 上各发一份 / 各等一次（id 对应第一个 AIV 核，id+16 对应第二个 AIV 核），保证两个 AIV 核都被点到；每个 AIV 核只操作自己域里的 0/1。
- **发送缓冲 ping-pong**：`MTE3_V / V_MTE3` HardEvent 保证上一 tile 的 MTE3 发送完成后再复用 UB 缓冲；
- **跨 rank 屏障**：全部 AllToAll 后 `SyncAll<true>` + `WriteStatusToWin / ReadStatus` 状态 flag 屏障（全卡软同步）：
  - **状态区**：每个 rank 的通信窗口首部为状态区（`APACE_MTE_STATE_WIN_SIZE`，1MB，存放完成标志），数据区从其后的 `rankId * APACE_EP_RANK_OFFSET_STEP` 开始，二者不重叠；
  - `WriteStatusToWin`：本 rank 把行分片写入各目标窗口后，向各目标窗口状态区写入完成标志 `1.0`；
  - `ReadStatus`：归约前从自己窗口状态区轮询各发送方的完成标志，全部就绪后才开始 `ReduceAdd`；读完将状态槽复位为 `0.0`，供下一轮/后续迭代复用。
- **HardEvent 配对**：`MTE2_V / V_MTE2 / V_MTE3 / S_MTE3 / S_MTE2 / MTE2_S` 均同迭代 Set/Wait 配对。

### 4.5 ReduceAdd

- **作用**：前面的 AllToAll 把每个 rank 算出的部分结果分散写到了各 rank 的窗口里。ReduceAdd 负责把同一个输出行的所有部分结果加起来，得到本 rank 最终的 `[M/R, N]` 结果，写进 y。
- **数据从哪来**：每个 rank 只归约自己负责的行。本 rank 的某一行，需要把各发送 rank 写在窗口里的对应行都读出来；这些行在窗口的数据区里按发送 rank 分段存放，每段是一块连续的 `[M/R, N]`。
- **怎么分工**：本 rank 的 `M/R` 行会尽量平均地分给所有 AIV 核，每个核只处理自己负责的那几行，写 y 时互不重叠。行数少于核数时，部分核没有任务。
- **每一行怎么算**：
  1. 从窗口把各 rank 的同一行搬到 UB；
  2. 把 bf16/fp16 转成 FP32；
  3. 逐份相加（第一份直接作为累加初值，省掉清零和一次加法）；
  4. 累加结果转回 bf16/fp16，写回 y 的对应行。
- **搬运怎么和计算重叠**：
  - rankSize ≤ 4：一行需要的所有 rank 数据一次搬进 UB，等一次搬运完成就可以连续算；这一行做最后的类型转换和写回时，下一行的搬运就可以开始。
  - rankSize > 4：一次搬两份、算两份，再搬下一组；两块输入缓冲反复使用，避免 UB 放不下。
- **精度**：累加过程始终用 FP32，只有最后输出时才转成 bf16/fp16，避免低精度累加带来的误差。
- **什么时候开始**：必须等所有 rank 的 AllToAll 都完成、并且跨 rank 的完成标志都到齐（4.4 末尾的屏障）之后才开始，保证窗口里的数据已经写全。

### 4.6 调用链路

```
quant_matmul_reduce_scatter (Python API)
  ├─ dtype / y_dtype 枚举、uint8 bitcast、bias/group_sizes/comm_mode 校验
  └─ torch.ops → MatmulReduceScatterV3 tiling
       └─ kernel launch
```

## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| torch_extension | [quant_matmul_reduce_scatter.py](./torch_extension/quant_matmul_reduce_scatter.py) | Python 直调接口（含 x1_dtype/x2_dtype/y_dtype 等枚举），内部经 torch_extension csrc 调用算子。 |
| 测试脚本 | [matmul_reduce_scatter_v3_test.py](./test/matmul_reduce_scatter_v3_test.py) | 覆盖当前支持的组合：x1 e4m3/e5m2、x2 e4m3 + FRACTAL_NZ、y bf16/fp16、转置/非转置，用于精度与性能测试。 |

## 测试与验证

### 测试脚本

| 文件 | 功能 |
| :--- | :--- |
| [matmul_reduce_scatter_v3_test.py](./test/matmul_reduce_scatter_v3_test.py) | 精度（precision）/ 性能（perf）测试脚本：多卡（torch.distributed）执行，CPU 侧生成量化数据与 golden 参考，覆盖当前支持的 dtype 和转置方向组合，输出精度比对或性能统计；内置 `DEFAULT_CASES` 用例表。 |
| [run_test.sh](./test/run_test.sh) | 一键入口：不带 dtype/format/orient 参数时，按当前支持的 8 组组合（e4m3/e5m2 × bf16/fp16 × 转置/非转置，x2 固定 e4m3 + NZ）批跑；其他参数原样透传给测试脚本。 |

### 使用示例

> 直接运行测试脚本前，请先 source CANN 环境并确认算子包与 torch_extension_custom 包已安装；`run_test.sh` 会额外设置算子 API 库路径和 `HCCL_BUFFSIZE`。

```bash
# 四卡精度（默认组合：e4m3 × e4m3，bf16，NZ 非转置）
python3 matmul_reduce_scatter_v3_test.py --mode precision --x2-format nz --world-size 4

# 指定内置用例（含边界回归用例）
python3 matmul_reduce_scatter_v3_test.py --mode precision --cases testcase1,trycase1 --world-size 4

# 自定义形状（--m 为每卡输出行数，输入 M = m * world-size）
python3 matmul_reduce_scatter_v3_test.py --mode precision --m 64 --k 2048 --n 3584 --world-size 4

# x1=e5m2、fp16 输出、转置 B
python3 matmul_reduce_scatter_v3_test.py --mode precision --x1-dtype e5m2 --x2-dtype e4m3 --y-dtype fp16 --x2-orient trans --world-size 4

# 小 M 边界（每卡 2 行）
python3 matmul_reduce_scatter_v3_test.py --mode precision --m 2 --k 2048 --n 3584 --world-size 4

# 单用例性能（fused-only，不跑 baseline）
python3 matmul_reduce_scatter_v3_test.py --mode perf --m 56 --k 4096 --n 6144 --x2-format nz --world-size 4

# 查看内置用例
python3 matmul_reduce_scatter_v3_test.py --list-cases

# 性能模式 + 小算子对照（批量入口，自动补充运行环境）
bash run_test.sh --mode perf --world-size 8 --with-baseline
```
