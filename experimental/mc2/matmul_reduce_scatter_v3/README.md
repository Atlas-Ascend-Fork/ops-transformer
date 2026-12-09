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

    - x1 指 Matmul 计算的左矩阵（MX fp8 量化存储）。
    - x2 指 Matmul 计算的右矩阵（MX fp8 量化存储）。
    - x1_scale / x2_scale 指对应的 e8m0 逐块缩放因子（每 32 个元素一组）。
    - M 为 x1 的行数（总行数），R 为 rank_size，N 为 x2 的列数。
    - 每个 rank 输出 `ReduceScatter` 后自身的行分片 `[M/R, N]`。

## 方案概览

- **融合语义**：各卡持有自己的左矩阵 `x1[M, K]`、右矩阵 `x2` 及对应 MX scale，先在本地完成 MX 量化矩阵乘，再对结果做 ReduceScatter；各 rank 输出自己负责的 `[M/R, N]` 行分片。**先计算后通信（compute-first）**。

  $$
  y_j = ReduceScatter\left(\sum_{i}\ \mathrm{dequant}(x1_i)\cdot\mathrm{dequant}(x2_i)\right)[j\cdot M/R : (j+1)\cdot M/R]
  $$

  scale 按 K 轴每 32 个元素一组（group size = 32），每组 2 个 e8m0 scale 值。

- **执行形态**：

  ```
  rank i（每卡）：
    x1[M,K] / x2[N,K]|[K,N]（本地）──▶ AIC: MX Matmul（L0C 结果 FP32）
                                          │ fixpipe（DualDst SplitM，M 对半）
                                          ▼
                            AIV 两个子核 UB（FP32 槽）──cast──▶ y dtype(bf16/fp16)
                                          │ AllToAll（UB → 各 peer 的 ubmem 窗口）
                                          ▼
                    SyncAll + status flag barrier ──▶ ReduceAdd（读各 peer 窗口本 rank 的 M/R 行）
                                          │ FP32 累加
                                          ▼
                                       y[M/R, N]
  ```

  1. Host 侧创建 ubmem 通信上下文（各 rank 内置 HCCL buffer 地址表）；
  2. AIC：`BlockMmad` 完成 MX 量化矩阵乘，L0C 结果经 fixpipe **直写两个 AIV 子核的 UB**（不落本卡 GM）；
  3. AIV：把 UB 中的 FP32 结果 cast 到 y dtype 后 **AllToAll** 发送到各 peer 的 ubmem 窗口；
  4. AIV：`SyncAll` + status flag 屏障后，各 rank 从 peer 窗口读取本 rank 的 `[M/R, N]` 行分片并 **ReduceAdd**（FP32 累加）写 y。

- **主要收益**：
  - 通信（AllToAll）被矩阵乘结果产出掩盖，无独立 ReduceScatter 算子；
  - 计算与通信粒度按 block 级细粒度切分，在 M 较小的场景下提升通算掩盖率；
  - L0C→UB 直通 + DualDst 按 M 对半分摊到 2 个 AIV 子核，Matmul 输出结果无需落盘GM后再搬入核内，提升通信带宽利用率；
  - ReduceAdd 阶段以 FP32 累加，避免低精度输出 dtype 累加误差。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnQuantMatmulReduceScatterV3GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnQuantMatmulReduceScatterV3”接口执行计算。

```cpp
aclnnStatus aclnnQuantMatmulReduceScatterV3GetWorkspaceSize(
    const aclTensor* context,
    const aclTensor* x1,
    const aclTensor* x2,
    const aclTensor* biasOptional,     // 接口占位：本算子不支持 bias，须传 nullptr
    const aclTensor* x1ScaleOptional,
    const aclTensor* x2ScaleOptional,
    const char*      group,
    int64_t          rankSize,
    int64_t          hcclBufferSize,
    int64_t          groupSize,
    const char*      commMode,
    const aclTensor* output,
    const aclTensor* amaxOutOptional,  // 接口占位输出：空张量 [0]（FP32），本算子不产出 amax
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnQuantMatmulReduceScatterV3(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream)
```

> 注：`x1Scale` / `x2Scale` 在算子 OpDef 中已声明为 `OPTIONAL`，但当前 MX 量化实现于 aclnn/tiling 层仍要求二者非空。


### 交付范围约束（客户场景）

- shape：per-rank m ≥ 1（total M ∈ [1, 8192] 且 M % rank_size == 0）；K ∈ [256, 10240]；N ∈ [256, 10240]
- x1：dtype 仅 e4m3/e5m2、格式恒 ND、不支持转置输入；x2：dtype 仅 e4m3、格式仅 FRACTAL_NZ
  （ND 会被拦截）
- scale：恒 e8m0 + ND；bias 不支持（接口占位，非空即拒绝）；rank_size 仅支持 {2, 4, 8}
- 超出上述范围的输入在进入 kernel 前被拦截：shape 范围与 rank_size 集合由 tiling 层把关，
  dtype/format/shape 一致性在 csrc 与 aclnn 层校验

### torch extension API

```python
def quant_matmul_reduce_scatter(
    x1: torch.Tensor,          # 左矩阵 [M, K]（非转置），dtype e4m3/e5m2
    x2: torch.Tensor,          # 右矩阵：2D view 恒为 [K, N]，仅支持 FRACTAL_NZ 存储。转置 B 传 format_cast([N,K]).t()；非转置 B 传 format_cast([K,N])；4D NZ storage view 为 C 层直调兼容形态；ND 会被算子拦截
    group,                     # 通信域名称（HcclGetCommName 返回的 commName）
    *,
    x1_scale: Optional[torch.Tensor] = None,  # [M, ceil(K/64), 2]（e8m0，ND）；接口 optional，MX 仍必传
    x2_scale: Optional[torch.Tensor] = None,  # x2 转置时 [N, ceil(K/64), 2] / 不转置时 [ceil(K/64), N, 2]（e8m0，ND）；转置场景支持连续 Tensor 或转置视图传入；接口 optional，MX 仍必传
    bias: Optional[torch.Tensor] = None,      # ubmem 路径不支持 bias（必须为 None）
    group_sizes: Optional[List[int]] = None,  # None/[] 全自动；0 字段按 scale 推导；最终须为 [1,1,32]，K 非 64 整除时显式传
    x1_dtype: Optional[int] = None,        # e4m3=292 / e5m2=291
    x2_dtype: Optional[int] = None,        # 仅 e4m3=292
    x1_scale_dtype: Optional[int] = None,  # 293（uint8 打包承载时）
    x2_scale_dtype: Optional[int] = None,
    y_dtype: Optional[int] = None,         # bf16=283 / fp16=257
    comm_mode: Optional[str] = "aiv",
) -> Tuple[torch.Tensor, torch.Tensor]:
    # 返回 (y, amax_out)：y 为 [M/rank_size, N]；amax_out 为空占位输出 (0,)（FP32，本版本不产出 amax）
```

> 说明：`x1_scale` / `x2_scale` 在接口层声明为 optional，可省略不传；
> 但当前 MX 量化计算路径仍必须提供两者，缺失时会在运行期（csrc/Meta）报错
> `x1_scale/x2_scale is required for MX quantization`。底层 aclnn 接口也仍对两者做非空校验。


## aclnnQuantMatmulReduceScatterV3GetWorkspaceSize

- **参数说明**

    <table style="undefined;table-layout: fixed; width: 1567px"><colgroup>
    <col style="width: 150px">
    <col style="width: 100px">
    <col style="width: 320px">
    <col style="width: 320px">
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 120px">
    <col style="width: 100px">
    </colgroup>
    <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th>数据格式</th>
        <th>维度(shape)</th>
        <th>非连续Tensor</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>context</td>
        <td>输入</td>
        <td>UBMEM 通信上下文（HCCL window 资源经 host 侧 HcclAllocComResourceByTiling 创建并包装）。</td>
        <td>内部由 torch_extension / 调用方自动创建并复用，通常无需显式构造。</td>
        <td>INT32</td>
        <td>ND</td>
        <td>1</td>
        <td>×</td>
    </tr>
    <tr>
        <td>x1</td>
        <td>输入</td>
        <td>Matmul 计算的左矩阵输入，即计算公式中的 x1。</td>
        <td>
            <ul>
                <li>shape 为（m，k）。</li>
                <li>支持原生 fp8 存储；uint8 bitcast 需配合 x1_dtype 枚举。</li>
            </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
        <td>ND</td>
        <td>2</td>
        <td>×</td>
    </tr>
    <tr>
        <td>x2</td>
        <td>输入</td>
        <td>Matmul 计算的右矩阵输入，即计算公式中的 x2。</td>
        <td>
            <ul>
                <li>支持转置/不转置场景：不转置时 shape 为（k，n）；转置时以（n，k）物理存储的转置视图表达，viewshape 仍为（k，n）、非连续。viewshape 必须为（k，n），k 轴与 x1 一致。</li>
                <li>仅支持两根轴转置情况下的非连续 Tensor，其他场景的非连续 Tensor 不支持。</li>
                <li>转置与否由 aclnn 入口按 view 的 stride 布局判定，方阵（k==n）场景无歧义。</li>
                <li>FRACTAL_NZ：为 2D 逻辑 view（npu_format_cast 产物）。不转置为 NZ（[k, n] 的分形存储），转置为 ZN（[n, k] 的分形存储的转置视图）；4D 分形 storage view 为 C 层直调兼容形态（无 stride 语义，方向按分形维度推断）。</li>
                <li>分形 storage 为 4 维；NZ 构造经 uint8 中转（npu_format_cast 不支持 fp8 dtype）。</li>
            </ul>
        </td>
        <td>FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1</td>
        <td>ND、FRACTAL_NZ</td>
        <td>2（或 4，NZ storage）</td>
        <td>√（仅适用转置场景）</td>
    </tr>
    <tr>
        <td>biasOptional</td>
        <td>输入（可选）</td>
        <td>偏置输入（接口占位）。</td>
        <td>本算子不支持 bias：必须传 nullptr，非空将被 aclnn 层拒绝。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>1</td>
        <td>×</td>
    </tr>
    <tr>
        <td>x1ScaleOptional</td>
        <td>输入（可选）</td>
        <td>x1 的 MX e8m0 缩放因子。</td>
        <td>
            <ul>
                <li>shape 为（m，ceil(k/64)，2），每 32 个元素一组一个 scale。</li>
                <li>接口声明为 optional，但 MX 量化路径仍必须传入；aclnn 层做非空校验。</li>
            </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>3</td>
        <td>×</td>
    </tr>
    <tr>
        <td>x2ScaleOptional</td>
        <td>输入（可选）</td>
        <td>x2 的 MX e8m0 缩放因子。</td>
        <td>
            <ul>
                <li>当 x2 转置时 shape 为（n，ceil(k/64)，2）；当 x2 不转置时 shape 为（ceil(k/64)，n，2）。</li>
                <li>x2 转置场景下，x2Scale 支持转置/不转置输入：可以以连续 Tensor 传入，也可以以转置视图（非连续，如 [ceil(k/64), n, 2] view over [n, ceil(k/64), 2] 存储）传入，算子按 stride 识别后统一归一化。</li>
                <li>接口声明为 optional，但 MX 量化路径仍必须传入；aclnn 层做非空校验。</li>
            </ul>
        </td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>3</td>
        <td>×</td>
    </tr>
    <tr>
        <td>group</td>
        <td>输入</td>
        <td>通信域名称。</td>
        <td>通过 Hccl 提供的接口 “extern HcclResult HcclGetCommName(HcclComm comm, char* commName);” 获取，其中 commName 即为 group。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>rankSize</td>
        <td>输入</td>
        <td>通信域内的卡数（ReduceScatter 的 rank_size）。</td>
        <td>取值 2、4、8、16，且 M 必须为 rankSize 的整数倍。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>output</td>
        <td>输出</td>
        <td>ReduceScatter 通信与 Matmul 计算的结果，即计算公式中的 y。</td>
        <td>
            <ul>
                <li>shape 为（m/rank_size，n）。</li>
            </ul>
        </td>
        <td>BFLOAT16、FLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>×</td>
    </tr>
    <tr>
        <td>amaxOutOptional</td>
        <td>输出（可选）</td>
        <td>amax 输出（接口占位）。</td>
        <td>本算子不产出 amax：仅接受空张量占位（shape [0]、FP32、ND、空 tensor），由调用方原样持有。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>1</td>
        <td>×</td>
    </tr>
    <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在 Device 侧申请的 workspace 大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回 op 执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    </tbody></table>

- **返回值**

    返回 aclnnStatus 状态码，具体参见 [aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

    第一段接口完成入参校验，出现以下场景时报错：

    <table style="undefined;table-layout: fixed; width: 1166px"> <colgroup>
    <col style="width: 267px">
    <col style="width: 124px">
    <col style="width: 775px">
    </colgroup>
    <thead>
    <tr>
        <th>返回值</th>
        <th>错误码</th>
        <th>描述</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>传入的 context、x1、x2、x1_scale、x2_scale 或 y 是空指针。</td>
    </tr>
    <tr>
        <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="2">161002</td>
        <td>x1、x2、x1_scale、x2_scale 或 y 的数据类型 / 数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
        <td>group 或 rank_size 不符合约束要求。</td>
    </tr>
    </tbody></table>

## aclnnQuantMatmulReduceScatterV3

- **参数说明**
    <table style="undefined;table-layout: fixed; width: 1166px"> <colgroup>
    <col style="width: 173px">
    <col style="width: 133px">
    <col style="width: 860px">
    </colgroup>
    <thead>
    <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>workspace</td>
        <td>输入</td>
        <td>在 Device 侧申请的 workspace 内存地址。</td>
    </tr>
    <tr>
        <td>workspaceSize</td>
        <td>输入</td>
        <td>在 Device 侧申请的 workspace 大小，由第一段接口 <code>aclnnQuantMatmulReduceScatterV3GetWorkspaceSize</code> 获取。</td>
    </tr>
    <tr>
        <td>executor</td>
        <td>输入</td>
        <td>op 执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
        <td>stream</td>
        <td>输入</td>
        <td>指定执行任务的 stream。</td>
    </tr>
    </tbody></table>

- **返回值：**

    返回 aclnnStatus 状态码，具体参见 [aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 产品与通信引擎约束：
  - 仅 <term>Ascend 950PR&950DT系列产品</term>，apace / ubmem / MTE-window 路径。
- 参数说明中 shape 涉及的变量说明：
  - m 为卡数 rank_size 的整数倍，rank_size 支持 2、4、8。
  - k 支持范围 [256, 10240]。
  - n 支持范围 [256, 10240]。
  - total m 支持范围 [1, 8192]（整除 rank_size 后即 per-rank m ≥ 1）。
- 性能优势区间：**total m ≤ 512**。
- dtype 配对约束：
  - x1 支持 e4m3 / e5m2，x2 仅支持 e4m3。
  - x1_scale / x2_scale 固定为 e8m0；接口声明为 optional（可省略不传），但 MX 量化计算路径仍必须提供两者。
  - y 支持 bf16 / fp16。
- format / 布局约束：
  - x1 恒为 ND，且不支持转置输入。
  - x2 仅支持 FRACTAL_NZ。
  - 输入 x2 为 2 维逻辑 view，viewshape 必须为（k，n），k 轴与 x1 一致；（n，k）连续直传不支持。
  - x2/x2Scale 支持转置/不转置输入：x2 转置以（n，k）物理存储的转置视图表达（非连续 Tensor），转置与否按 x2 逻辑 view 的 stride 布局判定（方阵 k==n 无歧义）；x2Scale 在 x2 转置场景可传连续 Tensor 或转置视图。
  - x2 的格式与 is_trans_b 正交：ZN（NZ+转置）/ NZ（NZ+非转置）两种组合均合法。
  - 4D FRACTAL_NZ storage view 为 C 层直调兼容形态（无 stride 语义，方向按分形维度推断）。
  - fp8 的 FRACTAL_NZ 数据需经 uint8 承载字节中转构造（torch_npu 的 npu_format_cast 不支持 fp8 dtype）。
- 精度：融合算子默认确定性实现，L0C 结果经 DualDst 直写 AIV 的 UB（FP32）后再 cast 到 y dtype，ReduceScatter 阶段以 FP32 累加。

## 详细设计

### 4.1 总体数据流

1. **Host（torch_extension / aclnn）**
   - 根据 `group` 取得 HCCL comm，创建/复用 ubmem 通信上下文（`CommUbmemContext`）；
   - 按 (dtype, format, transpose) 推断 N 并分配 `y[M/R, N]`；
   - 调 aclnn → tiling → kernel launch。
2. **AIC（计算阶段）**
   - `BlockMmad` 完成 MX 量化矩阵乘，L0C 结果为 FP32；
   - fixpipe（`L0C2UB_MODE_DUAL_DST_SPLIT_M`）把 L0C 按 M 对半**直写两个 AIV 子核的 UB FP32 槽**；
   - 每 tile 完成后 `Sync::NotifyVector(0)` 通知对应 AIV；下一 tile fixpipe 前 `Sync::WaitForVector(1)` 等 AIV ack。
3. **AIV（all-to-all + reduce 阶段）**
   - `Sync::WaitForCube(0)` 等本 tile 数据就绪 → cast FP32→y dtype → `Sync::NotifyCube(1)` ack → AllToAll 到各 peer 窗口；
   - 全部 tile 发送完成后 `SyncAll<true>` + status flag 屏障 → ReduceAdd：从各 peer 窗口读本 rank 行分片、FP32 累加、cast 回 y。

### 4.2 ubmem 通信窗口

- **上下文**：`CommUbmemContext` 由 HCCL 建链生成，包含 `rankId`、`rankSize`、`commBufferAddrs[rankSize]`；torch_extension 按 group 名缓存复用，避免重复建链。
- **每个 rank 内置 buffer 的布局**（host/kernel 同源常量）：
  - `[0, APACE_MTE_STATE_WIN_SIZE)`（1MB）：元数据 / status 区；
  - 其后为数据区：各 peer 的 AllToAll 落点按 `dstRank * APACE_EP_RANK_OFFSET_STEP`（1024B）步进错开。
- **数据/元数据分离**：kernel 侧数据区地址 = `commBufferAddrs[dstRank] + APACE_MTE_STATE_WIN_SIZE + dstRank * APACE_EP_RANK_OFFSET_STEP`，不覆盖 status / 元数据区（对齐 R14 硬红线）。

### 4.3 分核策略

- 核配比 **AIC:AIV = 1:2**（`KERNEL_TYPE_MIX_AIC_1_2`）；
- **DualDst SplitM**：一个 AIC 的 L0C 结果按 M 对半交给两个 AIV 子核并行 cast/发送；
- AIV 侧 ReduceAdd 按 `tpRankM = M/rankSize` 行在全部 AIV 上 `SplitToCore` 均分，**多核并行归约**（避免单核归约写竞争）。

### 4.4 通算流水与同步

- **INTRA 子核域内 AIC↔AIV 同步**（flags：fwd=0、ack=1、vec1 域 = id+16）：
  - AIC：`Sync::NotifyVector(0)`；下一 tile 前 `Sync::WaitForVector(1)`；
  - AIV：`Sync::WaitForCube(0)` → `Sync::NotifyCube(1)`；
- **发送缓冲 ping-pong**：`MTE3_V / V_MTE3` HardEvent 保证上一 tile 的 MTE3 发送完成后再复用 UB 缓冲；
- **跨 rank 屏障**：全部 AllToAll 后 `SyncAll<true>` + `WriteStatusToWin / ReadStatus` 状态 flag 屏障：
  - **状态区**：每个 rank 的通信窗口首部为状态区（`APACE_MTE_STATE_WIN_SIZE`，1MB，存放完成标志），数据区从其后的 `rankId * APACE_EP_RANK_OFFSET_STEP` 开始，二者不重叠；
  - `WriteStatusToWin`：本 rank 把行分片写入各目标窗口后，向各目标窗口状态区写入完成标志 `1.0`；
  - `ReadStatus`：归约前从自己窗口状态区轮询各发送方的完成标志，全部就绪后才开始 `ReduceAdd`；读完将状态槽复位为 `0.0`，供下一轮/后续迭代复用。
- **HardEvent 配对**：`MTE2_V / V_MTE2 / V_MTE3 / S_MTE3 / S_MTE2 / MTE2_S` 均同迭代 Set/Wait 配对。

### 4.5 调用链路

```
quant_matmul_reduce_scatter (Python API)
  ├─ dtype / y_dtype 枚举、uint8 bitcast、bias/group_sizes/comm_mode 校验
  └─ torch.ops → aclnnQuantMatmulReduceScatterV3GetWorkspaceSize
       └─ CheckDtypeAndFormat / CheckAttrs / CheckShape
            └─ MatmulReduceScatterV3 tiling
                └─ kernel launch
```

## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| aclnn接口 | [aclnn_matmul_reduce_scatter_v3.cpp](./op_api/aclnn_matmul_reduce_scatter_v3.cpp) | 两段式 aclnn 接口实现，含 dtype/format/attr 校验与 x2 归一化。 |
| torch_extension | [quant_matmul_reduce_scatter.py](./torch_extension/quant_matmul_reduce_scatter.py) | Python 直调接口（含 x1_dtype/x2_dtype/y_dtype 等枚举），内部经 torch_extension csrc 透传 aclnn。 |
| 测试脚本 | [matmul_reduce_scatter_v3_test.py](./test/matmul_reduce_scatter_v3_test.py) | 覆盖 dtype（e4m3/e5m2/fp4）× y（bf16/fp16）× x2 format（ND/NZ）× 转置（trans/non-trans）的精度与性能测试；超出算子范围的组合会在接口层被拦截，脚本仍可构造这些输入。 |

## 测试与验证

### 测试脚本

| 文件 | 功能 |
| :--- | :--- |
| [matmul_reduce_scatter_v3_test.py](./test/matmul_reduce_scatter_v3_test.py) | 精度（precision）/ 性能（perf）测试脚本：多卡（torch.distributed）执行，CPU 侧生成量化数据与 golden 参考，输出精度比对或性能统计；内置 `DEFAULT_CASES` 用例表。 |
| [run_test.sh](./test/run_test.sh) | 一键入口：未指定 dtype/format/orient 时批跑 36 组组合（dtype × y × format × orient）；也透传任意参数给测试脚本。 |

### 使用示例

```bash
# 四卡精度，批跑 36 组 dtype×format×orient 组合
bash run_test.sh --world-size 4

# 指定内置用例（含踩坑点回归用例）
bash run_test.sh --mode precision --cases test_case_1,test_case_2 --world-size 4

# 自定义形状（--m 为每卡输出行数，输入 M = m * world-size）
bash run_test.sh --mode precision --m 64 --k 2048 --n 3584 --world-size 4

# 性能模式 + 小算子对照
bash run_test.sh --mode perf --world-size 8 --with-baseline

# 查看内置用例
python matmul_reduce_scatter_v3_test.py --list-cases
```
