# aclnnTextGatedResidual

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：融合分组RMSNorm、低秩down/SiLU/up、sigmoid混合及可选inject，输出mixed；needBackward=true时同时输出invRmsOptional、downPreActOptional、upPreActOptional。

- 计算公式：

### 分组RMS归一化

设输入 `x` 的shape为 $(B,S,C\times H)$，按通道拆分为 $x_{b,s,c,h}$。分组RMS归一化定义为：

$$
invRms_{b,s,c}=\frac{1}{\sqrt{\frac{1}{H}\sum_{j=0}^{H-1}x_{b,s,c,j}^{2}+\epsilon}}
$$

$$
xNorm_{b,s,c,h}=x_{b,s,c,h}\cdot invRms_{b,s,c}\cdot(1+\gamma_{cH+h})
$$

未提供 `gamma` 时缩放因子为1；传入的gamma不应提前加1。

### 低秩融合路径

将 $xNorm$ 展平为 $(B,S,C\times H)$ 后计算：

$$
downPreAct_{b,s,r}=\sum_{d=0}^{C\times H-1}xNorm_{b,s,d}\,wDown_{r,d}
$$

$$
gate_{b,s,c,h}=\operatorname{sigmoid}\left(\sum_{r=0}^{R-1}\operatorname{SiLU}\left(\frac{downPreAct_{b,s,r}}{C}\right)\,wUp_{c\times H+h,r}\right)
$$

$$
mixed_{b,s,h}=\frac{1}{C}\sum_{c=0}^{C-1}gate_{b,s,c,h}\,xNorm_{b,s,c,h}
$$

### 反向缓存和使用方式

定义D=C×H，upPreActOptional缓存为：

$$
upPreAct_{b,s,d}=\sum_{r=0}^{R-1}\operatorname{SiLU}\left(\frac{downPreAct_{b,s,r}}{C}\right)\,wUp_{d,r}
$$

downPreActOptional为未除以C的下投影结果，upPreActOptional为sigmoid之前的上投影结果，二者dtype均与x一致。
needBackward=true时必须提供invRmsOptional、downPreActOptional和upPreActOptional；该要求不受wGateOptional是否传入影响。needBackward=false时三个缓存输出可传入nullptr，其内容无效，不应读取。

### 注入路径

当`wGateOptional`非空时，注入路径为：

$$
inject_{b,s,c}=2\cdot\operatorname{sigmoid}\left(\frac{1}{C}\sum_{d=0}^{C\times H-1}xNorm_{b,s,d}\,wGate_{c,d}\right)
$$

### 符号说明

其中 $B,S$ 为Batch和序列长度，$C$ 为通道数，$H$ 为每通道隐藏维度，$R$ 为瓶颈维度；`gamma` 为shape $(C\times H)$ 的可选原始权重，缩放因子为 $1+\gamma_{cH+h}$。

`needBackward=true` 时，前向另输出 `invRmsOptional`、`downPreActOptional` 和 `upPreActOptional` 供反向计算；`wGateOptional` 非空时输出 `injectOptional`，反向由 `injectOptional / 2` 还原注入门控值。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnTextGatedResidualGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnTextGatedResidual”接口执行计算。

```cpp
aclnnStatus aclnnTextGatedResidualGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *wDown,
    const aclTensor *wUp,
    const aclTensor *wGateOptional,
    const aclTensor *gammaOptional,
    int64_t          channels,
    double           eps,
    bool             needBackward,
    const aclTensor *mixed,
    const aclTensor *injectOptional,
    const aclTensor *invRmsOptional,
    const aclTensor *downPreActOptional,
    const aclTensor *upPreActOptional,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnTextGatedResidual(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnTextGatedResidualGetWorkspaceSize

### 参数说明

<table style="undefined;table-layout: fixed; width: 1550px">
<colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 271px">
  <col style="width: 330px">
  <col style="width: 223px">
  <col style="width: 101px">
  <col style="width: 190px">
  <col style="width: 140px">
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
</tr>
</thead>
<tbody>
<tr>
  <td>x（aclTensor*）</td>
  <td>输入</td>
  <td>前向输入张量。</td>
  <td>shape为 [B,S,C×H]。</td>
  <td>FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>(B,S,C×H)</td>
  <td>√</td>
</tr>
<tr>
  <td>wDown（aclTensor*）</td>
  <td>输入</td>
  <td>低秩融合路径降维投影权重。</td>
  <td>shape为 [R,C×H]。</td>
  <td>FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>(R,C×H)</td>
  <td>√</td>
</tr>
<tr>
  <td>wUp（aclTensor*）</td>
  <td>输入</td>
  <td>低秩融合路径升维投影权重。</td>
  <td>shape为 [C×H,R]。</td>
  <td>FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>(C×H,R)</td>
  <td>√</td>
</tr>
<tr>
  <td>wGateOptional（aclTensor*）</td>
  <td>可选输入</td>
  <td>注入路径投影权重。</td>
  <td>传入时计算inject，且injectOptional必须提供；省略时跳过；shape为 [C,C×H]。</td>
  <td>FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>(C,C×H)</td>
  <td>√</td>
</tr>
<tr>
  <td>gammaOptional（aclTensor*）</td>
  <td>可选输入</td>
  <td>分组RMS归一化权重。</td>
  <td>使用逐元素gamma[C×H] 原始权重，缩放因子为1+gamma，沿Batch和sequence维广播。</td>
  <td>FLOAT32</td>
  <td>ND</td>
  <td>(C×H)</td>
  <td>√</td>
</tr>
<tr>
  <td>channels（int64_t）</td>
  <td>输入</td>
  <td>通道数C。</td>
  <td>指定输入末维拆分出的通道数C。</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
</tr>
<tr>
  <td>eps（double）</td>
  <td>可选属性</td>
  <td>RMS数值稳定参数。</td>
  <td>可选属性，默认1e-6；须为非负有限值且可表示为FLOAT。</td>
  <td>DOUBLE</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
</tr>
<tr>
  <td>needBackward（bool）</td>
  <td>可选属性</td>
  <td>是否返回反向计算需要保存的前向中间量。</td>
  <td>可选属性，默认false；为true时invRms、downPreAct、upPreAct必须提供，为false时均可为空指针。</td>
  <td>BOOL</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
</tr>
<tr>
  <td>mixed（aclTensor*）</td>
  <td>输出</td>
  <td>通道维度加权平均后的混合结果。</td>
  <td>shape为 [B,S,H]；B或S为0时支持空输出，dtype与x相同。</td>
  <td>FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>(B,S,H)</td>
  <td>√</td>
</tr>
<tr>
  <td>injectOptional（aclTensor*）</td>
  <td>可选输出</td>
  <td>由注入门控生成的注入权重。</td>
  <td>wGateOptional非空时shape为 [B,S,C]；wGateOptional为空时可为空指针。</td>
  <td>FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>(B,S,C)</td>
  <td>√</td>
</tr>
<tr>
  <td>invRmsOptional（aclTensor*）</td>
  <td>可选输出</td>
  <td>RMS反向需要的逐组逆RMS。</td>
  <td>needBackward=true时保存；shape为 [B,S,C]。</td>
  <td>FLOAT32</td>
  <td>ND</td>
  <td>(B,S,C)</td>
  <td>√</td>
</tr>
<tr>
  <td>downPreActOptional（aclTensor*）</td>
  <td>可选输出</td>
  <td>下投影的SiLU输入，用于重建SiLU导数。</td>
  <td>needBackward=true时保存；shape为 [B,S,R]。</td>
  <td>FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>(B,S,R)</td>
  <td>√</td>
</tr>
<tr>
  <td>upPreActOptional（aclTensor*）</td>
  <td>可选输出</td>
  <td>混合分支上投影的输出，即sigmoid输入，用于反向重建混合门控。</td>
  <td>needBackward=true时必须提供；shape为 [B,S,C×H]，dtype与x相同，支持FLOAT16、BFLOAT16；false时可为空指针。</td>
  <td>FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>(B,S,C×H)</td>
  <td>√</td>
</tr>
<tr>
  <td>workspaceSize（uint64_t*）</td>
  <td>输出</td>
  <td>返回Device侧所需workspace大小。</td>
  <td>由第一段接口返回workspace大小与executor；调用侧据返回值申请workspace。</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
</tr>
<tr>
  <td>executor（aclOpExecutor**）</td>
  <td>输出</td>
  <td>返回包含算子执行流程的executor。</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
</tr>
</tbody>
</table>

### 返回值

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

第一段接口完成入参校验，出现以下场景时报错：

<table style="undefined;table-layout: fixed; width: 1232px">
<colgroup>
  <col style="width: 330px">
  <col style="width: 140px">
  <col style="width: 762px">
</colgroup>
<thead>
<tr>
  <th>返回值</th>
  <th>错误码</th>
  <th>描述</th>
</tr>
</thead>
<tbody>
<tr>
  <td>ACLNN_ERR_PARAM_NULLPTR</td>
  <td>161001</td>
  <td>x、wDown、wUp或mixed为空指针；wGateOptional非空时，injectOptional为空指针；needBackward=true时，invRmsOptional、downPreActOptional或upPreActOptional为空指针。</td>
</tr>
<tr>
  <td>ACLNN_ERR_PARAM_INVALID</td>
  <td>161002</td>
  <td>x、wDown、wUp、wGate、mixed、inject、downPreAct支持FLOAT16/BFLOAT16且计算张量dtype一致；gamma、invRms为FLOAT32；upPreAct与x dtype相同；shape/rank不匹配或数据格式不为ND。</td>
</tr>
<tr>
  <td>ACLNN_ERR_PARAM_INVALID</td>
  <td>161002</td>
  <td>eps非有限、小于0或超出FLOAT可表示范围，channels与x/wDown/wUp/wGate shape不匹配，或C、H、R不满足输入限制。</td>
</tr>
<tr>
  <td>ACLNN_ERR_INNER_CREATE_EXECUTOR</td>
  <td>561101</td>
  <td>接口内部创建aclOpExecutor失败。</td>
</tr>
<tr>
  <td>ACLNN_ERR_INNER_NULLPTR</td>
  <td>561103</td>
  <td>接口内部创建节点或输出时返回空指针。</td>
</tr>
<tr>
  <td>ACLNN_ERR_RUNTIME_ERROR</td>
  <td>361001</td>
  <td>接口内部调用NPU Runtime接口异常。</td>
</tr>
</tbody>
</table>

## aclnnTextGatedResidual

### 参数说明

<table style="undefined;table-layout: fixed; width: 1148px">
<colgroup>
  <col style="width: 170px">
  <col style="width: 134px">
  <col style="width: 844px">
</colgroup>
<thead>
<tr>
  <th>参数名</th>
  <th>输入/输出</th>
  <th>描述</th>
</tr>
</thead>
<tbody>
<tr>
  <td>workspace</td>
  <td>输入</td>
  <td>Device侧workspace内存地址。</td>
</tr>
<tr>
  <td>workspaceSize</td>
  <td>输入</td>
  <td>workspace大小，由第一段接口获取。</td>
</tr>
<tr>
  <td>executor</td>
  <td>输入</td>
  <td>第一段接口返回的算子执行器。</td>
</tr>
<tr>
  <td>stream</td>
  <td>输入</td>
  <td>指定执行任务的Stream。</td>
</tr>
</tbody>
</table>

### 返回值

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

### 确定性计算

- aclnnTextGatedResidual采用默认确定性实现。

### Batch一致性说明

- aclnnTextGatedResidual采用默认Batch一致性实现。

### 规格约束

- 输入限制：通道数C为整数，满足2≤C≤10；每通道隐藏维度H满足256≤H≤4096 且H%256=0；低秩维度R满足64≤R≤896 且R%64=0。
- 输入x的shape为 [B,S,D]，D=C×H，H=D/C；wDown、wUp的shape分别为 [R,D]、[D,R]，可选wGateOptional的shape为 [C,D]，可选gammaOptional的shape为 [D]。
- 输入和输出计算张量支持FLOAT16、BFLOAT16；gamma和invRms为FLOAT32；upPreAct与x相同。
- `needBackward`为false时反向缓存输出可为空指针；为true时必须提供`invRmsOptional`、`downPreActOptional`和`upPreActOptional`。

## 调用示例

以下示例使用FLOAT16输入，开启inject，关闭反向缓存。

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_text_gated_residual.h"

// FP16 zero inputs: mixed and inject must both be zero. No backward cache requested.
namespace {
constexpr int64_t EXAMPLE_SEQUENCE = 32;
constexpr int64_t EXAMPLE_CHANNELS = 4;
constexpr int64_t EXAMPLE_RANK = 64;
constexpr int64_t EXAMPLE_HIDDEN = 512;
constexpr size_t MIXED_ALLOCATION_INDEX = 4;
} // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS)
        return 1;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS)
        return 1;
    std::vector<aclTensor*> tensors;
    std::vector<void*> allocations;
    auto tensor = [&](std::vector<int64_t> shape) -> aclTensor* {
        std::vector<int64_t> strides(shape.size());
        int64_t elements = 1;
        for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
            strides[i] = elements;
            elements *= shape[i];
        }
        void* data = nullptr;
        if (aclrtMalloc(&data, elements * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
            return nullptr;
        allocations.push_back(data);
        std::vector<uint16_t> zeros(elements, 0);
        if (aclrtMemcpy(data, elements * sizeof(uint16_t), zeros.data(), elements * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
            return nullptr;
        auto* t = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, strides.data(), 0, ACL_FORMAT_ND,
                                  shape.data(), shape.size(), data);
        if (t)
            tensors.push_back(t);
        return t;
    };
    auto* x = tensor({1, EXAMPLE_SEQUENCE, EXAMPLE_CHANNELS * EXAMPLE_HIDDEN});
    auto* down = tensor({EXAMPLE_RANK, EXAMPLE_CHANNELS * EXAMPLE_HIDDEN});
    auto* up = tensor({EXAMPLE_CHANNELS * EXAMPLE_HIDDEN, EXAMPLE_RANK});
    auto* gate = tensor({EXAMPLE_CHANNELS, EXAMPLE_CHANNELS * EXAMPLE_HIDDEN});
    auto* mixed = tensor({1, EXAMPLE_SEQUENCE, EXAMPLE_HIDDEN});
    auto* inject = tensor({1, EXAMPLE_SEQUENCE, EXAMPLE_CHANNELS});
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    int result = 1;
    void* workspace = nullptr;
    if (x && down && up && gate && mixed && inject &&
        aclnnTextGatedResidualGetWorkspaceSize(x, down, up, gate, nullptr, EXAMPLE_CHANNELS, 1e-6, false, mixed, inject,
                                               nullptr, nullptr, nullptr, &bytes, &executor) == ACL_SUCCESS &&
        (bytes == 0 || aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
        aclnnTextGatedResidual(workspace, bytes, executor, stream) == ACL_SUCCESS &&
        aclrtSynchronizeStream(stream) == ACL_SUCCESS) {
        std::vector<uint16_t> output(EXAMPLE_SEQUENCE * EXAMPLE_HIDDEN);
        if (aclrtMemcpy(output.data(), output.size() * sizeof(uint16_t), allocations[MIXED_ALLOCATION_INDEX],
                        output.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
            result = 0;
            for (auto value : output)
                if ((value & 0x7fff) != 0)
                    result = 1;
        }
    }
    if (workspace)
        aclrtFree(workspace);
    for (auto* t : tensors)
        aclDestroyTensor(t);
    for (auto* p : allocations)
        aclrtFree(p);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    std::printf("TextGatedResidual example: %s\n", result == 0 ? "PASS" : "FAIL");
    return result;
}
```
