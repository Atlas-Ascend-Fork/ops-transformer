# aclnnIndexerQuantCacheV2

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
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

- 接口功能：在Indexer注意力机制的Epilogue阶段，对KV Cache进行原地压缩更新。将`float16`/`bfloat16`的激活值按逐块动态量化（Per-Block Dynamic Quantization）压缩为FP8（E4M3/E5M2）、HiFloat8（UINT8承载浮点编码）、MX-FP4或HiFloat4格式，并按`slotMapping`将量化结果与对应`cacheScale`散写到cache，值为-1的token跳过不处理。支持MX-FP8、Normal、HiFloat8、MX-FP4、HiFloat4五种量化模式，并支持通过`scaleAlg`选择量化scale计算算法。

- 版本演进：本接口兼容[aclnnIndexerQuantCache](aclnnIndexerQuantCache.md)功能，在其基础上新增`scaleAlg`参数，支持MX-FP4（`quantMode=3`）E2M1格式下基于FP32的amax与scale计算算法。在Ascend 960DT上还支持HiFloat4无偏量化。

- 计算公式：

  对`x`的最后一维（d轴）按量化粒度计算每组的amax并量化为目标dtype，记第g组为$x_g$（MX-FP8/MX-FP4模式每32个元素一组；HiFloat4模式每64个元素一组，Normal/HiFloat8模式整行一组）：

  - 场景1（`scaleAlg=0`）：与[aclnnIndexerQuantCache](aclnnIndexerQuantCache.md)计算公式一致，支持`quantMode=0/1/2/3/4`五种量化模式：

    $$
    scale_g = \frac{\max(|x_g|)}{Q\_MAX}, \quad q_i = \mathrm{round}\left(\frac{x_i}{scale_g}\right)
    $$

    其中，$Q\_MAX$为目标量化格式的最大可表示值（`FLOAT8_E4M3FN`为448，`FLOAT8_E5M2`为57344，HiFloat8为32768，`FLOAT4_E2M1`为6，`FLOAT4_E1M2`为1.75）。

    - `quantMode=0`（MX-FP8）：scale存储为`float8_e8m0`，固定向上取到2的幂，不受`roundScale`控制。
    - `quantMode=1`（Normal）：按行动态量化，scale存储为`float32`；`roundScale=true`时，对正scale取$2^{\lceil\log_2(scale)\rceil}$用于量化并写回。
    - `quantMode=2`（HiFloat8）：输出为$x \times xScale$后的hifloat8，不更新`cacheScaleRef`。
    - `quantMode=3`（MX-FP4）：按每32个元素量化为FP4（每字节打包2个fp4值），scale存储为`float8_e8m0`。
    - `quantMode=4`（HiFloat4）采用mse_first算法，Eb和Ec的判定阈值分别为4和2。

  - 场景2（`scaleAlg=1`）：当`quantMode=3`且`cacheRef`数据类型为`FLOAT4_E2M1`时，对每32个元素组成的有限值组$x_g$，在FP32精度下计算真实amax、scale和量化值：

    $$
    amax_g = \max\left(\max(|x_g|),\ 6 \times 2^{-126}\right), \quad t_g = \mathrm{FP32}\left(amax_g \times \mathrm{FP32}\left(\frac{1}{6}\right)\right)
    $$

    $$
    scale_g = 2^{\lceil\log_2(t_g)\rceil}, \quad q_i = \mathrm{E2M1\_RNE}\left(\mathrm{clamp}\left(\frac{x_i}{scale_g},\ -6,\ 6\right)\right)
    $$

    其中，scale以`float8_e8m0`存储（全零组的scale编码为1），FP4每字节打包2个值；若组内包含Inf或NaN，该组scale写为E8M0 NaN编码`0xFF`，该组FP4数据写为正零，不影响其他组。`roundScale`与`xScale`在该模式下不生效。

    当`quantMode=4`时，HiFloat4采用无偏量化。每64个元素共享一个E6M2尺度Ea。每8个元素的绝对值最大值乘以Ea的倒数后，大于等于3.75时置Eb为1。每4个元素的绝对值最大值乘以Ea的倒数后，若所在组的Eb为1则再乘以0.5，结果大于等于1.875时置Ec为1。每组4字节的scale依次存储Ea、8个Eb位和16个Ec位。`roundScale`和`xScale`均不生效。

- 示例：

  ```text
  # cache/cache_scale均为4D [blockNum, blockSize, 1, headDim]; num_slots = blockNum * blockSize = 32
  cache shape:        [4, 8, 1, 32]   # FLOAT4_E2M1, headDim=32 >= d(32)
  cache_scale shape:  [4, 8, 1, 1]    # FLOAT8_E8M0, mode3 scaleCol=1
  x shape:            [2, 32]         # FLOAT16
  slot_mapping shape: [2]             # INT32, 例如 [1, -1]
  quantMode = 3
  roundScale = true
  xScale = 1.0
  scaleAlg = 1
  cache out shape:        [4, 8, 1, 32]   (原地更新)
  cache_scale out shape:  [4, 8, 1, 1]    (原地更新)
  ```

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnIndexerQuantCacheV2GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnIndexerQuantCacheV2”接口执行计算。

```cpp
aclnnStatus aclnnIndexerQuantCacheV2GetWorkspaceSize(
  aclTensor       *cacheRef,
  aclTensor       *cacheScaleRef,
  const aclTensor *x,
  const aclTensor *slotMapping,
  int64_t          quantMode,
  bool             roundScale,
  float            xScale,
  int64_t          scaleAlg,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnIndexerQuantCacheV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnIndexerQuantCacheV2GetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 220px">
  <col style="width: 110px">
  <col style="width: 300px">
  <col style="width: 300px">
  <col style="width: 240px">
  <col style="width: 100px">
  <col style="width: 160px">
  <col style="width: 110px">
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
      <td>cacheRef（aclTensor*）</td>
      <td>输入/输出</td>
      <td>表示当前层的分页KV Cache，原地更新，对应计算公式中的量化目标。MX-FP4和HiFloat4模式下每字节打包2个fp4值。</td>
      <td><ul><li>不支持空Tensor。</li><li>既是输入也是输出（原地操作）。</li><li>数据类型需与quantMode、scaleAlg匹配。</li><li>仅支持四维[blockNum, blockSize, 1, headDim]，dim2固定为1，仅在blockNum维支持非连续（分页）。</li></ul></td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2、UINT8、FLOAT4_E2M1、FLOAT4_E1M2、HIFLOAT4</td>
      <td>ND</td>
      <td>[blockNum, blockSize, 1, headDim]（num_slots=blockNum×blockSize）</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cacheScaleRef（aclTensor*）</td>
      <td>输入/输出</td>
      <td>表示每块量化的scale因子，原地更新，对应计算公式中scale。</td>
      <td><ul><li>不支持空Tensor。</li><li>既是输入也是输出（原地操作）；HiFloat8模式下保持原值不变。</li><li>数据类型需与quantMode匹配。</li><li>仅支持四维[blockNum, blockSize, 1, scaleHeadDim]，dim2固定为1，scaleHeadDim≥scaleCol，仅在blockNum维支持非连续（分页）。</li></ul></td>
      <td>FLOAT、FLOAT8_E8M0、HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>[blockNum, blockSize, 1, scaleHeadDim]（scaleHeadDim≥scaleCol）</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x（const aclTensor*）</td>
      <td>输入</td>
      <td>待量化的激活输入，对应计算公式中x。</td>
      <td><ul><li>不支持空Tensor。</li><li>最后一维d须能被32整除且d≤8192。HiFloat4模式下d须为64的倍数。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>[..., d]（前导维乘积为bs）</td>
      <td>√</td>
    </tr>
    <tr>
      <td>slotMapping（const aclTensor*）</td>
      <td>输入</td>
      <td>token到cache slot的索引映射，值为-1表示跳过该token。</td>
      <td><ul><li>不支持空Tensor。</li><li>维度需等于x的维度减1。</li><li>元素取值范围为[-1, num_slots-1]。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>与x去掉最后一维后的shape一致</td>
      <td>√</td>
    </tr>
    <tr>
      <td>quantMode（int64_t）</td>
      <td>输入</td>
      <td>量化模式。</td>
      <td>支持0（MX-FP8）、1（Normal）、2（HiFloat8）、3（MX-FP4）、4（HiFloat4）。scaleAlg=1时仅支持3（E2M1）或4。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundScale（bool）</td>
      <td>输入</td>
      <td>Normal模式下是否将scale向上取到2的幂。</td>
      <td>仅在scaleAlg=0且quantMode=1时生效。建议值为true。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>xScale（float）</td>
      <td>输入</td>
      <td>HiFloat8模式下的全局scale乘数。</td>
      <td>仅在scaleAlg=0且quantMode=2时生效。建议值为1.0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg（int64_t）</td>
      <td>输入</td>
      <td>量化scale算法选择。</td>
      <td>0保持原量化算法。1在MX-FP4 E2M1下采用FP32计算scale，在HiFloat4下采用无偏量化。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回算子执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>码值</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>cacheRef、cacheScaleRef、x、slotMapping、workspaceSize或executor存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>scaleAlg取值不在{0, 1}范围内，或scaleAlg=1时使用了MX-FP4 E2M1和HiFloat4以外的量化格式。</td>
    </tr>
    <tr>
      <td>cacheRef、cacheScaleRef、x或slotMapping为空Tensor。</td>
    </tr>
    <tr>
      <td>scaleAlg=1时cacheRef或cacheScaleRef不为四维，或两者的blockNum、blockSize不一致。</td>
    </tr>
    <tr>
      <td>cacheRef或cacheScaleRef布局不符合约束（须连续或仅blockNum维非连续）。</td>
    </tr>
  </tbody></table>

## aclnnIndexerQuantCacheV2

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnIndexerQuantCacheV2GetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：aclnnIndexerQuantCacheV2默认确定性实现。
- Batch一致性：aclnnIndexerQuantCacheV2默认Batch一致性实现。
- 数据类型组合需与`quantMode`、`scaleAlg`匹配：
  - `scaleAlg=0`：`quantMode=0`（MX-FP8）时`cacheRef`为`FLOAT8_E4M3FN`/`FLOAT8_E5M2`且`cacheScaleRef`为`FLOAT8_E8M0`；`quantMode=1/2`（Normal/HiFloat8）时`cacheRef`为`FLOAT8_E4M3FN`/`FLOAT8_E5M2`/`UINT8`且`cacheScaleRef`为`FLOAT`；`quantMode=3`（MX-FP4）时`cacheRef`为`FLOAT4_E2M1`/`FLOAT4_E1M2`且`cacheScaleRef`为`FLOAT8_E8M0`。
  - `quantMode=3`且`scaleAlg=1`时，`cacheRef`须为`FLOAT4_E2M1`，`cacheScaleRef`须为`FLOAT8_E8M0`。
  - Ascend 960DT的`quantMode=4`模式下，两种算法均要求`cacheRef`为`HIFLOAT4`，`cacheScaleRef`为`HIFLOAT4_SCALE`。
- `cacheRef`与`cacheScaleRef`均仅支持四维shape `[blockNum, blockSize, 1, headDim]`，倒数第二维固定为1，各block内连续，仅在`blockNum`维支持非连续（分页）；其中`scaleAlg=1`或`quantMode=4`时要求两者的`blockNum`和`blockSize`分别相等。
- `headDim`长度约束：
  - `cacheRef`的`headDim`须大于等于`d`（MX-FP4和HiFloat4模式按逻辑FP4元素计且必须为偶数）。
  - `cacheScaleRef`的`scaleHeadDim`须大于等于`scaleCol`（`quantMode=0/3`时`scaleCol=d/32`，`quantMode=4`时`scaleCol=d/64`，`quantMode=1/2`时`scaleCol=1`）。
- `x`的最后一维（d轴）须能被32整除且`d≤8192`。HiFloat4模式下`d`须为64的倍数。
- `slotMapping`的维度应等于`x`的维度减1；值为-1的token会被跳过不处理，其余有效元素取值范围为`[0, blockNum × blockSize - 1]`，且元素值应保证不重复，重复时不保证结果正确性。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_indexer_quant_cache_v2.h"

namespace {
bool Check(aclError status, const char* operation)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    std::cerr << operation << " failed: " << status << std::endl;
    return false;
}

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    void* workspace = nullptr;
    std::vector<void*> buffers;
    std::vector<aclTensor*> tensors;

    ~Resources()
    {
        if (stream != nullptr) {
            Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream (cleanup)");
        }
        for (auto tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        for (auto buffer : buffers) {
            Check(aclrtFree(buffer), "aclrtFree");
        }
        if (workspace != nullptr) {
            Check(aclrtFree(workspace), "aclrtFree workspace");
        }
        if (stream != nullptr) {
            Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        }
        if (deviceSet) {
            Check(aclrtResetDevice(0), "aclrtResetDevice");
        }
        if (initialized) {
            Check(aclFinalize(), "aclFinalize");
        }
    }

    aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype, const void* data, size_t bytes)
    {
        void* deviceData = nullptr;
        // 申请device侧内存并拷贝host侧输入数据
        if (!Check(aclrtMalloc(&deviceData, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc tensor")) {
            return nullptr;
        }
        buffers.push_back(deviceData);
        if (!Check(aclrtMemcpy(deviceData, bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D")) {
            return nullptr;
        }
        // 计算连续tensor的strides
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i) {
            strides[i - 1] = strides[i] * shape[i];
        }
        // 创建aclTensor
        auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                      shape.size(), deviceData);
        if (tensor == nullptr) {
            std::cerr << "aclCreateTensor failed" << std::endl;
            return nullptr;
        }
        tensors.push_back(tensor);
        return tensor;
    }
};
} // namespace

int main()
{
    // 1. device/stream初始化
    Resources resources;
    if (!Check(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    resources.initialized = true;
    if (!Check(aclrtSetDevice(0), "aclrtSetDevice")) {
        return 1;
    }
    resources.deviceSet = true;
    if (!Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    // 2.构造输入与原地输出（以quantMode=3、scaleAlg=1的MX-FP4 E2M1模式为例）
    constexpr int64_t slots = 32;
    constexpr int64_t d = 32;
    constexpr int64_t tokens = 2;
    std::vector<uint8_t> cacheData(slots * d / 2, 0x5A);
    std::vector<uint8_t> scaleData(slots, 0xA5);
    // 0x3f00为FP16数值1.75；slotData={1, -1}表示写入slot 1，跳过第2个token
    std::vector<uint16_t> xData(tokens * d, 0x3f00);
    std::vector<int32_t> slotData = {1, -1};
    auto cache = resources.CreateTensor({4, 8, 1, d}, ACL_FLOAT4_E2M1, cacheData.data(), cacheData.size());
    auto scale = resources.CreateTensor({4, 8, 1, 1}, ACL_FLOAT8_E8M0, scaleData.data(), scaleData.size());
    auto x = resources.CreateTensor({tokens, d}, ACL_FLOAT16, xData.data(), xData.size() * sizeof(uint16_t));
    auto mapping = resources.CreateTensor({tokens}, ACL_INT32, slotData.data(), slotData.size() * sizeof(int32_t));
    if (cache == nullptr || scale == nullptr || x == nullptr || mapping == nullptr) {
        return 1;
    }

    // 3.调用aclnnIndexerQuantCacheV2两段式接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (!Check(aclnnIndexerQuantCacheV2GetWorkspaceSize(cache, scale, x, mapping, 3, true, 1.0f, 1, &workspaceSize,
                                                        &executor),
               "GetWorkspaceSize")) {
        return 1;
    }
    if (workspaceSize != 0 &&
        !Check(aclrtMalloc(&resources.workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc workspace")) {
        return 1;
    }
    if (!Check(aclnnIndexerQuantCacheV2(resources.workspace, workspaceSize, executor, resources.stream),
               "aclnnIndexerQuantCacheV2") ||
        !Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }

    // 4. 拷回原地更新后的结果并校验
    if (!Check(aclrtMemcpy(cacheData.data(), cacheData.size(), resources.buffers[0], cacheData.size(),
                           ACL_MEMCPY_DEVICE_TO_HOST),
               "aclrtMemcpy cache D2H") ||
        !Check(aclrtMemcpy(scaleData.data(), scaleData.size(), resources.buffers[1], scaleData.size(),
                           ACL_MEMCPY_DEVICE_TO_HOST),
               "aclrtMemcpy scale D2H")) {
        return 1;
    }

    // E2M1: ceil_pow2(1.75 / 6) = 1/2 (E8M0编码126)，缩放值3.5舍入为4 (编码6)
    for (int64_t slot = 0; slot < slots; ++slot) {
        const uint8_t expectedScale = slot == 1 ? 126 : 0xA5;
        if (scaleData[slot] != expectedScale) {
            std::cerr << "scale mismatch at slot " << slot << std::endl;
            return 1;
        }
        for (int64_t col = 0; col < d / 2; ++col) {
            const uint8_t expected = slot == 1 ? 0x66 : 0x5A;
            if (cacheData[slot * d / 2 + col] != expected) {
                std::cerr << "cache mismatch at slot " << slot << ", column " << col << std::endl;
                return 1;
            }
        }
    }
    std::cout << "IndexerQuantCacheV2 PASS: cache, scale and untouched slots verified." << std::endl;
    return 0;
}
```
