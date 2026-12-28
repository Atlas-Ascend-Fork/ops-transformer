# aclnnStemOamPrepVarlenQ

## 产品支持情况

<!-- npu="960" id7 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id7 -->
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

- 接口功能：完成Stem OAM block-sparse attention中Q侧预处理计算，将按token维拼接存储的变长Q Tensor（shape为[total_tokens, H_q, D]）转化为按stem block（128个token）分组的flattened qFlat输出，供后续OAM score计算。
- 计算公式：

  符号说明：B = stemBlockSize，表示每个stem block的token数（当前仅支持128）；S = stemStride，表示每行内的stride group数（当前仅支持16）；R = 128 / 16 = 8，表示每个stem block内的行数；num_Qb[b] = ⌈qSeqLens[b] / B⌉，表示第b个batch的stem block数。

  阶段1 Scale Fusion：

  $$
  scale[b,h,pos] = qScale[cuSeqLensQ[b]+pos,\ h]
  $$

  其中scale为各token位置的缩放因子，pos为batch内token下标。

  阶段2 Varlen定位：

  $$
  Q\_seg[b] = q[cuSeqLensQ[b]:cuSeqLensQ[b]+qSeqLens[b],\ :,\ :]
  $$

  $$
  q\_padded[b] = num\_Qb[b] \times B
  $$

  $$
  Q\_dense[b] = zeros(q\_padded[b],\ H\_q,\ D,\ \text{FP32});\quad Q\_dense[b][:qSeqLens[b]] = Cast(Q\_seg[b],\ \text{FP32})
  $$

  超出qSeqLens[b]的位置补零。

  阶段3 Weighted Group Sum（自然顺序，NO flip）：

  $$
  Q\_blocks[b,h] = reshape(Q\_dense[b][:num\_Qb[b] \times B,\ h,\ :],\ [num\_Qb[b],\ R,\ S,\ D])
  $$

  $$
  Q\_weighted[b,h,qb,r,g,:] = Q\_blocks[b,h,qb,r,g,:] \times scale[b,\ h,\ qb \times B + r \times S + g]
  $$

  $$
  Q\_group\_sum[b,h,qb,g,:] = \sum_{r=0}^{R-1} Q\_weighted[b,h,qb,r,g,:]
  $$

  阶段4 Flatten：

  $$
  qFlat[b,h,qb,:] = reshape(Q\_group\_sum[b,h,qb,:,:],\ [kflat\_dim = S \times D])
  $$

  展开式：$qFlat[b,h,qb,\ g \times D : (g+1) \times D] = Q\_group\_sum[b,h,qb,g,:]$，其中g ∈ [0, S-1]（自然顺序）。

  阶段5 Cast输出：

  $$
  qFlat\_out = qFlat.to(\text{BF16})
  $$

  其中，b为batch下标，h为注意力头下标（共H_q个头），pos为batch内token下标，qb为batch内stem block下标，r为stem block内行下标（共R行，R=stemBlockSize/stemStride=8），g为行内stride group下标（g∈[0, S-1]，S=stemStride），D=128为head_dim；scale[b,h,pos]为第b个batch第pos个token在第h个头上的缩放因子；Q_seg[b]为第b个batch的Q序列；Q_dense[b]为Q_seg[b]经Cast FP32并补零到q_padded[b]个token后的结果；Q_blocks[b,h,qb,r,g,:]表示Q_dense[b]中第qb×stemBlockSize+r×stemStride+g个token在第h个头上的D维向量；Q_weighted[b,h,qb,r,g,:]为Q_blocks[b,h,qb,r,g,:]乘以对应位置的缩放因子。

- 关键特性：Q侧stride维度为自然顺序（不翻转），与K侧的翻转处理不同。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnStemOamPrepVarlenQGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnStemOamPrepVarlenQ”接口执行计算。

```cpp
aclnnStatus aclnnStemOamPrepVarlenQGetWorkspaceSize(
  const aclTensor   *q,
  const aclIntArray *qSeqLens,
  const aclIntArray *cuSeqLensQ,
  const aclTensor   *qScale,
  int64_t            stemBlockSize,
  int64_t            stemStride,
  aclTensor         *qFlat,
  uint64_t          *workspaceSize,
  aclOpExecutor     **executor)
```

```cpp
aclnnStatus aclnnStemOamPrepVarlenQ(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnStemOamPrepVarlenQGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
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
      <td>q（aclTensor*）</td>
      <td>输入</td>
      <td>表示变长Q Tensor，所有batch的token拼接存储。对应公式中q。</td>
      <td><ul><li>支持空Tensor，空Tensor时直接返回，workspaceSize为0。</li><li>最后一维必须等于128。</li><li>数据类型仅支持FLOAT8_E4M3FN。</li></ul></td>
      <td>FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>3 ([total_tokens, H_q, D])，D=128</td>
      <td>√</td>
    </tr>
    <tr>
      <td>qSeqLens（aclIntArray*）</td>
      <td>输入</td>
      <td>表示每个batch的Q序列长度。对应公式中qSeqLens。</td>
      <td><ul><li>长度等于batch，batch取值范围为[0, 1024]。</li><li>每个值≥0。</li><li>长度为0时按空Tensor处理，直接返回。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>1 ([batch])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cuSeqLensQ（aclIntArray*）</td>
      <td>输入</td>
      <td>表示Q的累积序列长度偏移量，用于varlen索引。对应公式中cuSeqLensQ。</td>
      <td><ul><li>长度等于batch+1。</li><li>cuSeqLensQ[0]必须为0。</li><li>cuSeqLensQ[batch]必须等于total_tokens。</li><li>满足前缀和关系cuSeqLensQ[b+1]-cuSeqLensQ[b]=qSeqLens[b]（零长序列允许相邻值相等）。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>1 ([batch+1])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>qScale（aclTensor*）</td>
      <td>输入</td>
      <td>表示Q的per-token scale factor。对应公式中qScale。</td>
      <td><ul><li>必填，q为FLOAT8_E4M3FN时不可为nullptr。</li><li>shape为[total_tokens, H_q]。</li><li>数据类型必须为FLOAT。</li><li>空Tensor：q为空Tensor或qSeqLens长度为0时接口直接返回，不校验qScale；其余场景不支持空Tensor。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>2 ([total_tokens, H_q])</td>
      <td>√</td>
    </tr>
    <tr>
      <td>stemBlockSize（int64_t）</td>
      <td>输入</td>
      <td>表示stem block大小，对应公式中B。控制每个stem block的token数量，决定Q Processing的分组粒度。</td>
      <td><ul><li>仅支持128。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>stemStride（int64_t）</td>
      <td>输入</td>
      <td>表示stem stride大小，对应公式中S。控制stem block内stride group的token数量，决定qFlat的维度粒度。</td>
      <td><ul><li>仅支持16。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>qFlat（aclTensor*）</td>
      <td>输出</td>
      <td>表示flattened Q输出，供OAM score计算使用。对应公式中qFlat_out。</td>
      <td><ul><li>数据类型固定为BFLOAT16。</li><li>shape为[batch, H_q, max_Qb, kflat_dim]，其中max_Qb=ceil(max(qSeqLens)/stemBlockSize)，kflat_dim=stemStride×D=16×128=2048。</li><li>空Tensor：q为空Tensor或qSeqLens长度为0时接口直接返回，不写入qFlat；其余场景shape必须为[batch, H_q, max_Qb, kflat_dim]。</li></ul></td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>4 ([batch, H_q, max_Qb, kflat_dim])</td>
      <td>√</td>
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
      <td>返回op执行器，包含了算子计算流程。</td>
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

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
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
      <td>q、qSeqLens、cuSeqLensQ、qFlat、workspaceSize、executor存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>q的数据类型不为FLOAT8_E4M3FN（不支持其他数据类型）。</td>
    </tr>
    <tr>
      <td>q为FP8时qScale为nullptr。</td>
    </tr>
    <tr>
      <td>qScale的数据类型不为FLOAT。</td>
    </tr>
    <tr>
      <td>qFlat的数据类型不为BFLOAT16。</td>
    </tr>
    <tr>
      <td>q的维度不为3或最后一维不等于128；qScale维度不为2；qFlat维度不为4。</td>
    </tr>
    <tr>
      <td>qSeqLens长度大于1024、或存在qSeqLens[b]小于0；cuSeqLensQ长度不等于batch+1、cuSeqLensQ[0]不为0、cuSeqLensQ非单调递增、cuSeqLensQ[b+1]-cuSeqLensQ[b]不等于qSeqLens[b]、或cuSeqLensQ[batch]不等于total_tokens。</td>
    </tr>
    <tr>
      <td>stemBlockSize不为128或stemStride不为16。</td>
    </tr>
  </tbody></table>

## aclnnStemOamPrepVarlenQ

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnStemOamPrepVarlenQGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第二段接口执行Tiling与Kernel下发，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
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
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>Tiling校验失败：qScale的shape与[total_tokens, H_q]不匹配，或qFlat的shape不满足[batch, H_q, max_Qb, kflat_dim]（max_Qb小于ceil(max(qSeqLens)/stemBlockSize)，或kflat_dim小于2048）。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_FIND_KERNEL_ERROR</td>
      <td>561003</td>
      <td>内部错误，查找Kernel二进制失败（如无匹配当前SoC版本的二进制）。</td>
    </tr>
  </tbody></table>

## 约束说明

- 确定性说明：aclnnStemOamPrepVarlenQ默认确定性实现。
- q的最后一维D必须等于128。
- stemBlockSize仅支持128，stemStride仅支持16。派生值：R = stemBlockSize / stemStride = 8，kflat_dim = stemStride × D = 2048。
- qFlat输出维度kflat_dim = stemStride × D = 16 × 128 = 2048。
- Q侧stride维度为自然顺序（g ∈ [0, S-1]），不翻转（与K侧处理不同）。
- 当qSeqLens中某batch值为0时，该batch对应的qFlat输出填充为零。
- q仅支持FLOAT8_E4M3FN数据类型，qScale必填且数据类型为FLOAT，qFlat输出固定为BFLOAT16。
- 支持空Tensor输入：当q为空或qSeqLens长度为0时，在属性校验通过后直接返回，workspaceSize为0。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

<!-- npu="960,950" id8 -->
<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：

```cpp
#include <iostream>
#include <vector>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_stem_oam_prep_varlen_q.h"

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);
    return 0;
}

int main()
{
    int32_t deviceId = 0; // 根据实际设备ID填写
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 参数设置
    int64_t total_tokens = 256;
    int64_t H_q = 32;
    int64_t D = 128;
    int64_t batch = 2;
    int64_t stemBlockSize = 128;
    int64_t stemStride = 16;
    int64_t max_Qb = 1; // ceil(max(qSeqLens)/stemBlockSize)
    int64_t kflat_dim = stemStride * D;

    // qSeqLens和cuSeqLensQ
    int64_t qSeqLens_data[] = {128, 128};
    int64_t cuSeqLensQ_data[] = {0, 128, 256};

    // 创建输入输出形状
    std::vector<int64_t> qShape = {total_tokens, H_q, D};
    std::vector<int64_t> qScaleShape = {total_tokens, H_q};
    std::vector<int64_t> qFlatShape = {batch, H_q, max_Qb, kflat_dim};

    // 设备地址
    void* qDeviceAddr = nullptr;
    void* qScaleDeviceAddr = nullptr;
    void* qFlatDeviceAddr = nullptr;

    // aclTensor
    aclTensor* q = nullptr;
    aclTensor* qScale = nullptr;
    aclTensor* qFlat = nullptr;
    aclIntArray* qSeqLens = nullptr;
    aclIntArray* cuSeqLensQ = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    int32_t exitCode = 0;

    // 任一步失败都break到函数末尾统一释放资源，避免中途return造成泄漏
    do {
        // 创建q tensor (FP8_E4M3FN)
        std::vector<uint8_t> hostQ(GetShapeSize(qShape), 1);
        ret = CreateAclTensor(hostQ, qShape, &qDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &q);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create q tensor failed. ERROR: %d\n", ret); exitCode = ret; break);

        // 创建qScale tensor (FLOAT)
        std::vector<float> hostQScale(GetShapeSize(qScaleShape), 1.0f);
        ret = CreateAclTensor(hostQScale, qScaleShape, &qScaleDeviceAddr, aclDataType::ACL_FLOAT, &qScale);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create qScale tensor failed. ERROR: %d\n", ret); exitCode = ret;
                  break);

        // 创建qFlat output tensor (BFLOAT16)
        std::vector<uint16_t> hostQFlat(GetShapeSize(qFlatShape), 0);
        ret = CreateAclTensor(hostQFlat, qFlatShape, &qFlatDeviceAddr, aclDataType::ACL_BF16, &qFlat);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create qFlat tensor failed. ERROR: %d\n", ret); exitCode = ret; break);

        // 创建qSeqLens和cuSeqLensQ
        qSeqLens = aclCreateIntArray(qSeqLens_data, batch);
        CHECK_RET(qSeqLens != nullptr, LOG_PRINT("aclCreateIntArray qSeqLens failed\n"); exitCode = -1; break);

        cuSeqLensQ = aclCreateIntArray(cuSeqLensQ_data, batch + 1);
        CHECK_RET(cuSeqLensQ != nullptr, LOG_PRINT("aclCreateIntArray cuSeqLensQ failed\n"); exitCode = -1; break);

        // 1. 获取workspace大小
        ret = aclnnStemOamPrepVarlenQGetWorkspaceSize(q, qSeqLens, cuSeqLensQ, qScale, stemBlockSize, stemStride, qFlat,
                                                      &workspaceSize, &executor);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnStemOamPrepVarlenQGetWorkspaceSize failed. ERROR: %d\n", ret);
                  exitCode = ret; break);

        // 2. 申请workspace
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); exitCode = ret;
                      break);
        }

        // 3. 执行计算
        ret = aclnnStemOamPrepVarlenQ(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnStemOamPrepVarlenQ failed. ERROR: %d\n", ret); exitCode = ret;
                  break);

        // 4. 同步等待任务执行结束
        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); exitCode = ret;
                  break);

        // 5. 获取输出结果
        auto qFlatSize = GetShapeSize(qFlatShape);
        std::vector<uint16_t> qFlatData(qFlatSize, 0);
        ret = aclrtMemcpy(qFlatData.data(), qFlatData.size() * sizeof(qFlatData[0]), qFlatDeviceAddr,
                          qFlatSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
                  exitCode = ret; break);

        // 打印前10个结果 (BF16 -> float转换打印)
        for (int64_t i = 0; i < 10 && i < qFlatSize; i++) {
            uint16_t bf16Val = qFlatData[i];
            uint32_t floatBits = static_cast<uint32_t>(bf16Val) << 16;
            float floatVal;
            std::memcpy(&floatVal, &floatBits, sizeof(float));
            LOG_PRINT("qFlat[%ld] is: %f\n", i, floatVal);
        }
    } while (0);

    // 6. 释放资源
    if (q != nullptr) {
        aclDestroyTensor(q);
    }
    if (qScale != nullptr) {
        aclDestroyTensor(qScale);
    }
    if (qFlat != nullptr) {
        aclDestroyTensor(qFlat);
    }
    if (qSeqLens != nullptr) {
        aclDestroyIntArray(qSeqLens);
    }
    if (cuSeqLensQ != nullptr) {
        aclDestroyIntArray(cuSeqLensQ);
    }

    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    if (qDeviceAddr != nullptr) {
        aclrtFree(qDeviceAddr);
    }
    if (qScaleDeviceAddr != nullptr) {
        aclrtFree(qScaleDeviceAddr);
    }
    if (qFlatDeviceAddr != nullptr) {
        aclrtFree(qFlatDeviceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return exitCode;
}
```

<!-- end id8 -->
