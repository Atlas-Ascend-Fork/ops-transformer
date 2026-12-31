# aclnnSparseFlashAttentionV3

[查看源码](https://gitcode.com/cann/ops-transformer/tree/master/attention/sparse_flash_attention)

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：sparse_flash_attention（SFA）是针对大序列长度推理场景的高效注意力计算模块，该模块通过“只计算关键部分”大幅减少计算量，然而会引入大量的离散访存，造成数据搬运时间增加，进而影响整体性能。V3在V2基础上增加TND Query/KV累计长度参数，并通过attentionOut的Tensor类型选择输出类型，V1/V2接口保持不变。

- 长度参数约定：Query和KV分别按各自布局校验。例如Query为TND、KV为PA_BSND时，Query传`cuSeqLengthsQueryOptional`，KV传`actualSeqLengthsKvOptional`和`blockTableOptional`。

  TND下，`cuSeqLengths*`表示每个batch的累计存储边界，可同时传入`actualSeqLengths*`表示各batch实际参与计算的长度；不传`actualSeqLengths*`时使用相邻`cuSeqLengths*`的差值。例如`cuSeqLengths*=[0, 5, 10]`、`actualSeqLengths*=[3, 4]`表示各占5个位置，分别使用前3个和前4个。这不改变V1/V2在TND布局下`[B]`累计结束位置的语义。

- 计算公式：

$$
\text{softmax}(\frac{Q@\tilde{K}^T}{\sqrt{d_k}})@\tilde{V}
$$

其中$\tilde{K},\tilde{V}$为基于某种选择算法（如`lightning_indexer`）得到的重要性较高的Key和Value，一般具有稀疏或分块稀疏的特征，$d_k$为$Q,\tilde{K}$每一个头的维度。

## 函数原型

每个算子分为[两段式接口](https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/context/two_phase_api.md)，必须先调用“aclnnSparseFlashAttentionV3GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnSparseFlashAttentionV3”接口执行计算。

```cpp
aclnnStatus aclnnSparseFlashAttentionV3GetWorkspaceSize(
    const aclTensor     *query,
    const aclTensor     *key,
    const aclTensor     *value,
    const aclTensor     *sparseIndices,
    const aclTensor     *blockTableOptional,
    const aclTensor     *actualSeqLengthsQueryOptional,
    const aclTensor     *actualSeqLengthsKvOptional,
    const aclTensor     *cuSeqLengthsQueryOptional,
    const aclTensor     *cuSeqLengthsKvOptional,
    const aclTensor     *queryRopeOptional,
    const aclTensor     *keyRopeOptional,
    const aclTensor     *sinksOptional,
    double              scaleValue,
    int64_t             sparseBlockSizeOptional,
    char                *layoutQueryOptional,
    char                *layoutKvOptional,
    int64_t             sparseMode,
    int64_t             preTokens,
    int64_t             nextTokens,
    int64_t             attentionMode,
    bool                returnSoftmaxLse,
    const aclTensor     *attentionOut,
    const aclTensor     *softmaxMax,
    const aclTensor     *softmaxSum,
    uint64_t            *workspaceSize,
    aclOpExecutor       **executor)
```

```cpp
aclnnStatus aclnnSparseFlashAttentionV3(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    const aclrtStream stream)
```

## aclnnSparseFlashAttentionV3GetWorkspaceSize

  > [!NOTE]
  >
  >- query、key、value参数维度含义：B（Batch Size）表示输入样本批量大小、S（Sequence Length）表示输入样本序列长度、H（Head Size）表示hidden层的大小、N（Head Num）表示多头数、D（Head Dim）表示hidden层最小的单元尺寸，且满足D=H/N、T表示所有Batch输入样本序列长度的累加和。
  >- Q\_S和S1表示query shape中的S，KV\_S和S2表示key shape中的S，Q\_N和N1表示num\_query\_heads，KV\_N和N2表示num\_key\_value\_heads，T1表示query shape中的T，T2表示key shape中的输入样本序列长度的累加和。
  >- sparse_size表示一次离散选取的block数。

### 参数说明

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| query（aclTensor） | 输入 | attention结构的Query输入。 | 不支持空tensor。 | FLOAT16、BFLOAT16 | ND | layoutQueryOptional为BSND时，shape为(B,S1,N1,D)。<br>layoutQueryOptional为TND时，shape为(T1,N1,D)。 | x |
| key（aclTensor） | 输入 | attention结构的Key输入。 | 不支持空tensor。<br>block_num为PageAttention时block总数。 | FLOAT16、BFLOAT16 | ND | layoutKvOptional为PA_BSND时，shape为(block_num, block_size, KV_N, D)。<br>layoutKvOptional为BSND时，shape为(B, S2, KV_N, D)。<br>layoutKvOptional为TND时，shape为(T2, KV_N, D)。 | ✓ |
| value（aclTensor） | 输入 | attention结构的Value输入。 | 支持传入空指针。传入空指针时，使用key作为value；不支持空tensor。<br>当sparseBlockSizeOptional为1、2或4时，非空value的数据须与key一致，由调用方保证；可以是不同的Tensor对象。 | FLOAT16、BFLOAT16 | ND | shape与key的shape一致。 | ✓ |
| sparseIndices（aclTensor） | 输入 | 离散取kvCache的索引。 | 不支持空tensor。<br>需要保证每行有效值均在前半部分，无效值均在后半部分，且需要满足sparse_size大于0。 | INT32 | ND | layoutQueryOptional为BSND时，shape为(B, S1, N2, sparse_size)。<br>layoutQueryOptional为TND时，shape为(T1, N2, sparse_size)。 | x |
| blockTableOptional（aclTensor） | 输入 | 表示PageAttention中kvCache存储使用的block映射表。 | 不支持空tensor。<br>第二维长度不小于所有batch中最大的S2对应的block数量，即S2_max / block_size向上取整。 | INT32 | ND | shape为(B,block_table_size)，其中block_table_size不小于ceilDiv(S2_max,block_size)。 | x |
| actualSeqLengthsQueryOptional（aclTensor） | 输入 | 各batch的Query有效token数。 | 可选。TND时可与cuSeqLengthsQueryOptional同时传入，指定每段前缀中参与计算的token数；不传时使用cu相邻差。BSND时不传使用Query的S长度。值须非负且不超过对应存储段长度，由调用方保证；不支持空tensor。 | INT32 | ND | (B,) | x |
| actualSeqLengthsKvOptional（aclTensor） | 输入 | 各batch的Key和Value有效token数。 | TND时可与cuSeqLengthsKvOptional同时传入，指定每段前缀中参与计算的token数；不传时使用cu相邻差。BSND时可选，不传使用Key的S长度；PA_BSND时必传。值须非负且不超过对应存储段长度，由调用方保证；不支持空tensor。 | INT32 | ND | (B,) | x |
| cuSeqLengthsQueryOptional（aclTensor） | 输入 | TND布局中各batch的Query累计存储边界。 | layoutQueryOptional为TND时必传，BSND时不传。首项为0，后续值非递减，末项为Query的T1，相邻差表示各batch存储段长度；数据内容由调用方保证，不支持空tensor。 | INT32 | ND | (B+1,) | x |
| cuSeqLengthsKvOptional（aclTensor） | 输入 | TND布局中各batch的KV累计存储边界。 | layoutKvOptional为TND时必传，BSND或PA_BSND时不传。首项为0，后续值非递减，末项为KV的T2，相邻差表示各batch存储段长度；数据内容由调用方保证，不支持空tensor。 | INT32 | ND | (B+1,) | x |
| queryRopeOptional（aclTensor） | 输入 | 表示MLA结构中的query的RoPE信息。 | 可选项。须与keyRopeOptional成对为空指针（不使用RoPE），或成对传入非空tensor（使用RoPE，Dr为64）。<br>不支持空tensor。 | FLOAT16、BFLOAT16 | ND | layoutQueryOptional为TND时，shape为(T1,N1,Dr)。<br>layoutQueryOptional为BSND时，shape为(B,S1,N1,Dr)。 | x |
| keyRopeOptional（aclTensor） | 输入 | 表示MLA结构中的key的RoPE信息。 | 可选项。须与queryRopeOptional成对为空指针（不使用RoPE），或成对传入非空tensor（使用RoPE，Dr为64）。<br>不支持空tensor。 | FLOAT16、BFLOAT16 | ND | layoutKvOptional为TND时，shape为(T2,N2,Dr)。<br>layoutKvOptional为BSND时，shape为(B,S2,N2,Dr)。<br>layoutKvOptional为PA_BSND时，shape为(block_num,block_size,N2,Dr)。 | ✓ |
| sinksOptional（aclTensor） | 输入 | attention结构中的可学习的sinks信息。 | 当前支持的平台须传入空指针。 | FLOAT | ND | shape支持(N1)。 | x |
| scaleValue（double） | 输入 | 代表缩放系数。 | - | - | - | - | - |
| sparseBlockSizeOptional（int64_t） | 输入 | 代表sparse阶段的block大小。 | sparseBlockSizeOptional为1时，为Token-wise稀疏化场景，将每个token视为独立单元，在计算重要性分数时，评估每个查询token与每个键值token之间的独立关联程度。<br>sparseBlockSizeOptional为大于1小于等于128时，为Block-wise稀疏化场景，将token序列划分为固定大小的连续块，以块为单位进行重要性评估，块内token共享相同的稀疏化决策。 | INT64 | - | - | - |
| layoutQueryOptional（char） | 输入 | 标识输入query的数据排布格式。 | 支持传入BSND和TND。 | STRING | - | - | - |
| layoutKvOptional（char） | 输入 | 标识输入key的数据排布格式。 | 支持传入TND、BSND和PA_BSND，其中PA_BSND在开启PageAttention时使用。 | STRING | - | - | - |
| sparseMode（int64_t） | 输入 | 表示sparse的模式。 | sparseMode为0时，代表全部计算。<br>sparseMode为3时，代表rightDownCausal模式的mask，对应以右下顶点往左上为划分线的下三角场景。 | INT64 | - | - | - |
| preTokens（int64_t） | 输入 | 用于稀疏计算，表示attention需要和前几个Token计算关联。 | 仅支持2^63-1。 | INT64 | - | - | - |
| nextTokens（int64_t） | 输入 | 用于稀疏计算，表示attention需要和后几个Token计算关联。 | 仅支持2^63-1。 | INT64 | - | - | - |
| attentionMode（int64_t） | 输入 | 表示attention的计算模式。 | 仅支持传入2，表示MLA-absorb模式。 | INT64 | - | - | - |
| returnSoftmaxLse（bool） | 输入 | 用于表示是否返回softmaxMax和softmaxSum。 | True表示返回，False表示不返回。 | BOOL | - | - | - |
| attentionOut（aclTensor） | 输出 | 公式中的输出。 | 不支持空tensor。输出数据类型由调用方创建的attentionOut Tensor决定。FLOAT16或BFLOAT16须与query的数据类型一致。 | FLOAT16、BFLOAT16、FLOAT32 | ND | layoutQueryOptional为BSND时，shape为(B,S1,N1,D)。<br>layoutQueryOptional为TND时，shape为(T1,N1,D)。 | x |
| softmaxMax（aclTensor） | 输出 | Attention算法对query乘key的结果，取max得到softmaxMax。 | 不支持空tensor。returnSoftmaxLse为True时结果有效；为False时结果不可用。 | FLOAT | ND | layoutQueryOptional为BSND时，shape为(B,N2,S1,N1/N2)。<br>layoutQueryOptional为TND时shape为(N2,T1,N1/N2)。 | x |
| softmaxSum（aclTensor） | 输出 | Attention算法query乘key的结果减去softmaxMax，再取exp，接着求sum，得到softmaxSum。 | 不支持空tensor。returnSoftmaxLse为True时结果有效；为False时结果不可用。 | FLOAT | ND | layoutQueryOptional为BSND时，shape为(B,N2,S1,N1/N2)。<br>layoutQueryOptional为TND时shape为(N2,T1,N1/N2)。 | x |
| workspaceSize（uint64_t*） | 输出 | 返回需要在Device侧申请的workspace大小。 | - | - | - | - | - |
| executor（aclOpExecutor） | 输出 | 返回op执行器，包含了算子计算流程。 | - | - | - | - | - |

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/context/aclnn_return_code.md)。

  第一段接口校验输入的布局、类型和shape。前缀和首项为0、非递减、末项匹配输入T轴，以及actual值非负且不超过对应cu区间长度等设备数据内容由调用方保证。TND存储段的有效token位于前缀，尾部padding位置的输出不作为有效结果。

  第一段接口会完成入参校验，出现以下场景时报错：

    <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
    <col style="width: 319px">
    <col style="width: 144px">
    <col style="width: 671px">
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
                <td>如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。value传入空指针时，使用key作为value，不因value为空指针返回该错误码。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>query、key、value、sparseIndices、blockTableOptional、actualSeqLengthsQueryOptional、actualSeqLengthsKvOptional、cuSeqLengthsQueryOptional、cuSeqLengthsKvOptional、queryRopeOptional、keyRopeOptional、sinksOptional、scaleValue、sparseBlockSizeOptional、layoutQueryOptional、layoutKvOptional、sparseMode、attentionMode、returnSoftmaxLse、attentionOut、softmaxMax、softmaxSum的数据类型和数据格式不在支持的范围内。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_RUNTIME_ERROR</td>
                <td>361001</td>
                <td>在Atlas A2/A3系列产品上，sinksOptional传入非空指针。</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>sparseMode、sparseBlockSizeOptional、preTokens、nextTokens等参数的取值不在支持范围内，且在Tiling阶段校验失败。</td>
            </tr>
        </tbody>
    </table>

## aclnnSparseFlashAttentionV3

### 参数说明

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| workspace | 输入 | 在Device侧申请的workspace内存地址。 | - | - | - | - | - |
| workspaceSize | 输入 | 在Device侧申请的workspace大小，由第一段接口aclnnSparseFlashAttentionV3GetWorkspaceSize获取。 | - | - | - | - | - |
| executor | 输入 | op执行器，包含了算子计算流程。 | - | - | - | - | - |
| stream | 输入 | 指定执行任务的Stream。 | - | - | - | - | - |

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 该接口支持推理场景下使用。
- N1支持情况：

  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：
    - N1支持1~128。
  <!-- end id8 -->

- N2仅支持1。
- block_size为一个block的token数，block_size取值为16的倍数，且最大支持1024。
- 参数query中的D和key、value的D值相等为512。
- queryRopeOptional与keyRopeOptional须成对为空指针或成对传入非空tensor：均为空指针时表示不使用RoPE，仅对512维nope部分做注意力计算；均传入非空tensor时Dr相等为64。不支持空tensor。
- 参数query、key、value的数据类型必须保持一致。
- sparseBlockSizeOptional为1、2或4时，第二次矩阵乘实际复用key数据作为value；若value非空，调用方须保证其数据与key一致，不要求二者为同一个Tensor对象。
- `layoutKvOptional`为`BSND`或`TND`时，必须与`layoutQueryOptional`一致；为`PA_BSND`时，Query支持`BSND`或`TND`。
- attentionOut为FLOAT16或BFLOAT16时须与query类型一致。

  <!-- npu="A3,910b" id9 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：支持attentionOut输出FLOAT32。
  <!-- end id9 -->

- 支持sparseBlockSizeOptional整除block_size。

  <!-- npu="A3,910b" id10 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：
    - 支持[1,128]，且要求是2的幂次方，在PageAttention场景下要求sparseBlockSizeOptional整除block_size。
  <!-- end id10 -->

- returnSoftmaxLse为True时，layoutKvOptional约束如下：

  <!-- npu="A3,910b" id11 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：
    - 支持layoutKvOptional为PA_BSND。
  <!-- end id11 -->

- 仅在layoutKvOptional为PA_BSND时，key、value和keyRopeOptional支持首轴非连续，其余轴必须连续。

  <!-- npu="A3,910b" id12 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：PA_BSND场景下，key、value和传入的keyRopeOptional的首轴stride须为各自每个token元素数的整数倍，换算成token行数后的物理页间距不得小于逻辑页大小。key和value的物理页间距必须一致，RoPE缓存可使用独立的物理页间距。
  <!-- end id12 -->

<!-- npu="A3,910b" id13 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：参数sinksOptional须传入空指针。
<!-- end id13 -->

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](https://gitcode.com/cann/ops-transformer/blob/master/docs/zh/context/compile_and_run_sample.md)。

```cpp
/*!
 * \file test_aclnn_sparse_flash_attention_v3.cpp
 * \brief aclnnSparseFlashAttentionV3接口调用示例
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include "acl/acl.h"
#include "aclnn/opdev/fp16_t.h"
#include "aclnnop/aclnn_sparse_flash_attention_v3.h"

#define CHECK_RET(cond, return_expr) \
    do {                               \
        if (!(cond)) {                   \
            return_expr;                   \
        }                                \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                              \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtContext* context, aclrtStream* stream) {
    // 固定写法，AscendCL初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateContext(context, deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetCurrentContext(*context);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * aclDataTypeSize(dataType);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main() {
    // 1. （固定写法）device/context/stream初始化，参考AscendCL对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtContext context;
    aclrtStream stream;
    auto ret = Init(deviceId, &context, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> qShape = {1, 16, 512};                // T1, N1, D
    std::vector<int64_t> kShape = {2048, 1, 512};              // T2, N2, D
    std::vector<int64_t> vShape = {2048, 1, 512};              // T2, N2, D
    std::vector<int64_t> sparseIndicesShape = {1, 1, 2048};    // T1, N2, K
    std::vector<int64_t> outShape = {1, 16, 512};             // T1, N1, D
    std::vector<int64_t> softmaxMaxShape = {1, 1, 16};        // N2, T1, G
    std::vector<int64_t> softmaxSumShape = {1, 1, 16};        // N2, T1, G
    std::vector<int64_t> actSeqQLenshape = {2};               // B+1
    std::vector<int64_t> actSeqKvLenshape = {2};           // B+1
    std::vector<int64_t> qRopeShape = {1, 16, 64};            // T1, N1, Drope
    std::vector<int64_t> kRopeShape = {2048, 1, 64};          // T2, N2, Drope

    void* qDeviceAddr = nullptr;
    void* kDeviceAddr = nullptr;
    void* vDeviceAddr = nullptr;
    void* sparseIndicesDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    void* softmaxMaxDeviceAddr = nullptr;
    void* softmaxSumDeviceAddr = nullptr;
    void* actSeqQLenDeviceAddr = nullptr;
    void* actSeqKvLenDeviceAddr = nullptr;
    void* qRopeDeviceAddr = nullptr;
    void* kRopeDeviceAddr = nullptr;

    aclTensor* q = nullptr;
    aclTensor* k = nullptr;
    aclTensor* v = nullptr;
    aclTensor* sparseIndices = nullptr;
    aclTensor* out = nullptr;
    aclTensor* softmaxMax = nullptr;
    aclTensor* softmaxSum = nullptr;
    aclTensor* actSeqQLen = nullptr;
    aclTensor* actSeqKvLen = nullptr;
    aclTensor* qRope = nullptr;
    aclTensor* kRope = nullptr;

    std::vector<op::fp16_t> qHostData(1 * 16 * 512, 1.0);
    std::vector<op::fp16_t> kHostData(2048 * 1 * 512, 1.0);
    std::vector<op::fp16_t> vHostData(2048 * 1 * 512, 1.0);
    std::vector<int32_t> sparseIndicesHostData(2048);
    std::iota(sparseIndicesHostData.begin(), sparseIndicesHostData.end(), 0);
    std::vector<op::fp16_t> outHostData(1 * 16 * 512, 1.0);
    std::vector<float> softmaxMaxHostData(16, 3.0);
    std::vector<float> softmaxSumHostData(16, 3.0);
    std::vector<int32_t> actSeqQLenHostData = {0, 1};
    std::vector<int32_t> actSeqKvLenHostData = {0, 2048};
    std::vector<op::fp16_t> qRopeHostData(1 * 16 * 64, 1.0);
    std::vector<op::fp16_t> kRopeHostData(2048 * 1 * 64, 1.0);

    ret = CreateAclTensor(qHostData, qShape, &qDeviceAddr, aclDataType::ACL_FLOAT16, &q);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(kHostData, kShape, &kDeviceAddr, aclDataType::ACL_FLOAT16, &k);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vHostData, vShape, &vDeviceAddr, aclDataType::ACL_FLOAT16, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sparseIndicesHostData, sparseIndicesShape,
                          &sparseIndicesDeviceAddr, aclDataType::ACL_INT32, &sparseIndices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT16, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(softmaxMaxHostData, softmaxMaxShape,
                          &softmaxMaxDeviceAddr, aclDataType::ACL_FLOAT, &softmaxMax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(softmaxSumHostData, softmaxSumShape,
                          &softmaxSumDeviceAddr, aclDataType::ACL_FLOAT, &softmaxSum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(actSeqQLenHostData, actSeqQLenshape,
                          &actSeqQLenDeviceAddr, aclDataType::ACL_INT32, &actSeqQLen);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(actSeqKvLenHostData, actSeqKvLenshape,
                          &actSeqKvLenDeviceAddr, aclDataType::ACL_INT32, &actSeqKvLen);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(qRopeHostData, qRopeShape, &qRopeDeviceAddr, aclDataType::ACL_FLOAT16, &qRope);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(kRopeHostData, kRopeShape, &kRopeDeviceAddr, aclDataType::ACL_FLOAT16, &kRope);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    double scaleValue = 0.0416666666666667;
    int64_t sparseBlockSize = 1;
    int64_t sparseMode = 0;
    int64_t attentionMode = 2;
    int64_t preTokens = 9223372036854775807;
    int64_t nextTokens = 9223372036854775807;
    // bool deterministic = false;
    char layoutQuery[5] = {'T', 'N', 'D', 0};
    char layoutKey[5] = {'T', 'N', 'D', 0};

    // 3. 调用CANN算子库API，需要修改为具体的API名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    bool returnSoftmaxLse = false;

    // 调用aclnnSparseFlashAttentionV3第一段接口
    ret = aclnnSparseFlashAttentionV3GetWorkspaceSize(q, k, v, sparseIndices, nullptr, nullptr, nullptr,
                                                      actSeqQLen, actSeqKvLen, qRope, kRope, nullptr, scaleValue, sparseBlockSize, layoutQuery,
                                                      layoutKey, sparseMode, preTokens, nextTokens, attentionMode,
                                                      returnSoftmaxLse, out, softmaxMax, softmaxSum, &workspaceSize,
                                                      &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnSparseFlashAttentionV3GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用aclnnSparseFlashAttentionV3第二段接口
    ret = aclnnSparseFlashAttentionV3(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSparseFlashAttentionV3 failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    aclDestroyTensor(q);
    aclDestroyTensor(k);
    aclDestroyTensor(v);
    aclDestroyTensor(sparseIndices);
    aclDestroyTensor(out);
    aclDestroyTensor(softmaxMax);
    aclDestroyTensor(softmaxSum);
    aclDestroyTensor(actSeqQLen);
    aclDestroyTensor(actSeqKvLen);
    aclDestroyTensor(qRope);
    aclDestroyTensor(kRope);

    // 6. 释放device资源
    aclrtFree(qDeviceAddr);
    aclrtFree(kDeviceAddr);
    aclrtFree(vDeviceAddr);
    aclrtFree(sparseIndicesDeviceAddr);
    aclrtFree(softmaxMaxDeviceAddr);
    aclrtFree(softmaxSumDeviceAddr);
    aclrtFree(outDeviceAddr);
    aclrtFree(actSeqQLenDeviceAddr);
    aclrtFree(actSeqKvLenDeviceAddr);
    aclrtFree(qRopeDeviceAddr);
    aclrtFree(kRopeDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}

```
