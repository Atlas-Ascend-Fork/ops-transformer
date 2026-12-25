# aclnnGroupedMatmulActivation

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

融合分组矩阵乘（Grouped Matrix Multiplication，GMM）和Swish门控线性单元（Swish-Gated Linear Unit，SwiGLU）激活，用于混合专家网络的专家前向计算。`x`、`weight`和`y`均为ND格式。

设`M`为输入token总数，`K`为输入特征维度，`N`为矩阵乘输出维度，`E`为专家个数。根据`groupList`沿M轴将输入矩阵`X`分组。对专家$i$分到的行组成的矩阵$X_i$及其权重$W_i$，按FLOAT32累加计算分组矩阵乘结果$C_i$。其中$m$为组内行索引，$n$为输出列索引。

$$
C_i[m,n] = \sum_{k=0}^{K-1} X_i[m,k] \times W_i[k,n]
$$

GMM中间结果的逻辑shape为`(M,N)`。`swigluMode=2`时，沿N轴将$C_i$的前$N/2$列作为激活分支$C_{glu}$，后$N/2$列作为线性分支$C_{gate}$。激活分支先做上限裁剪，再计算带`gluAlpha`的Swish激活。线性分支对称裁剪后加上`gluBias`。两分支按对应位置相乘，得到每个token的$N/2$个输出元素。

$$
\begin{aligned}
u &= \min(C_{glu}, clampLimit), \\
v &= \operatorname{clip}(C_{gate},-clampLimit,clampLimit)+gluBias, \\
y_i &= \operatorname{Cast}_{T}\left(\frac{u}{1+\exp(-gluAlpha\times u)}\times v\right).
\end{aligned}
$$

SwiGLU在FLOAT32精度下计算，`clampLimit`、`gluAlpha`和`gluBias`均由double转换为FLOAT32参与计算。结果最终转换为`x`的数据类型$T$。

## 函数原型

先调用`aclnnGroupedMatmulActivationGetWorkspaceSize`获取计算所需的workspace大小及执行器，再调用`aclnnGroupedMatmulActivation`执行计算。

```cpp
aclnnStatus aclnnGroupedMatmulActivationGetWorkspaceSize(
    const aclTensor*     x,
    const aclTensor*     xScale,
    const aclTensor*     groupList,
    const aclTensorList* weight,
    const aclTensorList* weightScale,
    const aclTensorList* bias,
    int64_t              dequantMode,
    int64_t              dequantDtype,
    const char*          actType,
    int64_t              groupListType,
    const aclIntArray*   tuningConfig,
    int64_t              swigluMode,
    double               clampLimit,
    double               gluAlpha,
    double               gluBias,
    aclTensor*           y,
    uint64_t*            workspaceSize,
    aclOpExecutor**      executor)
```

```cpp
aclnnStatus aclnnGroupedMatmulActivation(
    void*          workspace,
    uint64_t       workspaceSize,
    aclOpExecutor* executor,
    aclrtStream    stream)
```

## aclnnGroupedMatmulActivationGetWorkspaceSize

- **参数说明**

  | 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | [非连续Tensor](../../../docs/zh/context/non_contiguous_tensor.md) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | x（const aclTensor*） | 输入 | 激活矩阵，对应公式中的X。 | 不支持空Tensor。按M轴分组，每行对应一个token。 | FLOAT16、BFLOAT16 | ND | `(M,K)` | √ |
  | xScale（const aclTensor*） | 输入 | 预留的激活缩放因子。 | 仅支持`nullptr`，不支持用空Tensor代替。 | - | - | - | - |
  | groupList（const aclTensor*） | 输入 | 专家分组信息。 | 须位于Device侧，不支持空Tensor。长度为E，元素含义由`groupListType`指定。 | INT64 | ND | `(E)` | √ |
  | weight（const aclTensorList*） | 输入 | 权重列表，对应公式中的W。 | 长度须为1，唯一的Tensor包含全部E个专家的权重，不支持空Tensor。数据类型须与`x`一致。转置状态由stride识别，布局见[约束说明](#约束说明)。 | FLOAT16、BFLOAT16 | ND | `(E,K,N)` | √ |
  | weightScale（const aclTensorList*） | 输入 | 预留的权重缩放因子列表。 | 仅支持`nullptr`或长度为0的列表。 | - | - | - | - |
  | bias（const aclTensorList*） | 输入 | 预留的矩阵乘偏置。 | 仅支持`nullptr`或长度为0的列表。 | - | - | - | - |
  | dequantMode（int64_t） | 输入 | 反量化模式。 | 仅支持2。该值用于接口兼容，非量化输入不执行反量化。 | - | - | - | - |
  | dequantDtype（int64_t） | 输入 | GMM中间结果的数据类型。 | 仅支持0，表示FLOAT32。 | - | - | - | - |
  | actType（const char*） | 输入 | 激活类型。 | 仅支持字符串`"swiglu"`。 | - | - | - | - |
  | groupListType（int64_t） | 输入 | 分组列表解释方式。 | 仅支持0和1。0表示各组的累计结束位置，1表示各组的token数。 | - | - | - | - |
  | tuningConfig（const aclIntArray*） | 输入 | 预留的调优配置。 | 仅支持`nullptr`或长度为0的数组。 | - | - | - | - |
  | swigluMode（int64_t） | 输入 | SwiGLU计算模式。 | 仅支持2，表示沿N轴前后分半，先裁剪再激活，计算过程见[功能说明](#功能说明)。 | - | - | - | - |
  | clampLimit（double） | 输入 | 激活分支的裁剪上限和线性分支的对称裁剪阈值。 | 须为不超过FLOAT32最大有限值的正有限数，转换为FLOAT32后须大于0。 | - | - | - | - |
  | gluAlpha（double） | 输入 | sigmoid输入缩放系数。 | 须为有限数且绝对值不超过FLOAT32最大有限值。 | - | - | - | - |
  | gluBias（double） | 输入 | 线性分支裁剪后加上的标量偏置。 | 须为有限数且绝对值不超过FLOAT32最大有限值。 | - | - | - | - |
  | y（aclTensor*） | 输出 | SwiGLU计算结果。 | 不支持空Tensor。数据类型须与`x`一致。 | FLOAT16、BFLOAT16 | ND | `(M,N/2)` | × |
  | workspaceSize（uint64_t*） | 输出 | 返回需要在Device侧申请的workspace大小。 | - | - | - | - | - |
  | executor（aclOpExecutor**） | 输出 | 返回算子执行器，包含了算子计算流程。 | - | - | - | - | - |

  <!-- npu="950" id8 -->
  - <term>Ascend 950PR&950DT系列产品</term>：`y`不支持非连续Tensor。
  <!-- end id8 -->

- **返回值**

  接口返回`aclnnStatus`，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验并创建执行器。常见返回码如下。

  | 返回码 | 码值 | 描述 |
  | --- | --- | --- |
  | `ACLNN_SUCCESS` | `0` | 已生成执行器并返回workspace大小。 |
  | `ACLNN_ERR_PARAM_NULLPTR` | `161001` | x、groupList、weight、y、workspaceSize或executor为空指针。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | weight的TensorList长度不为1，或唯一的元素为空指针。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | x、weight[0]、y的数据类型不一致，或输入输出Tensor的数据类型、数据格式、shape不符合要求。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | M、K、N或E超出支持范围，K、N不满足128对齐，或E × K × N超过INT64最大值。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | groupList不在Device内存。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | Tensor的stride、偏移或底层存储范围不符合要求。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | xScale不为`nullptr`，weightScale或bias为非空列表，或tuningConfig为非空数组。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | dequantMode不为2、dequantDtype不为0、actType为空指针或不为`"swiglu"`、groupListType不为0或1，或swigluMode不为2。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | clampLimit、gluAlpha或gluBias含非有限值或绝对值超出FLOAT32最大有限值，或clampLimit转换为FLOAT32后不大于0。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | 当前设备架构不受支持。 |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | y为非连续Tensor。 |
  | `ACLNN_ERR_INNER_CREATE_EXECUTOR` | `561101` | 创建执行器失败。 |
  | `ACLNN_ERR_INNER_NULLPTR` | `561103` | 准备输入、创建内部张量、构建计算任务或准备输出拷贝时未获得所需的内部对象。 |

## aclnnGroupedMatmulActivation

- **参数说明**

  | 参数名 | 输入/输出 | 描述 |
  | --- | --- | --- |
  | workspace | 输入 | 在Device侧申请的workspace内存地址。workspaceSize为0时可传`nullptr`。 |
  | workspaceSize | 输入 | 在Device侧申请的workspace大小，由第一段接口aclnnGroupedMatmulActivationGetWorkspaceSize获取，单位为字节。 |
  | executor | 输入 | 第一段接口返回的执行器，包含算子计算流程。 |
  | stream | 输入 | 指定执行任务的ACL stream。 |

- **返回值**

  接口返回`aclnnStatus`，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：aclnnGroupedMatmulActivation默认确定性实现。
- M、K、N的取值范围为`[1, 2147483647]`，其中K、N均须为128的整数倍。N为GMM输出列数，SwiGLU输出列数为N/2。
- E的取值范围为`[1,1024]`。权重的逻辑元素数E × K × N不得超过INT64最大值。
- 输入输出Tensor的数据类型、数据格式及shape如下。`x`、`weight[0]`和`y`须同时选择FLOAT16或同时选择BFLOAT16，不支持混用。

| Tensor | 数据类型（dtype） | 数据格式 | 调用方传入的视图shape |
| --- | --- | --- | --- |
| x | FLOAT16、BFLOAT16 | ND | `(M,K)` |
| weight[0] | FLOAT16、BFLOAT16 | ND | `(E,K,N)` |
| groupList | INT64 | ND | `(E,)` |
| y | FLOAT16、BFLOAT16 | ND | `(M,N/2)` |

- `weight`列表只包含一个三维Tensor。无论权重是否转置，传给`aclCreateTensor`的视图shape均为`(E,K,N)`。常用ND布局的描述符如下，stride以元素为单位。

| 布局 | weight[0]的stride | weight[0]的storage shape |
| --- | --- | --- |
| 非转置 | `(K*N,N,1)` | `(E,K,N)` |
| 转置 | `(K*N,1,K)` | `(E,N,K)` |

- 接口通过`(K*N,1,K)`识别转置权重，无需传入转置标志。使用非连续Tensor时，偏移和stride须非负，视图访问的所有元素须落在声明的底层存储范围内。
- `groupListType=0`时，groupList须非负、单调非递减，最后一个值不大于M；`groupListType=1`时，各组token数须非负且总和不超过M。允许专家的token数为0，分组数值由调用方保证合法。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：

    以下示例分别演示BF16输入、BF16输出和FP16输入、FP16输出的两段式调用。两次调用均使用非转置ND权重。

    ```cpp
    #include <acl/acl.h>
    #include <aclnn/acl_meta.h>
    #include <aclnnop/aclnn_grouped_matmul_activation.h>

    #include <algorithm>
    #include <cstdint>
    #include <cstdio>
    #include <cstring>
    #include <numeric>
    #include <vector>

    namespace {
    constexpr int64_t kE = 3;
    constexpr int64_t kM = 4;
    constexpr int64_t kK = 128;
    constexpr int64_t kN = 256;

    struct Tensor {
        void* data = nullptr;
        aclTensor* desc = nullptr;
        aclTensorList* list = nullptr;

        ~Tensor()
        {
            if (list != nullptr) {
                aclDestroyTensorList(list);  // 同时释放列表内的Tensor描述符
            } else if (desc != nullptr) {
                aclDestroyTensor(desc);
            }
            if (data != nullptr) {
                aclrtFree(data);
            }
        }
    };

    // 本例中的Tensor均为连续ND布局，视图shape与storage shape相同。
    template <typename T>
    bool CreateAclTensor(Tensor& t, const std::vector<int64_t>& shape, aclDataType dtype,
                        const std::vector<T>& values)
    {
        const size_t bytes = values.size() * sizeof(T);
        if (aclrtMalloc(&t.data, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMemcpy(t.data, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            return false;
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i) {
            strides[i - 1] = strides[i] * shape[i];
        }
        t.desc = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                shape.data(), shape.size(), t.data);
        return t.desc != nullptr;
    }

    float ToFloat(uint16_t value, aclDataType dtype)
    {
        if (dtype == ACL_FLOAT16) {
            return aclFloat16ToFloat(value);
        }
        // BF16的16位编码对应FLOAT32的高16位。
        const uint32_t bits = static_cast<uint32_t>(value) << 16;
        float result;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    }

    bool Run(aclrtStream stream, aclDataType dtype)
    {
        // 用uint16_t保存BF16或FP16的原始编码。
        const uint16_t one = (dtype == ACL_BF16) ? 0x3f80 : 0x3c00;
        std::vector<uint16_t> xData(kM * kK, one);
        std::vector<uint16_t> weightData(kE * kK * kN, one);
        std::vector<uint16_t> yData(kM * (kN / 2), 0);
        for (int64_t k = 0; k < kK; ++k) {
            auto row = weightData.begin() + (2 * kK + k) * kN;
            std::fill_n(row + kN / 2, kN / 2, 0);  // 专家2的线性分支权重置零
        }

        constexpr int64_t groupListType = 0;
        const std::vector<int64_t> groupData = {1, 1, 3};
        Tensor x, weight, groupList, y;
        if (!CreateAclTensor(x, {kM, kK}, dtype, xData) ||
            !CreateAclTensor(weight, {kE, kK, kN}, dtype, weightData) ||
            !CreateAclTensor(groupList, {kE}, ACL_INT64, groupData) ||
            !CreateAclTensor(y, {kM, kN / 2}, dtype, yData)) {
            return false;
        }
        // 全部专家共用一个三维权重Tensor，TensorList长度为1。
        weight.list = aclCreateTensorList(&weight.desc, 1);
        if (weight.list == nullptr) {
            return false;
        }

        constexpr int64_t dequantMode = 2;
        constexpr int64_t dequantDtype = 0;
        constexpr char actType[] = "swiglu";
        constexpr int64_t swigluMode = 2;
        constexpr double clampLimit = 7.0;
        constexpr double gluAlpha = 1.702;
        constexpr double gluBias = 1.0;

        // 第一段获取workspace大小和执行器。非量化场景不传缩放因子、矩阵乘偏置或调优配置。
        const aclTensor* xScale = nullptr;
        const aclTensorList* weightScale = nullptr;
        const aclTensorList* bias = nullptr;
        const aclIntArray* tuningConfig = nullptr;
        aclOpExecutor* executor = nullptr;
        uint64_t workspaceSize = 0;
        aclnnStatus ret = aclnnGroupedMatmulActivationGetWorkspaceSize(
            x.desc, xScale, groupList.desc, weight.list, weightScale, bias, dequantMode, dequantDtype, actType,
            groupListType, tuningConfig, swigluMode, clampLimit, gluAlpha, gluBias, y.desc, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::fprintf(stderr, "aclnnGroupedMatmulActivationGetWorkspaceSize failed: %d\n", static_cast<int>(ret));
            return false;
        }
        void* workspace = nullptr;
        if (workspaceSize > 0 && aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            aclDestroyAclOpExecutor(executor);
            return false;
        }

        // 第二段提交计算。执行器由ACLNN管理，同步完成后再释放workspace并读取输出。
        ret = aclnnGroupedMatmulActivation(workspace, workspaceSize, executor, stream);
        const auto syncRet = aclrtSynchronizeStream(stream);
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
        if (ret != ACL_SUCCESS || syncRet != ACL_SUCCESS) {
            std::fprintf(stderr, "execute: %d, synchronize: %d\n", static_cast<int>(ret), static_cast<int>(syncRet));
            return false;
        }

        // 两种编码对应相同分组。只拷贝有定义的输出行。
        const int64_t validRows = groupListType == 0 ? groupData.back() :
            std::accumulate(groupData.begin(), groupData.end(), int64_t{0});
        const size_t validBytes = validRows * (kN / 2) * sizeof(uint16_t);
        if (aclrtMemcpy(yData.data(), validBytes, y.data, validBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            return false;
        }
        for (int64_t row = 0; row < validRows; ++row) {
            const float expected = row == 0 ? 56.0f : 7.0f;
            for (int64_t col = 0; col < kN / 2; ++col) {
                const float actual = ToFloat(yData[row * (kN / 2) + col], dtype);
                if (actual != expected) {
                    std::fprintf(stderr, "expected %f, got %f\n", expected, actual);
                    return false;
                }
            }
        }
        return true;
    }
    }  // namespace

    int main()
    {
        constexpr int32_t deviceId = 0;
        if (aclInit(nullptr) != ACL_SUCCESS) {
            return 1;
        }
        if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
            aclFinalize();
            return 1;
        }
        aclrtStream stream = nullptr;
        bool ok = false;
        if (aclrtCreateStream(&stream) == ACL_SUCCESS) {
            const bool bf16Ok = Run(stream, ACL_BF16);
            const bool fp16Ok = Run(stream, ACL_FLOAT16);
            std::printf("BF16 %s, FP16 %s\n", bf16Ok ? "PASS" : "FAIL", fp16Ok ? "PASS" : "FAIL");
            ok = bf16Ok && fp16Ok;
            aclrtDestroyStream(stream);
        }
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ok ? 0 : 1;
    }
    ```

<!-- end id7 -->
