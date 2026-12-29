# 互转换关系

当一个API（如aclnnAdd、aclnnMul等）**输出的aclTensor数据类型**与**输入的数据类型**推导后的计算类型不一致时，API内部会检查计算结果能否转换成输出的数据类型。

以下转换规则涉及的[数据类型](data_type.md)包括：

- 基础浮点类型：ACL\_FLOAT16、ACL\_FLOAT、ACL\_DOUBLE、ACL\_BF16。
- 低精度浮点类型：ACL\_HIFLOAT8、ACL\_FLOAT8\_E5M2、ACL\_FLOAT8\_E4M3FN、ACL\_FLOAT8\_E8M0、ACL\_FLOAT6\_E3M2、ACL\_FLOAT6\_E2M3、ACL\_FLOAT4\_E2M1、ACL\_FLOAT4\_E1M2、ACL\_HIFLOAT4。
- 整数类型：ACL\_INT8、ACL\_UINT8、ACL\_INT16、ACL\_UINT16、ACL\_INT32、ACL\_UINT32、ACL\_INT64、ACL\_UINT64。
- 复数类型：ACL\_COMPLEX32、ACL\_COMPLEX64、ACL\_COMPLEX128。
- 布尔类型：ACL\_BOOL。

转换需要满足以下规则，不满足规则时，调用API会出现参数校验失败。

- 整数类型间可以转换，也支持往基础浮点类型、复数类型转换。
- 基础浮点类型间可以转换，也支持往复数类型转换。基础浮点类型到整数类型的转换以具体算子API文档为准。
- 复数类型间可以转换。复数类型到基础浮点类型的转换以具体算子API文档为准，不支持往其他非复数类型转换。
- 布尔类型支持往整数类型、基础浮点类型、复数类型转换，非布尔类型不支持往布尔类型转换。
- 涉及低精度浮点类型的转换规则以具体接口说明为准。

除了以上场景，其他场景的转换均不支持。

以上规则仅用于判断计算结果能否隐式转换为输出的数据类型，不保证转换前后的数值精度一致。如果和算子API说明有冲突，以具体API说明为准。
