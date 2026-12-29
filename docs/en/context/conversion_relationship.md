# Conversion Relationship

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T22:50:47.848Z -->

When the **output aclTensor data type** differs from the computation type deduced from the **input data types**, APIs such as aclnnAdd and aclnnMul check whether the result can be implicitly converted to the output data type.

The following [data types](data_type.md) are covered by these rules.

- Basic floating-point types include ACL_FLOAT16, ACL_FLOAT, ACL_DOUBLE, and ACL_BF16.
- Low-precision floating-point types include ACL_HIFLOAT8, ACL_FLOAT8_E5M2, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, ACL_FLOAT6_E3M2, ACL_FLOAT6_E2M3, ACL_FLOAT4_E2M1, ACL_FLOAT4_E1M2, and ACL_HIFLOAT4.
- Integer types include ACL_INT8, ACL_UINT8, ACL_INT16, ACL_UINT16, ACL_INT32, ACL_UINT32, ACL_INT64, ACL_UINT64.
- Complex types include ACL_COMPLEX32, ACL_COMPLEX64, ACL_COMPLEX128.
- The Boolean type is ACL_BOOL.

Conversions must follow the rules below. The API fails parameter validation if a conversion violates them.

- An integer type can be converted to another integer type, a basic floating-point type, or a complex type.
- A basic floating-point type can be converted to another basic floating-point type or a complex type. For conversions to integer types, see the documentation for the specific operator API.
- A complex type can be converted to another complex type. For conversions from complex types to basic floating-point types, see the documentation for the specific operator API. Conversions from complex types to all other non-complex types are not supported.
- A Boolean value can be converted to an integer, basic floating-point, or complex type. Only Boolean values can be implicitly converted to the Boolean type.
- For conversions involving low-precision floating-point types, see the documentation for the specific API.

Conversions in scenarios other than those described above are not supported.

These rules apply only to implicit conversion of computation results to the output data type. A permitted conversion may lose precision. If these rules conflict with the documentation for a specific operator API, the API documentation takes precedence.
