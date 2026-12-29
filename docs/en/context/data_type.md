# Data Types

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T22:51:17.450Z -->

For the full list of data types supported by **aclCreateTensor**, see "Data Types and Operation APIs > aclDataType" in the [*Runtime API*](https://hiascend.com/en/document/redirect/CannCommunityRuntimeApi). The parameter descriptions for two-phase APIs use the following abbreviations.

**Table 1**  Data Type Abbreviations

|   Primitive Data Type    | Abbreviation (Case-Insensitive) |
| :---------------: | :----------------------: |
|     ACL_FLOAT     |      FLOAT or FLOAT32      |
|    ACL_FLOAT16    |         FLOAT16          |
|     ACL_INT8      |           INT8           |
|     ACL_INT32     |          INT32           |
|     ACL_UINT8     |          UINT8           |
|     ACL_INT16     |          INT16           |
|    ACL_UINT16     |          UINT16          |
|    ACL_UINT32     |          UINT32          |
|     ACL_INT64     |          INT64           |
|    ACL_UINT64     |          UINT64          |
|    ACL_DOUBLE     |     DOUBLE or FLOAT64      |
|     ACL_BOOL      |           BOOL           |
|    ACL_STRING     |          STRING          |
|   ACL_COMPLEX64   |        COMPLEX64         |
|  ACL_COMPLEX128   |        COMPLEX128        |
|     ACL_BF16      |      BF16 or BFLOAT16      |
|     ACL_INT4      |           INT4           |
|     ACL_UINT1     |          UINT1           |
|   ACL_COMPLEX32   |        COMPLEX32         |
|   ACL_HIFLOAT8    |         HIFLOAT8         |
|  ACL_FLOAT8_E5M2  |       FLOAT8_E5M2        |
| ACL_FLOAT8_E4M3FN |      FLOAT8_E4M3FN       |
|  ACL_FLOAT8_E8M0  |       FLOAT8_E8M0        |
|  ACL_FLOAT6_E3M2  |       FLOAT6_E3M2        |
|  ACL_FLOAT6_E2M3  |       FLOAT6_E2M3        |
|  ACL_FLOAT4_E2M1  |       FLOAT4_E2M1        |
|  ACL_FLOAT4_E1M2  |       FLOAT4_E1M2        |
|   ACL_HIFLOAT4    |         HIFLOAT4         |
| ACL_HIFLOAT4_SCALE |      HIFLOAT4_SCALE      |

> **NOTE**
>
> - ACL_DT_UNDEFINED indicates that the data type is undefined and is therefore omitted from the table.
> - Supported data types vary by product. See the documentation for the specific operator for details.
