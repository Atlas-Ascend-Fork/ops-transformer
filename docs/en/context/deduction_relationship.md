# Deduction Relationship

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T22:54:51.188Z -->

This document explains how aclnn APIs determine the computation type when inputs have different data types. It provides tables and examples for Tensor-Tensor and Tensor-Scalar inputs.

## Tensor-Tensor Deduction Relationship

### Deduction Rules

When the two **input aclTensor data types** differ, APIs such as aclnnAdd and aclnnMul use both types to determine the computation type.

For a list of data types supported by aclTensor, see [Data Types](data_type.md). The rules below apply to a subset of these types and are similar to [Type Promotion](https://pytorch.org/docs/stable/tensor_attributes.html#type-promotion-doc) in PyTorch.

> **NOTE**
>
> - The table uses the abbreviations shown in parentheses for ACL\_FLOAT\(f32\), ACL\_FLOAT16\(f16\), ACL\_DOUBLE\(f64\), ACL\_BF16\(bf16\), ACL\_INT8\(s8\), ACL\_UINT8\(u8\), ACL\_INT16\(s16\), ACL\_UINT16\(u16\), ACL\_INT32\(s32\), ACL\_UINT32\(u32\), ACL\_INT64\(s64\), ACL\_UINT64\(u64\), ACL\_BOOL\(bool\), ACL\_COMPLEX32\(c32\), ACL\_COMPLEX64\(c64\), ACL\_COMPLEX128\(c128\).
> - Find the two input data types in the leftmost column and the header row. The cell at their intersection gives the deduced type.
> - A cross (×) means that no type can be deduced for this input combination. See each API's documentation for the input types it supports.

**Table 1**  Data type deduction relationship

|    Data Type    | f32 | f16 | f64 | bf16 |  s8  |  u8  | s16 | u16 | s32 | u32 | s64 | u64 | bool | c32 | c64 | c128 |
| :------------: | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :-: | :--: | :-: | :--: | :-: | :--: | :--: | :--: | :--: |
| **f32** | f32 | f32 | f64 | f32 | f32 | f32 | f32 | × | f32 | × | f32 | × | f32 | c64 | c64 | c128 |
| **f16** | f32 | f16 | f64 | f32 | f16 | f16 | f16 | × | f16 | × | f16 | × | f16 | c32 | c64 | c128 |
| **f64** | f64 | f64 | f64 | f64 | f64 | f64 | f64 | × | f64 | × | f64 | × | f64 | c128 | c128 | c128 |
| **bf16** | f32 | f32 | f64 | bf16 | bf16 | bf16 | bf16 | × | bf16 | × | bf16 | × | bf16 | c64 | c64 | c128 |
|  **s8**  | f32 | f16 | f64 | bf16 |  s8  | s16 | s16 | × | s32 | × | s64 | × |  s8  | c32 | c64 | c128 |
|  **u8**  | f32 | f16 | f64 | bf16 | s16 |  u8  | s16 | × | s32 | × | s64 | × |  u8  | c32 | c64 | c128 |
| **s16** | f32 | f16 | f64 | bf16 | s16 | s16 | s16 | × | s32 | × | s64 | × | s16 | c32 | c64 | c128 |
| **u16** |  ×  |  ×  |  ×  |  ×  |  ×  |  ×  |  ×  | u16 |  ×  | × |  ×  | × |  ×  |  ×  | c64 | c128 |
| **s32** | f32 | f16 | f64 | bf16 | s32 | s32 | s32 | × | s32 | × | s64 | × | s32 | c32 | c64 | c128 |
| **u32** |  ×  |  ×  |  ×  |  ×  |  ×  |  ×  |  ×  | × |  ×  | u32 |  ×  | × |  ×  |  ×  | c64 | c128 |
| **s64** | f32 | f16 | f64 | bf16 | s64 | s64 | s64 | × | s64 | × | s64 | × | s64 | c32 | c64 | c128 |
| **u64** |  ×  |  ×  |  ×  |  ×  |  ×  |  ×  |  ×  | × |  ×  | × |  ×  | u64 |  ×  |  ×  | c128 | c128 |
| **bool** | f32 | f16 | f64 | bf16 |  s8  |  u8  | s16 | × | s32 | × | s64 | × | bool | c32 | c64 | c128 |
| **c32** | c64 | c32 | c128 | c64 | c32 | c32 | c32 | × | c32 | × | c32 | × | c32 | c32 | c64 | c128 |
| **c64** | c64 | c64 | c128 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c128 | c64 | c64 | c64 | c128 |
| **c128** | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 | c128 |

### Deduction Examples

- For float16 and float32 inputs, aclnnAdd deduces float32.
- For float32 and bool inputs, aclnnAdd deduces float32.

## Tensor-Scalar Deduction Relationship

### Deduction Rules

When the **input Tensor data type** differs from the **input Scalar data type**, APIs such as aclnnAdds and aclnnMuls use both types to deduce a data type.

For a list of data types supported by aclTensor, see [Data Types](data_type.md). The rules below apply to a subset of these types and are similar to [Type Promotion](https://pytorch.org/docs/stable/tensor_attributes.html#type-promotion-doc) in PyTorch.

> **NOTE**
>
> - The table uses the abbreviations shown in parentheses for ACL\_FLOAT\(f32\), ACL\_FLOAT16\(f16\), ACL\_DOUBLE\(f64\), ACL\_BF16\(bf16\), ACL\_INT8\(s8\), ACL\_UINT8\(u8\), ACL\_INT16\(s16\), ACL\_UINT16\(u16\), ACL\_INT32\(s32\), ACL\_UINT32\(u32\), ACL\_INT64\(s64\), ACL\_UINT64\(u64\), ACL\_BOOL\(bool\), ACL\_COMPLEX32\(c32\), ACL\_COMPLEX64\(c64\), ACL\_COMPLEX128\(c128\).
> - Find the Scalar type in the leftmost column and the Tensor type in the header row. The cell at their intersection gives the initial type deduced from the input type categories.
> - A cross (×) means that no type can be deduced for this input combination. An API may adjust the computation type based on the product model, Scalar value, or output data type. See the documentation for the specific API.

**Table 2**  Data type deduction relationship

|    Data Type    | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 | bool | c32 | c64 | c128 |
| :------------: | :-: | :-: | :--: | :--: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--: | :--: | :--: | :--: |
| **f32** | f32 | f16 | f64 | bf16 | f32 | f32 | f32 | × | f32 | × | f32 | × | f32 | c32 | c64 | c128 |
| **f16** | f32 | f16 | f64 | bf16 | f32 | f32 | f32 | × | f32 | × | f32 | × | f32 | c32 | c64 | c128 |
| **f64** | f32 | f16 | f64 | bf16 | f32 | f32 | f32 | × | f32 | × | f32 | × | f32 | c128 | c128 | c128 |
| **bf16** | f32 | f16 | f64 | bf16 | f32 | f32 | f32 | × | f32 | × | f32 | × | f32 | c32 | c64 | c128 |
|  **s8**  | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 |  s8  | c32 | c64 | c128 |
|  **u8**  | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 |  u8  | c32 | c64 | c128 |
| **s16** | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 | s16 | c32 | c64 | c128 |
| **u16** | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 |  ×  | c32 | c64 | c128 |
| **s32** | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 | s32 | c32 | c64 | c128 |
| **u32** | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 |  ×  | c32 | c64 | c128 |
| **s64** | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 | s64 | c32 | c64 | c128 |
| **u64** | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 |  ×  | c32 | c64 | c128 |
| **bool** | f32 | f16 | f64 | bf16 | s8 | u8 | s16 | u16 | s32 | u32 | s64 | u64 | bool | c32 | c64 | c128 |
| **c32** | c64 | c32 | c128 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c32 | c64 | c128 |
| **c64** | c64 | c32 | c128 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c32 | c64 | c128 |
| **c128** | c64 | c32 | c128 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c64 | c32 | c64 | c128 |

### Deduction Examples

- For a float16 Tensor and a float32 Scalar, Table 2 gives an initial type of float16.
- For a bool Tensor and a float32 Scalar, Table 2 gives an initial type of float32.
