# CHANGELOG

> 本文档记录各版本的重要变更，版本按时间倒序排列。

## 9.3.0-beta.1

[源码标签 v9.3.0-beta.1](https://gitcode.com/cann/ops-transformer/tags/v9.3.0-beta.1) · [CANN 版本说明与配套关系](https://gitcode.com/cann/release-management/blob/master/9.3.0-beta.1/release-notes.md)

- 在 Atlas A2 和 Atlas A3 系列产品上，MsaIndexScore 优化了短序列解码时的多核任务分配，减少仅有少数核参与计算的情况。
- 在 Atlas A2 和 Atlas A3 系列产品上，GenericBlockSparseAttention 的 KV 输入支持 `TND` 和 `PA_BBND` 两种布局，`headDim` 支持 1～256，`topK` 上限为 512。

## 9.2.0

[源码标签 v9.2.0](https://gitcode.com/cann/ops-transformer/tags/v9.2.0) · [CANN 版本说明与配套关系](https://gitcode.com/cann/release-management/blob/master/9.2.0/release-notes.md)

- Atlas A2 和 Atlas A3 系列产品新增 GenericBlockSparseAttention、GenericBlockSparseAttentionGrad 及配套的元数据算子，正向和反向计算均可自定义稀疏块大小。
- FusedInferAttentionScore 在非量化 MLA 解码场景下支持 1～128 的任意整数 `headNum`。
- PyTorch 扩展支持按算子独立编译和定制子包，也支持在首次调用时编译所需算子。

## 9.1.0

[源码标签 v9.1.0](https://gitcode.com/cann/ops-transformer/tags/v9.1.0) · [CANN 版本说明与配套关系](https://gitcode.com/cann/release-management/blob/master/9.1.0/release-notes.md)

- 新增 SparseFlashMla 和 LightningIndexerV2。SparseFlashMla 支持在稀疏注意力计算中合并 KV。
- MoeInitRoutingV3 在非量化场景下支持 DropPad。
- Atlas A2 和 Atlas A3 系列产品新增 MhcPreSinkhorn、MhcPost 及其反向算子 MhcPreSinkhornBackward、MhcPostBackward。

## 9.0.0

[源码标签 v9.0.0](https://gitcode.com/cann/ops-transformer/tags/v9.0.0) · [CANN 版本说明与配套关系](https://gitcode.com/cann/release-management/blob/master/9.0.0/release-notes.md)

- SparseFlashAttentionGrad、LightningIndexerGrad 和 DenseLightningIndexerGradKLLoss 支持确定性计算。
- 新增 MatmulAlltoAll 和 AlltoAllMatmul，将矩阵乘法与 All-to-All 通信融合，用于采用 Ulysses 并行的长序列训练。
- `aclnnFusedInferAttentionScore`、`aclnnFusedInferAttentionScoreV2` 和 `aclnnFusedInferAttentionScoreV3` 自此版本起标记为废弃，建议迁移至 `aclnnFusedInferAttentionScoreV4`。

## 8.5.0

[源码标签 v8.5.0](https://gitcode.com/cann/ops-transformer/tags/v8.5.0) · [CANN 版本说明](https://gitcode.com/cann/release-management/blob/master/8.5.0/release-notes.md)

- 在 Atlas A3 系列产品上，AlltoAllvGroupedMatMul 和 GroupedMatMulAlltoAllv 支持 128 卡专家并行通信域。
- 扩展了 FlashAttention 正反向算子在 `TND` 布局下的接口支持，并优化了反向算子在 `TND` 布局和确定性计算场景下的性能。

## 8.5.0-beta.1

发布日期：2025-12-30

ops-transformer算子首个Beta版本8.5.0-beta.1 现已发布。本版本引入了多项新增特性、问题修复及性能改进，目前仍处于测试阶段。
我们诚挚欢迎社区反馈，以进一步提升ops-transformer的稳定性和功能完备性。
使用方式请参阅[官方文档](https://atomgit.com/cann/ops-transformer/blob/master/README.md)。

### 🔗 版本地址

[CANN 8.5.0-beta 1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/)

```
版本目录说明如下：
├── aarch64                  # CPU为ARM类型
│   ├── ops                  # ops算子包目录，用于归档算子子包
│   ├── ...
├── x86_64                   # CPU为X86类型
│   ├── ops                  # ops算子包目录，用于归档算子子包
│   ├── ...
```

### 📌 版本配套

**ops-transformer子包及相关组件与CANN版本配套关系**

| **CANN子包版本**                      | **配套CANN版本**        |
|:----------------------------------|---------------------|
| cann-ops-transformer 8.5.0-beta.1 | CANN 8.5.0-beta.1   |
| cann-ops-math 8.5.0-beta.1        | CANN 8.5.0-beta.1   |
| cann-ops-nn 8.5.0-beta.1          | CANN 8.5.0-beta.1   |
| cann-ops-cv 8.5.0-beta.1          | CANN 8.5.0-beta.1   |
| cann-hccl 8.5.0-beta.1            | CANN 8.5.0-beta.1   |
| cann-hixl 8.5.0-beta.1            | CANN 8.5.0-beta.1   |

### 🚀 关键特性

- 【工程能力】transformer类onnx算子插件支持。([#539](https://atomgit.com/cann/ops-transformer/pull/539))
- 【算子实现】部分推理算子新增对KirinX90支持。([#609](https://atomgit.com/cann/ops-transformer/pull/609))
- 【资料优化】增加QUICK_START，离线编译模式，aicore/graph模式下开发指南完善。([#612](https://atomgit.com/cann/ops-transformer/pull/612)、[#629](https://atomgit.com/cann/ops-transformer/pull/629)、[#342](https://atomgit.com/cann/ops-transformer/pull/342))
- 【资料优化】优化贡献指南中新算子贡献流程。([#384](https://atomgit.com/cann/ops-transformer/pull/384))

### 🐛 问题修复

- mc2通信域支持统一的torch.dist.group问题。([Issue47](https://atomgit.com/cann/ops-transformer/issues/47))
- add_example样例算子执行调用问题修复。([Issue174](https://atomgit.com/cann/ops-transformer/issues/174))
- 修复install_deps.sh脚本不支持openEuler系统的问题。([Issue255](https://atomgit.com/cann/ops-transformer/issues/255))
