# Ascend 950 Operator List

> **Instruction**:
>
> - **Operator directory**: The directory name is the lowercase underscore form of the operator name. Each directory contains all deliverables of the operator, including code implementation, examples, and documents. For details about the directory, see [Project Directory](./install/dir_structure.md).
> - **Operator execution hardware unit**: Most operators run on AI Core, and a few run on AI CPU. By default, operators mentioned in the project refer to AI Core operators. For details about AI Core and AI CPU, see [Ascend C Operator Development](https://hiascend.com/en/document/redirect/CannCommunityOpdevAscendC). In version 8.5.0 or later, the corresponding section is "Hardware Implementation". In other versions, the corresponding section is "Concepts and Terms > Hardware Architecture and Data Processing Principles".
> - **Operator API list**: To facilitate operator calls, CANN provides a set of C APIs for executing operators, generally prefixed with aclnn. For the full API list, see [aclnn List](op_api_list.md).
> - **V version evolution**: Some operators have multiple V versions. Select the highest V version when using them. A higher-version operator is compatible with all capabilities of lower-version operators.

Operators supported by Ascend 950 and their categories are as follows:

<table><thead>
  <tr>
    <th rowspan="2">Operator Category</th>
    <th rowspan="2">Operator Directory</th>
    <th colspan="2">Operator Implementation</th>
    <th>aclnn Call</th>
    <th>Graph Mode Call</th>
    <th rowspan="2">Operator Execution Hardware Unit</th>
    <th rowspan="2">Description</th>
  </tr>
  <tr>
    <th>op_kernel</th>
    <th>op_host</th>
    <th>op_api</th>
    <th>op_graph</th>
  </tr></thead>
<tbody>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/attention_update/README_en.md">attention_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the intermediate results lse and localOut output by the PA operator in each SP domain into global results.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/attention_worker_combine/README_en.md">attention_worker_combine</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses the attention token data processed by multiple computation units, weights the results based on expert weights, outputs the final attention fusion result, and updates the layer ID.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/attn_epilogue/README_en.md">attn_epilogue</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Attention output projection post-processing that fuses inverse RoPE, two-stage MXFP8 activation quantization, and WoA/WoB matrix multiplication; supports NG=8/2/1 and ND/NZ weights.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/block_sparse_attention/README_en.md">block_sparse_attention</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs forward computation of BlockSparseAttention in training scenarios.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/dense_lightning_indexer_softmax_lse/README_en.md">dense_lightning_indexer_softmax_lse</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>DenseLightningIndexerSoftmaxLse operator.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/flash_attention_score/README_en.md">flash_attention_score</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements self-attention computation using the FlashAttention algorithm.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/flash_attention_score_grad/README_en.md">flash_attention_score_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward output of attention in training scenarios, that is, the backward computation of FlashAttentionScore.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/flash_attn/README_en.md">flash_attn</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the forward output of FlashAttention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/flash_attn_grad/README_en.md">flash_attn_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of FlashAttention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/fused_causal_conv1d/README_en.md">fused_causal_conv1d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs causal 1D convolution on the sequence. Uses cached data along the sequence dimension (length is the convolution kernel width minus 1) to pad the head of each sequence, ensuring that the output depends on the current and historical inputs. After the convolution completes, updates the current sequence part data to the cache. Based on the output of causal 1D convolution, adds the original input to the output to implement residual connection. Supports APC (Automatic Prefix Caching), MTP (speculative decoding), residual connection, and other features.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/fused_infer_attention_score/README_en.md">fused_infer_attention_score</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>FlashAttention operator for decode and prefill scenarios.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/gather_pa_kv_cache/README_en.md">gather_pa_kv_cache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>According to the blockId values in blockTables and the seqLen of key/value in seqLens, moves and concatenates non-contiguous tokens from keyCache/valueCache into contiguous key/value sequences.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/generic_block_sparse_attention/README_en.md">generic_block_sparse_attention</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Forward attention computation that specifies the sparse block pattern through sparseBlockIdx/sparseBlockCount.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/generic_block_sparse_attention_grad/README_en.md">generic_block_sparse_attention_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Generic block sparse attention backward operator. Computes and propagates gradients on the selected Q blocks according to rsvdBlockIdx/rsvdBlockCount.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/generic_block_sparse_attention_grad_metadata/README_en.md">generic_block_sparse_attention_grad_metadata</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI CPU</td>
    <td>Preceding operator of generic_block_sparse_attention_grad, used to compute the load balancing of generic_block_sparse_attention_grad.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/inplace_fused_causal_conv1d/README_en.md">inplace_fused_causal_conv1d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs causal 1D convolution on the sequence. Uses cached data along the sequence dimension (length is the convolution kernel width minus 1) to pad the head of each sequence, ensuring that the output depends on the current and historical inputs. After the convolution completes, updates the current sequence part data to the cache. Based on the output of causal 1D convolution, adds the original input to the output to implement residual connection. Supports APC (Automatic Prefix Caching), MTP (speculative decoding), residual connection, in-place update, and other features.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/kv_quant_sparse_flash_attention/README_en.md">kv_quant_sparse_flash_attention</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Supports `Per-Token-Head-Tile-128 quantization` input based on Sparse Flash Attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/lightning_indexer/README_en.md">lightning_indexer</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Obtains the Top-k positions corresponding to each token based on a series of operations.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/lightning_indexer_v2/README_en.md">lightning_indexer_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the Top-k positions of each token based on Query, Key, and weight.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/masked_causal_conv1d/README_en.md">masked_causal_conv1d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a masked causal 1D grouped convolution operation on the tokens of the hidden layer.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/masked_causal_conv1d_backward/README_en.md">masked_causal_conv1d_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs the backward gradient calculation of the 1D grouped convolution operation on the tokens of the hidden layer.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/mla_prolog_v3/README_en.md">mla_prolog_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Inference MlaPrologV3WeightNz operator.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/mla_prolog_v4/README_en.md">mla_prolog_v4</a></td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>AI Core</td>
    <td>Performs MLA preprocessing for non-quantized input and supports Q and Cache quantization.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/quant_mla_prolog/README_en.md">quant_mla_prolog</a></td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>AI Core</td>
    <td>Performs MLA preprocessing for quantized input.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/quant_lightning_indexer/README_en.md">quant_lightning_indexer</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Preprocessing calculation of SparseFlashAttention in inference scenarios. It selects key sparse tokens and performs quantization on the input query and key to implement store-8-compute-8.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/chunk_kda_fwd/README_en.md">chunk_kda_fwd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes the chunked forward computation of KDA without CP splitting.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/recurrent_gated_delta_rule/README_en.md">recurrent_gated_delta_rule</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Recurrent Gated Delta Rule operator for the incremental inference scenario.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/recurrent_kda/README_en.md">recurrent_kda</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes the recursive forward calculation of KDA (Kimi Delta Attention), for decode and MTP short-sequence tasks.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/ring_attention_update/README_en.md">ring_attention_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>In training scenarios, updates the results of two FlashAttention computations.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/scatter_pa_cache/README_en.md">scatter_pa_cache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the key at the specified position in KCache.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/scatter_pa_kv_cache/README_en.md">scatter_pa_kv_cache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the key and value at the specified position in KCache and VCache.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/sparse_flash_attention/README_en.md">sparse_flash_attention</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>An efficient attention computation module for inference tasks with long sequence lengths.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/sparse_flash_attention_grad/README_en.md">sparse_flash_attention_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs backward gradient computation of SparseFlashAttention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/sparse_lightning_indexer_grad_kl_loss/README_en.md">sparse_lightning_indexer_grad_kl_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The SparselightningIndexerGradKlLoss operator is the backward operator of LightningIndexer, and additionally fuses the Loss computation function.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/stem_oam_prep_paged_kv/README_en.md">stem_oam_prep_paged_kv</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The preceding scoring module of the dynamic sparse attention mechanism for large model inference. It provides preceding scoring for block-sparse-attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/compressor/README_en.md">compressor</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Preprocessing operator of SMLA and QLI in inference scenarios. It compresses the KV cache of every 4 or 128 tokens into one, and then each token performs DSA computation with these compressed KV caches.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/compressor_grad/README_en.md">compressor_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward operator of Compressor, used to compute the gradients of input X, weights W^KV/W^Gate, and position encoding Ape. When gradEnabled is true, the forward pass exports softmax_score and the kv intermediate result as the input of this operator.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/block_attn_res_prepare/README_en.md">block_attn_res_prepare</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the inter-block attention of historical residuals, and outputs the weighted numerator, maximum logit, and exponential sum of online Softmax.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/block_attn_res_update/README_en.md">block_attn_res_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Updates the local residual in place, merges it with the historical online Softmax state to obtain the attention output, and supports optional output RMSNorm.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/block_sparse_attention_grad/README_en.md">block_sparse_attention_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of block sparse attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/bsa_select_block_mask/README_en.md">bsa_select_block_mask</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Generates the block sparse attention mask based on Query and Key.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/chunk_gated_delta_rule/README_en.md">chunk_gated_delta_rule</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the chunked Gated Delta Rule.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/dense_lightning_indexer_grad_kl_loss/README_en.md">dense_lightning_indexer_grad_kl_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient and KL Loss of Dense LightningIndexer.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/dense_lightning_indexer_kl_loss_grad/README_en.md">dense_lightning_indexer_kl_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the Dense LightningIndexer KL Loss.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/dense_lightning_indexer_softmax_lse_v2/README_en.md">dense_lightning_indexer_softmax_lse_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the attention score and LSE of Dense LightningIndexer.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/flash_mla/docs/torchapi_flash_mla_en.md">flash_mla</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Uses the KV Cache to compute non-quantized MLA attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/fused_floyd_attention/README_en.md">fused_floyd_attention</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the forward output of FloydAttention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/fused_floyd_attention_grad/README_en.md">fused_floyd_attention_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of FloydAttention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/indexer_quant_cache/README_en.md">indexer_quant_cache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the input and updates the Indexer cache at the specified position.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/kda_input_proj/README_en.md">kda_input_proj</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Projects the hidden state and generates the qkv, beta, gate, and g required by Recurrent KDA.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/key_pool/README_en.md">key_pool</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Compresses the Key in attention computation.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/kv_compress_epilog/README_en.md">kv_compress_epilog</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Compresses and updates the KV Cache in place.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/kv_quant_sparse_flash_attention_v2/README_en.md">kv_quant_sparse_flash_attention_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes sparse attention that supports Per-Token-Head-Tile-128 quantized input.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/lightning_indexer_grad/README_en.md">lightning_indexer_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the gradients of Query, Key, and weight based on the sparse index.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/mixed_quant_sparse_flash_mla/README_en.md">mixed_quant_sparse_flash_mla</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes sparse MLA attention that supports KV quantized input.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/mla_prolog/README_en.md">mla_prolog</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the preprocessing result of MLA attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/mla_prolog_v2/README_en.md">mla_prolog_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the preprocessing result of MLA attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/msa_index_score/README_en.md">msa_index_score</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the block score of the MSA index branch.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/pool_key_indexer/README_en.md">pool_key_indexer</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Top-k positions corresponding to each token.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/quant_compressor/README_en.md">quant_compressor</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the quantized output of Compressor.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/quant_flash_attn/docs/torchapi_quant_flash_attn_en.md">quant_flash_attn</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the forward output of quantized FlashAttention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/quant_flash_attn_grad/README_en.md">quant_flash_attn_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of quantized FlashAttention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/quant_flash_mla/docs/torchapi_quant_flash_mla_en.md">quant_flash_mla</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Uses the KV Cache to compute quantized MLA attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/quant_lightning_indexer_v2/README_en.md">quant_lightning_indexer_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the Top-k sparse index based on quantized Query and Key.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/quant_sparse_flash_mla/README_en.md">quant_sparse_flash_mla</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes fully quantized sparse MLA attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/rain_fusion_attention/README_en.md">rain_fusion_attention</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes attention according to the sparse block specified by selectIdx.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/scatter_pa_kv_cache_with_k_scale/README_en.md">scatter_pa_kv_cache_with_k_scale</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the Key, Value, and the quantization scale of the Key at the specified position in the KV Cache.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/sparse_flash_mla/README_en.md">sparse_flash_mla</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes sparse MLA attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/sparse_flash_mla_grad/README_en.md">sparse_flash_mla_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of sparse MLA attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/sparse_flash_mla_softmax_l1_norm/README_en.md">sparse_flash_mla_softmax_l1_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the Softmax L1 norm of sparse MLA attention.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/sparse_lightning_indexer_kl_loss_grad/README_en.md">sparse_lightning_indexer_kl_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the sparse LightningIndexer KL Loss.</td>
  </tr>
  <tr>
    <td>attention</td>
    <td><a href="../../attention/stem_oam_prep_varlen_q/README_en.md">stem_oam_prep_varlen_q</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Stem OAM attention preprocessing result of the variable-length Query.</td>
  </tr>
  <tr>
    <td>engram</td>
    <td><a href="../../engram/engram_fused_weight/README_en.md">engram_fused_weight</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements weight fusion for Engram gating.</td>
  </tr>
  <tr>
    <td>engram</td>
    <td><a href="../../engram/engram_hash/README_en.md">engram_hash</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the n-gram hash index computation for Engram gating.</td>
  </tr>
  <tr>
    <td>gmm</td>
    <td><a href="../../gmm/grouped_matmul/README_en.md">grouped_matmul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements grouped matrix multiplication computation.</td>
  </tr>
  <tr>
    <td>gmm</td>
    <td><a href="../../gmm/grouped_matmul_add/README_en.md">grouped_matmul_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements grouped matrix multiplication computation. The dimension size of each group of matrix multiplication can be different.</td>
  </tr>
  <tr>
    <td>gmm</td>
    <td><a href="../../gmm/grouped_matmul_finalize_routing/README_en.md">grouped_matmul_finalize_routing</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A fusion operator of GroupedMatmul and MoeFinalizeRouting. The output of GroupedMatmul is combined according to the index.</td>
  </tr>
  <tr>
    <td>gmm</td>
    <td><a href="../../gmm/grouped_matmul_swiglu_quant_v2/README_en.md">grouped_matmul_swiglu_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses GroupedMatmul, dequant, SwiGLU, and quant. Supports MXFP8 quantization and the MX A8W4 WeightNZ scenario. MX A8W4 supports passing smoothScale by expert before quantization (supported only by the AI processor of Ascend 950PR&950DT products).</td>
  </tr>
  <tr>
    <td>gmm</td>
    <td><a href="../../gmm/quant_grouped_matmul_inplace_add/README_en.md">quant_grouped_matmul_inplace_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements grouped matrix multiplication computation and addition computation.</td>
  </tr>
  <tr>
    <td>gmm</td>
    <td><a href="../../gmm/grouped_matmul_activation/README_en.md">grouped_matmul_activation</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Fuses A4W4 WeightNZ grouped matrix multiplication with the front/rear split SwiGLU, and directly outputs the BF16 result.</td>
  </tr>
  <tr>
    <td>gmm</td>
    <td><a href="../../gmm/grouped_matmul_activation_quant/README_en.md">grouped_matmul_activation_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses grouped matrix multiplication, activation, and quantization computation.</td>
  </tr>
  <tr>
    <td>mamba</td>
    <td><a href="../../mamba/causal_conv1d/README_en.md">causal_conv1d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes causal 1D convolution and updates the state.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/all_gather_matmul/README_en.md">all_gather_matmul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes AllGather communication and MatMul computation fusion.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/all_gather_matmul_v2/README_en.md">all_gather_matmul_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the fusion of AllGather communication and MatMul computation.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/all_gather_matmul_v3/docs/torchapi_all_gather_quant_matmul_en.md">all_gather_matmul_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Fuses AllGather communication with MX quantization matrix multiplication.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/allto_all_matmul/README_en.md">allto_all_matmul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes AlltoAll communication and MatMul computation fusion.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/allto_allv_grouped_mat_mul/README_en.md">allto_allv_grouped_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the fusion of routing expert AlltoAllV, Permute, and GroupedMatMul, and implements parallel fusion with the shared expert MatMul. Communication first, then computation.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/allto_allv_quant_grouped_mat_mul/README_en.md">allto_allv_quant_grouped_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the fusion of routing expert AlltoAllV, Permute, and QuantGroupedMatMul, and implements parallel fusion with the shared expert MatMul.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/distribute_barrier/README_en.md">distribute_barrier</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes full-card synchronization within the communication domain. xRef is used only to build the Tensor dependency, and no operation is performed on xRef within the API.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/distribute_barrier_extend/README_en.md">distribute_barrier_extend</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the extended version of full-card synchronization within the communication domain.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/grouped_mat_mul_allto_allv/README_en.md">grouped_mat_mul_allto_allv</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the fusion of routing expert GroupedMatMul, Unpermute, and AlltoAllV, and implements parallel fusion with the shared expert MatMul. Computation first, then communication.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/matmul_all_reduce/README_en.md">matmul_all_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Complete MatMul computation and AllReduce communication fusion.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/matmul_allto_all/README_en.md">matmul_allto_all</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Complete MatMul computation and AlltoAll communication fusion.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/matmul_reduce_scatter/README_en.md">matmul_reduce_scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Complete mm + reduce_scatter_base computation.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/matmul_reduce_scatter_v2/README_en.md">matmul_reduce_scatter_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the mm + reduce_scatter_base computation.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/mega_moe/README_en.md">mega_moe</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the end-to-end fused computation of dispatch + group_matmul1 + swiglu_quant + group_matmul2 + combine.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_distribute_combine/README_en.md">moe_distribute_combine</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>When there is TP-domain communication, first perform ReduceScatterV communication, then perform AlltoAllV communication, and finally integrate the received data (multiply by weights and then add). When there is no TP-domain communication, perform AlltoAllV communication, and finally integrate the received data (multiply by weights and then add).</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_distribute_combine_add_rms_norm/README_en.md">moe_distribute_combine_add_rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>When there is TP-domain communication, first perform ReduceScatterV communication, then perform AlltoAllV communication, and finally integrate the received data (multiply by weights and then add). When there is no TP-domain communication, perform AlltoAllV communication, and finally integrate the received data (multiply by weights and then add), then complete the Add + RmsNorm fusion.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_distribute_combine_v2/README_en.md">moe_distribute_combine_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>When TP-domain communication exists, first perform ReduceScatterV communication, then perform AlltoAllV communication, and finally integrate the received data (multiply by weight and then add). When TP-domain communication does not exist, perform AlltoAllV communication, and finally integrate the received data (multiply by weight and then add).</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_distribute_combine_v3/README_en.md">moe_distribute_combine_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>When TP-domain communication exists, first perform ReduceScatterV communication, then perform AlltoAllV communication, and finally integrate the received data (multiply by weight and then add). When TP-domain communication does not exist, perform AlltoAllV communication, and finally integrate the received data (multiply by weight and then add).</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_distribute_dispatch/README_en.md">moe_distribute_dispatch</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the token data (optional). When TP-domain communication exists, first perform AlltoAllV communication in the EP (Expert Parallelism) domain, then perform AllGatherV communication in the TP (Tensor Parallelism) domain. When TP-domain communication does not exist, perform AlltoAllV communication in the EP (Expert Parallelism) domain.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_distribute_dispatch_v2/README_en.md">moe_distribute_dispatch_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the token data (optional). When TP-domain communication exists, first perform AlltoAllV communication in the EP (Expert Parallelism) domain, then perform AllGatherV communication in the TP (Tensor Parallelism) domain. When TP-domain communication does not exist, perform AlltoAllV communication in the EP (Expert Parallelism) domain.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_distribute_dispatch_v3/README_en.md">moe_distribute_dispatch_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the token data (optional). When TP-domain communication exists, first perform AlltoAllV communication in the EP (Expert Parallelism) domain, then perform AllGatherV communication in the TP (Tensor Parallelism) domain. When TP-domain communication does not exist, perform AlltoAllV communication in the EP (Expert Parallelism) domain.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_update_expert/README_en.md">moe_update_expert</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the mapping from the topK logical expert IDs of each token to physical device IDs.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/quant_all_reduce/README_en.md">quant_all_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the quantized AllReduce communication.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/quant_grouped_mat_mul_allto_allv/README_en.md">quant_grouped_mat_mul_allto_allv</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the fusion of routing expert QuantGroupedMatMul, Unpermute, and AlltoAllV, and implements parallel fusion with the shared expert MatMul.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/quant_reduce_scatter/README_en.md">quant_reduce_scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the quantized ReduceScatter communication.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/allto_all_matmul_v2/docs/torchapi_all_to_all_quant_matmul_en.md">allto_all_matmul_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Fuses AlltoAll communication with MX quantization matrix multiplication.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/attention_to_ffn_v2/README_en.md">attention_to_ffn_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Sends the data of the Attention node to the FFN node.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/engram_fetch">engram_fetch</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Obtains Engram data by index.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/engram_fetch_grad">engram_fetch_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the Engram data obtaining operation.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/engram_fetch_wait">engram_fetch_wait</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Waits for the Engram data obtaining to complete.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/ffn_to_attention_v2/README_en.md">ffn_to_attention_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Sends the data of the FFN node to the Attention node.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_ep_combine">moe_ep_combine</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Combines the tokens after MoE expert-parallel computation.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_ep_combine_epilogue">moe_ep_combine_epilogue</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Processes the result of MoE expert-parallel token combination.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_ep_dispatch">moe_ep_dispatch</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Dispatches tokens to MoE expert-parallel nodes.</td>
  </tr>
  <tr>
    <td>mc2</td>
    <td><a href="../../mc2/moe_ep_dispatch_epilogue">moe_ep_dispatch_epilogue</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Processes the result of MoE expert-parallel token dispatching.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/mhc_post/README_en.md">mhc_post</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs Post Mapping on the output of the previous layer in the mHC architecture based on a series of computations, performs Res Mapping on the input of the previous layer, then performs residual connection on the two to obtain the input of the next layer.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/mhc_post_backward/README_en.md">mhc_post_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs backward propagation of the mhc_post operator.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/mhc_pre/README_en.md">mhc_pre</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Obtains the $H^{res}$ and $H^{post}$ projection matrices of the hidden layer in the MHC architecture and the input matrix $h^{in}$ of the Attention or MLP layer based on a series of computations.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/mhc_pre_backward/README_en.md">mhc_pre_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of the mhc_pre operator. Obtains the gradient of the hidden layer in the MHC architecture based on a series of computations.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/mhc_pre_sinkhorn/README_en.md">mhc_pre_sinkhorn</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The mhc_pre_sinkhorn operator supports the output of the Hin, Hpre, Hres, and Hpost matrices in the MHC architecture.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/mhc_sinkhorn/README_en.md">mhc_sinkhorn</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Projects the mixing matrix of hyper-connections onto the doubly stochastic matrix manifold based on the Sinkhorn-Knopp iterative algorithm. This stabilizes signal propagation in deep networks and solves the vanishing/exploding gradient problem.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/mhc_sinkhorn_backward/README_en.md">mhc_sinkhorn_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward operator of mhc_sinkhorn.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/block_attention_residuals_grad/README_en.md">block_attention_residuals_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward operator of BlockAttentionResiduals. Computes the gradients of partial_block, block_res, proj_weight, and norm_weight.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/block_attention_residuals/README_en.md">block_attention_residuals</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs normalization, projection scoring, and Softmax weighted summation on the residual block.</td>
  </tr>
  <tr>
    <td>mhc</td>
    <td><a href="../../mhc/mhc_pre_sinkhorn_backward/README_en.md">mhc_pre_sinkhorn_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of MhcPreSinkhorn.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_compute_expert_tokens/README_en.md">moe_compute_expert_tokens</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>During MoE computation, finds the position of the last row processed by each expert through binary search.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_finalize_routing_v2/README_en.md">moe_finalize_routing_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>During MoE computation, finally process and merge the output result of the MoE FFN.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_finalize_routing_v2_grad/README_en.md">moe_finalize_routing_v2_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of aclnnMoeFinalizeRoutingV2.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_gating_top_k/README_en.md">moe_gating_top_k</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>During MoE computation, performs Sigmoid computation on input x, sorts the computation results by group, and finally selects the top k experts according to the grouped sort results.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_gating_top_k_backward/README_en.md">moe_gating_top_k_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward operator of MoeGatingTopK.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_gating_top_k_softmax/README_en.md">moe_gating_top_k_softmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>During MoE computation, perform Softmax computation on the output of x and take the TopK operation.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_gating_top_k_softmax_v2/README_en.md">moe_gating_top_k_softmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>In MoE computation, if renorm=0, perform Softmax on the output of x first, then perform the topk operation. If renorm=1, perform the topk operation on the output of x first, then perform the Softmax operation.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_init_routing/README_en.md">moe_init_routing</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>MoE routing computation. Performs routing processing according to the computation result of <a href="../../moe/moe_gating_top_k_softmax/docs/aclnnMoeGatingTopKSoftmax_en.md">aclnnMoeGatingTopKSoftmax</a>.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_init_routing_quant_v2/README_en.md">moe_init_routing_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>MoE routing computation. Performs routing processing according to the computation result of <a href="../../moe/moe_gating_top_k_softmax_v2/docs/aclnnMoeGatingTopKSoftmaxV2_en.md">aclnnMoeGatingTopKSoftmaxV2</a>.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_init_routing_v2/README_en.md">moe_init_routing_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Takes the output x and expert_idx of the MoeGatingTopKSoftmax operator as input, and outputs the Routing matrix expanded_x and other results for subsequent computation.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_init_routing_v2_grad/README_en.md">moe_init_routing_v2_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of <a href="../../moe/moe_init_routing_v2/docs/aclnnMoeInitRoutingV2_en.md">aclnnMoeInitRoutingV2</a>. Completes the weighted summation of tokens.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_init_routing_v3/README_en.md">moe_init_routing_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>MoE routing computation. Performs routing processing according to the computation result of <a href="../../moe/moe_gating_top_k_softmax_v2/docs/aclnnMoeGatingTopKSoftmaxV2_en.md">aclnnMoeGatingTopKSoftmaxV2</a>. Supports non-quantization and dynamic quantization modes.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_re_routing/README_en.md">moe_re_routing</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>In an MoE network, after the AlltoAll operation obtains the tokens to be computed from other devices, rearrange the tokens according to expert order.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_token_permute_with_routing_map/README_en.md">moe_token_permute_with_routing_map</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>MoE permute computation. Broadcasts and sorts tokens and optional probs according to the index indices, and slices them according to the range in rangeOptional.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_token_permute_with_routing_map_grad/README_en.md">moe_token_permute_with_routing_map_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs backward propagation of aclnnMoeTokenPermuteWithRoutingMap.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_token_unpermute_with_routing_map/README_en.md">moe_token_unpermute_with_routing_map</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Accumulates permutedTokens processed by aclnnMoeTokenpermuteWithRoutingMap back to the original unpermutedTokens. Obtains the input data stored in permutedTokens according to the stored subscript of sortedIndices. If probs data exists, permutedTokens is multiplied by probs. Finally performs accumulation and summation, and outputs the computation result.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_token_unpermute_with_routing_map_grad/README_en.md">moe_token_unpermute_with_routing_map_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of aclnnMoeTokenUnpermuteWithRoutingMap.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_fused_topk/README_en.md">moe_fused_topk</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs Sigmoid and grouped sorting on the input to select the Top-k experts.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_init_routing_v4/README_en.md">moe_init_routing_v4</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Rearranges tokens according to the expert selection result, and supports non-quantization, static quantization, and dynamic quantization.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_re_routing_v2/README_en.md">moe_re_routing_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Rearranges the tokens received by AlltoAll according to expert order.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_token_permute_with_ep/README_en.md">moe_token_permute_with_ep</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Rearranges tokens and optional weights by expert-parallel index, and slices the specified range.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_token_permute_with_ep_grad/README_en.md">moe_token_permute_with_ep_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of expert-parallel token rearrangement.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_token_unpermute_with_ep/README_en.md">moe_token_unpermute_with_ep</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Restores the token order by index and performs weighted merging.</td>
  </tr>
  <tr>
    <td>moe</td>
    <td><a href="../../moe/moe_token_unpermute_with_ep_grad/README_en.md">moe_token_unpermute_with_ep_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the expert-parallel token restoration operation.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/apply_rotary_pos_emb/README_en.md">apply_rotary_pos_emb</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes rotary position encoding calculation. The inference network fuses the query and key operators into one path to improve performance.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/apply_rotary_pos_emb_grad/README_en.md">apply_rotary_pos_emb_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes the backward computation of the dual-path rotary position encoding ApplyRotaryPosEmb. Computes the rope backward gradients of query and key simultaneously and fuses them into one kernel call.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/inplace_partial_rotary_mul_grad/README_en.md">inplace_partial_rotary_mul_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs backward computation of InplacePartialRotaryMul. Performs rotary position encoding gradient calculation on the [start, end) slice of the D dimension of input dy. Writes the result back to dy in place.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/kv_rms_norm_rope_cache/README_en.md">kv_rms_norm_rope_cache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Splits the tail axis of the input tensor (kv) into the left half for rms_norm computation and the right half for rope computation. Then scatters the computation results into two caches respectively.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/norm_rope_concat/README_en.md">norm_rope_concat</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs fused RmsNorm, RoPE, and Concat computation.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/norm_rope_concat_grad/README_en.md">norm_rope_concat_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs backward gradient computation of NormRopeConcat.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/rope_with_sin_cos_cache/README_en.md">rope_with_sin_cos_cache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>To improve performance, the inference network passes sin and cos inputs through cache and performs rotary position encoding calculation.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/rotary_position_embedding/README_en.md">rotary_position_embedding</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs single-path rotary position encoding calculation.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/rotary_position_embedding_grad/README_en.md">rotary_position_embedding_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs backward computation of single-path rotary position encoding.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/dequant_rope_quant_kvcache/README_en.md">dequant_rope_quant_kvcache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses dequantization, Q/K/V split, rotary position encoding, quantization, and KV Cache update.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/inplace_partial_rotary_mul/README_en.md">inplace_partial_rotary_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes single-path rotary position encoding in place.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/partial_rotary_mul_quant/README_en.md">partial_rotary_mul_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs partial rotary position encoding on a specified range and performs quantization on the result.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/qkv_rms_norm_rope_cache/README_en.md">qkv_rms_norm_rope_cache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses Q/K/V split, RMS normalization, rotary position encoding, quantization, and KV Cache update.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/qkv_rms_norm_rope_cache_with_k_scale/README_en.md">qkv_rms_norm_rope_cache_with_k_scale</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Splits Q/K/V and updates the KV Cache and the quantization scale of the Key.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/rope_quant_kvcache/README_en.md">rope_quant_kvcache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Splits Q/K/V, performs rotary position encoding on Q/K, and quantizes and updates the KV Cache.</td>
  </tr>
  <tr>
    <td>posembedding</td>
    <td><a href="../../posembedding/und_gen_qkv_rms_norm_rope_cache/README_en.md">und_gen_qkv_rms_norm_rope_cache</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Q/K/V preprocessing result of the multimodal model.</td>
  </tr>
  <tr>
    <td>examples</td>
    <td><a href="../../examples/add_example/README_en.md">add_example</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Example operator used to demonstrate the operator development process.</td>
  </tr>
  <tr>
    <td>ffn</td>
    <td><a href="../../ffn/ffn_worker_batching/README_en.md">ffn_worker_batching</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Rearranges the tokens on the FFN node when Attention and FFN are deployed separately.</td>
  </tr>
</tbody>
</table>
