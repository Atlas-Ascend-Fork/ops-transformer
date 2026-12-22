# ChunkKdaFwd Design

## 1 Scope and interface

`ChunkKdaFwd` performs Prepare, FwdH and Finalize within one device kernel invocation, with `aclnnChunkKdaFwd` and the Python API providing the public entry points. A single L0 operator schedules all three stages using shared input, output and attribute definitions.

`use_gate_in_kernel` controls internal gate computation, `safe_gate` selects the activation, and `a_log`, `dt_bias` and `lower_bound` provide the corresponding parameters. `state_v_first` specifies the order of the final two dimensions of public state tensors.

| Item | Contract |
| --- | --- |
| q/k/v | A common FP16 or BF16 dtype |
| g and beta | Independently FP32 or BF16 |
| Head dimensions | K and V are each independently 16, 32, 48, 64, 80, 96, 112 or 128 (K != V supported) |
| Public chunk size C | 64 or 128 |
| Layout | BSND, BNSD, TND or NTD |
| States | FP32 initial/final state; public h has q's dtype |
| Head mapping | HV is a positive multiple of H; value head $h_v$ maps to q/k head $\lfloor h_v/(H_V/H)\rfloor$ |
| Platforms | arch22 for A2/A3; arch35 for A5 |

Non-square dimensions, unsupported dimensions and invalid alignment are rejected before launching the kernel. D does not select a local-memory resource tier.

## 2 One launch, three stages

```text
Python / ACLNN
  → ChunkKdaFwd L0
  → chunk_kda_fwd (MIX_AIC_1_2)
      Prepare all chunks
      SyncAll<false>()
      FwdH, sequential chunks within each sequence/head
      SyncAll<false>()
      Finalize all chunks
```

Prepare and Finalize distribute chunk/head work. FwdH distributes sequence/head work. Complete intermediate results reside in shared GM, so a consumer does not depend on the identity of the producing core.

Both barriers occur after an entire stage, outside loops whose iteration counts differ across cores. All AICs and both AIV children participate, including cores with no stage work. blockDim is bounded by simultaneously resident physical mixed-core groups, and batch scheduling is retained.

The three compute stages use separate, non-overlapping TPipe scopes. Each stage drains asynchronous transfers and its ready/free protocol, destroys its TPipe, and reaches SyncAll before the next stage constructs a new TPipe. A `PIPE_ALL` follows Finalize's TPipe destruction. SDK construction and destruction therefore manage reserved events throughout their lifetime; a cross-stage Reset must not clear ownership records while preset signals remain unconsumed. Public exports after the first barrier share FwdH's scope. Their local Reset runs only on AIVs and leaves the AIC event pool intact. Resetting a pipe does not replace the matching waits for outstanding cross-core counters.

## 3 Computation

The equations below describe one valid chunk of one logical sequence and one value head. Let $1\le n\le C$ be the number of valid tokens in the chunk, $i,j\in\{0,\ldots,n-1\}$ the token indices, $d\in\{0,\ldots,D-1\}$ the valid channel index, and $\ell=n-1$ the last valid token. $H$ and $H_V$ are the q/k and value head counts, respectively. $q$ and $k$ use head $\lfloor h_v/(H_V/H)\rfloor$; all other inputs use the current value head $h_v$. Sequence, head and current-chunk indices are omitted.

$\odot$ denotes elementwise multiplication, $\cdot$ denotes matrix multiplication, and $2^X$ applies exponentiation elementwise. $\boldsymbol{\beta}$ is broadcast from each token to all valid channels. $s$ is the caller's `scale`, $T$ is the FP16/BF16 dtype of $q$, and $\operatorname{cast}_T$ and $\operatorname{fp32}$ convert to $T$ and FP32, respectively. The equations describe the valid-region mathematical relationships; padding and intermediate conversions follow the implementation rules below.

### 3.1 Prepare

The gate parameters determine the activation, which is accumulated within each public chunk as log2 values $G$. Let $b_g$ and $b_s$ be the Boolean values of `use_gate_in_kernel` and `safe_gate`, $a$ the current head's `a_log`, $\delta_d$ its per-channel `dt_bias`, $\lambda$ the `lower_bound`, and $\sigma$ the sigmoid function:

$$
\begin{aligned}
\gamma_{i,d}
&=\begin{cases}
g_{i,d}, & b_g=0,\\
-e^a\operatorname{softplus}(g_{i,d}+\delta_d), & b_g=1,\ b_s=0,\\
\lambda\,\sigma\!\left(e^a(g_{i,d}+\delta_d)\right), & b_g=1,\ b_s=1,
\end{cases}\\
G_{i,d}&=\frac{1}{\ln 2}\sum_{r=0}^{i}\gamma_{r,d}.
\end{aligned}
$$

When use_gate_in_kernel is true, a_log is required. An absent dt_bias uses zero bias. Public gk contains G.

$$
\begin{aligned}
\mathrm{qg}_{i,d}&=q_{i,d}\,2^{G_{i,d}},\\
\mathrm{kg}_{i,d}&=k_{i,d}\,2^{G_{\ell,d}-G_{i,d}},\\
\mathrm{Aqk}_{i,j}&=\mathbf{1}_{j\le i}\,s\sum_{d=0}^{D-1}
q_{i,d}k_{j,d}\,2^{G_{i,d}-G_{j,d}},\\
L_{i,j}&=\mathbf{1}_{j<i}\,\beta_i\sum_{d=0}^{D-1}
k_{i,d}k_{j,d}\,2^{G_{i,d}-G_{j,d}},\\
\mathrm{Akk}&=(I_n+L)^{-1},\\
w&=\mathrm{Akk}\cdot\left(\boldsymbol{\beta}\odot k\odot 2^G\right),\\
u&=\mathrm{Akk}\cdot\left(\boldsymbol{\beta}\odot v\right).
\end{aligned}
$$

Here $\mathbf{1}_{\mathcal P}$ is 1 when condition $\mathcal P$ holds and 0 otherwise, and $I_n$ is the $n\times n$ identity matrix. $\mathrm{Aqk}$, $L$ and $\mathrm{Akk}$ in these equations denote their $n\times n$ submatrices for valid tokens.

BF16 with C=64 uses a cooperative Cube/Vector Prepare pipeline with four-head groups and valid-D input handling. C=128 uses a Vector path to solve the complete 128-token triangular system. FP16 uses this Vector path for both C values, forming $G_{i,d}-G_{j,d}$ in FP32 before exponentiation and dot products. This avoids overflowing FP16 by separately converting large exponential factors that subsequently cancel. C=128 includes all cross-block terms; two independent 64-token chunks are not equivalent. Aqk/Akk have public row stride C.

For BF16 with C=128, score factors remain FP32 through the dot product, avoiding extra quantization before the triangular system is formed. For BF16 with C=64, $\boldsymbol{\beta}\odot v$ retains the FP32 product and is split into BF16 high and residual components:

$$
\begin{aligned}
X&=\operatorname{fp32}(\boldsymbol{\beta})\odot\operatorname{fp32}(v),\\
\mathrm{hi}&=\operatorname{cast}_{\mathrm{BF16}}(X),\\
\mathrm{lo}_{i,d}
&=\begin{cases}
\operatorname{cast}_{\mathrm{BF16}}\!\left(X_{i,d}-\operatorname{fp32}(\mathrm{hi}_{i,d})\right),
& \mathrm{hi}_{i,d}\text{ is finite},\\
0, & \text{otherwise}.
\end{cases}
\end{aligned}
$$

The products $\mathrm{Akk}\cdot\mathrm{hi}$ and $\mathrm{Akk}\cdot\mathrm{lo}$ accumulate into the same FP32 L0C before the final conversion to the public u dtype. A nonfinite high component uses a zero residual to preserve its nonfinite propagation. The high and residual components each use an RHS transfer and matrix product, reusing retired UB, L1 and GM buffers.

Public qg excludes scale. A separate private qgScaled feeds Finalize. The caller's scale is preserved rather than being recomputed from PAD_DIM. Gate processing and required accumulations use FP32, with low-precision conversions at the defined intermediate boundaries.

### 3.2 FwdH

Workgroups distribute sequence/head tasks and process each head's public chunks in order. Arch22 assigns one head per group; arch35 pairs two heads from the same sequence. State recurrence is decomposed into the following matrix products and vector computations:

$$
\begin{aligned}
\mathrm{hCompute}^{(c)}&=\operatorname{cast}_T(h_c),\\
P&=w\cdot\mathrm{hCompute}^{(c)},\\
\mathrm{v\_new}&=\operatorname{cast}_T\!\left(\operatorname{fp32}(u)-P\right),\\
\Delta h_c&=\mathrm{kg}^{\mathsf T}\cdot\mathrm{v\_new},\\
h_{c+1}&=2^{G_{\ell,:}}\odot h_c+\Delta h_c.
\end{aligned}
$$

Here $c$ is the chunk index within the sequence, $h_c\in\mathbb R^{D\times D}$ is the KV-ordered state before the current chunk's update, and $\Delta h_c$ corresponds to `update` in the implementation. $2^{G_{\ell,:}}$ scales state rows along K and broadcasts along V. The superscript $\mathsf T$ denotes matrix transpose.

Cube uses Catlass copies, MMAD and Fixpipe, producing FP32 P and update. On arch22, AIV0 holds the 128×128 FP32 recurrent state and AIV1 participates in the handshake. On arch35, each AIV holds one head's complete state, while Cube interleaves P0, P1, update0 and update1. The low-precision hCompute snapshot supplies matrix products without replacing the FP32 recurrent state.

Arch35 gives each AIV a separate P/update GM slot. Before producing that head's next P, Cube consumes its previous UPDATE_DONE to protect slot reuse. After the last chunk, both completion signals are consumed before leaving the sequence task. A missing odd-HV peer performs every handshake without accessing tensors. Empty sequences produce no signals and perform no waits.

Arch35 uses one Vector Function call for v_new and one for the state update, processing fixed 128-column rows in registers. State multiplication and addition retain two FP32 roundings without FMA contraction. Arch22 uses the corresponding high-level Vector APIs. Both paths preserve transfer boundaries, output conversions and workgroup handshakes.

For C=128, P covers the whole chunk, update reduces over all valid tokens, and the public chunk advances the state once. h stores the state before that update. An empty sequence has no chunks and returns its initial state, or zeros, when final_state is requested.

Initial/final states use canonical KV order inside the kernel. The ACLNN wrapper uses state_v_first to convert between the public state layout and internal KV order.

### 3.3 Finalize

$$
\begin{aligned}
\mathrm{qgScaled}&=s\,\mathrm{qg},\\
\mathrm{attn\_out}
&=\operatorname{cast}_T\!\left(
\mathrm{qgScaled}\cdot\mathrm{hCompute}^{(c)}
+\mathrm{Aqk}\cdot\mathrm{v\_new}\right).
\end{aligned}
$$

Both products accumulate into one FP32 L0C tensor before conversion to q's dtype. Output rows use 64-token tiles. For C=128, each tile's second product still reduces over the entire public chunk. Output is written directly as BSND/TND, with only D valid columns. Cube reads inputs directly through the GM-to-L1 path, while AIVs participate in the fused kernel's outer synchronization.

## 4 Fixed 128-dimensional resources

PAD_DIM is 128, and `validKDim` / `validVDim` hold the caller's K and V. For a given architecture, dtype and C, every supported (K, V) pair uses the same UB/L1 capacities, layouts, buffer counts and reuse rules. Neither tiling keys nor resource tiers depend on K or V.

| Data | Private representation | Valid region |
| --- | --- | --- |
| q/k/v, w/u/kg/qgScaled/v_new | 128 columns per token | Public GM accesses use D; padded multiplicands are zero |
| gk | 128 FP32 columns per token | Padded activated gate and cumulative values are zero; exponential factors are one |
| hCompute | 128×128, dtype T, per chunk/head | Both axes masked; public h writes K×V |
| Recurrent state | 128×128 FP32 | Padded rows/columns start at zero; final writes K×V |
| Aqk/Akk | C columns per token | Full public triangular matrix semantics |

Padding is defined on every buffer reuse. Zeroing raw gate alone is insufficient; padded channels must remain neutral after gate activation. Token tails and padded head dimensions have separate masks.

FwdH allocates 32 KiB each for L1 A/B and L0A/L0B, and 64 KiB for L0C. Each AIV holding state uses a fixed 162 KiB UB allocation: FP32 state, low-precision state/input storage, a shared FP32 P/update buffer, and temporary rows. This applies to AIV0 on arch22 and both AIVs on arch35. Finalize uses the same matrix product component. These allocations do not vary with D.

On arch35, Cube omits L1 clearing when M/N/K are multiples of 16 and transfers completely overwrite the consumed fractals. A partial token fractal is still cleared first. This condition changes neither local capacities and slots nor the 128-wide padding strategy for public D. The producing stage still zeros D padding in the inputs.

## 5 Workspace and synchronization lifetime

| Buffer | Producer | Last consumer |
| --- | --- | --- |
| gk, w, u, kg | Prepare | FwdH and optional public export |
| qgScaled, Aqk | Prepare | Finalize |
| qg, Akk | Prepare | Saved public outputs |
| hCompute, v_new | FwdH | Finalize and optional public export |
| P/update scratch | FwdH Cube | One slot per group on arch22; one per paired AIV on arch35; reusable after acknowledgement |

Private token tensors use BNSD/NTD with stride 128. hCompute is `[batch,chunks,HV,128,128]`. The L0 public h buffer is head-first; ACLNN converts it to the public chunk-first form and applies state_v_first to its final axes.

For the C=64 BF16 residual, arch35 reuses retired gate UB, Q-context GM and score L1. The RHS ready/free protocol covers all three RHS planes. Arch22 temporarily stores the residual in private u and finishes reading it before the final u store. It reuses temporary L1 only after the inverse computation retires, and returns lane-free after the last L1 read. Consecutive accumulation into the same L0C uses a PIPE_M barrier where required by the MMAD small-matrix constraint.

A null optional output disables only its public write. Required private workspace remains available. Prepare outputs are exported after the first global barrier without overwriting downstream inputs.

FwdH pairs H_READY, P_READY, V_READY, D_READY and UPDATE_DONE operations. A2/A3 use mode 2; A5 uses mode 4 with the 16-ID peer offset. IDs 0, 2, 4, 6 and 8 avoid reserved synchronization/transfer IDs. Local events are allocated for the actual producer/consumer pipes, waited on, and released. No stage leaves outstanding counters for the next stage.

## 6 Organization and validation

```text
op_kernel/
  chunk_kda_fwd.cpp
  chunk_kda_fwd_tiling_key.h
  chunk_kda_fwd_struct.h
  arch22/, arch35/
    chunk_kda_pipeline.h
    prepare/
    fwdh/
    finalize/
```

The root directory contains the kernel entry, tiling keys and argument structures. Each architecture directory implements its own three-stage pipeline with independent include dependencies. Public C selects the tiling key, while operator registration selects dtype. D is only a valid-region parameter.

Validation must cover A2/A5 builds, all 10000 frozen ATK main cases, FP16/small-D/C128 supplements, negative checks for each public constraint, memory and determinism coverage for every tiling key, and msopprof measurements on representative shapes. Every requested intermediate output is compared. Actual execution records determine test status; this design does not assert that validation has passed.
