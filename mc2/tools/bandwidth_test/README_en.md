# Bandwidth Test User Guide

English | [简体中文](./README.md)

## Overview

`bandwidth_test` is a bandwidth-test operator that measures the bandwidth of the EP communication
(token-dispatch all-to-all) path. It supports three communication methods: **MTE** (UB memory-domain
window write), **URMA** (ordinary batched write), and **URMA shared Jetty** (a single Jetty serving
multiple peers; intra-domain UB_CTP / cross-domain UB_RTP).

This tool provides **only a pure C++ aclnn direct-invocation entry** and does not depend on
torch / torch_extension:

- Operator body: `op_api` / `op_host` / `op_kernel` (built and installed as an operator package)
- Test tool: `examples/` (`test_aclnn_bandwidth_test.cpp` + launch scripts), the only runtime entry of this tool

A uniform "one process per device per host" deployment is used (single-host and multi-host alike).
Per-process call chain: `aclInit` → `SetDevice/CreateContext/CreateStream` → TCP exchange of
`HcclRootInfo` → `HcclCommInitRootInfo(Config)` domain establishment → `HcclGetCommName` to obtain the
comm-domain registered name (used as the group argument) → **caller-built context** (the first input
of the new aclnn signature: ordinary mode goes through `Mc2Context::GetMc2ContextTensor`, shared Jetty
through the built-in pure C++ builder) → the two-stage call of
`aclnnBandwidthTestGetWorkspaceSize` + `aclnnBandwidthTest`.

For the aclnn API reference, see [docs/aclnnBandwidthTest.md](docs/aclnnBandwidthTest.md).

## Prerequisites

1. The CANN toolkit environment is ready: `source <toolkit_path>/bin/setenv.bash`.
2. The bandwidth_test operator package has been built and installed (built-in or custom package),
   i.e. `libopapi_transformer.so` (built-in) or `libcust_opapi.so` (custom package) exists in the environment.
3. Shared Jetty tests additionally require the asc-comm development header (`hcomm/hcomm_host.h`,
   CANN `<arch>-linux/asc/include/adv_api`).

## Build and Run

Method 1: repository standard entry (run from the repository root; automatically links the installed
operator library):

```bash
bash build.sh --run_example bandwidth_test eager --soc=ascend950
```

Method 2: the unified script `examples/run_multi_host.sh` (auto-detects headers and operator
libraries, builds, then runs in "one process per device" mode; defaults to single-host
`server_num=1` when `--server_num` is omitted; `--compile-only` builds without running):

```bash
bash examples/run_multi_host.sh [program args...]
```

Quick start (see "Usage Examples" for full details per communication method):

```bash
bash examples/run_multi_host.sh --mode=0 --configs=single --bs=2 --data_size=8192  # MTE precision + golden comparison
bash examples/run_multi_host.sh --mode=1 --configs=all                            # multi-config bandwidth
bash examples/run_multi_host.sh --comm_alg=urma --mode=1 --configs=all            # URMA business-send bandwidth
# Shared Jetty (single Jetty, multiple peers); modes 2/5 and other entries in "Usage Examples"
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=4 --mode=3 --configs=all
```

## Parameters

**Common parameters:**

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--mode=N` | 0: precision mode (full flow + golden comparison); 1: business-send mode (send + notify + wait, no output copy-back, bandwidth test); 2: streaming (mte raw write / urma direct Win streaming, ordinary or shared Jetty); 3: every Jetty to all peers (shared Jetty only); 4: one Jetty per peer (shared Jetty only); 5: RTT latency test (MTE: DataCopy → MTE3 end; URMA: WriteNbi → Drain end) | 1 |
| `--dtype=S` | fp16 / bf16 | fp16 |
| `--comm_alg=S` | Communication algorithm: mte or urma | mte |
| `--aiv_num=N` | AIV core count; <=0 uses all platform cores | -1 |
| `--batch_tokens=N` | WQEs per urma batch, 0 = auto-selected by UB capacity; must be 0 for mte; ignored in mode 3 | 0 |
| `--drain_threshold=N` | urma per-channel/Jetty in-flight WQE limit | 8192 |
| `--shared_jetty=0/1` | Use the URMA shared-Jetty kernel and context (requires `--comm_alg=urma`) | 0 |
| `--shared_jetty_num=N` | Number of shared Jettys (also the sending core count), [1, min(aiv_num, 56)]; mode 4 ignores it and requires world_size-1 | 1 |
| `--shared_jetty_comm_level=N` | Shared-Jetty link selection: 0 = intra-domain UB_CTP / inter-domain UB_RTP, 1 = all UB_CTP, 2 = all UB_RTP | 0 |
| `--peers_per_jetty=N` | Remote count per Jetty in mode 3, 0 = all remotes; must be 0 in other modes | 0 |
| `--loop=N` | Performance iterations | 100 |
| `--warmup=N` | Warmup iterations | 5 |
| `--configs=S` | all: 17 built-in configs (2KB–128MB, no BS=8192); single: use `--bs/--data_size/--max_bs` | all |
| `--bs=N` | Token count (single config) | 2 |
| `--data_size=N` | Hidden size H (element count, single config) | 8192 |
| `--max_bs=N` | Max batch size (single config) | =bs |
| `--hccl_buffsize=N` | HCCL_BUFFSIZE (MB); 0 = auto-calculated by the Python formula; the shared-Jetty registered Win capacity is 2× this value; set a larger value (e.g. 200) to troubleshoot suspected window-too-small HCCL link/channel failures | 0 |
| `--check=0/1` | mode=0 performs the golden comparison (when disabled, the final line prints `precision check: SKIPPED` instead of a misleading PASS); mode=2/3/4 (shared Jetty) verifies the remote set on flow-control slots (a wrong peer selection fails the run) | 1 |
| `--graph=0/1` | 1: aclgraph capture/replay mode (mode=1/2/3/4 only; requires a CANN version with the aclmdlRI capture APIs) | 0 |
| `--cycles_per_us=N` | mode=5 cycle→us conversion for the kernel `GetSystemCycle` | 1000 |

**Single-host mode (default, no extra arguments):** just run the script; it defaults to
`--server_num=1 --server_index=0 --master_ip=127.0.0.1` and starts one rank process per local device.
Use `--rank_per_dev=N` when the local host does not have 8 devices.

**Multi-host mode (one process per device per host, launched by `run_multi_host.sh`):**

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--server_num=N` | Total host count; >0 enables multi-host mode | -1 (single host) |
| `--server_index=M` | Index of the current host, [0, server_num) | required |
| `--rank_per_dev=D` | Device count per host | 8 |
| `--local_dev=D` | Device bound to this process, [0, rank_per_dev) | required (auto-filled by the script) |
| `--master_ip=S` | IP of the host running rank 0 (an intranet IP reachable from all hosts, used for the TCP exchange of domain-establishment info) | 127.0.0.1 |
| `--master_port=P` | TCP port | 50001 |
| `--cluster_file=S` | HCCL rank table json file (domain built via `HcclCommInitClusterInfoConfig`, same as torch_npu); both hosts hold one copy of the **same content**, and the path only needs to be locally readable | empty |

Multi-host defaults align with torch_npu's `init_process_group(tcp://...)`: **rootInfo domain
establishment directly**, without auto-probing host/dev IPs and without auto-generating a v1.0 rank
table. When a rank table is needed, provide `--cluster_file` or `RANK_TABLE_FILE` /
`HCCL_RANK_TABLE_FILE` explicitly (a v2.0 file with identical content on both hosts).
Multi-host defaults to legacy `HcclCommInitRootInfo` first (consistent with torch_npu/MoE), with the
Config variant as fallback; force one with `BANDWIDTH_TEST_ROOTINFO_API=config|legacy`.

Equivalent environment variables: `BANDWIDTH_TEST_CLUSTER_FILE`.
The standard `RANK_TABLE_FILE` (or `HCCL_RANK_TABLE_FILE`) is also honored: when set, it is used
directly as the cluster info file.
`BANDWIDTH_TEST_MASTER_IP` overrides `--master_ip`.

**Scheduler auto-detection:** when `--server_num/--server_index/--master_ip` are not passed, the
script reads them from the scheduler; only when none are present does it run as single host. This way
two hosts executing **the same command** still get the correct `server_index`, instead of both
starting as rank0 and degrading world_size to 8.
Multi-host logs are written to per-node directories
`logs_multi_host/node<server_index>/bandwidth_test_rank<dev>.log`.

## Execution Modes

| mode | Behavior | Bandwidth accounting (per-rank payload) |
| ----- | -------- | ---------------------------------------- |
| 0 | Input dispatch, synchronization, receive, and output generation | Precision mode (element-wise golden comparison) |
| 1 | Input dispatch and synchronization, receive copy-back skipped | `BS * (W-1) / W * H * 2` |
| 2 | Stream and wait for completion: mte raw-writes the input to the remote window / urma streams directly from the registered Win | urma: `floor(BS/W) * (W-1) * H * 2`; mte: `BS * H * 2` |
| 3 | Every Jetty sends the full BS to all (or specified) peers (shared Jetty only) | `jetty_count * BS * peers * H * 2` |
| 4 | One Jetty per peer, each sending the full BS (shared Jetty only) | `BS * (W-1) * H * 2` |
| 5 | RTT latency measurement: each call has AIV0 perform a single-token remote window write (MTE: DataCopy until MTE3 end; URMA: WriteNbi until Drain end) | One `H*2`-byte write per call |

mode 0/1/2 support mte and urma (in mode 2 the streaming source and bandwidth accounting differ
between the two algs, see each path's description); mode 3/4 require shared Jetty (urma only).
mode 5 supports ordinary mte/urma mode (requires `world_size>1`; shared Jetty and aclgraph are not
supported).
In urma mode 2 each peer streams `floor(BS/W)` tokens: when `BS` is not divisible by `world_size`,
the remainder tokens do not participate in streaming (e.g. `--bs=100` on 8 devices actually streams
12 tokens per peer); the tool prints a WARN at startup stating the actual streamed volume.

## Usage Examples

The following gives complete usage for the three communication methods; for common multi-host
deployment parameters and environment variables, see "Parameters" above.

### MTE (UB memory-domain window write)

Applicable to mode 0/1/2/5 (mode 5 single host only); cross-host requires the same supernode / UB
memory domain.

#### Single host: single-config precision (mode=0, element-wise golden comparison, small configs recommended)

The full business flow (input dispatch + status synchronization + receive copy-back) runs once, then
the host side is compared element-wise, bit-exactly against the CPU golden (both `y` and
`receive_cnt` are verified); when everything passes, `rank <N> precision check: PASS` is printed.
With `--check=0` the comparison is skipped and the final line is
`rank <N> precision check: SKIPPED (--check=0)`. For the multi-host precision command, see the
"Cross-host" subsection below:

```bash
bash examples/run_multi_host.sh --mode=0 --configs=single --bs=2 --data_size=8192
```

#### Single host: multi-config bandwidth (mode=1, prints a summary table)

```bash
bash examples/run_multi_host.sh --mode=1 --configs=all

# aclgraph mode: steady-state performance with per-call host dispatch overhead removed
# (mechanism in "Implementation Notes")
bash examples/run_multi_host.sh --mode=1 --configs=all --graph=1
```

#### Single host: raw Win streaming (mode=2)

Drops routing / slot calculation / cross-core barriers; all tokens rotate in large contiguous writes
to the remote window (one 16KB MTE3 per token), measuring the **upper bound of the MTE3 remote-write
path**; comparing with mode=1 separates "protocol/logic overhead" from "link/engine limits".
Per-rank link bytes = all tokens (`BS*H*dtype`, including the portion landing locally in mode=1),
and the bandwidth table applies no `(W-1)/W` reduction; the `batch_tokens` parameter has no effect
(the kernel derives the single-batch size from UB capacity):

```bash
bash examples/run_multi_host.sh --mode=2 --configs=single --bs=8192 --data_size=8192
```

#### Single host: RTT latency test (mode=5, MTE path)

Latency measurement of a single remote window write: each call has AIV0 write one token
(`H*dtype` bytes) to the ring-next rank.
**MTE semantics**: from `DataCopy` dispatch until MTE3 drains (`SyncFunc MTE3_S` returns), not
including MTE2 source preparation.
Timing uses `GetSystemCycle()` inside the kernel; raw cycles are written to `y[0..1]` and read back
per iteration by the host, converted to us via `--cycles_per_us`, reporting mean/min/p50/max plus an
e2e reference.

```bash
bash examples/run_multi_host.sh --comm_alg=mte --mode=5 --configs=single --bs=1 --data_size=256 --loop=1000
```

Constraints: `world_size > 1`, `data_size * dtype_size >= 16` (result buffer coverage),
`--graph=1` not supported; the MTE path is single host only (same UB domain).
To validate the conversion factor: the real RTT must be smaller than e2e; if RTT > e2e the scale is
wrong (`GetSystemCycle` frequency mismatch with `--cycles_per_us`) — correct by the
`reported RTT / e2e` ratio and rerun.

#### Cross-host (same supernode, mode=0/1)

```bash
# On host A:
bash examples/run_multi_host.sh --server_num=2 --server_index=0 --rank_per_dev=8 \
    --master_ip=<host-A intranet IP> --comm_alg=mte --mode=1 --configs=all

# On host B (only --server_index differs):
bash examples/run_multi_host.sh --server_num=2 --server_index=1 --rank_per_dev=8 \
    --master_ip=<host-A intranet IP> --comm_alg=mte --mode=1 --configs=all
```

### URMA (ordinary batched write)

Applicable to mode 0/1/2/5. The new aclnn signature requires a caller-built context: this tool
creates it before the first call via `Mc2Context::GetMc2ContextTensor` per group (UBC_CTP protocol,
cached independently from mte's UB_MEM); no manual link setup is needed.

urma constraints: `bs == max_bs` (the 17 built-in configs already satisfy this), `data_size` a
multiple of 16 and < 32768, and identical communication parameters across ranks; an explicit
`batch_tokens` cannot exceed the tiling cap (auto cap 2048) and is bounded by `drain_threshold`;
it depends on the deployment SDK's Hcomm providing
`MakeBatchHandle/BatchCommit/Drain/Lock/Unlock`.

#### Single host: single-config precision (mode=0, element-wise golden comparison, small configs recommended)

```bash
bash examples/run_multi_host.sh --comm_alg=urma --mode=0 --configs=single --bs=2 --data_size=8192
```

#### Single host: business-send bandwidth (mode=1)

```bash
bash examples/run_multi_host.sh --comm_alg=urma --mode=1 --configs=all

# aclgraph mode (mechanism in "Implementation Notes")
bash examples/run_multi_host.sh --comm_alg=urma --mode=1 --configs=all --graph=1

# Sweep batch size: explicit WQEs per batch and in-flight limit (0 = auto)
bash examples/run_multi_host.sh --comm_alg=urma --mode=1 --configs=all --batch_tokens=64 --drain_threshold=8192
```

#### Single host: Win streaming (mode=2)

Each rank sends `floor(BS/W)*(W-1)` tokens, streaming directly from the registered Win and waiting
for completion (urma only):

```bash
bash examples/run_multi_host.sh --comm_alg=urma --mode=2 --configs=single --bs=8192 --data_size=8192
```

#### Single host: RTT latency test (mode=5, URMA path)

Same measurement method as the MTE path (AIV0 single-token ring write, in-kernel `GetSystemCycle()`
timing, host-side conversion via `--cycles_per_us`).
**URMA semantics**: from `WriteNbi` dispatch to `Drain` return (including `BatchCommit`), excluding
Lock/link setup; the source reads token 0 of x directly (same shape as business send):

```bash
bash examples/run_multi_host.sh --comm_alg=urma --mode=5 --configs=single --bs=1 --data_size=256 --loop=1000
# Vary the payload to sweep the RTT-vs-size curve
bash examples/run_multi_host.sh --comm_alg=urma --mode=5 --configs=all
```

Constraints and the scale-validation method are the same as the MTE path (see the "RTT latency test
(mode=5, MTE path)" subsection above).

#### Cross-host (default cross-host communication method)

Taking 2 hosts × 8 devices as an example (rank 0 on host A). **Both hosts must run at the same
time**, and `--master_ip` must be host A's **intranet IP** (reachable from both hosts; NAT/public
IPs are usually unreachable inside containers):

```bash
# On host A:
bash examples/run_multi_host.sh --server_num=2 --server_index=0 --rank_per_dev=8 \
    --master_ip=<host-A intranet IP> --comm_alg=urma --mode=1 --configs=all

# On host B (only --server_index differs):
bash examples/run_multi_host.sh --server_num=2 --server_index=1 --rank_per_dev=8 \
    --master_ip=<host-A intranet IP> --comm_alg=urma --mode=1 --configs=all

# Multi-host precision (mode=0, one command on each host):
bash examples/run_multi_host.sh --server_num=2 --server_index=0 --master_ip=<host-A IP> \
    --comm_alg=urma --mode=0 --configs=single --bs=2 --data_size=8192
bash examples/run_multi_host.sh --server_num=2 --server_index=1 --master_ip=<host-A IP> \
    --comm_alg=urma --mode=0 --configs=single --bs=2 --data_size=8192
```

`run_multi_host.sh` starts one rank process per local device
(`global_rank = server_index * rank_per_dev + local_dev`; log paths in "Parameters"); after the run
it prints the key lines of every rank and replays rank 0's performance summary table to the
terminal (details remain in the per-rank logs; likewise for MTE / shared-Jetty cross-host runs).

```bash
# Manual launch without the script: on each host, one process per device (increment --local_dev):
examples/bandwidth_test_aclnn --server_num=2 --server_index=0 --rank_per_dev=8 \
    --local_dev=0 --master_ip=<host-A IP> --comm_alg=urma --mode=1 &
```

### Shared Jetty (single Jetty, multiple peers; urma only)

Applicable to mode 0/1/2/3/4 (mode 5 unsupported). Just add `--shared_jetty=1 --comm_alg=urma`.

The context is created by the tool's built-in pure C++ builder: `aclrtMalloc` allocates a
`2×HCCL_BUFFSIZE` Win and registers it with HCCL; protocols are selected per the network-layer
resolution (intra-domain UB_CTP by default, cross-domain UB_RTP; force all-CTP / all-RTP with
`--shared_jetty_comm_level=1/2`); for each Jetty, a link is established via `AcquireWithConfig`
with a shared-queue tag, and `MakeMultiChannelHandle` produces the device-side handle; each remote
registered Win address is then queried, and finally `SharedJettyContext` is copied into the HCCL
EngineCtx and the context tensor is generated. HCCL fwk / asc-comm host APIs are loaded at runtime
via `dlsym`; only headers are required at build time. Since CANN 9.3, `MakeMultiChannelHandle` and
`HcclChannelDescInit` no longer export dynamic symbols (the former is deprecated to a header inline
shim forwarding the new API `asccomm_make_multi_channel_handle`); the tool falls back
automatically: for `MakeMultiChannelHandle` it first dlsym's the new symbol, and on failure takes
the header inline shim address whose new-API call goes through link-time resolution
(`run_multi_host.sh` links `-lhcomm` by existence, same as the torch extension);
`HcclChannelDescInit` directly takes the header inline implementation address.

Constraints: urma only; `shared_jetty_num` must not exceed the selected AIV count and stays in
[1, 56]; mode 3/4 require `world_size > 1` (mode 4's `shared_jetty_num` requirement: see the
parameter table and the mode 4 subsection); `peers_per_jetty` is mode-3 only and in
`[1, world_size)`. Cross-host (UB_RTP) link setup requires the deployment environment to provide
the corresponding shared-queue capability; `--shared_jetty_comm_level=1/2` can force all CTP /
all RTP for comparison. mode 1/2/3/4 can all add `--graph=1` for aclgraph mode (serialization and
`aiv_num` rules: see "Communication Constraints").

#### mode 0/1: business path (O(N) counting + batched WriteNbi + status synchronization)

```bash
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=1 --mode=1 --configs=all
```

#### mode 2: Win streaming (same accounting as ordinary mode 2)

```bash
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=8 --mode=2 --configs=all
```

#### mode 3: every Jetty to all peers

Every Jetty sends the full BS to all peers (per-rank traffic = jetty_count × BS × peer_count ×
H×2B); `--peers_per_jetty` selects a rotating peer subset per Jetty (0 = all).
`--check=1` (default on) verifies the flow-control slots after the run using the same
send/receive mapping as the kernel (flags of the expected source set must equal that Jetty's
epoch, and all other slots must be 0): it asserts that each Jetty's received source-rank set
matches the remote set derived from `peers_per_jetty`; any mismatch fails the whole run
(instead of merely printing bandwidth numbers):

```bash
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=4 --mode=3 --configs=all
```

#### mode 4: one Jetty per peer

Each remote device gets one fixed Jetty (requires `--shared_jetty_num=world_size-1`, validated by
the script), each sending the full BS:

```bash
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --mode=4 --configs=single --bs=512 --data_size=8192
```

#### Environment requirements (multi-peer testing)

To measure single-Jetty multi-peer bandwidth, use `--server_num=2` dual hosts (world size ≥ 16) or a
Clos-topology environment; a single host's "independent endpoint per peer" topology cannot
establish one Jetty with multiple peers.

#### Topology-matrix sweep (sweep_shared_jetty.sh)

- **jetty_scan**: mode 3, `shared_jetty_num ∈ {1,2,4,8,16,32}`, peers = all remotes
- **peer_scan**: mode 3, `shared_jetty_num=15`, `peers ∈ {1,2,4,...} ∪ {world_size-1}` (powers of two plus the full set)
- **mode4_baseline**: mode 4, `shared_jetty_num=world_size-1`

Each topology = fresh processes + a fresh comm domain (a shared-Jetty context cannot be rebuilt
within the same process); within a group, the comm domain is reused to run all 17 shapes
sequentially; rank 0's bandwidth table is parsed into `results.csv` / `results.md` (rewritten
incrementally as each group completes, so finished results survive a later failure; any topology
failure aborts the sweep, consistent with the Python behavior). At world_size=16 this is 12
topologies × 17 shapes = 204 cases.

```bash
# Single host, 8 devices, all UB_RTP (default comm_level=2)
bash examples/sweep_shared_jetty.sh

# Quick validation (fewer iterations)
bash examples/sweep_shared_jetty.sh --loop=20 --warmup=3

# Dual host, 16 devices (both hosts run the same args at the same time; master_ip is the rank-0 host's IP)
bash examples/sweep_shared_jetty.sh --server_num=2 --server_index=0 --rank_per_dev=8 --master_ip=<host-A IP>
bash examples/sweep_shared_jetty.sh --server_num=2 --server_index=1 --rank_per_dev=8 --master_ip=<host-A IP>

# Custom matrix (jettys:peers[:mode], peers 0 = all remotes) and plan preview
bash examples/sweep_shared_jetty.sh --cases="1:0,4:0,15:2,7:0:4"
bash examples/sweep_shared_jetty.sh --dry-run
```

Output: `./Bandwidth_Sweep_Results_aclnn/server_<idx>/<timestamp>/` holds per-rank logs grouped by
topology (`NN_<experiment>_j<J>_p<P>/rank*.log`), with the summarized `results.csv` / `results.md`
at the root; at the end, the best bandwidth of each topology and the global optimum are printed.
Sweep-specific arguments: `--rank_per_dev/--server_num/--server_index/--master_ip/
--master_port/--comm_level/--cases/--out_dir/--dry-run`; all other arguments
(`--loop/--warmup/--dtype/--aiv_num/...`) are passed through to the binary unchanged.

Differences from the Python-side sweep: C++ uses raw `aclrtEvent` timing (no per-sample −2 us
correction as with the Python profiler); each CSV row contains only the mean time and mean/max
bandwidth (no min/max time or batch_tokens columns).

## Output Examples

Bandwidth mode (mode=1):

```
============================================================
Bandwidth Test Performance Results (world_size=8, dtype=fp16, comm_alg=mte)
============================================================
No.   BS     H          Total Data(KB)   Mean BW(GB/s)    Max BW(GB/s)     Mean Time(us)
------------------------------------------------------------------------------------------
1     1      1024       0.2500           45.23            48.12            88.56
2     2      1024       0.5000           78.45            82.31            102.34
...
Maximum Bandwidth: xxx.xx GB/s (H=8192, Total Data=... KB, Mean Time=... us)
============================================================
```

Precision mode (mode=0):

```
[PASS] rank 0 golden check passed (bs=2, h=8192, ws=8)
...
rank 0 precision check: PASS
```

With `--check=0` the golden comparison is skipped and the final line is
`rank 0 precision check: SKIPPED (--check=0)`.

Shared-Jetty streaming modes (mode=2/3/4, printed after the run with `--check=1`):

```
[PASS] rank 0 shared-jetty stream check passed (mode=3, jettys=4, peers_per_jetty=0, calls=1785)
```

RTT mode (mode=5):

```
============================================================
Bandwidth Test RTT Results (world_size=8, dtype=fp16, comm_alg=mte)
mode=5 latency: DataCopy -> MTE3 end (SyncFunc MTE3_S); measured in kernel cycles, /1000 cycles per us
============================================================
No.   Payload(B)   RTT Mean(us)   RTT Min(us)    RTT P50(us)    RTT Max(us)    E2E Mean(us)
------------------------------------------------------------------------------------------
1     512          0.316          0.238          0.325          0.337          11.35
...
============================================================
```

## Key Mechanisms

### Win Layout and Capacity

- mode 0/1: each MTE device window is at least
  `1 MiB + 2*(world_size+1)*maxBs*align512(H*2)` bytes (a 1 MiB state area + a double-buffered data
  area, each half containing one max_bs staging block + world_size receive blocks);
  URMA sends read the source directly from x in GM (a URMA local source does not need to be in the
  registered Win), so each device window only needs
  `1 MiB + 2*world_size*maxBs*align512(H*2)` (no staging block; the HCCL_BUFFSIZE auto formula still
  reserves the staging block per the MTE convention, which is merely extra headroom for URMA).
- urma mode 2/3/4: uniformly `1 MiB + 2 * BS * H * 2` (state area + a read-only BS-token source
  area + a common BS-token receive area); source token `i` is written to token `i` of the target
  receive area; mode 2 keeps the target slicing and per-core rules, modes 3/4 send the full BS.
  The receive area allows concurrent overwriting; completion flags are stored independently per
  source and per core (`--check=1` verifies these slots after the run; see the mode 3 subsection
  under "Shared Jetty").
  mte mode 2 has no source-area concept: it raw-writes the remote window directly from input x,
  reusing the mode 0/1 window layout (writing into the remote partition slots, with the cursor
  wrapping to reuse addresses).
- `HCCL_BUFFSIZE` is set automatically by the tool from the largest config (aligned with the
  Python `cal_hccl_buffsize`; override with `--hccl_buffsize`); the shared-Jetty registered Win
  capacity is `2 × HCCL_BUFFSIZE`.

### Drain Threshold

`--drain_threshold` (default 8192) is the cap on WQEs cumulatively submitted per Jetty/locked
channel since the last Drain (one WQE per token; flag/count WQEs each take one but are not counted
in bandwidth). When the accumulated value plus the next batch would exceed the threshold, a Drain
happens first; a final Drain occurs at the end of sending; mode 0/1 completes the data-stage Drain
before publishing status. The single-batch size is also bounded by the threshold.
Ordinary URMA keeps accumulating across batches while holding the lock, and only releases the
lock and switches the channel after the final Drain; shared Jetty keeps accumulating across target
devices. `batch_tokens` is the number of single-SGE WQEs per submission (0 = the tiling
auto-selects by UB capacity, cap 2048; mode 3 ignores it and takes
`min(BS, tiling max, drain_threshold)`; mode 4 takes
`min(batch_tokens or BS, BS, tiling max, drain_threshold)`).

### Communication Constraints

- The shared-Jetty kernel does not re-validate parameter ranges or communication return values;
  `batch_tokens` and `drain_threshold` must fit the deployment SDK's actual SQ/CQ capacity.
- Calls on the same context must be serialized; ordinary URMA requires rebuilding the context when
  the core count changes, while shared Jetty allows changing `aiv_num` after a completed
  synchronization (still requiring `aiv_num >= shared_jetty_num`).

## Implementation Notes

- Input generation: each rank independently generates identical deterministic random data with an
  LCG (`x` uniformly distributed over [-1,1), `dst_rank_id` evenly assigned then randomly shuffled),
  equivalent to Python's `generate_inputs` (fixed `random_seed=90`).
- Golden: mirrors `gen_golden_data`; y is zero-initialized over `max_bs*world_size` rows with the
  actually received data filled at the front, compared bit-exactly (a communication operator does
  no computation, so results must match bit for bit).
- Bandwidth statistics: each rank times every iteration with `aclrtEvent`; only the last 50
  iterations per rank are taken (aligned with the Python `op_summary.tail(50)` convention), merged
  across all ranks to compute mean/min/max; the bandwidth formula matches
  `get_bandwidth_performance`.
- aclgraph mode (`--graph=1`): after eager warmup, `--loop` operator calls are captured into one
  aclgraph (`aclmdlRICaptureBegin/End`), then replayed 5 times for timing (`aclmdlRIExecuteAsync`
  + event fences); per-operator time = whole-graph replay time / loop. What is measured is the
  steady-state per-operator time with per-call host dispatch overhead removed.

## Limitations

- After changing communication parameters / tiling, rebuild and reinstall the operator package,
  then rebuild the `examples` tool.
- Multi-host mode requires every host to reach the rank-0 host's `master_ip:master_port` (TCP), and
  each host's `--rank_per_dev` must not exceed its actual device count; both hosts must run the
  same parameters at the same time.
- The mode=0 golden check materializes all ranks' inputs on the host side; large configs use a lot
  of memory, so `--bs<=16` is recommended.
- aclgraph mode (`--graph=1`) can only measure fixed-shape steady-state performance and requires
  a CANN version providing the `aclmdlRI` capture APIs (mechanism in "Implementation Notes").
