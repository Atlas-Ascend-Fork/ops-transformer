# Bandwidth Test 使用说明

## 概述

`bandwidth_test` 是带宽测试算子，用于测量 EP 通信（token 分发 all-to-all）路径的带宽性能，
支持三种通信方式：**MTE**（UB 内存域窗口写）、**URMA**（普通批量写）与 **URMA 共享 Jetty**
（单 Jetty 多对端，域内 UB_CTP / 跨域 UB_RTP）。

本工具**只提供纯 C++ aclnn 直调入口**，不依赖 torch / torch_extension：

- 算子本体：`op_api` / `op_host` / `op_kernel`（编译安装为算子包）
- 测试工具：`examples/`（`test_aclnn_bandwidth_test.cpp` + 启动脚本），是本工具唯一的运行入口

统一采用"每机每卡一个进程"部署（单机多机一致）。每进程调用链：`aclInit` →
`SetDevice/CreateContext/CreateStream` → TCP 交换 `HcclRootInfo` → `HcclCommInitRootInfo(Config)`
建域 → `HcclGetCommName` 获取通信域注册名（作为 group 参数）→ **调用方自建 context**
（新 aclnn 签名第一个输入：普通模式走 `Mc2Context::GetMc2ContextTensor`，共享 Jetty 走内置
纯 C++ 构建器）→ `aclnnBandwidthTestGetWorkspaceSize` + `aclnnBandwidthTest` 两段式调用。

aclnn 接口参考见 [docs/aclnnBandwidthTest.md](docs/aclnnBandwidthTest.md)。

## 前提条件

1. CANN toolkit 环境已就绪：`source <toolkit_path>/bin/setenv.bash`。
2. bandwidth_test 算子包已编译安装（内置或自定义包均可），即环境中存在
   `libopapi_transformer.so`（内置）或 `libcust_opapi.so`（自定义包）。
3. 共享 Jetty 测试另需 asc-comm 开发头（`hcomm/hcomm_host.h`，CANN `<arch>-linux/asc/include/adv_api`）。

## 编译与运行

方式一：仓库标准入口（需在仓库根目录执行，自动链接已安装的算子库）：

```bash
bash build.sh --run_example bandwidth_test eager --soc=ascend950
```

方式二：统一脚本 `examples/run_multi_host.sh`（自动探测头文件与算子库，编译后以"每卡一进程"
方式运行；未传 `--server_num` 时默认单机 `server_num=1`；`--compile-only` 只编译不运行）：

```bash
bash examples/run_multi_host.sh [程序参数...]
```

快速上手（详细用法按通信方式见「使用示例」）：

```bash
bash examples/run_multi_host.sh --mode=0 --configs=single --bs=2 --data_size=8192  # MTE 精度 + golden 对比
bash examples/run_multi_host.sh --mode=1 --configs=all                             # 多配置带宽
bash examples/run_multi_host.sh --comm_alg=urma --mode=1 --configs=all             # URMA 业务发送带宽
# 共享 Jetty（单 Jetty 多对端）；mode 2/5 等其余入口见「使用示例」
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=4 --mode=3 --configs=all
```

## 参数说明

**通用参数：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--mode=N` | 0：精度模式（全流程+golden 对比）；1：业务发送模式（发送+通知+等待，不回收输出，带宽测试）；2：打流（mte 裸写 / urma Win 直打，普通或共享 Jetty）；3：每 Jetty 全对端（仅共享 Jetty）；4：每对端一 Jetty（仅共享 Jetty）；5：RTT 时延测试（MTE：DataCopy→MTE3 结束；URMA：WriteNbi→Drain 结束） | 1 |
| `--dtype=S` | fp16 / bf16 | fp16 |
| `--comm_alg=S` | 通信算法：mte 或 urma | mte |
| `--aiv_num=N` | AIV 核数，<=0 表示使用平台全核 | -1 |
| `--batch_tokens=N` | urma 单批 WQE 数，0=按 UB 容量自动选择；mte 须为 0；mode 3 忽略 | 0 |
| `--drain_threshold=N` | urma 单通道/Jetty 累计在途 WQE 上限 | 8192 |
| `--shared_jetty=0/1` | 使用 URMA 共享 Jetty kernel 与 context（需 `--comm_alg=urma`） | 0 |
| `--shared_jetty_num=N` | 共享 Jetty 数量（也是发送核数），[1, min(aiv_num, 56)]；mode 4 忽略并要求 world_size-1 | 1 |
| `--shared_jetty_comm_level=N` | 共享 Jetty 建链：0=域内 UB_CTP/域间 UB_RTP，1=全 UB_CTP，2=全 UB_RTP | 0 |
| `--peers_per_jetty=N` | mode 3 每个 Jetty 的远端数，0=全部远端；其他模式须为 0 | 0 |
| `--loop=N` | 性能迭代次数 | 100 |
| `--warmup=N` | 预热迭代次数 | 5 |
| `--configs=S` | all：内置 17 组配置（2KB~128MB，不含 BS=8192）；single：使用 `--bs/--data_size/--max_bs` | all |
| `--bs=N` | 单配置 token 数 | 2 |
| `--data_size=N` | 单配置 hidden size（元素个数） | 8192 |
| `--max_bs=N` | 单配置最大 batch size | =bs |
| `--hccl_buffsize=N` | HCCL_BUFFSIZE（MB），0=按 Python 公式自动计算；共享 Jetty 的注册 Win 容量为 2×该值；怀疑窗口过小导致 HCCL 建链/通道失败时可设大值（如 200）排查 | 0 |
| `--check=0/1` | mode=0 做 golden 对比；mode=2/3/4（共享 Jetty）对流控槽位做远端集合校验（远端选择算错即失败） | 1 |
| `--graph=0/1` | 1：aclgraph 图捕获/重放模式（仅 mode=1/2/3/4，需支持 aclmdlRI 图捕获接口的 CANN 版本） | 0 |
| `--cycles_per_us=N` | mode=5 时 kernel `GetSystemCycle` 的 cycle→us 换算 | 1000 |

**单机模式（默认，无需额外参数）：** 直接运行脚本即可，默认 `--server_num=1 --server_index=0
--master_ip=127.0.0.1`，本机每张卡各起一个 rank 进程。
单机卡数非 8 时用 `--rank_per_dev=N` 指定。

**多机模式（每机每卡一个进程，由 `run_multi_host.sh` 启动）：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--server_num=N` | 机器总数；>0 时启用多机模式 | -1（单机） |
| `--server_index=M` | 当前机器编号，[0, server_num) | 必填 |
| `--rank_per_dev=D` | 每机卡数 | 8 |
| `--local_dev=D` | 本进程绑定的设备号，[0, rank_per_dev) | 必填（脚本自动填充） |
| `--master_ip=S` | rank 0 所在机器的 IP（所有机器都能访问的内网 IP，用于 TCP 交换建域信息） | 127.0.0.1 |
| `--master_port=P` | TCP 端口 | 50001 |
| `--cluster_file=S` | HCCL rank table json 文件路径（走 `HcclCommInitClusterInfoConfig` 建域，与 torch_npu 同姿势）；两台机器各放一份**同内容**文件，路径只需本机可读 | 空 |

多机默认与 torch_npu 的 `init_process_group(tcp://...)` 对齐：**直接走 rootInfo 建域**，不再自动探测
host/dev IP，也不自动生成 v1.0 rank table。需要 rank table 时显式提供 `--cluster_file` 或 `RANK_TABLE_FILE` / `HCCL_RANK_TABLE_FILE`（两机同内容 v2.0 文件）。
多机默认优先 legacy `HcclCommInitRootInfo`（与 torch_npu/MoE 一致），Config 变体作为回退；可用`BANDWIDTH_TEST_ROOTINFO_API=config|legacy` 强制指定。

等价环境变量：`BANDWIDTH_TEST_CLUSTER_FILE`。
另兼容标准 `RANK_TABLE_FILE`（或 `HCCL_RANK_TABLE_FILE`）：设置后直接作为 cluster info 文件使用。
`BANDWIDTH_TEST_MASTER_IP` 可覆盖 `--master_ip`。

**多机调度器自动识别：** 不传 `--server_num/--server_index/--master_ip` 时，脚本会读取调度器自动补齐；都没有才按单机运行。这样两台机器执行
**同一条命令**时也能得到正确的 `server_index`，不会双双以 rank0 启动导致 world_size 退化为 8。
多机日志按节点分目录写入 `logs_multi_host/node<server_index>/bandwidth_test_rank<dev>.log`。

## 执行模式

| mode | 行为 | 带宽口径（每 rank payload） |
| --- | --- | --- |
| 0 | 输入分发、同步、接收并生成输出 | 精度模式（golden 逐元素对比） |
| 1 | 输入分发和同步，省去接收搬运 | `BS * (W-1) / W * H * 2` |
| 2 | 打流并等待完成：mte 裸写输入到远端窗口 / urma 从注册 Win 直打 | urma：`floor(BS/W) * (W-1) * H * 2`；mte：`BS * H * 2` |
| 3 | 每 Jetty 向全部（或指定）远端发送完整 BS（仅共享 Jetty） | `jetty数 * BS * peers * H * 2` |
| 4 | 每对端一 Jetty，各发送完整 BS（仅共享 Jetty） | `BS * (W-1) * H * 2` |
| 5 | RTT 时延测量：每次调用 AIV0 做一次单 token 远端窗口写（MTE：DataCopy 到 MTE3 结束；URMA：WriteNbi 到 Drain 结束） | 每次调用 1 次 `H*2` 字节写 |

mode 0/1/2 支持 mte 与 urma（mode 2 两种 alg 的打流来源与带宽口径不同，见各路径说明）；
mode 3/4 要求共享 Jetty（仅 urma）。
mode 5 支持 mte/urma 普通模式（要求 `world_size>1`，不支持共享 Jetty 与 aclgraph）。
urma mode 2 每对端打流 `floor(BS/W)` 个 token：`BS` 不能整除 `world_size` 时尾数 token 不参与打流
（如 `--bs=100`、8 卡实际每对端 12 个），启动时工具会打 WARN 提示实际打流量。

## 使用示例

以下按三种通信方式分别给出完整用法；公共的多机部署参数与环境变量见上方「参数说明」。

### MTE（UB 内存域窗口写）

适用 mode 0/1/2/5（mode 5 仅单机）；跨机需同一超节点 / UB 内存域。

#### 单机：单配置精度（mode=0，golden 逐元素对比，建议小配置）

完整业务流程（输入分发 + 状态同步 + 接收搬运）执行一次后，host 侧与 CPU golden 逐元素
bit 级对比（`y` 与 `receive_cnt` 均校验），全部通过输出 `rank <N> precision check: PASS`；
`--check=0` 跳过对比时输出 `rank <N> precision check: SKIPPED (--check=0)`。多机精度命令见下方「跨机」小节：

```bash
bash examples/run_multi_host.sh --mode=0 --configs=single --bs=2 --data_size=8192
```

#### 单机：多配置带宽（mode=1，输出汇总表）

```bash
bash examples/run_multi_host.sh --mode=1 --configs=all

# aclgraph 图模式：消除逐次 host 下发开销后的稳态性能（机制见「实现口径说明」）
bash examples/run_multi_host.sh --mode=1 --configs=all --graph=1
```

#### 单机：Win 裸写打流（mode=2）

去掉路由 / 槽位计算 / 跨核栅栏，全部 token 轮转批量连续写远端窗口（每 token 一条 16KB MTE3），
测 **MTE3 远端写路径的吞吐上限**；与 mode=1 对比可分离"协议/逻辑开销"与"链路/引擎上限"。
每 rank 链路字节 = 全部 token（`BS*H*dtype`，含 mode=1 下落本地的部分），带宽表不做
`(W-1)/W` 折减；`batch_tokens` 参数不生效（核内按 UB 容量自算单批量）：

```bash
bash examples/run_multi_host.sh --mode=2 --configs=single --bs=8192 --data_size=8192
```

#### 单机：RTT 时延测试（mode=5，MTE 路径）

单次远端窗口写的时延测量：每次调用由 AIV0 向环形下一个 rank 写一个 token（`H*dtype` 字节）。
**MTE 口径**：`DataCopy` 下发到 MTE3 搬空（`SyncFunc MTE3_S` 返回），不含 MTE2 源数据准备。
kernel 内 `GetSystemCycle()` 计时，原始 cycle 写入 `y[0..1]`，host 逐迭代读回按
`--cycles_per_us` 折算 us，输出 mean/min/p50/max 与 e2e 参考值。

```bash
bash examples/run_multi_host.sh --comm_alg=mte --mode=5 --configs=single --bs=1 --data_size=256 --loop=1000
```

约束：`world_size > 1`、`data_size * dtype_size >= 16`（结果缓冲覆盖）、不支持 `--graph=1`；
MTE 路径仅限单机（UB 同域）。校验换算系数：真实 RTT 必然小于 e2e，若出现 RTT > e2e 即刻度错误
（`GetSystemCycle` 频率与 `--cycles_per_us` 不符），按 `报告RTT/e2e` 比例修正后重跑。

#### 跨机（同一超节点，mode=0/1）

```bash
# 机器 A 上执行：
bash examples/run_multi_host.sh --server_num=2 --server_index=0 --rank_per_dev=8 \
    --master_ip=<机器A的内网IP> --comm_alg=mte --mode=1 --configs=all

# 机器 B 上执行（仅 --server_index 不同）：
bash examples/run_multi_host.sh --server_num=2 --server_index=1 --rank_per_dev=8 \
    --master_ip=<机器A的内网IP> --comm_alg=mte --mode=1 --configs=all
```

### URMA（普通批量写）

适用 mode 0/1/2/5。新 aclnn 签名要求调用方自建 context：本工具在首次调用前通过
`Mc2Context::GetMc2ContextTensor` 按 group 自动创建（UBC_CTP 协议，与 mte 的 UB_MEM 独立缓存），
无需手动建链。

urma 约束：`bs == max_bs`（内置 17 组配置已满足）、`data_size` 为 16 的倍数且 < 32768、
各 rank 通信参数一致；`batch_tokens` 显式值不能超过 tiling 上限（自动上限 2048），且受
`drain_threshold` 限制；依赖部署 SDK 的 Hcomm 提供 `MakeBatchHandle/BatchCommit/Drain/Lock/Unlock`。

#### 单机：单配置精度（mode=0，golden 逐元素对比，建议小配置）

```bash
bash examples/run_multi_host.sh --comm_alg=urma --mode=0 --configs=single --bs=2 --data_size=8192
```

#### 单机：业务发送带宽（mode=1）

```bash
bash examples/run_multi_host.sh --comm_alg=urma --mode=1 --configs=all

# aclgraph 图模式（机制见「实现口径说明」）
bash examples/run_multi_host.sh --comm_alg=urma --mode=1 --configs=all --graph=1

# 扫批量：显式指定单批 WQE 数与在途上限（也可从 0 自动选）
bash examples/run_multi_host.sh --comm_alg=urma --mode=1 --configs=all --batch_tokens=64 --drain_threshold=8192
```

#### 单机：Win 打流（mode=2）

每 rank 发送 `floor(BS/W)*(W-1)` 个 token，直接从注册 Win 打流并等待完成（仅 urma 支持）：

```bash
bash examples/run_multi_host.sh --comm_alg=urma --mode=2 --configs=single --bs=8192 --data_size=8192
```

#### 单机：RTT 时延测试（mode=5，URMA 路径）

与 MTE 路径同一测量方法（AIV0 单 token 环形写、kernel 内 `GetSystemCycle()` 计时、host 按
`--cycles_per_us` 折算 us）。
**URMA 口径**：`WriteNbi` 下发到 `Drain` 返回（含 `BatchCommit`），不含 Lock/建链；
源直读 x 第 0 个 token（与业务发送同形态）：

```bash
bash examples/run_multi_host.sh --comm_alg=urma --mode=5 --configs=single --bs=1 --data_size=256 --loop=1000
# 换 payload 大小扫 RTT-尺寸曲线
bash examples/run_multi_host.sh --comm_alg=urma --mode=5 --configs=all
```

约束与刻度校验方法同 MTE 路径（见上方「单机：RTT 时延测试（mode=5，MTE 路径）」小节）。

#### 跨机（跨机默认通信方式）

以 2 机 × 8 卡为例（rank 0 在机器 A）。**两台机器需同时执行**，`--master_ip` 都填机器 A 的
**内网 IP**（能同时被两台机器访问；NAT/公网 IP 在容器内通常不可达）：

```bash
# 机器 A 上执行：
bash examples/run_multi_host.sh --server_num=2 --server_index=0 --rank_per_dev=8 \
    --master_ip=<机器A的内网IP> --comm_alg=urma --mode=1 --configs=all

# 机器 B 上执行（仅 --server_index 不同）：
bash examples/run_multi_host.sh --server_num=2 --server_index=1 --rank_per_dev=8 \
    --master_ip=<机器A的内网IP> --comm_alg=urma --mode=1 --configs=all

# 多机精度（mode=0，两台机器各执行一条）：
bash examples/run_multi_host.sh --server_num=2 --server_index=0 --master_ip=<机器A的IP> \
    --comm_alg=urma --mode=0 --configs=single --bs=2 --data_size=8192
bash examples/run_multi_host.sh --server_num=2 --server_index=1 --master_ip=<机器A的IP> \
    --comm_alg=urma --mode=0 --configs=single --bs=2 --data_size=8192
```

`run_multi_host.sh` 会在本机为每张卡启动一个 rank 进程
（`global_rank = server_index * rank_per_dev + local_dev`，日志路径见「参数说明」），结束后汇总打印
各 rank 关键行，并将 rank0 的性能汇总表直接回放到终端（明细仍见各 rank 日志；MTE / 共享
Jetty 跨机同理）。

```bash
# 也可不经脚本手工启动：在每台机器上对每张卡各起一个进程（--local_dev 依次递增）：
examples/bandwidth_test_aclnn --server_num=2 --server_index=0 --rank_per_dev=8 \
    --local_dev=0 --master_ip=<机器A的IP> --comm_alg=urma --mode=1 &
```

### 共享 Jetty（单 Jetty 多对端，仅 urma）

适用 mode 0/1/2/3/4（mode 5 不支持）。加 `--shared_jetty=1 --comm_alg=urma` 即可。

context 由本工具内置的纯 C++ 构建器创建：`aclrtMalloc` 分配 `2×HCCL_BUFFSIZE` 的 Win 并注册
HCCL，按网络层解析结果选择协议（默认域内 UB_CTP、跨域 UB_RTP，可用 `--shared_jetty_comm_level=1/2`
强制全 CTP / 全 RTP），对每个 Jetty 以共享队列 tag `AcquireWithConfig` 建链并用
`MakeMultiChannelHandle` 生成设备侧句柄，再查询各远端注册 Win 地址，最后把 `SharedJettyContext`
拷入 HCCL EngineCtx 并生成 context tensor。HCCL fwk / asc-comm host API 均为运行期 `dlsym`
加载，编译时只需要头文件。CANN 9.3 起 `MakeMultiChannelHandle` 与 `HcclChannelDescInit` 不再
导出动态符号（前者废弃为头内联垫片，转发新 API `asccomm_make_multi_channel_handle`），工具自动
回退：`MakeMultiChannelHandle` 先 dlsym 新符号，仍失败则取头内联垫片地址、其新 API 调用改走
链接期解析（`run_multi_host.sh` 按存在性链接 `-lhcomm`，与 torch extension 一致）；
`HcclChannelDescInit` 直接取头内联实现地址。

约束：仅 `comm_alg=urma`；`shared_jetty_num` 不超过所选 AIV 数且 [1, 56]；mode 3/4 要求
`world_size > 1`（mode 4 的 `shared_jetty_num` 要求见参数表与 mode 4 小节）；`peers_per_jetty`
仅 mode 3 可用且 `[1, world_size)`。跨机（UB_RTP）建链需要部署环境提供对应共享队列能力，
`--shared_jetty_comm_level=1/2` 可强制全 CTP / 全 RTP 用于对比。mode 1/2/3/4 均可加
`--graph=1` 走 aclgraph 图模式（串行与 `aiv_num` 约束见「通信约束」）。

#### mode 0/1：业务路径（O(N) 计数 + 批量 WriteNbi + 状态同步）

```bash
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=1 --mode=1 --configs=all
```

#### mode 2：Win 打流（与普通 mode 2 口径一致）

```bash
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=8 --mode=2 --configs=all
```

#### mode 3：每 Jetty 全对端

每个 Jetty 都向全部远端发送完整 BS（每 rank 流量 = jetty数 × BS × 对端数 × H×2B）；
`--peers_per_jetty` 可指定每个 Jetty 的轮转对端子集（0=全部）。
`--check=1`（默认开）跑完后按 kernel 同一套收发映射校验流控槽位（预期源集合的 flag 须等于
该 Jetty 的 epoch，其余槽位须为 0）：断言每个 Jetty 收到的源 rank 集合与 `peers_per_jetty`
推导的远端集合一致，算错即整轮判失败（而非只输出带宽数字）：

```bash
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=4 --mode=3 --configs=all
```

#### mode 4：每对端一 Jetty

每张远端卡固定一个 Jetty（要求 `--shared_jetty_num=world_size-1`，脚本会校验），各发送完整 BS：

```bash
bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --mode=4 --configs=single --bs=512 --data_size=8192
```

#### 环境要求（测多对端）

测单 Jetty 多对端带宽请使用 `--server_num=2` 双机（world size ≥ 16）或 Clos 拓扑环境；单机
"每对端独立 endpoint"拓扑无法建立单 Jetty 多对端。

#### 拓扑矩阵批跑（sweep_shared_jetty.sh）

- **jetty_scan**：mode 3，`shared_jetty_num ∈ {1,2,4,8,16,32}`，peers=全部远端
- **peer_scan**：mode 3，`shared_jetty_num=15`，`peers ∈ {1,2,4,...} ∪ {world_size-1}`（2 的幂序列 + 全量）
- **mode4_baseline**：mode 4，`shared_jetty_num=world_size-1`

每组拓扑 = 全新进程 + 全新通信域（共享 Jetty context 无法在同进程内重建），组内复用通信域顺序执行
全部 17 组 shape；rank0 的带宽表解析为 `results.csv` / `results.md`（每完成一组即增量重写，失败前已完成的
结果保留；任一拓扑失败即中止，与 Python 行为一致）。world_size=16 时为 12 组拓扑 × 17 shape = 204 用例。

```bash
# 单机 8 卡、全 UB_RTP（默认 comm_level=2）
bash examples/sweep_shared_jetty.sh

# 快速验证（减少迭代）
bash examples/sweep_shared_jetty.sh --loop=20 --warmup=3

# 双机 16 卡（两台机器同时执行相同参数，master_ip 填 rank0 机器的 IP）
bash examples/sweep_shared_jetty.sh --server_num=2 --server_index=0 --rank_per_dev=8 --master_ip=<机器A的IP>
bash examples/sweep_shared_jetty.sh --server_num=2 --server_index=1 --rank_per_dev=8 --master_ip=<机器A的IP>

# 自定义矩阵（jettys:peers[:mode]，peers 0=全部远端）与只看计划
bash examples/sweep_shared_jetty.sh --cases="1:0,4:0,15:2,7:0:4"
bash examples/sweep_shared_jetty.sh --dry-run
```

输出：`./Bandwidth_Sweep_Results_aclnn/server_<idx>/<时间戳>/` 下按拓扑分目录存放各 rank 日志
（`NN_<experiment>_j<J>_p<P>/rank*.log`），根目录为汇总的 `results.csv` / `results.md`，结束打印每组拓扑
的最优带宽与全局最优。sweep 专用参数：`--rank_per_dev/--server_num/--server_index/--master_ip/
--master_port/--comm_level/--cases/--out_dir/--dry-run`；其余参数（`--loop/--warmup/--dtype/--aiv_num/...`）
原样透传给二进制。

与 Python 侧 sweep 的口径差异：C++ 为 `aclrtEvent` 原始计时（无 Python profiler 的每样本 -2 us 修正）；
CSV 每行仅含 mean 时间与 mean/max 带宽（无 min/max 时间与 batch_tokens 列）。

## 输出示例

带宽模式（mode=1）：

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

精度模式（mode=0）：

```
[PASS] rank 0 golden check passed (bs=2, h=8192, ws=8)
...
rank 0 precision check: PASS
```

`--check=0` 跳过 golden 对比时，末行为 `rank 0 precision check: SKIPPED (--check=0)`。

共享 Jetty 打流模式（mode=2/3/4，`--check=1` 时跑完后输出）：

```
[PASS] rank 0 shared-jetty stream check passed (mode=3, jettys=4, peers_per_jetty=0, calls=1785)
```

RTT 模式（mode=5）：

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

## 关键机制说明

### Win 布局与容量

- mode 0/1：MTE 每卡窗口至少 `1 MiB + 2*(world_size+1)*maxBs*align512(H*2)` 字节
  （1 MiB 状态区 + 双缓冲数据区，每半区含一个 max_bs 中转块 + world_size 个接收块）；
  URMA 发送 src 直读 x GM（URMA 本地源无需位于注册 Win），每卡窗口仅需
  `1 MiB + 2*world_size*maxBs*align512(H*2)`（无中转块；HCCL_BUFFSIZE 自动公式仍按 MTE
  口径预留中转块，对 URMA 多出的部分仅是余量）。
- urma mode 2/3/4：统一为 `1 MiB + 2 * BS * H * 2`（状态区 + BS 个 token 只读源区 + BS 个 token
  公共接收区）；源 token `i` 写入目标接收区的 token `i`；模式 2 保留目标分片与分核规则，
  模式 3/4 发送完整 BS。接收区允许并发覆盖，完成 flag 按来源和核独立存储（`--check=1` 跑完后
  校验这些槽位，见「共享 Jetty」mode 3 说明）。
  mte mode 2 无源区概念：直接从输入 x 裸写远端窗口，沿用 mode 0/1 的窗口布局（写入远端
  分区槽位，游标回绕复用地址）。
- `HCCL_BUFFSIZE` 由测试工具按最大配置自动设置（对齐 Python `cal_hccl_buffsize`，可
  `--hccl_buffsize` 覆盖）；共享 Jetty 的注册 Win 容量取 `2 × HCCL_BUFFSIZE`。

### Drain 阈值

`--drain_threshold`（默认 8192）为每个 Jetty/持锁通道自上次 Drain 后累计提交的 WQE 数上限
（每个 token 一个 WQE，flag/count 各占一个但不计带宽）。累计值加下一批将超过阈值时先 Drain；
发送结束再 Drain；mode 0/1 在发布状态前完成数据阶段 Drain。单批容量同时受阈值限制。
普通 URMA 的累计量在持锁期间跨批保留，最终 Drain 后才释放锁并切换通道；共享 Jetty 跨目标卡
继续累计。`batch_tokens` 为每次提交的单 SGE WQE 数（0 = tiling 按 UB 容量自动选择，上限 2048；
mode 3 忽略并取 `min(BS, tiling 最大值, drain_threshold)`；mode 4 取
`min(batch_tokens or BS, BS, tiling 最大值, drain_threshold)`）。

### 通信约束

- 共享 Jetty 的 kernel 不重复校验参数范围与通信返回值；`batch_tokens`、`drain_threshold`
  须符合部署 SDK 的实际 SQ/CQ 容量。
- 同一 context 的调用必须串行；普通 URMA 改变核数需重建 context，共享 Jetty 完成同步后可改
  `aiv_num`（仍须 `aiv_num >= shared_jetty_num`）。

## 实现口径说明

- 输入生成：各 rank 独立用确定性 LCG 生成一致的随机数据（`x` 均匀分布于 [-1,1)，`dst_rank_id`
  均衡分配后随机打乱），等价于 Python 的 `generate_inputs`（固定 `random_seed=90`）。
- golden：对齐 `gen_golden_data`，y 按 `max_bs*world_size` 行全零初始化，前段填充实际接收数据，
  bit 级对比（通信算子无计算，应逐位一致）。
- 带宽统计：每 rank 逐迭代用 `aclrtEvent` 计时，仅取每 rank 末尾 50 次迭代（对齐 Python
  `op_summary.tail(50)` 口径），合并所有 rank 后计算 mean/min/max；带宽公式与
  `get_bandwidth_performance` 一致。
- aclgraph 模式（`--graph=1`）：eager 预热后，把 `--loop` 次算子调用捕获为一张 aclgraph
  （`aclmdlRICaptureBegin/End`），重放 5 次计时（`aclmdlRIExecuteAsync` + 事件围栏），单算子耗时 = 整图重放耗时 / loop。测得的是消除逐次 host 下发开销后的稳态单算子耗时。

## 限制

- 修改通信参数 / tiling 后需重新构建安装算子包，再重新编译 `examples` 工具。
- 多机模式要求每台机器都能访问 rank0 机器的 `master_ip:master_port`（TCP），且每机 `--rank_per_dev`
  不能超过本机实际卡数；两台机器需同时执行相同参数。
- mode=0 的 golden 校验需要在 host 侧展开全部 rank 输入，大配置内存占用高，建议 `--bs<=16`。
- aclgraph 模式（`--graph=1`）只能测固定 shape 稳态性能，要求 CANN 提供 `aclmdlRI` 系列图捕获
  接口（机制见「实现口径说明」）。
