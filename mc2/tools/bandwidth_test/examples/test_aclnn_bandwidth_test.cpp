/**
 *  Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *  This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 *  CANN Open Software License Agreement Version 2.0 (the "License").
 *  Please refer to the License for details. You may not use this file except in compliance with the License.
 *  THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 *  INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 *  See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_bandwidth_test.cpp
 * \brief BandwidthTest 算子的 C++ aclnn 直调测试工具（不依赖 torch / torch_extension）。
 *
 * 部署模式（单算子模式）：
 *   - 每机每卡一个进程（统一入口 examples/run_multi_host.sh，单机默认 server_num=1）：
 *     进程间通过 TCP 交换 HcclRootInfo（master_ip:master_port，rank0 广播），
 *     再用 HcclCommInitRootInfo / HcclCommInitRootInfoConfig 建立通信域。
 *
 * 算子调用链：
 *   aclInit -> (每 rank) SetDevice/CreateContext/CreateStream -> HCCL 建域
 *   -> HcclGetCommName 拿通信域注册名作为 group 参数
 *   -> 调用方自建 context（新 aclnn 签名第一个输入）：
 *      - 普通模式（mte/urma）：Mc2Context::GetMc2ContextTensor，urma 用 UBC_CTP、其余 UB_MEM
 *      - 共享 Jetty（--shared_jetty=1，仅 urma）：内置纯 C++ 构建器，
 *        自建 Win 注册 HCCL + 共享队列 Acquire + MakeMultiChannelHandle + 远端 Win 查询
 *   -> aclnnBandwidthTestGetWorkspaceSize + aclnnBandwidthTest 两段式调用
 *
 * 支持：
 *   - mode=0 精度模式：单次调用后与 CPU golden 逐元素对比（建议小配置）
 *   - mode=1 业务发送模式（发送+通知+等待，不回收输出）：warmup + loop 次迭代，aclrtEvent 逐迭代计时，rank0
 * 汇总输出带宽表
 *   - mode=2 Win 打流（mte 裸写 / 普通 URMA 与共享 Jetty）：mte 从输入直写远端窗口（测 MTE3
 *     写路径上限），urma 从注册 Win 直打；每 rank payload：urma 为 floor(BS/W)*(W-1)*H*2 字节，
 *     mte 为 BS*H*2 字节（全部 token 轮转写远端，不折减）
 *   - mode=3 每 Jetty 全对端（仅共享 Jetty）：每个 Jetty 向全部（或 --peers_per_jetty 个）远端
 *     发送完整 BS；每 rank payload 为 shared_jetty_num * BS * peers * H * 2 字节
 *   - mode=4 每对端一 Jetty（仅共享 Jetty）：固定 world_size-1 个 Jetty，每个 Jetty 负责一张
 *     远端卡并发送完整 BS；每 rank payload 为 BS * (W-1) * H * 2 字节
 *   - mode 2/3/4（共享 Jetty）正确性校验（--check=1，默认开）：打流模式不写 y/receive_cnt，
 *     校验对象为 Win 状态区流控槽位（epoch/flag），按 kernel 同一套收发映射断言每个 Jetty 的
 *     远端集合与远端数（peers_per_jetty），远端选择算错立即失败而非只输出带宽数字
 *   - mode=5 RTT 时延测试（mte / urma 普通模式，world_size>1）：每次调用由 AIV0 做一次单 token
 *     远端窗口写；mte 测 DataCopy 下发到 MTE3 搬空（SyncFunc MTE3_S），urma 测 WriteNbi 下发到
 *     Drain 完成（含 BatchCommit）；kernel 内 GetSystemCycle 原始 cycle 写入 y[0..1]，host 逐迭代
 *     读回按 --cycles_per_us（默认 1000，ascend950 实测 1GHz）折算 us，输出 mean/min/p50/max
 *     与 e2e 参考值
 *   - 多配置批量测试（复用通信域）
 *   - aclgraph 模式（--graph=1，mode=1/2/3/4）：把 loop 次算子调用捕获为一张 aclgraph 后重放计时
 *     （基于 aclmdlRICaptureBegin/End + aclmdlRIExecuteAsync，
 *     需要支持 aclmdlRI 图捕获接口的 CANN 版本）
 *
 * 编译方式（二选一）：
 *   1) 仓库标准入口（需算子包已安装）：
 *      bash build.sh --run_example bandwidth_test eager --soc=ascend950
 *   2) 统一脚本 examples/run_multi_host.sh（自带编译步骤，每机每卡一个进程；
 *      未传 --server_num 时默认单机 server_num=1，多机传 --server_num/--master_ip）：
 *      bash examples/run_multi_host.sh [程序参数...]
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "securec.h" // SEC-4.1 安全函数 memcpy_s/memset_s/snprintf_s（CANN include 下发，链接 -lc_sec）
#include "acl/acl.h"
#include "acl/acl_mdl.h" // aclgraph 图捕获接口：aclmdlRICaptureBegin/End、aclmdlRIExecuteAsync、aclmdlRIDestroy
#include "hccl/hccl.h"
#if __has_include("hccl/hccl_comm.h") // HcclCommConfigInit / HcclCommInitRootInfoConfig（多机模式）
#include "hccl/hccl_comm.h"
#endif
#if __has_include("hccl/hccl_types.h")
#include "hccl/hccl_types.h"
#endif

#if __has_include("hccl/hccl_res.h") // CommProtocol / CommMem / CommEngine / HcclMemHandle 等
#include "hccl/hccl_res.h"
#endif
#if __has_include("hccl/hcomm_res_defs.h") // EndpointDesc / CommLink / ChannelHandle 资源定义
#include "hccl/hcomm_res_defs.h"
#else
#error "hccl/hcomm_res_defs.h not found: 共享 Jetty 建链需要 HCCL 资源定义头文件"
#endif
#if __has_include("hccl/hccl_rank_graph.h") // HcclRankGraphGetLinks 等网络分层查询
#include "hccl/hccl_rank_graph.h"
#endif
#if __has_include("hccl/hccl_channel.h") // HcclChannelDesc / HcclChannelConfig / 共享队列配置
#include "hccl/hccl_channel.h"
#endif
#if __has_include("hcomm/hcomm_host.h") // asc-comm Host API：MultiChannelHandle / MakeMultiChannelHandle
#include "hcomm/hcomm_host.h"
#else
#error "hcomm/hcomm_host.h not found: 共享 Jetty 需要 asc-comm Host 头（CANN <arch>-linux/asc/include/adv_api）"
#endif
#if __has_include("version/hcomm_version.h") // asc-comm 版本号：9.3 起 MakeMultiChannelHandle 等改为头内联垫片
#include "version/hcomm_version.h"
#endif

#if __has_include("aclnnop/aclnn_bandwidth_test.h")
#include "aclnnop/aclnn_bandwidth_test.h" // 已安装的算子包头（build.sh --run_example 路径）
#elif __has_include("aclnn_bandwidth_test.h")
#include "aclnn_bandwidth_test.h" // 源码路径：-I <repo>/mc2/tools/bandwidth_test/op_api -I <repo>/mc2/common/utils
#else
#error "aclnn_bandwidth_test.h not found. 请先编译安装 bandwidth_test 算子包，或通过 run_multi_host.sh 编译。"
#endif

// HcclGetCommName：部分 CANN 版本头文件未导出该声明（符号存在于 libhccl.so），与
// HcclCommInitRootInfo/HcclCommInitClusterInfo 一致，运行时 dlsym 解析函数指针后调用，
// 不以 extern 声明替代官方头文件。签名取自 HCCL 官方文档：
// HcclResult HcclGetCommName(HcclComm comm, char* commName)。
using HcclGetCommNameFn = HcclResult (*)(HcclComm, char*);

// HcclCommInitClusterInfo 的函数指针类型（该 API 在部分头文件中带 HCOMM_WEAK_SYMBOL
// 弱符号声明，直接链接可能在符号未导出时静默解析为 0，运行时 dlsym 探测后再调用更稳）。
// 签名取自 hccl_comm.h：HcclResult HcclCommInitClusterInfo(const char* clusterInfo,
// uint32_t rank, HcclComm* comm)，clusterInfo 为 HCCL rank table json 文件路径。
// torch_npu 实际走的是带 HcclCommConfig 的 Config 变体（HcclCommInitClusterInfoConfig），
// 它能拿到 hcclWorldRankID 等配置；这里两种都探测，优先 Config 变体。
using HcclCommInitClusterInfoFn = HcclResult (*)(const char*, uint32_t, HcclComm*);
using HcclCommInitClusterInfoConfigFn = HcclResult (*)(const char*, uint32_t, HcclCommConfig*, HcclComm*);
// 旧版 rootInfo 建域入口（无 HcclCommConfig）；torch_npu 未设置 RANK_TABLE_FILE 时走这条。
// 部分 CANN 版本上 HcclCommInitRootInfoConfig 在跨机场景会因 config 处理差异失败，
// 这里保留函数指针用于失败后回退。签名取自 hccl_comm.h。
using HcclCommInitRootInfoFn = HcclResult (*)(uint32_t, const HcclRootInfo*, uint32_t, HcclComm*);

// 普通模式 context：Mc2Context::GetMc2ContextTensor 由已安装算子包的 opapi 库导出
// （libopapi_transformer.so / libcust_opapi.so），链接期解析符号。不 include
// mc2/common/op_api/mc2_context.h——该头会拉入算子包内部 log/opdev 开发头（普通 CANN
// 环境缺 log/log.h 等），故此处本地声明原型，签名必须与 mc2_context.h 保持一致。
namespace Mc2Aclnn {
class Mc2Context {
public:
    static aclnnStatus GetMc2ContextTensor(const char* groupEp, const char* opName, uint64_t& hcclBuffSize,
                                           aclTensor*& mc2Context, CommProtocol protocol, uint32_t* rankSizePerServer);
};
} // namespace Mc2Aclnn

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf(message, ##__VA_ARGS__); \
        fflush(stdout); \
    } while (0)

// 配置与常量

constexpr uint32_t HCOM_NAME_LEN = 128;
constexpr uint32_t STREAM_SYNC_TIMEOUT_MS = 600000; // 10 min，防 hang
constexpr int32_t DTYPE_SIZE_FP16 = 2;
constexpr size_t STAT_TAIL_COUNT = 50;     // 带宽统计只取每 rank 最后 N 次迭代（对齐 Python tail(50)）
constexpr int32_t GRAPH_WARMUP_REPLAY = 2; // aclgraph 模式：图重放预热次数（首次重放含加载开销）
constexpr int32_t GRAPH_TIMED_REPLAY = 5; // aclgraph 模式：计时重放次数（每次重放含 loop 个算子调用）
// urma hidden 约束（与算子 BandwidthTestTiling::URMA_HIDDEN_ALIGN / URMA_MAX_HIDDEN 保持同步，
// 见 op_kernel/bandwidth_test_tiling.h，tiling 侧按同值校验）
constexpr int32_t URMA_HIDDEN_ALIGN = 16;  // data_size 须为 16 的倍数
constexpr int32_t URMA_MAX_HIDDEN = 32768; // data_size 上界（开区间）

struct TestConfig {
    int bs;
    int dataSize; // H 维度（元素个数）
    int maxBs;
};

// 多组配置（2KB ~ 128MB，BS 和 H 交替翻倍）
static const std::vector<TestConfig> kDefaultConfigs = {
    {1, 1024, 1},        // 2KB
    {2, 1024, 2},        // 4KB
    {2, 2048, 2},        // 8KB
    {4, 2048, 4},        // 16KB
    {4, 4096, 4},        // 32KB
    {8, 4096, 8},        // 64KB
    {16, 4096, 16},      // 128KB
    {32, 4096, 32},      // 256KB
    {32, 8192, 32},      // 512KB
    {64, 8192, 64},      // 1MB
    {128, 8192, 128},    // 2MB
    {256, 8192, 256},    // 4MB
    {256, 16384, 256},   // 8MB
    {512, 16384, 512},   // 16MB
    {1024, 16384, 1024}, // 32MB
    {2048, 16384, 2048}, // 64MB
    {4096, 16384, 4096}, // 128MB
};

struct GlobalArgs {
    int rankNum = 8; // 通信域 world size = server_num * rank_per_dev（ParseArgs 中计算）
    int mode = 1; // 0: 精度模式；1: 业务发送模式（发送+通知+等待）；2: 裸写打流；5: RTT时延（DataCopy->MTE3 /
                  // WriteNbi->Drain）
    std::string dtype = "fp16"; // fp16 / bf16
    std::string commAlg = "mte";
    int64_t aivNum = -1;              // <=0 表示使用平台全核
    int64_t batchTokens = 0;          // urma 单批 WQE 数，0 表示自动选择；mte 须为 0
    int64_t drainThreshold = 8192;    // urma 单通道累计在途 WQE 上限
    bool sharedJetty = false;         // 共享 Jetty kernel（仅 comm_alg=urma）
    int64_t sharedJettyNum = 1;       // 共享 Jetty 数量（也是发送核数），[1, 56]；mode 4 固定 ws-1
    int64_t sharedJettyCommLevel = 0; // 共享 Jetty 建链：0=域内UB_CTP/域间UB_RTP，1=全UB_CTP，2=全UB_RTP
    int64_t peersPerJetty = 0;        // mode 3 每个 Jetty 的远端数，0=全部远端；其他模式须为 0
    int loop = 100;
    int warmup = 5;
    int graphMode = 0;       // 1: aclgraph 图捕获/重放模式（仅 perf 模式）
    int cyclesPerUs = 1000;  // mode=5: GetSystemCycle 的 cycle->us 换算
    bool multiConfig = true; // true: 内置 17 组配置；false: 单配置
    bool check = true;       // mode=0 做 golden 对比；mode=2/3/4 共享 Jetty 做流控远端集合校验
    int bs = 2;
    int dataSize = 8192;
    int maxBs = -1;         // -1 表示等于 bs
    int hcclBuffsizeMb = 0; // >0: 覆盖自动计算的 HCCL_BUFFSIZE(MB)；0: 按 Python 公式自动
    // 部署参数（每机每卡一个进程，由 run_multi_host.sh 或手动逐进程启动）
    int serverNum = -1;                 // 机器数（必填 >0，本工具唯一部署形态）
    int serverIndex = -1;               // 当前机器编号 [0, server_num)
    int rankPerDev = 8;                 // 每机卡数
    int localDev = -1;                  // 本进程绑定的设备号 [0, rank_per_dev)，必填
    std::string masterIp = "127.0.0.1"; // rank0 所在机器 IP
    int masterPort = 50001;             // TCP 端口（对齐 Python init_method tcp://master:50001）
    // 多机 MTE/超节点支持：按 torch_npu 的姿势建域（cluster info 文件 → HcclCommInitClusterInfo）
    std::string clusterFile; // 非空：HCCL rank table json 文件路径（两机各放一份同内容文件，路径只需本机可读）
};

static int32_t DtypeSize(const std::string& dtype)
{
    (void)dtype;
    return DTYPE_SIZE_FP16; // 仅支持 fp16/bf16，均为 2 字节（OpDef 注册与 ParseArgs 已限定）
}

static aclDataType AclDtype(const std::string& dtype)
{
    if (dtype == "bf16") {
        return ACL_BF16;
    }
    return ACL_FLOAT16;
}

// 确定性随机数（各 rank 进程内独立生成但结果一致）

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed)
        : s(seed * 6364136223846793005ULL + 1442695040888963407ULL)
    {}
    // [0, 1) 均匀分布
    double NextDouble()
    {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>((s >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
    }
    // [0, n) 均匀分布
    uint32_t NextBelow(uint32_t n)
    {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>((s >> 33) % n);
    }
};

static constexpr uint64_t RANDOM_SEED = 90; // 固定随机种子

// float -> fp16 位模式（round-to-nearest 简化实现，带宽测试数据远离边界，golden 使用同一转换保证 bit 级一致）
static uint16_t FloatToFp16Bits(float f)
{
    uint32_t x = 0;
    errno_t memRet = memcpy_s(&x, sizeof(x), &f, sizeof(f));
    if (memRet != EOK) { // 等长拷贝实际不会失败，仅按安全函数规范检查返回值；失败返回 +0 位模式
        return 0;
    }
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x & 0x7FFFFFU) >> 13;
    if (((x >> 23) & 0xFF) == 0xFF) { // inf / nan
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

static uint16_t FloatToBf16Bits(float f)
{
    uint32_t x = 0;
    errno_t memRet = memcpy_s(&x, sizeof(x), &f, sizeof(f));
    if (memRet != EOK) { // 等长拷贝实际不会失败，仅按安全函数规范检查返回值；失败返回 +0 位模式
        return 0;
    }
    return static_cast<uint16_t>(x >> 16);
}

// 生成 rank r 的输入 x（元素均匀分布于 [-1, 1)），按 dtype 转成位模式存入 outBits
static void GenXForRank(int rank, int64_t bs, int64_t h, const std::string& dtype, std::vector<uint16_t>& outBits)
{
    int32_t elemBytes = DtypeSize(dtype);
    int64_t elemCnt = bs * h;
    outBits.assign(static_cast<size_t>(elemCnt * elemBytes / 2), 0); // 按 2 字节粒度存储
    Lcg rng(RANDOM_SEED + static_cast<uint64_t>(rank) * 1000003ULL);
    for (int64_t i = 0; i < elemCnt; i++) {
        float v = static_cast<float>(-1.0 + 2.0 * rng.NextDouble());
        outBits[i] = (dtype == "bf16") ? FloatToBf16Bits(v) : FloatToFp16Bits(v);
    }
}

// 生成 rank r 的 dst_rank_id：各 rank 均衡分配 + LCG Fisher-Yates 打乱
static void GenDstRankIdsForRank(int rank, int64_t bs, int32_t ws, std::vector<int32_t>& outIds)
{
    std::vector<int32_t> targets;
    targets.reserve(static_cast<size_t>(bs));
    int64_t base = bs / ws;
    int64_t rem = bs % ws;
    for (int32_t r = 0; r < ws; r++) {
        int64_t cnt = base + ((r < rem) ? 1 : 0);
        for (int64_t k = 0; k < cnt; k++) {
            targets.push_back(r);
        }
    }
    Lcg rng(RANDOM_SEED + 7919ULL + static_cast<uint64_t>(rank) * 1000003ULL);
    for (int64_t i = bs - 1; i > 0; i--) {
        int64_t j = rng.NextBelow(static_cast<uint32_t>(i + 1));
        std::swap(targets[static_cast<size_t>(i)], targets[static_cast<size_t>(j)]);
    }
    outIds = targets;
}

// HCCL_BUFFSIZE 计算

static int CalHcclBuffSizeMb(int64_t testBs, int64_t h, int32_t ws)
{
    // 窗口布局：1MiB状态区 + 双缓冲数据区（每半区含一个max_bs中转块 + world_size个接收块），
    // required = 1MB + 2*(ws+1)*bs*align512(h*2)
    constexpr int64_t winAddrAlign = 512;
    constexpr int64_t mb = 1024 * 1024;

    int64_t rowBytes = (h * 2 + winAddrAlign - 1) / winAddrAlign * winAddrAlign;
    int64_t rankBytes = testBs * rowBytes;
    int64_t required = mb + 2 * (static_cast<int64_t>(ws) + 1) * rankBytes;

    // A5实际窗口为HCCL_BUFFSIZE的2倍，留出余量
    constexpr int64_t halfMb = 2 * mb;
    constexpr int64_t hcclBuffSizeMarginMb = 5; // 在计算需求之上额外预留的 HCCL_BUFFSIZE 余量（MB）
    return static_cast<int>((required + halfMb - 1) / halfMb) + hcclBuffSizeMarginMb;
}

// 结果结构（需在 TcpExchanger 之前定义）

struct RankResult {
    int ret = 0;           // 0 表示该 rank 全部成功
    bool checkPass = true; // mode=0 golden 对比结果
    bool checkDone = false; // mode=0 golden 对比是否实际执行过（--check=0 时保持 false，最终汇总据此区分 PASS/SKIPPED）
    // 每个 config 一组每迭代耗时（ms），与 configs 下标一一对应
    std::vector<std::vector<double>> iterMsPerConfig;
    // mode=5: 每个 config 一组每迭代 RTT（us，kernel 内 cycle 换算），与 configs 下标一一对应
    std::vector<std::vector<double>> iterRttUsPerConfig;
};

// barrier 抽象

// rank 进程间同步原语（当前唯一实现为 TcpExchanger 的星型 TCP barrier），供 RunConfigOneRank 使用
// 多态接口：显式禁止拷贝，防止派生资源类被浅拷贝后误用
struct IBarrier {
    IBarrier() = default;
    IBarrier(const IBarrier&) = delete;
    IBarrier& operator=(const IBarrier&) = delete;
    virtual ~IBarrier() = default;
    // 返回 false 表示超时/异常（可能有 rank 已失败退出），调用方应一并退出
    virtual bool Wait() = 0;
};

// 多机模式：基于 TCP 的 rootInfo 交换 / barrier / 计时数据收集

// 拓扑：所有 rank 进程与 rank0 建立 TCP 连接（rank0 在 master_ip:port 监听）。
class TcpExchanger : public IBarrier {
public:
    TcpExchanger(int32_t myRank, int32_t worldSize, const std::string& ip, uint16_t port)
        : myRank_(myRank),
          worldSize_(worldSize),
          ip_(ip),
          port_(port)
    {}

    ~TcpExchanger() override
    {
        Close();
    }

    TcpExchanger(const TcpExchanger&) = delete;
    TcpExchanger& operator=(const TcpExchanger&) = delete;

    // rank0 监听并 accept 其余 worldSize-1 个进程；其余 rank 连接 rank0 并上报自己的 rank。
    // 连接建立顺序任意；成功返回即代表全组进程已就绪（隐含一次同步点）。
    bool ConnectPeers()
    {
        if (myRank_ == 0) {
            int32_t listenSock = socket(AF_INET, SOCK_STREAM, 0);
            if (listenSock < 0) {
                LOG_PRINT("[ERROR] rank 0 create listen socket failed\n");
                return false;
            }
            int32_t opt = 1;
            (void)setsockopt(listenSock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
            struct sockaddr_in addr = {};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port_);
            if (inet_pton(AF_INET, ip_.c_str(), &addr.sin_addr) != 1) {
                LOG_PRINT("[ERROR] invalid master ip: %s\n", ip_.c_str());
                close(listenSock);
                return false;
            }
            if (bind(listenSock, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0 ||
                listen(listenSock, worldSize_) < 0) {
                LOG_PRINT("[ERROR] rank 0 listen on %s:%d failed\n", ip_.c_str(), port_);
                close(listenSock);
                return false;
            }
            socks_.assign(static_cast<size_t>(worldSize_ - 1), -1);
            for (int32_t i = 0; i < worldSize_ - 1; i++) {
                int32_t s = accept(listenSock, nullptr, nullptr);
                if (s < 0) {
                    LOG_PRINT("[ERROR] rank 0 accept failed\n");
                    close(listenSock);
                    return false;
                }
                SetSockTimeout(s);
                int32_t peerRank = -1;
                if (!RecvAll(s, &peerRank, sizeof(peerRank)) || peerRank <= 0 || peerRank >= worldSize_ ||
                    socks_[static_cast<size_t>(peerRank - 1)] != -1) {
                    LOG_PRINT("[ERROR] rank 0 got invalid peer rank: %d\n", peerRank);
                    close(s);
                    close(listenSock);
                    return false;
                }
                socks_[static_cast<size_t>(peerRank - 1)] = s;
            }
            close(listenSock);
            return true;
        }

        socks_.assign(1, -1);
        int32_t s = socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) {
            return false;
        }
        struct sockaddr_in addr = {};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port_);
        if (inet_pton(AF_INET, ip_.c_str(), &addr.sin_addr) != 1) {
            LOG_PRINT("[ERROR] invalid master ip: %s\n", ip_.c_str());
            close(s);
            return false;
        }
        bool connected = false;
        for (int32_t retry = 0; retry < 300; retry++) { // 30s 内重试连接
            if (connect(s, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
                connected = true;
                break;
            }
            usleep(100000);
        }
        if (!connected) {
            LOG_PRINT("[ERROR] rank %d connect to master %s:%d failed (30s retry exhausted)\n", myRank_, ip_.c_str(),
                      port_);
            LOG_PRINT("[ERROR] master_ip 必须是两台机器/容器都能访问的内网 IP；NAT/公网 IP 在容器内通常不可达。"
                      "可用 BANDWIDTH_TEST_MASTER_IP=<rank0内网IP> 指定可达的内网 IP，"
                      "并确认两机同时启动、端口未被占用。\n");
            close(s);
            return false;
        }
        SetSockTimeout(s);
        if (!SendAll(s, &myRank_, sizeof(myRank_))) {
            LOG_PRINT("[ERROR] rank %d report rank id failed\n", myRank_);
            close(s);
            return false;
        }
        socks_[0] = s;
        return true;
    }

    // rank0 生成 HcclRootInfo 并广播；其余 rank 接收
    bool ExchangeRootInfo(HcclRootInfo& rootInfo)
    {
        if (myRank_ == 0) {
            if (HcclGetRootInfo(&rootInfo) != HCCL_SUCCESS) {
                LOG_PRINT("[ERROR] HcclGetRootInfo failed\n");
                return false;
            }
            for (int32_t r = 1; r < worldSize_; r++) {
                if (!SendAll(socks_[static_cast<size_t>(r - 1)], &rootInfo, sizeof(rootInfo))) {
                    return false;
                }
            }
            return true;
        }
        return RecvAll(socks_[0], &rootInfo, sizeof(rootInfo));
    }

    // 星型 TCP barrier：其余 rank 发 flag 给 rank0，rank0 收齐后广播放行
    bool Wait() override
    {
        int32_t flag = 1;
        if (myRank_ == 0) {
            for (int32_t r = 1; r < worldSize_; r++) {
                int32_t recvFlag = 0;
                if (!RecvAll(socks_[static_cast<size_t>(r - 1)], &recvFlag, sizeof(recvFlag))) {
                    return false;
                }
            }
            for (int32_t r = 1; r < worldSize_; r++) {
                if (!SendAll(socks_[static_cast<size_t>(r - 1)], &flag, sizeof(flag))) {
                    return false;
                }
            }
            return true;
        }
        if (!SendAll(socks_[0], &flag, sizeof(flag))) {
            return false;
        }
        int32_t recvFlag = 0;
        return RecvAll(socks_[0], &recvFlag, sizeof(recvFlag));
    }

    // 性能模式下把各 rank 的逐迭代耗时收集到 rank0（其余 rank 只发送）。
    // all 仅在 rank0 进程有效，调用前需 resize(worldSize)。
    // 泛化为按成员指针收集（iterMsPerConfig / iterRttUsPerConfig 共用）。
    // maxPerConfig 为对端样本数上界（本地参数推导：eager 每配置最多 loop 条，graph 最多 GRAPH_TIMED_REPLAY
    // 条）：对端声明的 cnt 完全来自 socket，超界即判通信异常，不按对端长度直接 resize/recv，
    // 防止异常 cnt 触发巨额分配或长阻塞。
    bool GatherVec2D(const std::vector<std::vector<double>>& mine, std::vector<std::vector<double>> RankResult::*field,
                     uint32_t maxPerConfig, std::vector<RankResult>& all)
    {
        size_t cfgNum = mine.size();
        if (myRank_ != 0) {
            for (size_t c = 0; c < cfgNum; c++) {
                uint32_t cnt = static_cast<uint32_t>(mine[c].size());
                if (!SendAll(socks_[0], &cnt, sizeof(cnt))) {
                    return false;
                }
                if (cnt > 0 && !SendAll(socks_[0], mine[c].data(), cnt * sizeof(double))) {
                    return false;
                }
            }
            return true;
        }
        all[0].*field = mine;
        for (int32_t r = 1; r < worldSize_; r++) {
            for (size_t c = 0; c < cfgNum; c++) {
                uint32_t cnt = 0;
                if (!RecvAll(socks_[static_cast<size_t>(r - 1)], &cnt, sizeof(cnt))) {
                    return false;
                }
                CHECK_RET(cnt <= maxPerConfig,
                          LOG_PRINT("[ERROR] rank %d got an implausible sample count %u from rank %d (max %u)\n",
                                    myRank_, cnt, r, maxPerConfig);
                          return false);
                (all[static_cast<size_t>(r)].*field)[c].resize(cnt);
                if (cnt > 0 && !RecvAll(socks_[static_cast<size_t>(r - 1)],
                                        (all[static_cast<size_t>(r)].*field)[c].data(), cnt * sizeof(double))) {
                    return false;
                }
            }
        }
        return true;
    }

    bool GatherTimings(const std::vector<std::vector<double>>& mine, uint32_t maxPerConfig,
                       std::vector<RankResult>& all)
    {
        return GatherVec2D(mine, &RankResult::iterMsPerConfig, maxPerConfig, all);
    }

    bool GatherRttTimings(const std::vector<std::vector<double>>& mine, uint32_t maxPerConfig,
                          std::vector<RankResult>& all)
    {
        return GatherVec2D(mine, &RankResult::iterRttUsPerConfig, maxPerConfig, all);
    }

    void Close()
    {
        for (auto s : socks_) {
            if (s >= 0) {
                close(s);
            }
        }
        socks_.clear();
    }

private:
    static bool SendAll(int32_t s, const void* buf, size_t len)
    {
        size_t sent = 0;
        const auto* p = static_cast<const char*>(buf);
        while (sent < len) {
            ssize_t n = send(s, p + sent, len - sent, 0);
            if (n <= 0) {
                return false;
            }
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    static bool RecvAll(int32_t s, void* buf, size_t len)
    {
        size_t received = 0;
        auto* p = static_cast<char*>(buf);
        while (received < len) {
            ssize_t n = recv(s, p + received, len - received, 0);
            if (n <= 0) {
                return false;
            }
            received += static_cast<size_t>(n);
        }
        return true;
    }

    static void SetSockTimeout(int32_t s)
    {
        struct timeval tv = {};
        tv.tv_sec = 300; // 5min，防止对端异常时永久挂起
        tv.tv_usec = 0;
        (void)setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }

    int32_t myRank_;
    int32_t worldSize_;
    std::string ip_;
    uint16_t port_;
    std::vector<int32_t> socks_; // rank0: 下标按对端 rank-1；其余: socks_[0] 为到 rank0 的连接
};

// aclTensor 构造辅助（对齐仓库 examples 惯例）

static int CreateAclTensor(const void* hostData, const std::vector<int64_t>& shape, aclDataType dataType,
                           size_t sizeBytes, void** deviceAddr, aclTensor** tensor)
{
    auto ret = aclrtMalloc(deviceAddr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] aclrtMalloc failed. ret: %d\n", ret); return ret);
    if (hostData != nullptr) {
        ret = aclrtMemcpy(*deviceAddr, sizeBytes, hostData, sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] aclrtMemcpy H2D failed. ret: %d\n", ret);
                  aclrtFree(*deviceAddr); *deviceAddr = nullptr; return ret);
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i) + 1] * strides[static_cast<size_t>(i) + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("[ERROR] aclCreateTensor failed.\n"); aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return -1);
    return 0;
}

static void DestroyAclTensor(aclTensor*& tensor, void*& deviceAddr)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
        tensor = nullptr;
    }
    if (deviceAddr != nullptr) {
        aclrtFree(deviceAddr);
        deviceAddr = nullptr;
    }
}

// golden 生成与对比

// 生成 rank 的 golden 输出。输入按 bs 行生成（与 device 输入完全一致）；y 容量为 maxBs*ws 行、
// 全零初始化（对齐 Python new_zeros），前 offset 字节填充实际收到的数据。
// 注意 bs 与 maxBs 可以不同，golden 遍历的是 bs 行输入；goldenY 以 2 字节粒度存储。
// 返回 0 成功；-1 失败（memcpy_s 剩余容量不足等异常，正常配置下不会发生）。
static int GenGoldenData(int32_t myRank, int32_t ws, int64_t bs, int64_t maxBs, int64_t h, const std::string& dtype,
                         std::vector<uint16_t>& goldenY, std::vector<int32_t>& goldenReceiveCnt)
{
    int32_t elemBytes = DtypeSize(dtype);
    int64_t rowBytes = h * elemBytes;
    goldenY.assign(static_cast<size_t>(maxBs * ws * rowBytes / 2), 0);
    goldenReceiveCnt.assign(static_cast<size_t>(ws), 0);

    int64_t offset = 0; // goldenY 的字节游标
    for (int32_t srcRank = 0; srcRank < ws; srcRank++) {
        std::vector<uint16_t> xBits;
        std::vector<int32_t> dstIds;
        GenXForRank(srcRank, bs, h, dtype, xBits);
        GenDstRankIdsForRank(srcRank, bs, ws, dstIds);
        int32_t cnt = 0; // receive_cnt[src] = 从该 rank 收到的 token 数（与拷贝同一遍扫描）
        for (int64_t t = 0; t < bs; t++) {
            if (dstIds[static_cast<size_t>(t)] % ws == myRank) {
                // destMax 为目标地址起的剩余容量（goldenY 总字节 - offset），SEC-4.2
                errno_t memRet = memcpy_s(goldenY.data() + offset / 2,
                                          goldenY.size() * sizeof(uint16_t) - static_cast<size_t>(offset),
                                          xBits.data() + t * rowBytes / 2, static_cast<size_t>(rowBytes));
                CHECK_RET(memRet == EOK, LOG_PRINT("[ERROR] rank %d golden memcpy_s failed. ret: %d\n", myRank, memRet);
                          return -1);
                offset += rowBytes;
                cnt++;
            }
        }
        goldenReceiveCnt[static_cast<size_t>(srcRank)] = cnt;
    }
    return 0;
}

// bit 级对比 NPU 输出与 golden，失败时打印首个不匹配位置
static bool CompareGolden(const void* npuY, const void* goldenY, size_t yBytes, const int32_t* npuCnt,
                          const int32_t* goldenCnt, int32_t ws, std::string& msg)
{
    const auto* y1 = static_cast<const uint8_t*>(npuY);
    const auto* y2 = static_cast<const uint8_t*>(goldenY);
    for (size_t i = 0; i < yBytes; i++) {
        if (y1[i] != y2[i]) {
            msg = "y mismatch at byte " + std::to_string(i);
            return false;
        }
    }
    for (int32_t i = 0; i < ws; i++) {
        if (npuCnt[i] != goldenCnt[i]) {
            msg = "receive_cnt mismatch at [" + std::to_string(i) + "]: npu=" + std::to_string(npuCnt[i]) +
                  " golden=" + std::to_string(goldenCnt[i]);
            return false;
        }
    }
    return true;
}

// 单个 rank 的执行环境

struct RankEnv {
    int32_t rank = 0;
    HcclComm hcclComm = nullptr;
    aclrtStream stream = nullptr;
    aclrtContext context = nullptr;
    char hcomName[HCOM_NAME_LEN] = {0};
    aclTensor* contextTensor = nullptr; // 调用方自建通信 context（新 aclnn 签名第一个输入）
    void* contextDev = nullptr;         // 共享 Jetty context 的 device 缓冲
    void* sjWin = nullptr;              // 共享 Jetty 自建注册 Win
    uint64_t cclBufferSize = 0;         // context 注册的通信窗口大小（字节）
    bool sharedJetty = false;
    int64_t sharedJettyNum = 1;
    int64_t peersPerJetty = 0;
    bool ok = false; // 初始化成功标志
};

// 调用方自建 context（新 aclnn 签名要求）

// HCCL fwk / asc-comm Host API：运行期 dlopen + dlsym（与仓库 hccl_common.h 的加载库一致）
using _HcclRankGraphGetLinksFn = HcclResult (*)(HcclComm, uint32_t, uint32_t, uint32_t, CommLink**, uint32_t*);
using _HcclRankGraphGetLayersFn = HcclResult (*)(HcclComm, uint32_t**, uint32_t*);
using _HcclRankGraphGetRanksByLayerFn = HcclResult (*)(HcclComm, uint32_t, uint32_t**, uint32_t*);
using _HcclEngineCtxCreateFn = HcclResult (*)(HcclComm, const char*, CommEngine, uint64_t, void**);
using _HcclEngineCtxCopyFn = HcclResult (*)(HcclComm, CommEngine, const char*, void*, uint64_t, uint64_t);
using _HcclCommMemRegFn = HcclResult (*)(HcclComm, const char*, const CommMem*, HcclMemHandle*);
using _HcclChannelGetRemoteMemsFn = HcclResult (*)(HcclComm, ChannelHandle, uint32_t*, CommMem**, char***);
using _HcclChannelDescInitFn = HcclResult (*)(HcclChannelDesc*, uint32_t);
using _HcclChannelConfigCreateFn = HcclResult (*)(HcclChannelConfig*);
using _HcclChannelConfigDestroyFn = HcclResult (*)(HcclChannelConfig);
using _HcclChannelConfigSetIntFn = HcclResult (*)(HcclChannelConfig, HcclChannelConfigType, uint32_t);
using _HcclChannelConfigSetStrFn = HcclResult (*)(HcclChannelConfig, HcclChannelConfigType, const char*);
using _HcclChannelAcquireWithConfigFn = HcclResult (*)(HcclComm, CommEngine, const HcclChannelDesc*, uint32_t,
                                                       HcclChannelConfig, ChannelHandle*);
using _MakeMultiChannelHandleFn = HcclResult (*)(HcclComm, const char*, const HcclChannelDesc*, uint32_t,
                                                 MultiChannelHandle*);

// 候选库句柄池上限
constexpr size_t SJ_LIB_POOL_MAX = 16;

// 共享 Jetty host API 表：14 个运行期 dlsym 解析出的函数指针与候选库句柄池收敛为单一对象，
// 不用文件作用域可变全局变量承载加载状态（避免隐式全局状态与非线程安全的惰性初始化竞争）
struct SjApiTable {
    _HcclRankGraphGetLinksFn rankGraphGetLinks = nullptr;
    _HcclRankGraphGetLayersFn rankGraphGetLayers = nullptr;
    _HcclRankGraphGetRanksByLayerFn rankGraphGetRanksByLayer = nullptr;
    _HcclEngineCtxCreateFn engineCtxCreate = nullptr;
    _HcclEngineCtxCopyFn engineCtxCopy = nullptr;
    _HcclCommMemRegFn commMemReg = nullptr;
    _HcclChannelGetRemoteMemsFn channelGetRemoteMems = nullptr;
    _HcclChannelDescInitFn channelDescInit = nullptr;
    _HcclChannelConfigCreateFn channelConfigCreate = nullptr;
    _HcclChannelConfigDestroyFn channelConfigDestroy = nullptr;
    _HcclChannelConfigSetIntFn channelConfigSetInt = nullptr;
    _HcclChannelConfigSetStrFn channelConfigSetStr = nullptr;
    _HcclChannelAcquireWithConfigFn channelAcquireWithConfig = nullptr;
    _MakeMultiChannelHandleFn makeMultiChannelHandle = nullptr;
    std::vector<void*> libs; // dlopen 成功的候选库句柄（去重）
    bool ok = false;         // 全部必需符号解析成功
};

// 候选库：共享 Jetty 的 host API 在不同 CANN 包中分布不同
// （libhccl_fwk / libhcomm 可能分立或合并，符号归属无规律），逐符号全量搜索
static void OpenSjLib(SjApiTable& api, const char* path)
{
    if (path == nullptr || path[0] == '\0' || api.libs.size() >= SJ_LIB_POOL_MAX) {
        return;
    }
    void* h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (h == nullptr) {
        // 文件存在却 dlopen 失败（通常是依赖缺失），打印原因；裸名/不存在的路径静默跳过
        if (access(path, F_OK) == 0) {
            const char* err = dlerror();
            LOG_PRINT("[WARN] dlopen %s failed: %s\n", path, err != nullptr ? err : "unknown");
        }
        return;
    }
    for (void* loaded : api.libs) {
        if (loaded == h) {
            return; // 同一文件重复打开时 dlopen 返回相同句柄
        }
    }
    api.libs.push_back(h);
    LOG_PRINT("[INFO] shared-jetty api lib loaded: %s\n", path);
}

static void OpenSjLibs(SjApiTable& api)
{
    static const char* kNames[] = {"libhccl_fwk.so", "libhccl.so", "libhcomm.so", "libasccl.so", nullptr};
    static const char* kDirs[] = {"/lib64/",
                                  "/aarch64-linux/asc/lib64/",
                                  "/x86_64-linux/asc/lib64/",
                                  "/aarch64-linux/lib64/",
                                  "/x86_64-linux/lib64/",
                                  nullptr};
    // 用户显式指定的库优先：BANDWIDTH_TEST_SJ_LIB=/abs/path/libxxx.so
    OpenSjLib(api, getenv("BANDWIDTH_TEST_SJ_LIB"));
    for (int i = 0; kNames[i] != nullptr; i++) {
        OpenSjLib(api, kNames[i]);
    }
    const char* home = getenv("ASCEND_HOME_PATH");
    if (home != nullptr) {
        for (int d = 0; kDirs[d] != nullptr; d++) {
            for (int l = 0; kNames[l] != nullptr; l++) {
                std::string p = std::string(home) + kDirs[d] + kNames[l];
                OpenSjLib(api, p.c_str());
            }
        }
    }
}

// 逐符号搜索：先全局作用域（启动加载 + RTLD_GLOBAL 打开的库），再逐个候选句柄
// verbose=false：调用方自带回退路径（如 9.3 头内联垫片）时，不在 dlsym 失败处打印误导性报错
template <typename T>
static bool DlSymAny(const SjApiTable& api, const char* name, T& out, bool verbose = true)
{
    void* sym = dlsym(RTLD_DEFAULT, name);
    if (sym == nullptr) {
        for (void* lib : api.libs) {
            sym = dlsym(lib, name);
            if (sym != nullptr) {
                break;
            }
        }
    }
    if (sym == nullptr) {
        if (verbose) {
            LOG_PRINT("[ERROR] dlsym %s failed (searched global scope + %d candidate libs)\n", name,
                      static_cast<int>(api.libs.size()));
        }
        return false;
    }
    out = reinterpret_cast<T>(sym);
    return true;
}

// 解析共享 Jetty 建链所需的全部 host API；任一符号缺失时 ok=false 并打印定位提示
static SjApiTable LoadSjApiTable()
{
    SjApiTable api;
    OpenSjLibs(api);
    if (api.libs.empty()) {
        LOG_PRINT("[ERROR] no shared-jetty host api lib could be dlopen'd\n");
        return api;
    }

    int missing = 0;
    missing += DlSymAny(api, "HcclRankGraphGetLinks", api.rankGraphGetLinks) ? 0 : 1;
    missing += DlSymAny(api, "HcclRankGraphGetLayers", api.rankGraphGetLayers) ? 0 : 1;
    missing += DlSymAny(api, "HcclRankGraphGetRanksByLayer", api.rankGraphGetRanksByLayer) ? 0 : 1;
    missing += DlSymAny(api, "HcclEngineCtxCreate", api.engineCtxCreate) ? 0 : 1;
    missing += DlSymAny(api, "HcclEngineCtxCopy", api.engineCtxCopy) ? 0 : 1;
    missing += DlSymAny(api, "HcclCommMemReg", api.commMemReg) ? 0 : 1;
    missing += DlSymAny(api, "HcclChannelGetRemoteMems", api.channelGetRemoteMems) ? 0 : 1;
    if (!DlSymAny(api, "HcclChannelDescInit", api.channelDescInit, false)) {
        // CANN 9.3 起 HcclChannelDescInit 是头文件 static inline（零填充循环，无外部符号引用），
        // 不再导出动态符号；编译头 >= 9.3 时直接取内联实现地址，与导出版行为一致。
#if defined(HCOMM_VERSION_NUM) && (HCOMM_VERSION_NUM >= 90300000)
        api.channelDescInit = &HcclChannelDescInit;
        LOG_PRINT("[INFO] HcclChannelDescInit resolved to header inline shim\n");
#else
        LOG_PRINT("[ERROR] dlsym HcclChannelDescInit failed (searched global scope + %d candidate libs)\n",
                  static_cast<int>(api.libs.size()));
        ++missing;
#endif
    }
    missing += DlSymAny(api, "HcclChannelConfigCreate", api.channelConfigCreate) ? 0 : 1;
    missing += DlSymAny(api, "HcclChannelConfigDestroy", api.channelConfigDestroy) ? 0 : 1;
    missing += DlSymAny(api, "HcclChannelConfigSetInt", api.channelConfigSetInt) ? 0 : 1;
    missing += DlSymAny(api, "HcclChannelConfigSetStr", api.channelConfigSetStr) ? 0 : 1;
    missing += DlSymAny(api, "HcclChannelAcquireWithConfig", api.channelAcquireWithConfig) ? 0 : 1;
    if (!DlSymAny(api, "MakeMultiChannelHandle", api.makeMultiChannelHandle, false)) {
        // CANN 9.3 起 MakeMultiChannelHandle 废弃为头文件 static inline 垫片（ASC_DEPRECATED 指向
        // 新 API），动态库不再导出旧符号。回退顺序：
        // 1) dlsym 新符号 asccomm_make_multi_channel_handle（若以原名/extern "C" 导出）
        // 2) 编译头 >= 9.3 时取内联垫片地址：垫片体内对新 API 的调用改走链接期符号解析
        // （新符号若为 C++ mangle 名，dlsym 原名查不到，但链接器能解析）。
        // 垫片引用的符号需可链——run_multi_host.sh 已按存在性链接 -lhcomm，
        // 与 torch extension（elastic_buffer.py）直调该 API 的链接方式一致；
        // 链接失败会在编译期明确报 undefined reference，不会静默。
        if (DlSymAny(api, "asccomm_make_multi_channel_handle", api.makeMultiChannelHandle, false)) {
            LOG_PRINT("[INFO] MakeMultiChannelHandle resolved to asccomm_make_multi_channel_handle\n");
        } else {
#if defined(HCOMM_VERSION_NUM) && (HCOMM_VERSION_NUM >= 90300000)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations" // 有意取废弃垫片地址：9.3 上这是获取该 API 的唯一途径
            api.makeMultiChannelHandle = static_cast<_MakeMultiChannelHandleFn>(&MakeMultiChannelHandle);
#pragma GCC diagnostic pop
            LOG_PRINT("[INFO] MakeMultiChannelHandle resolved to header inline shim (link-time)\n");
#else
            LOG_PRINT("[ERROR] dlsym MakeMultiChannelHandle failed (searched global scope + %d candidate libs)\n",
                      static_cast<int>(api.libs.size()));
            LOG_PRINT("[ERROR] neither legacy 'MakeMultiChannelHandle' nor replacement "
                      "'asccomm_make_multi_channel_handle' is exported by any candidate lib\n");
            ++missing;
#endif
        }
    }
    if (missing > 0) {
        LOG_PRINT("[ERROR] shared jetty host APIs are incomplete (%d missing)\n", missing);
        LOG_PRINT(
            "[ERROR] locate the provider lib and re-run with BANDWIDTH_TEST_SJ_LIB=/path/to/lib.so; find it with:\n"
            "  nm -D ${ASCEND_HOME_PATH}/lib64/*.so* 2>/dev/null | "
            "egrep 'HcclChannelDescInit|MakeMultiChannelHandle|asccomm_make_multi_channel_handle'\n");
        return api; // ok=false
    }
    api.ok = true;
    return api;
}

// 局部 static 一次性初始化（C++11 起具备线程安全初始化语义）并返回只读表；
// 调用处统一走 GetSjApi().xxx(...)，加载状态不再散落在文件作用域可变全局变量里
static const SjApiTable& GetSjApi()
{
    static const SjApiTable table = LoadSjApiTable();
    return table;
}

// 普通模式（mte/urma）：Mc2Context 查询/创建（镜像老版 op_api 内部实现）
static int BuildOrdinaryContext(const GlobalArgs& g, RankEnv& env)
{
    // urma 使用 UB_CTP 通道 context，其余使用 UB_MEM（与老版 op_api 一致）
    const auto protocol =
        (g.commAlg == "urma") ? CommProtocol::COMM_PROTOCOL_UBC_CTP : CommProtocol::COMM_PROTOCOL_UB_MEM;
    uint32_t rankSizePerServer = 0;
    auto ret = Mc2Aclnn::Mc2Context::GetMc2ContextTensor(env.hcomName, "bandwidth_test", env.cclBufferSize,
                                                         env.contextTensor, protocol, &rankSizePerServer);
    CHECK_RET(ret == 0, LOG_PRINT("[ERROR] rank %d GetMc2ContextTensor failed. ret: %d\n", env.rank, ret); return ret);
    LOG_PRINT("[INFO] rank %d GetMc2ContextTensor ok, hcclBuffSize=%lu MB, rankSizePerServer=%u (world=%d)\n", env.rank,
              static_cast<unsigned long>(env.cclBufferSize >> 20), rankSizePerServer, g.rankNum);
    // rankSizePerServer 只是 layer0 的 rank 数；非 ROCE 路径的 GetHcclCommResource
    // 已通过 HcclChannelGetHcclBuffer 填充全通信域的 Mc2MoeContext.epHcclBuffer_，
    // 因此 MTE kernel 可以直接跨机使用 epHcclBuffer_，不需要 HCCL 的 HcclOpParam。
    if (g.commAlg == "mte" && rankSizePerServer != 0 && rankSizePerServer != static_cast<uint32_t>(g.rankNum)) {
        LOG_PRINT("[INFO] rank %d Mc2Context epHcclBuffer_ covers all %d ranks; "
                  "rankSizePerServer=%u only reflects layer0.\n",
                  env.rank, g.rankNum, rankSizePerServer);
    }
    return 0;
}

// 共享 Jetty：网络分层解析（Auto = 域内 UB_CTP + 域间 UB_RTP；可强制全 CTP / 全 RTP）

constexpr uint32_t SJ_MAX_RANKS = 1024;
constexpr uint32_t SJ_MAX_JETTYS = 56;
constexpr uint64_t SJ_WIN_STATE_BYTES = 1024ULL * 1024ULL; // STATE_SIZE，见 moe_distribute_v2_constant.h
constexpr uint32_t SJ_TAG_MAX_LEN = 255;

// 共享 Jetty 流控槽位（镜像 op_kernel/bandwidth_test_urma_shared_jetty.h 的 Win 状态区布局）
// mode=2/3/4 打流模式不写 y/receive_cnt（kernel Init 提前返回，输出张量保持 host 初值），
// 可断言的正确性证据是状态区内独立于业务字段的流控槽位：
// epoch[j]     : jetty j 每执行一次算子调用 +1（STREAM_EPOCH_OFFSET + j*STREAM_FLAG_STRIDE，32B 步长）
// flag[s][j]   : 源 rank s 的 jetty j 每向本 rank 发送一轮完整 BS，写入它当时的 epoch
// （slot 下标 = s * URMA_MAX_SHARED_JETTYS + j）
constexpr uint32_t SJ_STREAM_FLAGS_OFFSET = 128U * 1024U; // STREAM_FLAGS_OFFSET，1MiB 状态区内
constexpr uint32_t SJ_STREAM_EPOCH_OFFSET =
    SJ_STREAM_FLAGS_OFFSET + static_cast<uint32_t>(SJ_MAX_JETTYS * SJ_MAX_RANKS) *
                                 static_cast<uint32_t>(sizeof(uint32_t)); // STREAM_EPOCH_OFFSET
constexpr uint32_t SJ_STREAM_EPOCH_STRIDE = 32U; // STREAM_FLAG_STRIDE（字节），每个 jetty 的 epoch 槽步长
constexpr uint32_t SJ_STREAM_EPOCH_WORDS = SJ_STREAM_EPOCH_STRIDE / static_cast<uint32_t>(sizeof(uint32_t));

// 线上布局与 kernel 侧 SharedJettyContext 一致
struct SharedJettyContext {
    uint32_t epRankId;
    uint32_t sharedJettyNum;
    uint64_t bufferSize;
    uint64_t epHcclBuffer_[SJ_MAX_RANKS];
    uint64_t sharedJettyHandle_[SJ_MAX_RANKS];
};

enum class SjCommLevel : int64_t {
    AUTO = 0,
    UB_CTP = 1,
    UB_RTP = 2,
};

struct SjRankLinkInfo {
    CommProtocol protocol;
    uint32_t layer;
};

struct SjLayerRanks {
    uint32_t layer;
    std::vector<uint32_t> ranks;
};

struct SjSharedLayer {
    uint32_t layer;
    size_t rankNum;
    EndpointDesc endpoint;
};

static CommLink* SjFindProtocolLink(HcclComm comm, uint32_t layer, uint32_t selfRank, uint32_t peer,
                                    CommProtocol protocol)
{
    CommLink* links = nullptr;
    uint32_t linkNum = 0;
    if (GetSjApi().rankGraphGetLinks(comm, layer, selfRank, peer, &links, &linkNum) != HCCL_SUCCESS ||
        links == nullptr) {
        return nullptr;
    }
    for (uint32_t i = 0; i < linkNum; i++) {
        if (links[i].linkAttr.linkProtocol == protocol) {
            return &links[i];
        }
    }
    return nullptr;
}

static int SjGetLayerRanks(HcclComm comm, uint32_t layer, uint32_t worldSize, uint32_t selfRank, SjLayerRanks& out)
{
    uint32_t* ranks = nullptr;
    uint32_t rankNum = 0;
    auto ret = GetSjApi().rankGraphGetRanksByLayer(comm, layer, &ranks, &rankNum);
    CHECK_RET(ret == HCCL_SUCCESS, LOG_PRINT("[ERROR] HcclRankGraphGetRanksByLayer failed. ret: %d\n", ret);
              return ret);
    CHECK_RET(ranks != nullptr && rankNum > 0, LOG_PRINT("[ERROR] layer %u returned no ranks\n", layer); return -1);
    std::vector<uint32_t> rankList(ranks, ranks + rankNum);
    bool hasSelf = false;
    for (uint32_t r : rankList) {
        CHECK_RET(r < worldSize, LOG_PRINT("[ERROR] layer %u contains invalid rank %u\n", layer, r); return -1);
        if (r == selfRank) {
            hasSelf = true;
        }
    }
    CHECK_RET(hasSelf, LOG_PRINT("[ERROR] layer %u does not contain local rank %u\n", layer, selfRank); return -1);
    out.layer = layer;
    out.ranks = std::move(rankList);
    return 0;
}

static bool SjHasSameEndpointAddress(const EndpointDesc& lhs, const EndpointDesc& rhs)
{
    return std::memcmp(lhs.commAddr.raws, rhs.commAddr.raws, sizeof(lhs.commAddr.raws)) == 0;
}

static bool SjContainsRanks(const SjLayerRanks& layer, const std::vector<uint32_t>& peers)
{
    for (uint32_t peer : peers) {
        bool found = false;
        for (uint32_t r : layer.ranks) {
            if (r == peer) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

static bool SjResolveLayerEndpoint(HcclComm comm, const SjLayerRanks& layer, uint32_t selfRank,
                                   const std::vector<uint32_t>& peers, CommProtocol protocol,
                                   EndpointDesc& resolvedEndpoint)
{
    if (!SjContainsRanks(layer, peers)) {
        return false;
    }
    // 单条共享 Jetty 只挂一个本地 endpoint：该层须对每个对端都存在指定协议链路，
    // 且全部对端的源 endpoint 地址必须一致，否则该层不能作为候选
    bool hasEndpoint = false;
    for (uint32_t peer : peers) {
        CommLink* link = SjFindProtocolLink(comm, layer.layer, selfRank, peer, protocol);
        if (link == nullptr) {
            return false;
        }
        if (!hasEndpoint) {
            resolvedEndpoint = link->srcEndpointDesc;
            hasEndpoint = true;
        } else if (!SjHasSameEndpointAddress(resolvedEndpoint, link->srcEndpointDesc)) {
            return false;
        }
    }
    return hasEndpoint;
}

static int SjFindSharedLayer(HcclComm comm, const std::vector<SjLayerRanks>& layers, uint32_t selfRank,
                             const std::vector<uint32_t>& peers, CommProtocol protocol, SjSharedLayer& out)
{
    std::vector<SjSharedLayer> candidates;
    for (const auto& layer : layers) {
        EndpointDesc cand = {};
        if (!SjResolveLayerEndpoint(comm, layer, selfRank, peers, protocol, cand)) {
            continue;
        }
        candidates.push_back({layer.layer, layer.ranks.size(), cand});
    }
    CHECK_RET(!candidates.empty(),
              LOG_PRINT("[ERROR] no layer can build one shared Jetty with protocol %d for all selected peers\n",
                        static_cast<int>(protocol));
              return -1);
    out = *std::max_element(candidates.begin(), candidates.end(),
                            [](const SjSharedLayer& a, const SjSharedLayer& b) { return a.rankNum < b.rankNum; });
    return 0;
}

static std::vector<uint32_t> SjRemoteRanks(const SjLayerRanks& layer, uint32_t selfRank)
{
    std::vector<uint32_t> peers;
    for (uint32_t r : layer.ranks) {
        if (r != selfRank) {
            peers.push_back(r);
        }
    }
    return peers;
}

static std::vector<uint32_t> SjAllRemoteRanks(uint32_t worldSize, uint32_t selfRank)
{
    std::vector<uint32_t> peers;
    for (uint32_t p = 0; p < worldSize; p++) {
        if (p != selfRank) {
            peers.push_back(p);
        }
    }
    return peers;
}

static int SjResolveProtocolLayers(HcclComm comm, uint32_t worldSize, uint32_t selfRank, SjCommLevel level,
                                   const std::vector<SjLayerRanks>& layers,
                                   std::unordered_map<uint32_t, SjRankLinkInfo>& rankLinkMap)
{
    rankLinkMap.clear();
    auto recordRanks = [&](const std::vector<uint32_t>& peers, CommProtocol protocol, uint32_t layer) {
        for (uint32_t peer : peers) {
            rankLinkMap[peer] = {protocol, layer};
        }
    };
    if (level == SjCommLevel::AUTO) {
        // 先找 UB 域（含本 rank 且新 peer 均有 UB_CTP 链路的最内层），域外走 UB_RTP
        SjLayerRanks ubDomain{0, {selfRank}};
        std::vector<bool> resolved(worldSize, false);
        resolved[selfRank] = true;
        for (const auto& layer : layers) {
            bool allNewPeersSupportCtp = true;
            for (uint32_t peer : layer.ranks) {
                if (!resolved[peer] && SjFindProtocolLink(comm, layer.layer, selfRank, peer,
                                                          CommProtocol::COMM_PROTOCOL_UB_CTP) == nullptr) {
                    allNewPeersSupportCtp = false;
                    break;
                }
            }
            if (!allNewPeersSupportCtp) {
                break;
            }
            for (uint32_t peer : layer.ranks) {
                resolved[peer] = true;
            }
            ubDomain = layer;
        }
        std::vector<uint32_t> ubPeers = SjRemoteRanks(ubDomain, selfRank);
        std::vector<uint32_t> crossPeers;
        for (uint32_t p = 0; p < worldSize; p++) {
            if (p != selfRank && !resolved[p]) {
                crossPeers.push_back(p);
            }
        }
        if (!ubPeers.empty() && !crossPeers.empty()) {
            // 枚举可同时覆盖两簇且 endpoint 相同的层组合，取 UB 域最大的组合
            std::vector<SjSharedLayer> ubLayers;
            std::vector<SjSharedLayer> crossLayers;
            for (const auto& layer : layers) {
                EndpointDesc e = {};
                if (SjResolveLayerEndpoint(comm, layer, selfRank, ubPeers, CommProtocol::COMM_PROTOCOL_UB_CTP, e)) {
                    ubLayers.push_back({layer.layer, layer.ranks.size(), e});
                }
                e = {};
                if (SjResolveLayerEndpoint(comm, layer, selfRank, crossPeers, CommProtocol::COMM_PROTOCOL_UB_RTP, e)) {
                    crossLayers.push_back({layer.layer, layer.ranks.size(), e});
                }
            }
            bool found = false;
            SjSharedLayer ubSel{};
            SjSharedLayer crossSel{};
            for (const auto& u : ubLayers) {
                for (const auto& c : crossLayers) {
                    // 单条共享 Jetty 只能绑定一个本地 endpoint：CTP 簇与 RTP 簇须在同一 endpoint 上
                    if (!SjHasSameEndpointAddress(u.endpoint, c.endpoint)) {
                        continue;
                    }
                    if (!found || u.rankNum > ubSel.rankNum ||
                        (u.rankNum == ubSel.rankNum && c.rankNum >= crossSel.rankNum)) {
                        ubSel = u;
                        crossSel = c;
                        found = true;
                    }
                }
            }
            CHECK_RET(found, LOG_PRINT("[ERROR] no compatible UB_CTP and UB_RTP layers can build one shared Jetty\n");
                      return -1);
            recordRanks(ubPeers, CommProtocol::COMM_PROTOCOL_UB_CTP, ubSel.layer);
            recordRanks(crossPeers, CommProtocol::COMM_PROTOCOL_UB_RTP, crossSel.layer);
        } else if (!ubPeers.empty()) {
            SjSharedLayer sel = {};
            CHECK_RET(SjFindSharedLayer(comm, layers, selfRank, ubPeers, CommProtocol::COMM_PROTOCOL_UB_CTP, sel) == 0,
                      return -1);
            recordRanks(ubPeers, CommProtocol::COMM_PROTOCOL_UB_CTP, sel.layer);
        } else if (!crossPeers.empty()) {
            SjSharedLayer sel = {};
            CHECK_RET(
                SjFindSharedLayer(comm, layers, selfRank, crossPeers, CommProtocol::COMM_PROTOCOL_UB_RTP, sel) == 0,
                return -1);
            recordRanks(crossPeers, CommProtocol::COMM_PROTOCOL_UB_RTP, sel.layer);
        }
    } else {
        const auto protocol =
            (level == SjCommLevel::UB_CTP) ? CommProtocol::COMM_PROTOCOL_UB_CTP : CommProtocol::COMM_PROTOCOL_UB_RTP;
        std::vector<uint32_t> peers = SjAllRemoteRanks(worldSize, selfRank);
        SjSharedLayer sel = {};
        CHECK_RET(SjFindSharedLayer(comm, layers, selfRank, peers, protocol, sel) == 0, return -1);
        recordRanks(peers, protocol, sel.layer);
    }
    CHECK_RET(rankLinkMap.size() == static_cast<size_t>(worldSize - 1),
              LOG_PRINT("[ERROR] incomplete shared Jetty topology: resolved %zu of %u remote ranks\n",
                        rankLinkMap.size(), worldSize - 1);
              return -1);
    return 0;
}

static CommLink* SjGetRecordedLink(HcclComm comm, uint32_t selfRank, uint32_t peer, const SjRankLinkInfo& info)
{
    CommLink* links = nullptr;
    uint32_t linkNum = 0;
    auto ret = GetSjApi().rankGraphGetLinks(comm, info.layer, selfRank, peer, &links, &linkNum);
    CHECK_RET(ret == HCCL_SUCCESS, LOG_PRINT("[ERROR] HcclRankGraphGetLinks failed. ret: %d\n", ret); return nullptr);
    CHECK_RET(links != nullptr && linkNum > 0,
              LOG_PRINT("[ERROR] no HCCL link from rank %u to %u on layer %u\n", selfRank, peer, info.layer);
              return nullptr);
    for (uint32_t i = 0; i < linkNum; i++) {
        if (links[i].linkAttr.linkProtocol == info.protocol) {
            return &links[i];
        }
    }
    LOG_PRINT("[ERROR] protocol %d unavailable from rank %u to %u on layer %u\n", static_cast<int>(info.protocol),
              selfRank, peer, info.layer);
    return nullptr;
}

// 构建全部远端的 channel 描述符：按解析出的 (协议, 层) 取链路端点，所有对端须共用同一本地 endpoint
static int SjBuildDescriptors(HcclComm comm, uint32_t worldSize, uint32_t selfRank, SjCommLevel level,
                              std::vector<HcclChannelDesc>& descs)
{
    descs = std::vector<HcclChannelDesc>(worldSize - 1);
    if (descs.empty()) {
        return 0;
    }
    uint32_t* layers = nullptr;
    uint32_t layerNum = 0;
    int ret = GetSjApi().rankGraphGetLayers(comm, &layers, &layerNum);
    CHECK_RET(ret == HCCL_SUCCESS, LOG_PRINT("[ERROR] HcclRankGraphGetLayers failed. ret: %d\n", ret); return ret);
    CHECK_RET(layers != nullptr && layerNum > 0, LOG_PRINT("[ERROR] HCCL returned no network layers\n"); return -1);
    std::vector<SjLayerRanks> layerRanks;
    layerRanks.reserve(layerNum);
    for (uint32_t i = 0; i < layerNum; i++) {
        SjLayerRanks lr = {};
        ret = SjGetLayerRanks(comm, layers[i], worldSize, selfRank, lr);
        CHECK_RET(ret == 0, return -1);
        layerRanks.push_back(std::move(lr));
    }
    std::unordered_map<uint32_t, SjRankLinkInfo> rankLinkMap;
    ret = SjResolveProtocolLayers(comm, worldSize, selfRank, level, layerRanks, rankLinkMap);
    CHECK_RET(ret == 0, return -1);
    ret = GetSjApi().channelDescInit(descs.data(), static_cast<uint32_t>(descs.size()));
    CHECK_RET(ret == HCCL_SUCCESS, LOG_PRINT("[ERROR] HcclChannelDescInit failed. ret: %d\n", ret); return ret);
    EndpointDesc localEndpoint = {};
    bool hasLocalEndpoint = false;
    for (uint32_t peer = 0; peer < worldSize; peer++) {
        if (peer == selfRank) {
            continue;
        }
        uint32_t index = peer < selfRank ? peer : peer - 1;
        const auto& info = rankLinkMap.at(peer);
        CommLink* link = SjGetRecordedLink(comm, selfRank, peer, info);
        CHECK_RET(link != nullptr, return -1);
        if (!hasLocalEndpoint) {
            localEndpoint = link->srcEndpointDesc;
            hasLocalEndpoint = true;
        } else {
            CHECK_RET(SjHasSameEndpointAddress(localEndpoint, link->srcEndpointDesc),
                      LOG_PRINT("[ERROR] shared jetty peers do not use one local endpoint; this environment "
                                "does not support one Jetty connecting every peer\n");
                      return -1);
        }
        auto& desc = descs[index];
        desc.remoteRank = peer;
        desc.channelProtocol = info.protocol;
        desc.localEndpoint = link->srcEndpointDesc;
        desc.remoteEndpoint = link->dstEndpointDesc;
    }
    return 0;
}

// 共享 Jetty context 构建主流程
static int BuildSharedJettyContext(const GlobalArgs& g, RankEnv& env)
{
    CHECK_RET(g.sharedJettyNum >= 1 && g.sharedJettyNum <= SJ_MAX_JETTYS,
              LOG_PRINT("[ERROR] --shared_jetty_num must be in [1, %u]\n", SJ_MAX_JETTYS);
              return -1);
    CHECK_RET(static_cast<uint32_t>(g.rankNum) <= SJ_MAX_RANKS,
              LOG_PRINT("[ERROR] world size %d exceeds the fixed shared-jetty context capacity %u\n", g.rankNum,
                        SJ_MAX_RANKS);
              return -1);
    CHECK_RET(GetSjApi().ok, return -1);

    // 所有 rank 必须使用相同的 Win tag（远端按 tag 查找注册窗口）
    const std::string tag = "bwtest_aclnn_sj";
    const std::string winTag = tag + "_win";
    const std::string longestQueueTag = tag + "_jetty_" + std::to_string(g.sharedJettyNum - 1);
    CHECK_RET(winTag.size() <= SJ_TAG_MAX_LEN && longestQueueTag.size() <= SJ_TAG_MAX_LEN,
              LOG_PRINT("[ERROR] shared jetty context tag is too long\n");
              return -1);
    // 注册 Win 容量 = 2 * HCCL_BUFFSIZE（MiB），须超过 1 MiB 状态区
    uint64_t bufferSize = 2ULL * static_cast<uint64_t>(g.hcclBuffsizeMb) * 1024ULL * 1024ULL;
    CHECK_RET(bufferSize > SJ_WIN_STATE_BYTES,
              LOG_PRINT("[ERROR] shared jetty Win must exceed the 1 MiB state area (HCCL_BUFFSIZE=%d MB)\n",
                        g.hcclBuffsizeMb);
              return -1);

    SharedJettyContext ctx = {};
    ctx.epRankId = static_cast<uint32_t>(env.rank);
    ctx.sharedJettyNum = static_cast<uint32_t>(g.sharedJettyNum);
    ctx.bufferSize = bufferSize;

    // HCCL EngineCtx：算子 context 的设备侧实体
    void* deviceContext = nullptr;
    auto hret = GetSjApi().engineCtxCreate(env.hcclComm, tag.c_str(), COMM_ENGINE_AIV, sizeof(SharedJettyContext),
                                           &deviceContext);
    CHECK_RET(hret == HCCL_SUCCESS && deviceContext != nullptr,
              LOG_PRINT("[ERROR] rank %d HcclEngineCtxCreate failed. ret: %d\n", env.rank, hret);
              return -1);

    // 分配并注册本地 Win（构造失败时故意不释放：HCCL 无反注册接口，进程退出更安全）
    auto aret = aclrtMalloc(&env.sjWin, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclrtMalloc(%lu) failed. ret: %d\n", env.rank,
                                             static_cast<unsigned long>(bufferSize), aret);
              return -1);
    aret = aclrtMemset(env.sjWin, bufferSize, 0, bufferSize);
    CHECK_RET(aret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclrtMemset failed. ret: %d\n", env.rank, aret);
              return -1);
    CommMem mem = {};
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = env.sjWin;
    mem.size = bufferSize;
    HcclMemHandle winHandle = nullptr;
    hret = GetSjApi().commMemReg(env.hcclComm, winTag.c_str(), &mem, &winHandle);
    CHECK_RET(hret == HCCL_SUCCESS && winHandle != nullptr,
              LOG_PRINT("[ERROR] rank %d HcclCommMemReg failed. ret: %d\n", env.rank, hret);
              return -1);

    // 解析网络层并构建 channel 描述符，全部绑定同一注册 Win
    std::vector<HcclChannelDesc> descs;
    auto ret = SjBuildDescriptors(env.hcclComm, static_cast<uint32_t>(g.rankNum), ctx.epRankId,
                                  static_cast<SjCommLevel>(g.sharedJettyCommLevel), descs);
    CHECK_RET(ret == 0, return -1);
    for (auto& desc : descs) {
        desc.memHandles = &winHandle; // memHandles 为句柄数组指针，本例仅一个注册 Win
        desc.memHandleNum = 1;
    }

    // 每个 Jetty：共享队列 Acquire（控制面）+ MakeMultiChannelHandle（数据面句柄）
    std::vector<ChannelHandle> queryChannels;
    for (uint32_t jetty = 0; jetty < ctx.sharedJettyNum; jetty++) {
        std::vector<ChannelHandle> channels;
        if (!descs.empty()) {
            HcclChannelConfig config = nullptr;
            auto cret = GetSjApi().channelConfigCreate(&config);
            CHECK_RET(cret == HCCL_SUCCESS, LOG_PRINT("[ERROR] HcclChannelConfigCreate failed. ret: %d\n", cret);
                      return -1);
            cret = GetSjApi().channelConfigSetInt(config, HCCL_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE, 1);
            if (cret == HCCL_SUCCESS) {
                const std::string queueTag = tag + "_jetty_" + std::to_string(jetty);
                cret =
                    GetSjApi().channelConfigSetStr(config, HCCL_CHANNEL_CONFIG_TYPE_SHARED_QUEUE_TAG, queueTag.c_str());
            }
            if (cret == HCCL_SUCCESS) {
                channels.assign(descs.size(), 0);
                cret =
                    GetSjApi().channelAcquireWithConfig(env.hcclComm, COMM_ENGINE_AIV, descs.data(),
                                                        static_cast<uint32_t>(descs.size()), config, channels.data());
            }
            const auto dret = GetSjApi().channelConfigDestroy(config);
            CHECK_RET(cret == HCCL_SUCCESS, LOG_PRINT("[ERROR] shared Jetty %u acquire failed. ret: %d\n", jetty, cret);
                      return -1);
            CHECK_RET(dret == HCCL_SUCCESS, LOG_PRINT("[ERROR] HcclChannelConfigDestroy failed. ret: %d\n", dret);
                      return -1);
            for (auto ch : channels) {
                CHECK_RET(ch != 0, LOG_PRINT("[ERROR] shared Jetty %u got a null channel\n", jetty); return -1);
            }
            if (jetty == 0) {
                queryChannels = channels;
            }
        }
        MultiChannelHandle mh = 0;
        const std::string queueTag = tag + "_jetty_" + std::to_string(jetty);
        hret = GetSjApi().makeMultiChannelHandle(env.hcclComm, queueTag.c_str(), descs.data(),
                                                 static_cast<uint32_t>(descs.size()), &mh);
        CHECK_RET(hret == HCCL_SUCCESS && mh != 0,
                  LOG_PRINT("[ERROR] rank %d MakeMultiChannelHandle(%u) failed. ret: %d\n", env.rank, jetty, hret);
                  return -1);
        ctx.sharedJettyHandle_[jetty] = static_cast<uint64_t>(mh);
    }

    // 收集各远端注册 Win 地址（Jetty 0 的标准 channel 足以查询）
    ctx.epHcclBuffer_[ctx.epRankId] = reinterpret_cast<uint64_t>(env.sjWin);
    CHECK_RET(g.rankNum == 1 || queryChannels.size() == static_cast<size_t>(g.rankNum - 1),
              LOG_PRINT("[ERROR] missing standard channels for remote Win lookup\n");
              return -1);
    for (uint32_t peer = 0; peer < static_cast<uint32_t>(g.rankNum); peer++) {
        if (peer == ctx.epRankId) {
            continue;
        }
        uint32_t channelIndex = peer < ctx.epRankId ? peer : peer - 1;
        uint32_t memNum = 0;
        CommMem* remoteMems = nullptr;
        char** memTags = nullptr;
        hret =
            GetSjApi().channelGetRemoteMems(env.hcclComm, queryChannels[channelIndex], &memNum, &remoteMems, &memTags);
        CHECK_RET(hret == HCCL_SUCCESS,
                  LOG_PRINT("[ERROR] rank %d GetRemoteMems(peer=%u) failed. ret: %d\n", env.rank, peer, hret);
                  return -1);
        bool found = false;
        if (remoteMems != nullptr && memTags != nullptr) {
            for (uint32_t m = 0; m < memNum; m++) {
                if (memTags[m] == nullptr || winTag != memTags[m]) {
                    continue;
                }
                CHECK_RET(remoteMems[m].type == COMM_MEM_TYPE_DEVICE,
                          LOG_PRINT("[ERROR] remote Win is not device memory for rank %u\n", peer);
                          return -1);
                CHECK_RET(remoteMems[m].addr != nullptr && remoteMems[m].size >= bufferSize,
                          LOG_PRINT("[ERROR] remote Win is null/too small for rank %u\n", peer);
                          return -1);
                ctx.epHcclBuffer_[peer] = reinterpret_cast<uint64_t>(remoteMems[m].addr);
                found = true;
                break;
            }
        }
        CHECK_RET(found, LOG_PRINT("[ERROR] registered Win tag '%s' is not found for rank %u\n", winTag.c_str(), peer);
                  return -1);
    }

    // context 拷入 HCCL EngineCtx，并生成本地 context tensor（kernel 的第一个输入）
    hret = GetSjApi().engineCtxCopy(env.hcclComm, COMM_ENGINE_AIV, tag.c_str(), &ctx, sizeof(SharedJettyContext), 0);
    CHECK_RET(hret == HCCL_SUCCESS, LOG_PRINT("[ERROR] rank %d HcclEngineCtxCopy failed. ret: %d\n", env.rank, hret);
              return -1);

    const int64_t elemNum = static_cast<int64_t>(sizeof(SharedJettyContext) / sizeof(int32_t));
    aret = aclrtMalloc(&env.contextDev, sizeof(SharedJettyContext), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclrtMalloc context failed. ret: %d\n", env.rank, aret);
              return -1);
    aret = aclrtMemcpy(env.contextDev, sizeof(SharedJettyContext), &ctx, sizeof(SharedJettyContext),
                       ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d copy context H2D failed. ret: %d\n", env.rank, aret);
              return -1);
    int64_t shape[1] = {elemNum};
    int64_t strides[1] = {1};
    env.contextTensor =
        aclCreateTensor(shape, 1, ACL_INT32, strides, 0, aclFormat::ACL_FORMAT_ND, shape, 1, env.contextDev);
    CHECK_RET(env.contextTensor != nullptr, LOG_PRINT("[ERROR] rank %d aclCreateTensor(context) failed\n", env.rank);
              return -1);

    env.cclBufferSize = bufferSize;
    env.sharedJetty = true;
    env.sharedJettyNum = g.sharedJettyNum;
    env.peersPerJetty = g.peersPerJetty;
    LOG_PRINT("[INFO] rank %d shared jetty context ready: jettys=%ld, win=%lu MB, level=%ld\n", env.rank,
              static_cast<long>(g.sharedJettyNum), static_cast<unsigned long>(bufferSize / (1024UL * 1024UL)),
              static_cast<long>(g.sharedJettyCommLevel));
    return 0;
}

// 共享 Jetty 打流模式（mode=2/3/4）的正确性校验

// 本 rank 每个 jetty 的预期源 rank 集合（与 kernel StreamFromWindow 的收发映射逐位一致）：
// mode 3: jetty j 以 delta_k = 1 + (j + k*(W-1)/P) % (W-1) 轮转 P 个远端（P=peers_per_jetty，0 归一化为
// W-1，与 tiling 一致）；逆映射：源 s 的 jetty j 用相同 delta 发给我，s=(me+W-delta)%W
// mode 4: 远端 s 固定用它的 jetty (me<s ? me : me-1) 给我发（即 RemoteRankForJetty 的逆）
// mode 2: 每个 jetty 与全部远端互发
static void SjExpectedStreamSources(const GlobalArgs& g, uint32_t selfRank, uint32_t jettys,
                                    std::vector<std::vector<uint32_t>>& sourcesPerJetty)
{
    const uint32_t ws = static_cast<uint32_t>(g.rankNum);
    sourcesPerJetty.assign(jettys, {});
    if (g.mode == 3) {
        const uint32_t peers = g.peersPerJetty > 0 ? static_cast<uint32_t>(g.peersPerJetty) : ws - 1U;
        for (uint32_t j = 0; j < jettys; j++) {
            for (uint32_t k = 0; k < peers; k++) {
                const uint32_t delta = 1U + (j + k * (ws - 1U) / peers) % (ws - 1U);
                sourcesPerJetty[j].push_back((selfRank + ws - delta) % ws);
            }
        }
    } else if (g.mode == 4) {
        for (uint32_t s = 0; s < ws; s++) {
            if (s == selfRank) {
                continue;
            }
            sourcesPerJetty[selfRank < s ? selfRank : selfRank - 1U].push_back(s);
        }
    } else {
        for (uint32_t j = 0; j < jettys; j++) {
            for (uint32_t s = 0; s < ws; s++) {
                if (s != selfRank) {
                    sourcesPerJetty[j].push_back(s);
                }
            }
        }
    }
}

// 校验流控槽位（--check=1 时 mode=2/3/4 调用）：按预期远端集合断言每个 (source, jetty) 槽位，
// 使「远端集合/远端数算错」（peers_per_jetty 或 mode 4 映射错误）能直接失败并给出定位，
// 而不是只输出带宽数字。预期槽位须 flag==epoch[j]（每轮调用都会推进）；其余槽位须恒为 0。
static bool VerifySharedJettyStream(const RankEnv& env, const GlobalArgs& g, std::string& msg, uint32_t& totalCalls)
{
    const uint32_t ws = static_cast<uint32_t>(g.rankNum);
    const uint32_t selfRank = static_cast<uint32_t>(env.rank);
    const uint32_t jettys = static_cast<uint32_t>(env.sharedJettyNum);
    totalCalls = 0;
    if (env.sjWin == nullptr || ws > SJ_MAX_RANKS || ws == 0) {
        msg = "shared-jetty window is not available for the stream check";
        return false;
    }
    if (jettys == 0 || jettys > SJ_MAX_JETTYS) {
        msg = "invalid shared jetty count " + std::to_string(jettys) + " for the stream check";
        return false;
    }
    // 流控槽位都在 1MiB 状态区内（与业务字段隔离），一次性 D2H 读回
    const size_t regionBytes =
        static_cast<size_t>(SJ_STREAM_EPOCH_OFFSET) + jettys * SJ_STREAM_EPOCH_STRIDE - SJ_STREAM_FLAGS_OFFSET;
    std::vector<uint8_t> region(regionBytes, 0);
    auto ret = aclrtMemcpy(region.data(), regionBytes, static_cast<uint8_t*>(env.sjWin) + SJ_STREAM_FLAGS_OFFSET,
                           regionBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, msg = "read stream flags failed, ret: " + std::to_string(ret); return false);
    const auto* flags = reinterpret_cast<const uint32_t*>(region.data());
    const auto* epochs =
        reinterpret_cast<const uint32_t*>(region.data() + (SJ_STREAM_EPOCH_OFFSET - SJ_STREAM_FLAGS_OFFSET));

    for (uint32_t j = 0; j < jettys; j++) {
        const uint32_t epoch = epochs[j * SJ_STREAM_EPOCH_WORDS]; // 32B 步长：j 号 jetty 的 epoch 槽
        if (epoch == 0) {
            msg = "jetty " + std::to_string(j) + " never executed (epoch=0)";
            return false;
        }
        if (epoch != epochs[0]) {
            msg = "jetty " + std::to_string(j) + " epoch " + std::to_string(epoch) + " differs from jetty 0 (" +
                  std::to_string(epochs[0]) + ")";
            return false;
        }
    }
    totalCalls = epochs[0];

    std::vector<std::vector<uint32_t>> sourcesPerJetty;
    SjExpectedStreamSources(g, selfRank, jettys, sourcesPerJetty);
    std::vector<std::vector<bool>> expected(jettys, std::vector<bool>(ws, false));
    for (uint32_t j = 0; j < jettys; j++) {
        for (uint32_t s : sourcesPerJetty[j]) {
            expected[j][s] = true;
        }
    }
    // 上面已断言所有 jetty 的 epoch 相等（即 totalCalls），槽位期望值直接复用，不再逐 jetty 重读
    for (uint32_t j = 0; j < jettys; j++) {
        for (uint32_t s = 0; s < ws; s++) {
            const uint32_t actual = flags[s * SJ_MAX_JETTYS + j];
            const uint32_t want = expected[j][s] ? totalCalls : 0U;
            if (actual != want) {
                msg = "stream flag [source=" + std::to_string(s) + ", jetty=" + std::to_string(j) + "] is " +
                      std::to_string(actual) + ", expected " + std::to_string(want) +
                      (expected[j][s] ? " (source is in the expected remote set)" :
                                        " (source is outside the expected remote set)") +
                      "; mode=" + std::to_string(g.mode) + ", peers_per_jetty=" + std::to_string(g.peersPerJetty) +
                      ", world_size=" + std::to_string(g.rankNum) + ", epoch=" + std::to_string(totalCalls);
                return false;
            }
        }
    }
    return true;
}

// 一次算子调用（两段式）。workspace 由调用方持有并按需扩容
static int CallBandwidthTestOp(RankEnv& env, aclTensor* x, aclTensor* dstRankId, int64_t worldSize, int64_t maxBs,
                               int64_t mode, const char* commAlg, int64_t aivNum, int64_t batchTokens,
                               int64_t drainThreshold, aclTensor* y, aclTensor* receiveCnt, void*& workspace,
                               size_t& workspaceAllocSize)
{
    auto doCall = [&]() -> int {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        auto ret = aclnnBandwidthTestGetWorkspaceSize(
            env.contextTensor, x, dstRankId, const_cast<char*>(env.hcomName), worldSize, maxBs, mode,
            static_cast<int64_t>(env.cclBufferSize), const_cast<char*>(commAlg), aivNum, batchTokens, env.sharedJetty,
            env.sharedJettyNum, drainThreshold, env.peersPerJetty, y, receiveCnt, &workspaceSize, &executor);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[ERROR] rank %d aclnnBandwidthTestGetWorkspaceSize failed. ret: %d\n", env.rank, ret);
                  return ret);
        if (workspaceSize > 0) {
            if (workspace == nullptr || workspaceSize > workspaceAllocSize) {
                if (workspace != nullptr) {
                    aclrtFree(workspace);
                }
                ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
                CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclrtMalloc workspace(%lu) failed. ret: %d\n",
                                                        env.rank, static_cast<unsigned long>(workspaceSize), ret);
                          workspace = nullptr; return ret);
                workspaceAllocSize = static_cast<size_t>(workspaceSize);
            }
        }
        ret = aclnnBandwidthTest(workspace, workspaceSize, executor, env.stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclnnBandwidthTest failed. ret: %d\n", env.rank, ret);
                  return ret);
        return 0;
    };

    return doCall();
}

// 单个 rank 上执行一个 config。返回 0 成功；失败时保证本次调用消耗恰好 2 次 barrier，
// 避免 count 错位导致其他 rank 在 barrier 上卡死（barrier 本身带超时兜底）。
static int RunConfigOneRank(const GlobalArgs& g, const TestConfig& cfg, size_t cfgIdx, IBarrier& barrier, RankEnv& env,
                            RankResult& result)
{
    if (!env.ok) {
        // 初始化失败的 rank：跟随 barrier 两次后直接返回
        (void)barrier.Wait();
        (void)barrier.Wait();
        return -1;
    }

    const int32_t ws = g.rankNum;
    const int64_t bs = cfg.bs;
    const int64_t h = cfg.dataSize;
    const int64_t maxBs = cfg.maxBs;
    const int32_t elemBytes = DtypeSize(g.dtype);
    const int64_t rowBytes = h * elemBytes;
    const int64_t xBytes = bs * rowBytes;
    const size_t yBytes = static_cast<size_t>(maxBs * ws) * static_cast<size_t>(rowBytes);

    int ret = 0;
    int barrierDone = 0; // 已消耗的 barrier 次数（成功路径恒为 2）
    void* xDev = nullptr;
    void* dstDev = nullptr;
    void* yDev = nullptr;
    void* cntDev = nullptr;
    void* workspace = nullptr;
    size_t workspaceAllocSize = 0;
    aclTensor* xTensor = nullptr;
    aclTensor* dstTensor = nullptr;
    aclTensor* yTensor = nullptr;
    aclTensor* cntTensor = nullptr;
    aclrtEvent evtStart = nullptr;
    aclrtEvent evtEnd = nullptr;

    auto cleanup = [&]() {
        if (evtEnd != nullptr) {
            aclrtDestroyEvent(evtEnd);
        }
        if (evtStart != nullptr) {
            aclrtDestroyEvent(evtStart);
        }
        DestroyAclTensor(xTensor, xDev);
        DestroyAclTensor(dstTensor, dstDev);
        DestroyAclTensor(yTensor, yDev);
        DestroyAclTensor(cntTensor, cntDev);
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
    };
    // 统一失败出口：清理资源 -> 补齐 barrier 次数 -> 返回错误码
    auto fail = [&](int code) {
        cleanup();
        env.ok = false;
        for (int i = barrierDone; i < 2; i++) {
            (void)barrier.Wait();
        }
        return code;
    };

    // 生成本 rank 输入（各 rank 独立确定性生成，结果一致）
    std::vector<uint16_t> xBits;
    std::vector<int32_t> dstIds;
    GenXForRank(env.rank, bs, h, g.dtype, xBits);
    GenDstRankIdsForRank(env.rank, bs, ws, dstIds);
    // y / receive_cnt 初始为全 0（全零初始化，mode=0 时 padding 区域参与对比）
    std::vector<uint16_t> yInit(yBytes / 2, 0);
    std::vector<int32_t> cntInit(static_cast<size_t>(ws), 0);

    // device 内存与 aclTensor
    ret = CreateAclTensor(xBits.data(), {bs, h}, AclDtype(g.dtype), static_cast<size_t>(xBytes), &xDev, &xTensor);
    CHECK_RET(ret == 0, return fail(ret));
    ret =
        CreateAclTensor(dstIds.data(), {bs}, ACL_INT32, static_cast<size_t>(bs * sizeof(int32_t)), &dstDev, &dstTensor);
    CHECK_RET(ret == 0, return fail(ret));
    ret = CreateAclTensor(yInit.data(), {maxBs * ws, h}, AclDtype(g.dtype), yBytes, &yDev, &yTensor);
    CHECK_RET(ret == 0, return fail(ret));
    ret = CreateAclTensor(cntInit.data(), {ws}, ACL_INT32, static_cast<size_t>(ws * sizeof(int32_t)), &cntDev,
                          &cntTensor);
    CHECK_RET(ret == 0, return fail(ret));

    // 所有 rank 就绪后统一起跑
    if (!barrier.Wait()) {
        cleanup();
        env.ok = false;
        // barrier 超时说明有 rank 已异常退出，只补第二次，靠超时兜底
        (void)barrier.Wait();
        return -1;
    }
    barrierDone = 1;

    if (env.rank == 0) {
        LOG_PRINT("[INFO] config[%zu]: bs=%d, data_size=%d, max_bs=%d, mode=%d, graph=%d, dtype=%s, comm_alg=%s, "
                  "aiv_num=%ld\n",
                  cfgIdx, cfg.bs, cfg.dataSize, cfg.maxBs, g.mode, g.graphMode, g.dtype.c_str(), g.commAlg.c_str(),
                  static_cast<long>(g.aivNum));
    }

    if (g.mode == 0) {
        // 精度路径：单次调用 + golden 对比
        ret = CallBandwidthTestOp(env, xTensor, dstTensor, ws, maxBs, 0, g.commAlg.c_str(), g.aivNum, g.batchTokens,
                                  g.drainThreshold, yTensor, cntTensor, workspace, workspaceAllocSize);
        CHECK_RET(ret == 0, return fail(ret));
        ret = aclrtSynchronizeStreamWithTimeout(env.stream, STREAM_SYNC_TIMEOUT_MS);
        CHECK_RET(ret == ACL_SUCCESS, return fail(ret));

        if (g.check) {
            result.checkDone = true; // golden 对比实际执行，最终汇总只在实际对比后输出 PASS
            std::vector<uint16_t> npuY(yBytes / 2, 0);
            std::vector<int32_t> npuCnt(static_cast<size_t>(ws), 0);
            ret = aclrtMemcpy(npuY.data(), yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
            CHECK_RET(ret == ACL_SUCCESS, return fail(ret));
            ret = aclrtMemcpy(npuCnt.data(), ws * sizeof(int32_t), cntDev, ws * sizeof(int32_t),
                              ACL_MEMCPY_DEVICE_TO_HOST);
            CHECK_RET(ret == ACL_SUCCESS, return fail(ret));

            std::vector<uint16_t> goldenY;
            std::vector<int32_t> goldenCnt;
            ret = GenGoldenData(env.rank, ws, bs, maxBs, h, g.dtype, goldenY, goldenCnt);
            CHECK_RET(ret == 0, return fail(ret));

            std::string msg;
            if (!CompareGolden(npuY.data(), goldenY.data(), yBytes, npuCnt.data(), goldenCnt.data(), ws, msg)) {
                result.checkPass = false;
                LOG_PRINT("[ERROR] rank %d golden check FAILED: %s\n", env.rank, msg.c_str());
            } else {
                LOG_PRINT("[PASS] rank %d golden check passed (bs=%d, h=%d, ws=%d)\n", env.rank, cfg.bs, cfg.dataSize,
                          ws);
            }
        }
    } else {
        // 性能路径：warmup + loop
        ret = aclrtCreateEvent(&evtStart);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d create event failed.\n", env.rank); return fail(ret));
        ret = aclrtCreateEvent(&evtEnd);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d create event failed.\n", env.rank); return fail(ret));

        std::vector<double>& iterMs = result.iterMsPerConfig[cfgIdx];
        iterMs.reserve(static_cast<size_t>(g.loop));
        std::vector<double>& iterRttUs = result.iterRttUsPerConfig[cfgIdx];
        iterRttUs.reserve(static_cast<size_t>(g.loop));

        if (g.graphMode != 0) {
            // aclgraph 模式（把 loop 次调用捕获为一张 aclgraph 后重放计时）
            // 把 loop 次算子调用捕获为一张 aclgraph 后重放计时：
            // eager 预热：完成 Mc2Context 初始化、预分配 workspace、预热通信链路
            // （device 内存必须在捕获前分配好，捕获期间禁止分配/同步/记录 event）；
            // 捕获：Begin/End 之间只下发两段式调用（GetWorkspaceSize 为纯 host 计算，
            // launch 被录入图）；
            // 重放计时：整图重放耗时 / loop 折算单算子耗时，消掉逐次 host 下发开销。
            // 捕获须在非默认 stream 上进行（本工具 stream 均由 aclrtCreateStream 创建），
            // 使用 THREAD_LOCAL 捕获模式。
            // 至少 1 次 eager 调用：Mc2Context 初始化等首次调用开销不能进入捕获区间
            int32_t graphWarmup = (g.warmup > 0) ? g.warmup : 1;
            for (int32_t i = 0; i < graphWarmup; i++) {
                ret = CallBandwidthTestOp(env, xTensor, dstTensor, ws, maxBs, g.mode, g.commAlg.c_str(), g.aivNum,
                                          g.batchTokens, g.drainThreshold, yTensor, cntTensor, workspace,
                                          workspaceAllocSize);
                CHECK_RET(ret == 0, return fail(ret));
                ret = aclrtSynchronizeStreamWithTimeout(env.stream, STREAM_SYNC_TIMEOUT_MS);
                CHECK_RET(ret == ACL_SUCCESS,
                          LOG_PRINT("[ERROR] rank %d sync stream failed at warmup %d. ret: %d\n", env.rank, i, ret);
                          return fail(ret));
            }

            ret = aclmdlRICaptureBegin(env.stream, aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL);
            CHECK_RET(ret == ACL_SUCCESS,
                      LOG_PRINT("[ERROR] rank %d aclmdlRICaptureBegin failed. ret: %d\n", env.rank, ret);
                      return fail(ret));
            // 校验 stream 确实处于捕获态（各 rank 每配置都校验，异常立即失败），并取捕获句柄
            // （与 CaptureEnd 返回的 modelRI 一致）；打印句柄即"确实在走 aclgraph"的运行时证据
            aclmdlRICaptureStatus captureStatus = static_cast<aclmdlRICaptureStatus>(-1);
            aclmdlRI capturingGraph = nullptr;
            ret = aclmdlRICaptureGetInfo(env.stream, &captureStatus, &capturingGraph);
            if (ret != ACL_SUCCESS || captureStatus != aclmdlRICaptureStatus::ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE ||
                capturingGraph == nullptr) {
                LOG_PRINT("[ERROR] rank %d stream not capturing after CaptureBegin. ret: %d, status: %d\n", env.rank,
                          ret, static_cast<int>(captureStatus));
                aclmdlRI discardGraph = nullptr;
                (void)aclmdlRICaptureEnd(env.stream, &discardGraph); // 先解除捕获状态再退出
                if (discardGraph != nullptr) {
                    (void)aclmdlRIDestroy(discardGraph);
                }
                return fail((ret != ACL_SUCCESS) ? ret : -1);
            }
            LOG_PRINT("[INFO] rank %d aclgraph capturing: status=ACTIVE, modelRI=%p\n", env.rank,
                      static_cast<void*>(capturingGraph));
            bool captureOk = true;
            for (int32_t i = 0; i < g.loop; i++) {
                if (CallBandwidthTestOp(env, xTensor, dstTensor, ws, maxBs, g.mode, g.commAlg.c_str(), g.aivNum,
                                        g.batchTokens, g.drainThreshold, yTensor, cntTensor, workspace,
                                        workspaceAllocSize) != 0) {
                    captureOk = false;
                    break;
                }
            }
            aclmdlRI graph = nullptr;
            // Begin 成功后无论捕获途中是否失败都必须 End，以解除 stream 的捕获状态
            ret = aclmdlRICaptureEnd(env.stream, &graph);
            if (ret != ACL_SUCCESS || graph == nullptr || !captureOk) {
                LOG_PRINT("[ERROR] rank %d aclgraph capture failed. ret: %d\n", env.rank, ret);
                if (graph != nullptr) {
                    (void)aclmdlRIDestroy(graph);
                }
                return fail((ret != ACL_SUCCESS) ? ret : -1);
            }
            if (env.rank == 0) {
                LOG_PRINT("[INFO] aclgraph mode: %d op calls captured per graph, %d warmup + %d timed replays\n",
                          g.loop, GRAPH_WARMUP_REPLAY, GRAPH_TIMED_REPLAY);
            }

            for (int32_t i = 0; i < GRAPH_WARMUP_REPLAY; i++) {
                ret = aclmdlRIExecuteAsync(graph, env.stream);
                CHECK_RET(ret == ACL_SUCCESS,
                          LOG_PRINT("[ERROR] rank %d aclmdlRIExecuteAsync failed. ret: %d\n", env.rank, ret);
                          (void)aclmdlRIDestroy(graph); return fail(ret));
                ret = aclrtSynchronizeStreamWithTimeout(env.stream, STREAM_SYNC_TIMEOUT_MS);
                CHECK_RET(
                    ret == ACL_SUCCESS,
                    LOG_PRINT("[ERROR] rank %d sync stream failed at replay warmup %d. ret: %d\n", env.rank, i, ret);
                    (void)aclmdlRIDestroy(graph); return fail(ret));
            }
            for (int32_t r = 0; r < GRAPH_TIMED_REPLAY; r++) {
                ret = aclrtRecordEvent(evtStart, env.stream);
                CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d record start event failed.\n", env.rank);
                          (void)aclmdlRIDestroy(graph); return fail(ret));
                ret = aclmdlRIExecuteAsync(graph, env.stream);
                CHECK_RET(ret == ACL_SUCCESS,
                          LOG_PRINT("[ERROR] rank %d aclmdlRIExecuteAsync failed. ret: %d\n", env.rank, ret);
                          (void)aclmdlRIDestroy(graph); return fail(ret));
                ret = aclrtRecordEvent(evtEnd, env.stream);
                CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d record end event failed.\n", env.rank);
                          (void)aclmdlRIDestroy(graph); return fail(ret));
                ret = aclrtSynchronizeStreamWithTimeout(env.stream, STREAM_SYNC_TIMEOUT_MS);
                CHECK_RET(ret == ACL_SUCCESS,
                          LOG_PRINT("[ERROR] rank %d sync stream failed at replay %d. ret: %d\n", env.rank, r, ret);
                          (void)aclmdlRIDestroy(graph); return fail(ret));
                float ms = 0.0F;
                ret = aclrtEventElapsedTime(&ms, evtStart, evtEnd);
                CHECK_RET(ret == ACL_SUCCESS,
                          LOG_PRINT("[ERROR] rank %d event elapsed failed. ret: %d\n", env.rank, ret);
                          (void)aclmdlRIDestroy(graph); return fail(ret));
                iterMs.push_back(ms / static_cast<float>(g.loop)); // 折算为单算子平均耗时
            }
            (void)aclmdlRIDestroy(graph);
        } else {
            // 单算子模式：逐迭代事件计时
            int32_t totalIter = g.warmup + g.loop;
            for (int32_t i = 0; i < totalIter; i++) {
                ret = aclrtRecordEvent(evtStart, env.stream);
                CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d record start event failed.\n", env.rank);
                          return fail(ret));
                ret = CallBandwidthTestOp(env, xTensor, dstTensor, ws, maxBs, g.mode, g.commAlg.c_str(), g.aivNum,
                                          g.batchTokens, g.drainThreshold, yTensor, cntTensor, workspace,
                                          workspaceAllocSize);
                CHECK_RET(ret == 0, return fail(ret));
                ret = aclrtRecordEvent(evtEnd, env.stream);
                CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d record end event failed.\n", env.rank);
                          return fail(ret));
                // 每迭代同步（对齐 Python 单算子模式 perf 行为），并读取事件耗时
                ret = aclrtSynchronizeStreamWithTimeout(env.stream, STREAM_SYNC_TIMEOUT_MS);
                CHECK_RET(ret == ACL_SUCCESS,
                          LOG_PRINT("[ERROR] rank %d sync stream failed at iter %d. ret: %d\n", env.rank, i, ret);
                          return fail(ret));
                if (i >= g.warmup) {
                    float ms = 0.0F;
                    ret = aclrtEventElapsedTime(&ms, evtStart, evtEnd);
                    CHECK_RET(ret == ACL_SUCCESS,
                              LOG_PRINT("[ERROR] rank %d event elapsed failed. ret: %d\n", env.rank, ret);
                              return fail(ret));
                    iterMs.push_back(ms);
                    if (g.mode == 5) {
                        // mode=5: 读回 kernel 写入 y 的 RTT 原始 cycle 数（[0..1]=uint64, [2]=payload字节）
                        uint64_t rttCycles = 0;
                        ret = aclrtMemcpy(&rttCycles, sizeof(rttCycles), yDev, sizeof(rttCycles),
                                          ACL_MEMCPY_DEVICE_TO_HOST);
                        CHECK_RET(ret == ACL_SUCCESS,
                                  LOG_PRINT("[ERROR] rank %d read RTT result failed. ret: %d\n", env.rank, ret);
                                  return fail(ret));
                        iterRttUs.push_back(static_cast<double>(rttCycles) / static_cast<double>(g.cyclesPerUs));
                    }
                }
            }
        }
    }

    // 收尾同步，防止快的 rank 提前进入下一 config
    if (!barrier.Wait()) {
        cleanup();
        env.ok = false;
        return -1;
    }
    barrierDone = 2;

    cleanup();
    return 0;
}

// 带宽汇总

struct ConfigPerf {
    size_t cfgIdx;
    double meanTimeUs = 0.0;
    double minTimeUs = 0.0;
    double meanBwGbps = 0.0;
    double maxBwGbps = 0.0;
    double singleRankDataKb = 0.0;
};

// RTT 汇总（mode=5）

// 收集全部 rank 某 config 的 RTT(us) 与 e2e 耗时(us)，均只取每 rank 末尾 STAT_TAIL_COUNT 条
static void CollectRttSamples(const std::vector<RankResult>& results, size_t cfgIdx, std::vector<double>& rttUs,
                              std::vector<double>& e2eUs)
{
    for (const auto& r : results) {
        if (cfgIdx >= r.iterRttUsPerConfig.size()) {
            continue;
        }
        const auto& v = r.iterRttUsPerConfig[cfgIdx];
        size_t start = (v.size() > STAT_TAIL_COUNT) ? (v.size() - STAT_TAIL_COUNT) : 0;
        for (size_t i = start; i < v.size(); i++) {
            rttUs.push_back(v[i]);
        }
        if (cfgIdx < r.iterMsPerConfig.size()) {
            const auto& m = r.iterMsPerConfig[cfgIdx];
            size_t mStart = (m.size() > STAT_TAIL_COUNT) ? (m.size() - STAT_TAIL_COUNT) : 0;
            for (size_t i = mStart; i < m.size(); i++) {
                e2eUs.push_back(m[i] * 1000.0); // ms -> us
            }
        }
    }
}

static void SummarizeRttAndPrint(const GlobalArgs& g, const std::vector<TestConfig>& configs,
                                 const std::vector<RankResult>& results)
{
    const int32_t dtypeBytes = DtypeSize(g.dtype);
    const char* algDesc =
        (g.commAlg == "urma") ? "WriteNbi -> Drain end (incl. BatchCommit)" : "DataCopy -> MTE3 end (SyncFunc MTE3_S)";
    LOG_PRINT("\n============================================================\n");
    LOG_PRINT("Bandwidth Test RTT Results (world_size=%d, dtype=%s, comm_alg=%s)\n", g.rankNum, g.dtype.c_str(),
              g.commAlg.c_str());
    LOG_PRINT("mode=5 latency: %s; measured in kernel cycles, /%d cycles per us\n", algDesc, g.cyclesPerUs);
    LOG_PRINT("============================================================\n");
    LOG_PRINT("%-5s %-12s %-14s %-14s %-14s %-14s %-14s\n", "No.", "Payload(B)", "RTT Mean(us)", "RTT Min(us)",
              "RTT P50(us)", "RTT Max(us)", "E2E Mean(us)");
    LOG_PRINT("------------------------------------------------------------------------------------------\n");
    for (size_t c = 0; c < configs.size(); c++) {
        std::vector<double> rttUs;
        std::vector<double> e2eUs;
        CollectRttSamples(results, c, rttUs, e2eUs);
        if (rttUs.empty()) {
            continue;
        }
        double payload = static_cast<double>(configs[c].dataSize) * dtypeBytes;
        std::vector<double> sorted(rttUs);
        std::sort(sorted.begin(), sorted.end());
        double sum = 0.0;
        for (double t : rttUs) {
            sum += t;
        }
        double mean = sum / static_cast<double>(rttUs.size());
        double p50 = sorted[sorted.size() / 2];
        double e2eMean = 0.0;
        if (!e2eUs.empty()) {
            for (double t : e2eUs) {
                e2eMean += t;
            }
            e2eMean /= static_cast<double>(e2eUs.size());
        }
        LOG_PRINT("%-5zu %-12.0f %-14.3f %-14.3f %-14.3f %-14.3f %-14.3f\n", c + 1, payload, mean, sorted.front(), p50,
                  sorted.back(), e2eMean);
    }
    LOG_PRINT("============================================================\n");
}

static void SummarizeAndPrint(const GlobalArgs& g, const std::vector<TestConfig>& configs,
                              const std::vector<RankResult>& results)
{
    if (g.mode == 5) {
        SummarizeRttAndPrint(g, configs, results);
        return;
    }
    std::vector<ConfigPerf> perfs;
    int32_t ws = g.rankNum;
    int32_t dtypeBytes = DtypeSize(g.dtype);

    for (size_t c = 0; c < configs.size(); c++) {
        // 合并所有 rank 的迭代耗时；每 rank 只取末尾 STAT_TAIL_COUNT 条（对齐 Python tail(50)）
        std::vector<double> allMs;
        for (const auto& r : results) {
            if (c >= r.iterMsPerConfig.size()) {
                continue;
            }
            const auto& v = r.iterMsPerConfig[c];
            size_t start = (v.size() > STAT_TAIL_COUNT) ? (v.size() - STAT_TAIL_COUNT) : 0;
            for (size_t i = start; i < v.size(); i++) {
                allMs.push_back(v[i]);
            }
        }
        if (allMs.empty()) {
            continue;
        }
        double sum = 0.0;
        double mn = allMs[0];
        for (double t : allMs) {
            sum += t;
            mn = std::min(mn, t);
        }
        ConfigPerf p;
        p.cfgIdx = c;
        p.meanTimeUs = (sum / allMs.size()) * 1000.0; // ms -> us
        p.minTimeUs = mn * 1000.0;

        double dataSizeBytes = static_cast<double>(configs[c].dataSize) * dtypeBytes;
        double bs = static_cast<double>(configs[c].bs);
        int64_t peers = (g.peersPerJetty > 0) ? g.peersPerJetty : (ws - 1);
        double singleRankDataBytes = 0.0;
        if (g.mode == 0 || g.mode == 1) {
            // 业务模式：均衡分布下发给自己的部分不跨链路
            singleRankDataBytes = bs * dataSizeBytes * (static_cast<double>(ws - 1) / ws);
        } else if (g.mode == 2) {
            if (g.commAlg == "urma") {
                // URMA Win 打流：每 rank 发送 floor(BS/W) 个 token 到 W-1 个远端，忽略除法余数
                singleRankDataBytes = std::floor(bs / ws) * (ws - 1) * dataSizeBytes;
            } else {
                // MTE 裸写打流：全部 token 轮转写远端（含 mode=1 下落本地的部分），链路字节不折减
                singleRankDataBytes = bs * dataSizeBytes;
            }
        } else if (g.mode == 3) {
            // 共享 mode 3：每个 Jetty 向 peers 个远端发送完整 BS
            singleRankDataBytes = static_cast<double>(g.sharedJettyNum * configs[c].bs * peers) * dataSizeBytes;
        } else {
            // mode 4：每远端一个 Jetty，每个 Jetty 发送完整 BS
            singleRankDataBytes = bs * (ws - 1) * dataSizeBytes;
        }
        double totalDataBytes = singleRankDataBytes * ws;
        double gb = 1024.0 * 1024.0 * 1024.0;
        p.meanBwGbps = (totalDataBytes / (p.meanTimeUs / 1e6)) / gb / ws;
        p.maxBwGbps = (totalDataBytes / (p.minTimeUs / 1e6)) / gb / ws;
        p.singleRankDataKb = singleRankDataBytes / 1024.0;
        perfs.push_back(p);
    }

    LOG_PRINT("\n============================================================\n");
    LOG_PRINT("Bandwidth Test Performance Results (world_size=%d, mode=%d, dtype=%s, comm_alg=%s)\n", ws, g.mode,
              g.dtype.c_str(), g.commAlg.c_str());
    if (g.mode == 2) {
        LOG_PRINT(
            "mode=2 Win stream (%s): rank data = %s\n", g.commAlg.c_str(),
            (g.commAlg == "urma") ? "floor(BS/W)*(W-1)*H*dtype bytes" : "BS*H*dtype bytes (all tokens to remote)");
    } else if (g.mode == 3) {
        LOG_PRINT("mode=3 shared jetty: rank data = shared_jetty_num*BS*peers*H*dtype bytes\n");
    } else if (g.mode == 4) {
        LOG_PRINT("mode=4 one jetty per peer: rank data = BS*(W-1)*H*dtype bytes\n");
    }
    LOG_PRINT("============================================================\n");
    LOG_PRINT("%-5s %-6s %-10s %-16s %-16s %-16s %-14s\n", "No.", "BS", "H", "Total Data(KB)", "Mean BW(GB/s)",
              "Max BW(GB/s)", "Mean Time(us)");
    LOG_PRINT("------------------------------------------------------------------------------------------\n");
    double maxBw = 0.0;
    const ConfigPerf* maxP = nullptr;
    for (const auto& p : perfs) {
        const auto& cfg = configs[p.cfgIdx];
        LOG_PRINT("%-5zu %-6d %-10d %-16.4f %-16.2f %-16.2f %-14.2f\n", p.cfgIdx + 1, cfg.bs, cfg.dataSize,
                  p.singleRankDataKb, p.meanBwGbps, p.maxBwGbps, p.meanTimeUs);
        if (p.maxBwGbps > maxBw) {
            maxBw = p.maxBwGbps;
            maxP = &p;
        }
    }
    if (maxP != nullptr) {
        const auto& cfg = configs[maxP->cfgIdx];
        LOG_PRINT("\nMaximum Bandwidth: %.2f GB/s (H=%d, Total Data=%.4f KB, Mean Time=%.2f us)\n", maxBw, cfg.dataSize,
                  maxP->singleRankDataKb, maxP->meanTimeUs);
    }
    LOG_PRINT("============================================================\n");
}

// 参数解析

static void PrintUsage(const char* prog)
{
    LOG_PRINT("Usage: %s [options]\n", prog);
    LOG_PRINT("Options (one process per device, launch via run_multi_host.sh):\n");
    LOG_PRINT("  --server_num=N   total host count, required (1 for single host)\n");
    LOG_PRINT("  --server_index=M host index of this machine, [0, server_num)\n");
    LOG_PRINT("  --rank_per_dev=D device count per host, default 8\n");
    LOG_PRINT("  --local_dev=D    device id bound to this process, [0, rank_per_dev), required\n");
    LOG_PRINT("  --master_ip=S    IP of the host where rank 0 runs, default 127.0.0.1\n");
    LOG_PRINT("  --master_port=P  TCP port for root-info exchange, default 50001\n");
    LOG_PRINT("Common options:\n");
    LOG_PRINT("  --mode=N         0: precision (full flow + golden check), 1: business send bandwidth test,\n");
    LOG_PRINT(
        "                   2: Win stream (mte or urma), 3: every jetty sends full BS to all peers (shared jetty),\n");
    LOG_PRINT("                   4: one jetty per remote rank, sends full BS (shared jetty),\n");
    LOG_PRINT("                   5: RTT latency test (mte: DataCopy -> MTE3 end; urma: WriteNbi -> Drain end),\n");
    LOG_PRINT("                   default 1\n");
    LOG_PRINT("  --dtype=S        fp16 / bf16, default fp16\n");
    LOG_PRINT("  --comm_alg=S     comm algorithm, mte or urma, default mte\n");
    LOG_PRINT("  --aiv_num=N      aiv core num, <=0 means platform full cores, default -1\n");
    LOG_PRINT("  --batch_tokens=N urma WQEs per commit, 0 (default) = auto by UB capacity; mte must be 0\n");
    LOG_PRINT("  --drain_threshold=N urma max outstanding WQEs per channel before Drain, default 8192\n");
    LOG_PRINT(
        "  --shared_jetty=0/1  use the URMA shared-Jetty kernel and context (requires --comm_alg=urma), default 0\n");
    LOG_PRINT(
        "  --shared_jetty_num=N number of shared jettys and sending AIVs, in [1, min(aiv_num, 56)], default 1;\n");
    LOG_PRINT("                      mode=4 ignores it and requires world_size-1\n");
    LOG_PRINT("  --shared_jetty_comm_level=N link selection: 0=intra-domain UB_CTP + inter-domain UB_RTP,\n");
    LOG_PRINT("                      1=all UB_CTP, 2=all UB_RTP, default 0\n");
    LOG_PRINT(
        "  --peers_per_jetty=N mode 3 remote count per jetty, 0=all remotes (other modes require 0), default 0\n");
    LOG_PRINT("  --loop=N         perf iterations, default 100\n");
    LOG_PRINT("  --warmup=N       warmup iterations, default 5\n");
    LOG_PRINT("  --graph=0/1      1: aclgraph capture/replay mode (mode=1/2/3/4 only, requires CANN with\n");
    LOG_PRINT("                   aclmdlRI capture APIs); default 0\n");
    LOG_PRINT("  --cycles_per_us=N mode=5 cycle->us conversion for kernel GetSystemCycle; default 1000\n");
    LOG_PRINT("                   rerun with the corrected value)\n");
    LOG_PRINT("  --configs=S      all: built-in 17 configs (default); single: use --bs/--data_size/--max_bs\n");
    LOG_PRINT("  --bs=N           token count (single config), default 2\n");
    LOG_PRINT("  --data_size=N    hidden size H (single config), default 8192\n");
    LOG_PRINT("  --max_bs=N       max batch size (single config), default = bs\n");
    LOG_PRINT("  --hccl_buffsize=N HCCL_BUFFSIZE in MB; 0 (default) = auto-calc by Python formula\n");
    LOG_PRINT("  --check=0/1      mode 0: golden comparison; mode 2/3/4 shared-jetty: remote-set check on\n");
    LOG_PRINT("                   stream flags (fails the run when peer selection is wrong), default 1\n");
    LOG_PRINT("  --help           show this help\n");
    LOG_PRINT("Examples (unified entry run_multi_host.sh, one process per device):\n");
    LOG_PRINT("  # single host, 8 devices, bandwidth test\n");
    LOG_PRINT("  bash examples/run_multi_host.sh --mode=1 --configs=all\n");
    LOG_PRINT("  # single host, aclgraph mode bandwidth test\n");
    LOG_PRINT("  bash examples/run_multi_host.sh --mode=1 --configs=all --graph=1\n");
    LOG_PRINT("  # Win stream (compare with --mode=1 on same config to separate protocol overhead)\n");
    LOG_PRINT(
        "  bash examples/run_multi_host.sh --comm_alg=urma --mode=2 --configs=single --bs=8192 --data_size=8192\n");
    LOG_PRINT("  # shared jetty: every jetty sends full BS to all peers (mode 3) / one jetty per peer (mode 4)\n");
    LOG_PRINT("  bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=4 --mode=3 "
              "--configs=all\n");
    LOG_PRINT("  bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --mode=4 --configs=single --bs=512 "
              "--data_size=8192\n");
    LOG_PRINT("  # single host, precision test\n");
    LOG_PRINT("  bash examples/run_multi_host.sh --mode=0 --configs=single --bs=2 --data_size=8192\n");
    LOG_PRINT("  # RTT latency test, 512B payload (fp16 H=256): mte / urma\n");
    LOG_PRINT("  bash examples/run_multi_host.sh --comm_alg=mte --mode=5 --configs=single --bs=1 --data_size=256 "
              "--loop=1000\n");
    LOG_PRINT("  bash examples/run_multi_host.sh --comm_alg=urma --mode=5 --configs=single --bs=1 --data_size=256 "
              "--loop=1000\n");
    LOG_PRINT("  # direct binary (one process per device; repeat with --local_dev=1..7 on this host):\n");
    LOG_PRINT("  %s --server_num=1 --server_index=0 --rank_per_dev=8 --local_dev=0 --mode=1 --configs=all\n", prog);
    LOG_PRINT("  # multi host (on each host, one process per device is started by run_multi_host.sh)\n");
    LOG_PRINT("  %s --server_num=2 --server_index=0 --rank_per_dev=8 --local_dev=0 --master_ip=<ip>\n", prog);
    LOG_PRINT("  #   (run_multi_host.sh auto-fills server_num/server_index/master_ip from\n");
    LOG_PRINT("  #    BANDWIDTH_TEST_SERVER_NUM/SERVER_INDEX/MASTER_IP or VC_WORKER_NUM/VC_TASK_INDEX)\n");
    LOG_PRINT("  # multi host MTE (same supernode/UB domain): provide a ready-made HCCL rank table json\n");
    LOG_PRINT("  #   on each host (Ascend950 requires version=2.0 + driver topo; v1.0 is rejected):\n");
    LOG_PRINT("  %s --server_num=2 --server_index=0 --rank_per_dev=8 --local_dev=0 --master_ip=<ip> \\\n", prog);
    LOG_PRINT("      --cluster_file=<ranktable.json> --comm_alg=mte --mode=1\n");
    LOG_PRINT("  #   RANK_TABLE_FILE=<ranktable.json> is also honored; otherwise use --comm_alg=urma cross-host\n");
}

static bool ParseArgs(int argc, char* argv[], GlobalArgs& g)
{
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto value = [&arg](const std::string& key) -> std::string { return arg.substr(key.size()); };
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            exit(0);
        } else if (arg.rfind("--server_num=", 0) == 0) {
            g.serverNum = atoi(value("--server_num=").c_str());
        } else if (arg.rfind("--server_index=", 0) == 0) {
            g.serverIndex = atoi(value("--server_index=").c_str());
        } else if (arg.rfind("--rank_per_dev=", 0) == 0) {
            g.rankPerDev = atoi(value("--rank_per_dev=").c_str());
        } else if (arg.rfind("--local_dev=", 0) == 0) {
            g.localDev = atoi(value("--local_dev=").c_str());
        } else if (arg.rfind("--master_ip=", 0) == 0) {
            g.masterIp = value("--master_ip=");
        } else if (arg.rfind("--master_port=", 0) == 0) {
            g.masterPort = atoi(value("--master_port=").c_str());
        } else if (arg.rfind("--cluster_file=", 0) == 0) {
            g.clusterFile = value("--cluster_file=");
        } else if (arg.rfind("--host_ip=", 0) == 0 || arg.rfind("--dev_ip=", 0) == 0) {
            // 兼容旧脚本：自动探测/自动生成 rank table 已删除，这两个参数不再生效。
            // 需要 rank table 时请改用 --cluster_file / RANK_TABLE_FILE（v2.0）。
            LOG_PRINT("[WARN] %s is deprecated and ignored; use --cluster_file for a v2.0 rank table\n", arg.c_str());
        } else if (arg.rfind("--mode=", 0) == 0) {
            g.mode = atoi(value("--mode=").c_str());
        } else if (arg.rfind("--dtype=", 0) == 0) {
            g.dtype = value("--dtype=");
        } else if (arg.rfind("--comm_alg=", 0) == 0) {
            g.commAlg = value("--comm_alg=");
        } else if (arg.rfind("--aiv_num=", 0) == 0) {
            g.aivNum = atoll(value("--aiv_num=").c_str());
        } else if (arg.rfind("--batch_tokens=", 0) == 0) {
            g.batchTokens = atoll(value("--batch_tokens=").c_str());
        } else if (arg.rfind("--drain_threshold=", 0) == 0) {
            g.drainThreshold = atoll(value("--drain_threshold=").c_str());
        } else if (arg.rfind("--shared_jetty=", 0) == 0) {
            g.sharedJetty = (atoi(value("--shared_jetty=").c_str()) != 0);
        } else if (arg.rfind("--shared_jetty_num=", 0) == 0) {
            g.sharedJettyNum = atoll(value("--shared_jetty_num=").c_str());
        } else if (arg.rfind("--shared_jetty_comm_level=", 0) == 0) {
            g.sharedJettyCommLevel = atoll(value("--shared_jetty_comm_level=").c_str());
        } else if (arg.rfind("--peers_per_jetty=", 0) == 0) {
            g.peersPerJetty = atoll(value("--peers_per_jetty=").c_str());
        } else if (arg.rfind("--loop=", 0) == 0) {
            g.loop = atoi(value("--loop=").c_str());
        } else if (arg.rfind("--warmup=", 0) == 0) {
            g.warmup = atoi(value("--warmup=").c_str());
        } else if (arg.rfind("--configs=", 0) == 0) {
            g.multiConfig = (value("--configs=") == "all");
        } else if (arg.rfind("--bs=", 0) == 0) {
            g.bs = atoi(value("--bs=").c_str());
        } else if (arg.rfind("--data_size=", 0) == 0) {
            g.dataSize = atoi(value("--data_size=").c_str());
        } else if (arg.rfind("--max_bs=", 0) == 0) {
            g.maxBs = atoi(value("--max_bs=").c_str());
        } else if (arg.rfind("--hccl_buffsize=", 0) == 0) {
            g.hcclBuffsizeMb = atoi(value("--hccl_buffsize=").c_str());
        } else if (arg.rfind("--check=", 0) == 0) {
            g.check = (atoi(value("--check=").c_str()) != 0);
        } else if (arg.rfind("--graph=", 0) == 0) {
            g.graphMode = atoi(value("--graph=").c_str());
        } else if (arg.rfind("--cycles_per_us=", 0) == 0) {
            g.cyclesPerUs = atoi(value("--cycles_per_us=").c_str());
        } else {
            LOG_PRINT("[ERROR] unknown argument: %s (see --help)\n", arg.c_str());
            return false;
        }
    }

    // 每机每卡一个进程：--server_num/--server_index/--local_dev 必填
    // （统一入口 run_multi_host.sh 会自动填充；world size 不受单机卡数限制）
    if (g.serverNum <= 0) {
        LOG_PRINT("[ERROR] --server_num is required (one process per device; "
                  "launch via examples/run_multi_host.sh)\n");
        return false;
    }
    if (g.serverIndex < 0 || g.serverIndex >= g.serverNum) {
        LOG_PRINT("[ERROR] --server_index must be in [0, server_num)\n");
        return false;
    }
    if (g.rankPerDev < 1 || g.rankPerDev > 64) {
        LOG_PRINT("[ERROR] --rank_per_dev must be in [1, 64]\n");
        return false;
    }
    if (g.localDev < 0 || g.localDev >= g.rankPerDev) {
        LOG_PRINT("[ERROR] --local_dev must be in [0, rank_per_dev)\n");
        return false;
    }
    g.rankNum = g.serverNum * g.rankPerDev; // world size
    // 外部输入派生量的入口校验：rankNum 用作固定容量数组（SharedJettyContext::epHcclBuffer_ 等，
    // SJ_MAX_RANKS=1024，与 kernel 侧 HCCL_MAX_RANK_SIZE 一致）的循环上界，超界会越界写栈上结构体；
    // <=0 同时拦截 server_num*rank_per_dev 的整型溢出回绕
    if (g.rankNum <= 0 || g.rankNum > static_cast<int>(SJ_MAX_RANKS)) {
        LOG_PRINT("[ERROR] world size (server_num * rank_per_dev = %d) must be in [1, %u]"
                  " (HCCL max rank size, shared-jetty context capacity)\n",
                  g.rankNum, SJ_MAX_RANKS);
        return false;
    }
    if (g.mode < 0 || g.mode > 5) {
        LOG_PRINT("[ERROR] --mode must be in [0, 5]\n");
        return false;
    }
    if (g.commAlg != "mte" && g.commAlg != "urma" && g.commAlg != "") {
        LOG_PRINT("[ERROR] --comm_alg must be mte or urma\n");
        return false;
    }
    if (g.batchTokens < 0) {
        LOG_PRINT("[ERROR] --batch_tokens must be >= 0\n");
        return false;
    }
    if (g.drainThreshold <= 0) {
        LOG_PRINT("[ERROR] --drain_threshold must be > 0\n");
        return false;
    }
    if (g.sharedJetty) {
        if (g.commAlg != "urma") {
            LOG_PRINT("[ERROR] --shared_jetty requires --comm_alg=urma\n");
            return false;
        }
        if (g.sharedJettyNum < 1 || g.sharedJettyNum > 56) {
            LOG_PRINT("[ERROR] --shared_jetty_num must be in [1, 56]\n");
            return false;
        }
        if (g.sharedJettyCommLevel < 0 || g.sharedJettyCommLevel > 2) {
            LOG_PRINT("[ERROR] --shared_jetty_comm_level must be 0, 1 or 2\n");
            return false;
        }
        if (g.aivNum > 0 && g.sharedJettyNum > g.aivNum) {
            LOG_PRINT("[ERROR] --shared_jetty_num must not exceed --aiv_num\n");
            return false;
        }
    }
    if ((g.mode == 3 || g.mode == 4) && g.commAlg != "urma") {
        LOG_PRINT("[ERROR] --mode=3/4 (shared jetty) requires --comm_alg=urma\n");
        return false;
    }
    if (g.mode == 5) {
        if (g.rankNum <= 1) {
            LOG_PRINT("[ERROR] --mode=5 (RTT latency) requires world_size > 1\n");
            return false;
        }
        if (g.sharedJetty) {
            LOG_PRINT("[ERROR] --mode=5 does not support --shared_jetty\n");
            return false;
        }
        if (g.graphMode != 0) {
            LOG_PRINT("[ERROR] --graph=1 is not supported with --mode=5\n");
            return false;
        }
        // kernel 会把 RTT 结果(12字节)写入 y 头部, payload 行宽须覆盖该区域
        if (!g.multiConfig && static_cast<int64_t>(g.dataSize) * DtypeSize(g.dtype) < 16) {
            LOG_PRINT("[ERROR] --mode=5 requires data_size * dtype_size >= 16 bytes\n");
            return false;
        }
    }
    if (g.mode >= 3 && g.mode <= 4 && !g.sharedJetty) {
        LOG_PRINT("[ERROR] --mode=3/4 requires --shared_jetty=1\n");
        return false;
    }
    if (g.mode == 3 && g.rankNum <= 1) {
        LOG_PRINT("[ERROR] --mode=3 requires world_size > 1\n");
        return false;
    }
    if (g.mode == 4 && (g.rankNum <= 1 || g.sharedJettyNum != g.rankNum - 1)) {
        LOG_PRINT("[ERROR] --mode=4 requires world_size > 1 and --shared_jetty_num=world_size-1\n");
        return false;
    }
    if (g.peersPerJetty != 0) {
        if (g.mode != 3 || !g.sharedJetty || g.peersPerJetty < 1 || g.peersPerJetty >= g.rankNum) {
            LOG_PRINT("[ERROR] --peers_per_jetty requires shared-jetty mode 3 and must be in [1, world_size)\n");
            return false;
        }
    }
    if (g.commAlg != "urma") {
        if (g.batchTokens != 0) {
            LOG_PRINT("[ERROR] --batch_tokens is only supported with --comm_alg=urma\n");
            return false;
        }
    }
    if (g.maxBs < 0) {
        g.maxBs = g.bs; // 未显式传 --max_bs 时默认等于 bs，须在 urma 约束校验前归一化
    }
    if (g.commAlg == "urma" && !g.multiConfig) {
        if (g.maxBs != g.bs) {
            LOG_PRINT("[ERROR] urma requires --max_bs == --bs\n");
            return false;
        }
        if (g.dataSize % URMA_HIDDEN_ALIGN != 0 || g.dataSize >= URMA_MAX_HIDDEN) {
            LOG_PRINT("[ERROR] urma requires --data_size divisible by 16 and < 32768\n");
            return false;
        }
    }
    // urma mode 2 每对端打流 floor(bs/world_size) 个 token（kernel 侧 axisBS_/epWorldSize_ 截断，
    // 带宽口径同公式），bs 非整除时尾数 token 不参与打流，提前告警避免"配 100 打 96"的静默差异
    if (g.commAlg == "urma" && g.mode == 2) {
        if (!g.multiConfig) {
            int32_t perPeer = g.bs / g.rankNum;
            if (g.bs % g.rankNum != 0) {
                LOG_PRINT("[WARN] urma mode 2 streams floor(bs/world_size) tokens per peer: bs=%d, world_size=%d "
                          "-> %d tokens/peer, %d tokens/rank to %d peers (last %d tokens dropped)\n",
                          g.bs, g.rankNum, perPeer, perPeer * (g.rankNum - 1), g.rankNum - 1, g.bs % g.rankNum);
            }
        } else {
            LOG_PRINT("[WARN] urma mode 2 streams floor(bs/world_size) tokens per peer; built-in configs with "
                      "bs < world_size (%d) stream no payload tokens\n",
                      g.rankNum);
        }
    }
    if (g.graphMode != 0 && g.graphMode != 1) {
        LOG_PRINT("[ERROR] --graph must be 0 or 1\n");
        return false;
    }
    if (g.graphMode == 1 && g.mode == 0) {
        LOG_PRINT("[ERROR] --graph=1 is only supported with perf modes (--mode=1/2/3/4)\n");
        return false;
    }
    if (g.hcclBuffsizeMb < 0) {
        LOG_PRINT("[ERROR] --hccl_buffsize must be >= 0\n");
        return false;
    }
    if (g.dtype != "fp16" && g.dtype != "bf16") {
        LOG_PRINT("[ERROR] --dtype must be fp16/bf16\n");
        return false;
    }
    if (g.loop < 1 || g.warmup < 0 || g.loop <= g.warmup) {
        LOG_PRINT("[ERROR] require 0 <= warmup < loop\n");
        return false;
    }
    if (g.cyclesPerUs <= 0) {
        LOG_PRINT("[ERROR] --cycles_per_us must be > 0\n");
        return false;
    }
    if (!g.multiConfig) {
        if (g.bs < 1 || g.dataSize < 1) {
            LOG_PRINT("[ERROR] --bs and --data_size must be positive\n");
            return false;
        }
        if (g.maxBs < g.bs) {
            LOG_PRINT("[ERROR] --max_bs must be >= bs\n");
            return false;
        }
    }
    if (g.mode == 0 && g.multiConfig) {
        LOG_PRINT("[WARN] mode=0 with --configs=all: golden data is large, suggest --configs=single with small bs\n");
    }
    return true;
}

// 多机多进程模式主流程

// 当前 SoC 是否为 Ascend 950（A5）。950 的 rank table 格式与 A2/A3 不同：
// 官方要求 version=2.0（rank_list / level_list，且需配合 /usr/local/Ascend/driver/topo
// 下的拓扑文件）；只有 server_list/device_ip 的 v1.0 json 会被 HCCL 拒绝。
static bool IsAscend950Soc()
{
    const char* socName = aclrtGetSocName();
    return socName != nullptr && strstr(socName, "950") != nullptr;
}

// 简易读取 rank table json 顶层的 "version" 字段（只扫文件开头，不引入 json 依赖）。
// 返回 "1.0"/"1.2"/"2.0" 等；读不到返回空串。
static std::string ReadRankTableVersion(const std::string& path)
{
    FILE* fp = fopen(path.c_str(), "r");
    if (fp == nullptr) {
        return "";
    }
    char buf[8192];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    (void)fclose(fp);
    buf[n] = '\0';
    const char* key = strstr(buf, "\"version\"");
    if (key == nullptr) {
        return "";
    }
    const char* p = strchr(key, ':');
    if (p == nullptr) {
        return "";
    }
    ++p;
    while (*p == ' ' || *p == '\t' || *p == '"' || *p == '\r' || *p == '\n') {
        ++p;
    }
    const char* q = p;
    while (*q != '\0' && *q != '"' && *q != ',' && *q != '}' && *q != '\r' && *q != '\n' && *q != ' ') {
        ++q;
    }
    return std::string(p, q);
}

// 每台机器每张卡各起一个进程（由 run_multi_host.sh 或手动启动），进程间通过 TCP 交换
// HcclRootInfo，再用 HcclCommInitRootInfo/HcclCommInitRootInfoConfig 建跨机通信域（多机默认 legacy，对齐
// torch_npu）。global rank = server_index * rank_per_dev + local_dev。
static int RunMultiHostMain(const GlobalArgs& g, const std::vector<TestConfig>& configs)
{
    const int32_t worldSize = g.rankNum; // ParseArgs 中已设置为 serverNum * rankPerDev
    const int32_t myRank = g.serverIndex * g.rankPerDev + g.localDev;
    LOG_PRINT("[INFO] multi-host mode: rank %d/%d, local_dev %d, master %s:%d\n", myRank, worldSize, g.localDev,
              g.masterIp.c_str(), g.masterPort);

    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclInit failed. ret: %d\n", myRank, ret); return ret);

    // 前置失败路径的兜底清理（完整清理在流程尾部）
    auto releaseRes = [&]() {
        (void)aclrtResetDevice(g.localDev);
        (void)aclFinalize();
    };

    RankEnv env;
    env.rank = myRank;
    ret = aclrtSetDevice(g.localDev);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[ERROR] rank %d aclrtSetDevice(%d) failed. ret: %d\n", myRank, g.localDev, ret);
              releaseRes(); return ret);
    ret = aclrtCreateContext(&env.context, g.localDev);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclrtCreateContext failed. ret: %d\n", myRank, ret);
              releaseRes(); return ret);
    ret = aclrtCreateStream(&env.stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclrtCreateStream failed. ret: %d\n", myRank, ret);
              releaseRes(); return ret);

    // TCP 交换 HcclRootInfo（master_ip 上的 rank0 进程负责生成与广播）
    TcpExchanger exchanger(myRank, worldSize, g.masterIp, static_cast<uint16_t>(g.masterPort));
    CHECK_RET(exchanger.ConnectPeers(), LOG_PRINT("[ERROR] rank %d tcp connect failed\n", myRank); releaseRes();
              return -1);
    HcclRootInfo rootInfo;
    CHECK_RET(exchanger.ExchangeRootInfo(rootInfo), LOG_PRINT("[ERROR] rank %d exchange rootInfo failed\n", myRank);
              releaseRes(); return -1);

    // 建域方式：与 torch_npu 的 init_process_group(tcp://...) 对齐
    // 默认直接用 rootInfo 建域（HcclCommInitRootInfo / Config），不再自动探测 host/dev IP，
    // 也不再自动生成 v1.0 rank table：950 只接受 v2.0 rank table，而且自动探测在两机结果
    // 不一致时会让部分 rank 多做一次 cluster-info 交换，rank0 等不齐对端会挂到超时。
    // 需要 rank table 时显式提供 --cluster_file= 或 RANK_TABLE_FILE / HCCL_RANK_TABLE_FILE
    // （两机同内容的 v2.0 文件，路径只需本机可读）。
    std::string clusterFile = g.clusterFile;
    if (clusterFile.empty()) {
        const char* envFile = getenv("BANDWIDTH_TEST_CLUSTER_FILE");
        if (envFile != nullptr) {
            clusterFile = envFile;
        }
    }
    if (clusterFile.empty()) {
        const char* envRankTable = getenv("RANK_TABLE_FILE");
        if (envRankTable == nullptr || envRankTable[0] == '\0') {
            envRankTable = getenv("HCCL_RANK_TABLE_FILE");
        }
        if (envRankTable != nullptr && envRankTable[0] != '\0') {
            clusterFile = envRankTable;
            LOG_PRINT("[INFO] rank %d use RANK_TABLE_FILE from env: %s\n", myRank, clusterFile.c_str());
        }
    }
    if (clusterFile.empty()) {
        LOG_PRINT("[INFO] rank %d no cluster info given; use rootInfo (torch_npu-compatible)\n", myRank);
    } else {
        LOG_PRINT("[INFO] rank %d use cluster info file: %s\n", myRank, clusterFile.c_str());
    }

    // 建立跨机 HCCL 通信域：有 cluster info 时优先 HcclCommInitClusterInfoConfig
    // （与 torch_npu 一致，能传 hcclWorldRankID），失败再试无 config 的旧接口；
    // 都失败或没有 cluster info 时走 rootInfo（与 torch_npu 未设置 RANK_TABLE_FILE 时一致）。
    HcclComm comm = nullptr;
    HcclResult hcclRet = HCCL_SUCCESS;
    auto initClusterInfoFn =
        reinterpret_cast<HcclCommInitClusterInfoFn>(dlsym(RTLD_DEFAULT, "HcclCommInitClusterInfo"));
    auto initClusterInfoCfgFn =
        reinterpret_cast<HcclCommInitClusterInfoConfigFn>(dlsym(RTLD_DEFAULT, "HcclCommInitClusterInfoConfig"));
    if (!clusterFile.empty() && (initClusterInfoCfgFn != nullptr || initClusterInfoFn != nullptr)) {
        const std::string rankTableVersion = ReadRankTableVersion(clusterFile);
        if (!rankTableVersion.empty()) {
            LOG_PRINT("[INFO] rank %d rank table version: %s (%s)\n", myRank, rankTableVersion.c_str(),
                      clusterFile.c_str());
        }
        if (IsAscend950Soc() && !rankTableVersion.empty() && rankTableVersion.rfind("2.", 0) != 0) {
            LOG_PRINT("[WARN] rank %d Ascend950 expects rank table version 2.0, got %s; "
                      "HcclCommInitClusterInfo* will likely fail (check super_device_id/rank_list/level_list).\n",
                      myRank, rankTableVersion.c_str());
        }
        HcclCommConfig config;
        HcclCommConfigInit(&config);
        config.hcclWorldRankID = static_cast<uint32_t>(myRank);
        if (initClusterInfoCfgFn != nullptr) {
            hcclRet = initClusterInfoCfgFn(clusterFile.c_str(), static_cast<uint32_t>(myRank), &config, &comm);
            LOG_PRINT("[INFO] rank %d HcclCommInitClusterInfoConfig ret=%d (file: %s)\n", myRank,
                      static_cast<int>(hcclRet), clusterFile.c_str());
        } else {
            hcclRet = initClusterInfoFn(clusterFile.c_str(), static_cast<uint32_t>(myRank), &comm);
            LOG_PRINT("[INFO] rank %d HcclCommInitClusterInfo ret=%d (file: %s)\n", myRank, static_cast<int>(hcclRet),
                      clusterFile.c_str());
        }
        if (hcclRet == HCCL_SUCCESS && comm != nullptr) {
            LOG_PRINT("[INFO] rank %d cluster-info comm init ok (file: %s)\n", myRank, clusterFile.c_str());
        } else {
            LOG_PRINT("[WARN] rank %d cluster-info comm init failed. ret: %d, fallback to rootInfo init\n", myRank,
                      static_cast<int>(hcclRet));
            if (IsAscend950Soc()) {
                LOG_PRINT("[WARN] rank %d Ascend950 needs a version=2.0 rank table (rank_list/level_list, "
                          "matching /usr/local/Ascend/driver/topo). Check the json format; see "
                          "docs/zh/user_guide/cluster_info_config/rank_table_config_a5.md in the HCCL doc.\n",
                          myRank);
            }
            comm = nullptr;
        }
    }
    if (comm == nullptr) {
        auto initRootInfoFn = reinterpret_cast<HcclCommInitRootInfoFn>(dlsym(RTLD_DEFAULT, "HcclCommInitRootInfo"));

        auto tryConfig = [&]() {
            HcclCommConfig config;
            HcclCommConfigInit(&config);
            config.hcclWorldRankID = static_cast<uint32_t>(myRank);
            comm = nullptr;
            hcclRet = HcclCommInitRootInfoConfig(static_cast<uint32_t>(worldSize), &rootInfo,
                                                 static_cast<uint32_t>(myRank), &config, &comm);
            LOG_PRINT("[INFO] rank %d HcclCommInitRootInfoConfig ret: %d\n", myRank, static_cast<int>(hcclRet));
        };
        auto tryLegacy = [&]() {
            if (initRootInfoFn == nullptr) {
                return;
            }
            comm = nullptr;
            hcclRet = initRootInfoFn(static_cast<uint32_t>(worldSize), &rootInfo, static_cast<uint32_t>(myRank), &comm);
            LOG_PRINT("[INFO] rank %d HcclCommInitRootInfo ret: %d\n", myRank, static_cast<int>(hcclRet));
        };

        // 与 torch_npu ProcessGroupHCCL 对齐：torch 未显式设置 commName 时走
        // HcclCommInitRootInfo（无 config），只有设置 commName 等选项时才走 Config 变体。
        // 部分 CANN/拓扑上 Config 变体跨机建域会返回 HCCL_E_NETWORK(19)，因此多机默认
        // 优先 legacy；单机保持原 Config 路径。可用 BANDWIDTH_TEST_ROOTINFO_API=config
        // 或 legacy 强制指定。
        bool legacyFirst = (g.serverNum > 1);
        const char* apiEnv = getenv("BANDWIDTH_TEST_ROOTINFO_API");
        if (apiEnv != nullptr && apiEnv[0] != '\0') {
            legacyFirst = (strcmp(apiEnv, "legacy") == 0);
        }
        if (legacyFirst) {
            tryLegacy();
            if (hcclRet != HCCL_SUCCESS || comm == nullptr) {
                LOG_PRINT("[WARN] rank %d legacy rootInfo init failed, retry with Config\n", myRank);
                tryConfig();
            }
        } else {
            tryConfig();
            if (hcclRet != HCCL_SUCCESS || comm == nullptr) {
                LOG_PRINT("[WARN] rank %d Config rootInfo init failed, fallback to legacy\n", myRank);
                tryLegacy();
            }
        }
    }
    CHECK_RET(hcclRet == HCCL_SUCCESS && comm != nullptr,
              LOG_PRINT("[ERROR] rank %d hccl comm init failed. ret: %d\n", myRank, static_cast<int>(hcclRet));
              exchanger.Close(); releaseRes(); return -1);
    errno_t memRet = memset_s(&rootInfo, sizeof(rootInfo), 0,
                              sizeof(rootInfo)); // 建域成功后清除（对齐 apace ST 习惯；memset_s 保证清零不被优化消除）
    CHECK_RET(memRet == EOK, LOG_PRINT("[ERROR] rank %d memset_s rootInfo failed. ret: %d\n", myRank, memRet);
              (void)HcclCommDestroy(comm); exchanger.Close(); releaseRes(); return -1);
    env.hcclComm = comm;
    env.ok = true;

    // 部分头文件版本未导出 HcclGetCommName 声明，运行时 dlsym 从已链接的 libhccl 解析
    auto getCommNameFn = reinterpret_cast<HcclGetCommNameFn>(dlsym(RTLD_DEFAULT, "HcclGetCommName"));
    CHECK_RET(getCommNameFn != nullptr, LOG_PRINT("[ERROR] rank %d resolve HcclGetCommName via dlsym failed\n", myRank);
              (void)HcclCommDestroy(comm); exchanger.Close(); releaseRes(); return -1);
    ret = getCommNameFn(comm, env.hcomName);
    CHECK_RET(ret == HCCL_SUCCESS, LOG_PRINT("[ERROR] rank %d HcclGetCommName failed. ret: %d\n", myRank, ret);
              (void)HcclCommDestroy(comm); exchanger.Close(); releaseRes(); return -1);
    LOG_PRINT("[INFO] rank %d hccl comm name: %s\n", myRank, env.hcomName);

    // HcclCommInitRootInfoConfig 建域期间 HCCL 会切换线程当前 context，须切回本进程 context 再下发任务，
    // 否则 LaunchKernel 报 stream not in current context（EE1010/107003）
    ret = aclrtSetCurrentContext(env.context);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[ERROR] rank %d aclrtSetCurrentContext failed. ret: %d\n", myRank, ret);
              (void)HcclCommDestroy(env.hcclComm); exchanger.Close(); releaseRes(); return ret);

    // 失败后继续循环以维持 barrier 对齐（后续 config 走 env.ok=false 快速路径），避免其他进程等超时
    // 调用方自建 context（新 aclnn 签名要求）：普通模式走 Mc2Context，共享 Jetty 走内置构建器
    ret = g.sharedJetty ? BuildSharedJettyContext(g, env) : BuildOrdinaryContext(g, env);
    CHECK_RET(ret == 0, LOG_PRINT("[ERROR] rank %d build context failed. ret: %d\n", myRank, ret);
              (void)HcclCommDestroy(env.hcclComm); exchanger.Close(); releaseRes(); return -1);
    if (!g.sharedJetty) {
        env.sharedJetty = false;
        env.sharedJettyNum = g.sharedJettyNum;
        env.peersPerJetty = g.peersPerJetty;
    }

    RankResult result;
    result.iterMsPerConfig.resize(configs.size());
    result.iterRttUsPerConfig.resize(configs.size());
    for (size_t i = 0; i < configs.size(); i++) {
        ret = RunConfigOneRank(g, configs[i], i, exchanger, env, result);
        if (ret != 0 && result.ret == 0) {
            result.ret = ret;
        }
    }

    int finalRet = 0;
    if (result.ret != 0) {
        LOG_PRINT("[ERROR] rank %d failed. ret: %d\n", myRank, result.ret);
        finalRet = 1;
    } else if (!result.checkPass) {
        // 失败详情已在出错现场打印（golden check FAILED / shared-jetty stream check FAILED），此处仅置失败码
        finalRet = 1;
    }

    if (g.mode >= 1) {
        // 性能模式：所有进程（含失败进程，发空数据）都参与 gather，保证全组 barrier 对齐；
        // rank0 统一汇总打印（数据缺失的 config 自动跳过）
        std::vector<RankResult> allResults(static_cast<size_t>(worldSize));
        for (auto& r : allResults) {
            r.iterMsPerConfig.resize(configs.size());
            r.iterRttUsPerConfig.resize(configs.size());
        }
        const uint32_t maxPerConfig = static_cast<uint32_t>(g.loop) + static_cast<uint32_t>(GRAPH_TIMED_REPLAY);
        bool gatherOk = exchanger.GatherTimings(result.iterMsPerConfig, maxPerConfig, allResults);
        if (gatherOk && g.mode == 5) {
            gatherOk = exchanger.GatherRttTimings(result.iterRttUsPerConfig, maxPerConfig, allResults);
        }
        if (!gatherOk) {
            LOG_PRINT("[ERROR] rank %d gather timings failed\n", myRank);
            finalRet = 1;
        } else if (myRank == 0) {
            SummarizeAndPrint(g, configs, allResults);
        }
        // 共享 Jetty 打流模式（mode=2/3/4）--check=1 时校验流控槽位：gather 成功意味着所有 rank 的
        // 最后一轮迭代已完成（每 config 尾部有 barrier + 逐迭代 stream 同步），此时读取本 rank Win
        // 的 flag/epoch 即可断言「每个 Jetty 的远端集合与远端数（peers_per_jetty）正确」，
        // 使远端选择算错直接判失败，而不是只输出带宽数字（y/receive_cnt 在打流模式不被写）。
        if (gatherOk && g.check && g.sharedJetty && g.mode >= 2 && g.mode <= 4) {
            std::string msg;
            uint32_t totalCalls = 0;
            if (!VerifySharedJettyStream(env, g, msg, totalCalls)) {
                result.checkPass = false;
                finalRet = 1;
                LOG_PRINT("[ERROR] rank %d shared-jetty stream check FAILED: %s\n", myRank, msg.c_str());
            } else {
                LOG_PRINT("[PASS] rank %d shared-jetty stream check passed (mode=%d, jettys=%ld, "
                          "peers_per_jetty=%ld, calls=%u)\n",
                          myRank, g.mode, static_cast<long>(env.sharedJettyNum), static_cast<long>(g.peersPerJetty),
                          totalCalls);
            }
        }
    } else if (finalRet == 0) {
        if (result.checkDone) {
            LOG_PRINT("rank %d precision check: PASS\n", myRank);
        } else {
            LOG_PRINT("rank %d precision check: SKIPPED (--check=0)\n", myRank);
        }
    }

    (void)HcclCommDestroy(env.hcclComm);
    (void)aclrtDestroyStream(env.stream);
    exchanger.Close();
    (void)aclrtResetDevice(g.localDev);
    (void)aclrtDestroyContext(env.context);
    (void)aclFinalize();
    return finalRet;
}

// main

int main(int argc, char* argv[])
{
    GlobalArgs g;
    if (!ParseArgs(argc, argv, g)) {
        return 1;
    }

    std::vector<TestConfig> configs;
    if (g.multiConfig) {
        configs = kDefaultConfigs;
    } else {
        configs.push_back({g.bs, g.dataSize, g.maxBs});
    }

    // HCCL_BUFFSIZE 必须在 aclInit / 建域之前设置（按最大配置计算）。
    // g.rankNum 已在 ParseArgs 中计算为 server_num * rank_per_dev
    {
        if (g.hcclBuffsizeMb <= 0) {
            // 窗口需求随 bs*align512(h*2) 单调增长，逐 config 取 CalHcclBuffSizeMb 的最大值即最大配置的需求；
            // 归一化存回 g：共享 Jetty 的注册 Win 容量按 2*HCCL_BUFFSIZE(MiB) 取
            int maxMb = 0;
            for (const auto& c : configs) {
                maxMb = std::max(maxMb, CalHcclBuffSizeMb(c.bs, c.dataSize, g.rankNum));
            }
            g.hcclBuffsizeMb = maxMb;
        }
        int buffMb = g.hcclBuffsizeMb;
        char buf[16] = {0};
        int printRet = snprintf_s(buf, sizeof(buf), sizeof(buf) - 1, "%d", buffMb);
        if (printRet < 0) { // 截断/编码错误（16 字节可容纳任何 int，实际不会触发）
            LOG_PRINT("[ERROR] format HCCL_BUFFSIZE failed. ret: %d\n", printRet);
            return 1;
        }
        (void)setenv("HCCL_BUFFSIZE", buf, 1);
        LOG_PRINT("[INFO] set HCCL_BUFFSIZE=%s MB%s\n", buf,
                  (g.hcclBuffsizeMb > 0) ? " (overridden by --hccl_buffsize)" : "");
    }

    // 每机每卡一个进程（由 run_multi_host.sh 启动或手动逐进程启动）
    return RunMultiHostMain(g, configs);
}
