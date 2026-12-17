# na3d_varlen 测试框架

## 测试范围

基于 pytest，校验 `Na3dVarlen`（packed 变长 3D 邻域注意力前向）的功能与精度：

- **输入**：按固定种子生成 `q/k/v`（fp32 正态采样后收窄到算子 dtype）
- **golden**：CPU 上以 fp32 计算同一语义（`na3d_varlen_golden.py`）
- **判据**：生态算子开源精度标准（混合容差），见 `result_compare_method.py`

## 三档用例

`na3d_varlen_paramset.py` 里有 16 个用例，分三档：

### ci 档（默认，6 例，约 10 秒）

结构等价、规模缩小：形状与生产**同窗口、同 stage 通道配置**，走相同的 kernel 路径，
但 CPU golden 只需秒级。用于日常回归，覆盖：

| 用例 | stage / heads×dim | 覆盖点 |
|---|---|---|
| `s0_clip_small` | 0 / 4×64 | stage0 单发 |
| `s0_anchor_kdegen` | 0 / 4×64 | 时间轴 `k_eff` 退化（`k_t > T`） |
| `s1_clip_small` | 1 / 8×128 | stage1、小 `k_t` |
| `s2_clip_small` | 2 / 16×128 | stage2 单发 |
| `s2_pack_n3` | 2 / 16×128 | 打包（clip + anchor 混合） |
| `s2_fp16_small` | 2 / 16×128 | **fp16** dtype 路径 |

### full 档（`NA3D_VARLEN_FULL=1`，9 例，约 35 分钟）

取自真实视频推理的形状抽样，与上库 fixture 的生产形状一致，
覆盖 3 个 stage × 单发/打包 × 上下边界。CPU golden 是分钟级，在提交前/发版前跑。

实测耗时：单例从数十秒到十余分钟不等（打包档最慢，单发小档最快），整档约为半小时量级。

### manual 档（`NA3D_VARLEN_MANUAL=1`，1 例，1 小时以上）

`s0_V_video_xlarge`（token 数最大的上边界档）——**不进自动回归**：CPU 参考实现对这个
形状需要小时级（`O(N × heads × k_eff × D)`，是测试基础设施的限制，与算子无关）。
该形状已用存储 golden 单独验证过：`matched_ratio 1.000000`、`max_abs 0.00781`、
`rel_rms 2.630e-03`。

> 仓库对用例数量的要求见精度标准 §1.1：强调**组合覆盖**（dtype / 格式 / 维度 / 属性），
> 不设数量下限。ci 档负责组合，full 档负责生产规模，两者都上库。

## 运行方法

先安装算子包并导出库路径：

```bash
export NA3D_VARLEN_OPAPI=${ASCEND_HOME_PATH}/opp/vendors/custom_transformer/op_api/lib/libcust_opapi.so
```

然后：

```bash
cd tests/pytest
bash test_run.sh single                        # ci 档（默认）
NA3D_VARLEN_FULL=1 bash test_run.sh single     # 追加 full 档
NA3D_VARLEN_MANUAL=1 bash test_run.sh single   # 连 manual 档一起
```

## 判据说明

- 逐元素：`|actual - golden| <= atol + rtol * |golden|`
- 用例通过：`matched_ratio >= 0.99` 且 `max_abs_error <= max(兜底值, 32*ULP)`
- bf16：`rtol = atol = 2^-7`；fp16：`rtol = atol = 2^-10`

## 备注

- golden 按 `query_chunk=256` 分块计算，否则大 shape 的邻居张量会吃掉几十 GB 内存；
- `na3d_varlen_aclnn.py` 用 ctypes 直调 `libcust_opapi.so`（已显式声明 `argtypes`，
  否则 ctypes 会按 32 位传指针导致挂死），不走 torch_npu 自定义算子注册；
- 算子按 **ascend910b** 与 **ascend910_93** 编译；`heads × dim` 仅支持 4×64 / 8×128 / 16×128。
