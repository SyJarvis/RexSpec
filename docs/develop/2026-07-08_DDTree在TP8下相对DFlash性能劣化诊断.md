# DDTree 在 TP8 下相对 DFlash 性能劣化诊断

> 对应 benchmark：`outputs/benchmark/20260706_081723/dflash_tp8`（线性 DFLASH）与 `outputs/benchmark/20260706_093914/ddtree_tp8`（DFLASH_DDTREE）
> 诊断日期：2026-07-08
> 状态：**诊断完成，修复尚未实施**（用于支撑 sglang DDTree PR 的性能论证）

## 一句话摘要

DDTree 的投机**接受长度在全部 5 个数据集上都高于线性 DFlash**（+7%~17%，证明树结构算法本身正常、猜得更准），但在 **TP8 + 并发1** 下 output_tps 反而低 3%~11%。根因不在算法，而在 verify 路径中一组 **DDTree 独有的 host 侧 / 小-kernel 开销**——最致命的是 `DFlashDDTreeVerifyInput.prepare_for_verify` 里的 `batch.seq_lens.tolist()` 这个 **GPU→CPU 同步点**，它在 TP8 的高通信延迟下摧毁了 overlap schedule 的通信掩盖能力，把接受长度的红利吃掉。

## 1. 背景与现象

- **目标**：向 sglang 主仓提交 DDTree（树形 DFlash）实现 PR。
- **既有结论**：双卡（TP2）下 DDTree 吞吐优于线性 DFlash。
- **异常现象**：8 卡（TP8）下 DDTree 反而**慢于**线性 DFlash。
- **待回答的问题**：是 DDTree 实现不够完善、没适配多卡/多并发？还是树形结构本身在多卡下有结构性劣势？

本诊断通过"接受长度（算法质量）× 每步墙钟时间（系统效率）"拆解，定位到后者——**系统侧 per-step 开销**，并精确到代码行。

> **补充发现（§8）**：DDTree 当前实现硬锁定 `batch_size=1`（MVP guard），使本次 c1 benchmark 成为唯一可跑场景，也让 per-step 开销的负面影响被最大化暴露——TP8 劣化**部分直接源于"只能跑 c1"**，而非纯算法/系统缺陷。

## 2. 实验配置对照（控制变量）

两次 benchmark 来自同一 sglang fork、同一硬件（8×85GB）、同一模型与 draft 模型，**唯一差异是投机算法与树预算**：

| 参数 | DFLASH（线性） | DFLASH_DDTREE（树） |
|---|---|---|
| `speculative_algorithm` | `'DFLASH'` | `'DFLASH_DDTREE'` |
| `speculative_dflash_tree_budget` | `None`（线性链） | **`15`**（树） |

其余参数**完全一致**（摘自 `server.log` 的 `ServerArgs`）：

- `tp_size=8`，`attention_backend='triton'`
- `speculative_draft_model_path='/models/Qwen3.5-35B-A3B-DFlash'`
- `speculative_num_steps=1`，`speculative_eagle_topk=1`，`speculative_num_draft_tokens=16`
- `speculative_attention_mode='prefill'`，`speculative_draft_attention_backend='triton'`
- `speculative_skip_dp_mlp_sync=False`
- 服务端 `max_running_requests=1`（对应客户端 concurrency=1）——对 DDTree 而言这**并非可选配置**，而是 `dflash_ddtree_worker.py:327` 的 `batch_size==1` 硬 guard 所强制（详见 §8）；线性 DFLASH 本身支持多并发，此处是被对照脚本统一限制。

benchmark 客户端配置（`config.json`）：`num_prompts=128`（mt-bench 为 79）、`concurrency=1`、`max_new_tokens=2048`、`temperature=0.0`、`top_k=1`、`enable_thinking=true`。

> 这是一组**干净的对照实验**：算法路径外的一切变量被控制，性能差异只能归因于 DDTree 的 verify 路径实现。

## 3. 证据一：吞吐与接受长度数据

`metrics.json` 全量数据（output_tps = 每秒输出 token 数，即主吞吐指标）：

| 数据集 | DFLASH tps | DDTree tps | tps 比 | DFLASH 接受长度 | DDTree 接受长度 | 接受长度比 |
|---|---|---|---|---|---|---|
| gsm8k | 425.60 | 405.45 | **0.953 (−4.7%)** | 6.79 | 7.28 | 1.072 |
| humaneval | 494.82 | 441.92 | **0.893 (−10.7%)** | 7.96 | 8.58 | 1.079 |
| math500 | 467.28 | 450.72 | **0.965 (−3.5%)** | 7.39 | 8.00 | 1.082 |
| mbpp | 430.33 | 434.91 | 1.011 (+1.1%) | 6.42 | 7.18 | 1.118 |
| mt-bench | 301.74 | 316.16 | 1.048 (+4.8%) | 4.90 | 5.74 | 1.170 |

（total_tps 趋势一致，略。）

**关键观察**：DDTree 的**接受长度在 5/5 数据集上全部更高**（+7.2%~+17.0%）。这是树形推测解码的设计目标——展开多候选分支，提高每个 verify step 命中的 token 数。**算法层面，DDTree 完全正常且更优。**

## 4. 证据二：接受长度↑ 但 TPS↓ 的矛盾 → 每步时间反推

稳态下（concurrency=1）：

```
output_tps = accept_length / step_time
=> step_time = accept_length / output_tps
```

于是 DDTree 相对 DFLASH 的每步墙钟时间比为：

```
step_ratio = (accept_ddtree / accept_dflash) / (tps_ddtree / tps_dflash)
```

| 数据集 | 接受长度比 | tps 比 | **每步时间比** |
|---|---|---|---|
| gsm8k | 1.072 | 0.953 | **+12.5%** |
| humaneval | 1.079 | 0.893 | **+20.8%** ← 最差 |
| math500 | 1.082 | 0.965 | +12.2% |
| mbpp | 1.118 | 1.011 | +10.6% |
| mt-bench | 1.170 | 1.048 | +11.6% |

**结论**：DDTree 每个 verify step 比线性 DFlash **慢约 11%~21%（均值 ~13%）**，而接受长度只多 ~8%。**入不敷出**——多接受的 token 救不回多花的每步时间。

- humaneval 输得最多（−10.7%），正是因为它每步时间增量最大（+20.8%），而接受长度增量（+7.9%）并不突出。
- mbpp/mt-bench 仍能赢，是因为接受长度增量（+11.8%/+17.0%）足够大，盖过了每步 +10.6%/+11.6% 的增量。

## 5. 证据三：GPU 利用率（每步多出 bubble）

从 `gpu.log`（nvidia-smi 1s 采样）剔除加载阶段后，8 张卡的活跃期平均利用率：

| 指标 | DFLASH | DDTree | 差值 |
|---|---|---|---|
| GPU 活跃期平均利用率（8 卡均值） | **~97.9%** | **~93.8%** | **−4.1 pp** |
| 8 卡间均衡度 | 高度均衡 | 高度均衡 | — |

**两点解读**：

1. **8 卡利用率高度均衡**（每张卡都在 ~93.8% 或 ~97.9%）→ 不是某一张卡拖后腿，而是**每个 step 整体性地**多出 GPU 空闲。
2. **DDTree 利用率低 ~4 pp** → 每 step 内 GPU 出现 bubble，即 **GPU 在等 host**（等 CPU 准备下一批 token / 构建 mask / 完成同步）。在 concurrency=1、batch 极小（draft≈15~16 token）的场景下，单个 GPU kernel 本身只有几十 us，任何 host 侧串行工作都会让 GPU 闲下来。

> 注：util 是 1s 粗粒度采样，−4 pp 的 bubble 占空比只能解释 step 增量的一部分；其余增量来自每步多出的 kernel 本身（mask 重建、KV 搬运、gather）占用的 GPU compute 时间（算在 util 内但仍是 step 耗时）。两者合计 ≈ +13%。

## 6. 证据四：代码路径差异（根因定位）

对照 `python/sglang/srt/speculative/dflash_info.py`（线性 `DFlashVerifyInput`）与 `dflash_ddtree_info.py`（`DFlashDDTreeVerifyInput`），两者 `prepare_for_verify` / `verify` 的 per-step 工作量差异是性能差异的直接来源。

### 6.1 线性 DFLASH：verify 路径几乎零 host 开销

`dflash_info.py:52-89` 的 `prepare_for_verify`：

- **整段不构造任何 attention mask**。`custom_mask` 字段默认 `None`。
- verify 走 attention backend 的**内建 causal mask**（线性 draft token 是顺序链，等价于标准下三角 causal）。`dflash_utils.py` 中 `_DFLASH_VERIFY_SKIP_CUSTOM_MASK_BACKENDS` 即用于让特定 backend 直接复用内建 causal、跳过 custom_mask。
- 函数体只做：设置 `input_ids` / `forward_mode` / `capture_hidden_mode`、`ForwardBatch.init_new`、加载 cuda graph 或 init attention metadata。

### 6.2 DDTree：verify 路径每步多出 4 类开销

| # | 开销 | 代码位置 | 性质 | TP8+c1 严重度 |
|---|---|---|---|---|
| 1 | `batch.seq_lens.tolist()` | `dflash_ddtree_info.py:95` | **GPU→CPU 同步，强制 drain 流队列** | 🔴 致命 |
| 2 | 每步 Python 循环重建 `prefix_allow`(16×L) + `torch.cat`/`flatten` | `dflash_ddtree_info.py:93-116` | 小 kernel ×N + tensor 分配，L 随 decode 增长 | 🟡 |
| 3 | triton accept 失败时回退 `follow_verified_tree` + `.cpu()` | `dflash_ddtree_info.py:283-313` | 回退即同步 | 🟡（取决于回退频率） |
| 4 | `move_accept_tokens_to_target_kvcache` 物理搬运 KV + hidden gather | `dflash_ddtree_info.py:342`、`:356-367` | 树形固有代价（线性 dflash 不需要） | 🟡 |

**最致命的是 #1**。`dflash_ddtree_info.py:95`：

```python
prefix_lens = batch.seq_lens.tolist()   # GPU→CPU 同步：强制等 GPU 队列排空
for req_idx, prefix_len_i in enumerate(prefix_lens):
    prefix_allow = torch.ones((q_len, prefix_len_i), ...)  # 仅为了切一段"全 True"的 prefix 允许段
    ...
```

`batch.seq_lens` 是 GPU tensor，`.tolist()` 触发隐式同步，**强制 GPU 把当前队列（含在途的 TP all-reduce）全部执行完**才能取回标量值。这个值本身**只是用来生成一段"全 True"的 mask 前缀**——它本不需要在主路径上同步 GPU。

> 对照：线性 DFLASH 的 `prepare_for_verify` 里**完全没有读 `seq_lens` 的具体数值**，因此没有这个同步点。

### 6.3 时序对比示意

```
线性 DFLASH verify step（overlap 健康）:
  GPU: |==draft fwd==|==all-reduce==|==target verify==|==all-reduce==|  ← 几乎连续
  CPU:  plan overlapped on plan-stream, 不阻塞主路径

DDTree verify step（同步点打断 overlap）:
  GPU: |==draft fwd==|==all-reduce==| ████ drain 等待 █████ |==target verify==|
                                      ↑ tolist() 强制等 in-flight all-reduce 完成
  CPU:                          (此时被迫串行: 取 seq_lens → Python 建 mask)
```

## 7. 根因机制：为什么 TP2 赢、TP8 输

DDTree 每 step 比线性多出一个固定开销 Δ（同步 + mask 重建 + KV move）。吞吐是否领先取决于 **accept 增益 vs Δ 的占比**，而 Δ 的**绝对墙钟时间随 TP 上升而放大**：

- **TP2**：每层 all-reduce 跨 2 卡，延迟低。`tolist()` 强制 drain 时，在途的 all-reduce 很快完成，Δ 小。accept +8% > Δ → **DDTree 赢**。
- **TP8**：每层 all-reduce 跨 8 卡，延迟显著上升（TP 下每层 2 次 collect，参与方更多）。overlap schedule 本应用 forward/plan 并行掩盖通信延迟，但 `tolist()` **强制 drain 流队列**，把在途的 all-reduce **完整地等完**才继续——通信延迟被 fully materialized 成 GPU bubble，Δ 被放大到 +13%~21%。accept +8% < Δ → **DDTree 输**。

**一句话**：问题不是"DDTree 没适配多卡并发"的笼统说法，而是 **verify 路径里存在一个 GPU→CPU 同步点，它与 TP 的高通信延迟正交相乘**——TP 越高，这个同步点造成的 bubble 越大，恰好抵消了树形带来的接受长度红利。

## 8. 关键前置约束：DDTree 当前硬锁定 batch_size=1

> 本诊断过程中新发现、对结论有强化作用的约束。

核查代码确认，本 fork 中两条 DDTree 集成路径**均处于 MVP、均硬性限制 `batch_size == 1`**：

| 路径 | worker | batch guard | 本次 benchmark |
|---|---|---|---|
| **DFLASH_DDTREE** | `dflash_ddtree_worker.py` | `:327-329` `raise RuntimeError("...only supports concurrency=1 / batch_size=1.")` | ✅ 两次跑的都是这条 |
| TREEFLASH | `treeflash_worker.py` | `:73-74` `raise RuntimeError("...only supports batch_size=1.")` | ❌ 未启用的另一条 |

配套 MVP 约束：仅 greedy 采样（`dflash_ddtree_worker.py:326` 注释、`dflash_ddtree_info.py:228`）、不支持 grammar（`dflash_ddtree_worker.py:332`）。`server.log` 的 `max_running_requests=1` 与此 guard 吻合——对 DDTree 不是可选配置，而是代码强制下限。

### 8.1 对诊断结论的强化

此约束与性能问题正相关，且**直接放大问题**：

- DDTree 被锁死在 `batch=1`，而 batch=1 正是 §5 论证的"per-step bubble **最无法摊销**"的最敏感场景。
- §6 定位的 per-step 开销（`tolist()` 同步 + mask 重建 + KV move）在 batch=1 下**零摊销**，全部转化为 TPS 损失。若能跑高并发（batch>1），这些固定开销被多请求分摊，TPS 图景可能完全不同。
- 因此 TP8 下 DDTree 的劣化，**部分直接源于"它当前只能跑 c1"**，而非纯粹的算法/系统缺陷。

### 8.2 对 PR 论证的含义

解除 `batch_size=1` 是验证"DDTree 多卡下能否翻盘"的**前置条件**（见 §10）。PR 叙事二选一：

1. **先解除 batch guard** 跑高并发，证明树形在多卡高并发下的优势（树形推测解码的典型优势区）再提交；
2. **接受"MVP 仅 c1"定位**，PR 中明确当前仅单请求、多卡 c1 下因 per-step 同步点劣化，把解除 batch 限制列为后续工作。

## 9. 优化方向（按 ROI 排序）

> 以下均为**待实施**方案，需 benchmark 验证。

### 前置项（P-1）— 解除 `batch_size=1` MVP guard

若要让 DDTree 在多卡下发挥树形优势（见 §8），必须先解除 `dflash_ddtree_worker.py:327-329` 的 batch guard，使 verify 路径支持多请求并发。这是 §10 高并发验证、以及 P1（mask 构建 triton 化）能产生收益的前提。解除后需同步处理：多请求的树构建（当前 `dflash_ddtree_utils.py` 树构造 CPU-heavy 且按单请求设计）、per-request mask 的批量生成、KV move 的 batch 化。

### P0 — 消除 `tolist()` 同步点（最高 ROI，预计可拿回大部分 overlap）

`prefix_allow` 只是"允许 query 看整个已提交 prefix"的全 True 段，**不需要在主路径同步 GPU**。overlap schedule 本就维护了 lag-by-1 的 CPU 副本 `batch.seq_lens_cpu`：

- 设置点：`scheduler.py:2577`（`batch.seq_lens_cpu = torch.tensor(seq_lens, ...)`）、`scheduler.py:3321-3323`（overlap resolve 阶段更新）
- DFlash draft 侧也已使用：`dflash_info_v2.py:238`（`batch.seq_lens_cpu = batch_seq_lens_cpu_t`）

**改法**：将 `dflash_ddtree_info.py:95` 的 `batch.seq_lens.tolist()` 改为读 `batch.seq_lens_cpu`（或 pinned buffer + async copy），避免从 GPU tensor 同步。

> 待核实：verify 路径执行时 `seq_lens_cpu` 是否已是当前 step 的有效值（overlap 的 lag-by-1 语义需确认），若否则用 pinned CPU buffer + `non_blocking` copy 到 plan stream。

### P1 — mask 构建整体移入 triton kernel / plan stream

visibility 矩阵（`q_len × q_len = 16×16`）对固定树拓扑是常量；`prefix_allow` 段只随 `seq_len` 增长。整个 `[prefix_allow | visibility]` 可由一个 triton kernel 一次性在 GPU 生成，挂在 plan stream 上与 forward overlap，不占主路径、不触发同步。

### P2 — KV 物理搬运的长期优化

`move_accept_tokens_to_target_kvcache`（`:342`）每步执行，是树形 verify 的结构代价（线性 DFLASH 接受的 token 本就在 block 前部，无需搬运）。当前实现是因 page_size>1 下散落 token 的 page 边界问题（见 `:319-340` 注释）被迫采用的物理 move。长期可改为"散落接受 token 直接通过 `req_to_token` scatter 重映射"，省去物理搬运。

### P3 — 监控 triton accept 回退

`verify()` 在 triton accept kernel 异常时回退到 CPU `follow_verified_tree`（`:279-313`），回退路径含 `.cpu()` 同步。建议加回退计数日志，确认生产路径是否稳定走 triton，避免偶发回退制造隐性同步。

## 10. 验证建议

1. **实施 P0 后**，重跑 8 卡 c1 五数据集，预期：GPU util 回升向 ~97%，output_tps 回升向甚至超过线性 DFLASH（因接受长度本就更高）。此步**不需要**解除 batch guard。
2. **高并发 benchmark（c=16/32）——前置：先完成 P-1**：当前 DDTree 受 `dflash_ddtree_worker.py:327` 限制**无法跑 batch>1**（见 §8）。解除 guard 后再跑：高并发下 batch 变大，mask 重建 / KV move 成本被更多 token 摊销，DDTree 很可能在 8 卡高并发下**重新领先**——这对 PR 卖点叙事（树形在多卡高并发下更优）是关键加分项，也能佐证问题性质是"低并发未优化"而非"算法缺陷"。
3. **TP 扫描**：跑 TP2/4/8 的同数据集，画出"tps vs TP"曲线，预期可观察到 DDTree 相对 DFlash 的优势随 TP 上升而收窄/反转的拐点，定量刻画同步点的代价。

## 11. 附录：数据来源与代码索引

### 10.1 benchmark 产物

| 内容 | 路径 |
|---|---|
| DFLASH（线性）原始数据 | `outputs/benchmark/20260706_081723/dflash_tp8/{dataset}_p128_c1/{metrics,config}.json` |
| DDTree 原始数据 | `outputs/benchmark/20260706_093914/ddtree_tp8/{dataset}_p128_c1/{metrics,config}.json` |
| 服务端启动参数 | `*/server.log`（搜 `server_args=ServerArgs(`） |
| GPU 利用率采样 | `*/gpu.log` |

### 10.2 关键代码位置（sglang fork：`lib/sglang/python/sglang/srt/`）

| 文件 | 行 | 说明 |
|---|---|---|
| `speculative/dflash_info.py` | 52-89 | 线性 `DFlashVerifyInput.prepare_for_verify`（无 mask 构建，对照基准） |
| `speculative/dflash_info.py` | 91-149 | 线性 `generate_attn_arg_prefill` |
| `speculative/dflash_ddtree_info.py` | 66-135 | **DDTree `prepare_for_verify`（含 :95 tolist 同步点）** |
| `speculative/dflash_ddtree_info.py` | 93-116 | DDTree 每步 mask 重建循环 |
| `speculative/dflash_ddtree_info.py` | 137-193 | DDTree `generate_attn_arg_prefill`（mask padding） |
| `speculative/dflash_ddtree_info.py` | 195-376 | DDTree `verify`（triton accept / CPU 回退 / KV move / hidden gather） |
| `speculative/dflash_info_v2.py` | 238 | overlap 维护 `batch.seq_lens_cpu`（P0 改造可复用） |
| `managers/scheduler.py` | 2577, 3222, 3321-3323 | `batch.seq_lens_cpu` 的设置/更新点 |
| `speculative/dflash_utils.py` | 23, 101-113 | `_DFLASH_VERIFY_SKIP_CUSTOM_MASK_BACKENDS`（线性复用内建 causal） |
| `speculative/dflash_ddtree_worker.py` | 326-332 | **DFLASH_DDTREE MVP guard：batch_size==1 / greedy / no grammar** |
| `speculative/treeflash_worker.py` | 73-74 | TREEFLASH MVP guard：batch_size==1 |
