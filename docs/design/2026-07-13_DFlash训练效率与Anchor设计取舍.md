# 2026-07-13 DFlash 训练效率与 Anchor 设计取舍

## 一句话摘要

当前 RexSpec DFlash 训练优先保持单样本、少量 anchors 的稳定实现；短期用 `max_anchors=8` 做小规模消融验证训练信号是否不足，中期再考虑 anchor 向量化，暂不直接引入 packed row 大改。

## 背景

当前全量数据重训使用 Qwen3-8B 作为 target，DFlash draft 读取 target hidden states 进行 block KL 训练。主配置沿用 500k run 的已验证参数：

| 项 | 当前值 |
|---|---|
| training mode | `online-vllm` |
| target model | `/home/runke.zhong/research/models/Qwen3-8B` |
| target layers | `[1, 9, 17, 25, 33]` |
| batch size | `16 / rank` |
| world size | `4` |
| block size | `16` |
| rollout steps | `15` |
| max anchors | `4` |
| global batch | `16 * 4 = 64 samples / step` |
| theoretical anchors | `64 * 4 = 256 anchors / global step` |

500k run 在修复推理路径后已经达到 `gsm8k accept length ~= 2.0`，但距离 DFlash 类方法常见的 `3-4` 仍有差距。全量数据重训的主要目标是先验证瓶颈是否在数据规模，而不是立刻扩大训练实现复杂度。

## 当前 RexSpec DFlash Anchor 设计

RexSpec 当前训练入口是 `src/rexspec/train/dflash.py`。每个训练样本包含一条 tokenized sequence 和一个 `prompt_len`。训练时流程是：

1. 从 vLLM hidden-state server 拉取该样本的 target hidden states。
2. 在 assistant continuation 区域采样 anchor positions。
3. 对每个 anchor 构造一个 block 训练目标。
4. 对每个 anchor 逐个执行 DFlash forward / KL loss / backward。

关键语义：

```text
max_anchors = 每个样本最多采样多少个 anchor
```

在当前配置下：

```text
batch_size = 16
world_size = 4
max_anchors = 4

anchors / rank / step = 16 * 4 = 64
anchors / global step = 16 * 4 * 4 = 256
```

代码里为了 DDP 稳定性，训练样本会尽量返回固定数量的 anchors。当候选 anchor 少于 `max_anchors` 时，会通过 replacement 补足，这样每个有效样本产生相同数量的 backward 调用，避免不同 rank 的 collective 顺序不一致。

这个设计的优点是简单、可验证、和现有 online-vLLM hidden-state 流程匹配；缺点是 anchor 之间没有向量化，`max_anchors` 增大时 step time 会近似线性上升。

## tree_flash 的 num_anchors 语义

`tree_flash` 里的 `num_anchors` 不是每条原始样本的 anchor 数，而是：

```text
每个 packed row 最多保留多少个 anchors
```

`packed row` 是把多个短样本拼到一条固定长度序列里，例如：

```text
pack_length = 3072

packed row:
[sample A][sample B][sample C][padding]
```

然后一个 batch 包含多条 packed rows：

```text
batch_size = 8
num_anchors = 128

theoretical anchors / rank / step = 8 * 128 = 1024
```

所以 `tree_flash num_anchors=128` 与 RexSpec `max_anchors=4` 不是同一口径。前者是在 packed row 上限内采样 anchors，后者是在单条样本 sequence 上采样 anchors。

如果 RexSpec 直接设：

```text
max_anchors = 128
```

则当前配置会变成：

```text
anchors / rank / step = 16 * 128 = 2048
anchors / global step = 8192
```

这比当前 `256 anchors / global step` 大 32 倍，并且 RexSpec 目前是逐 anchor 计算 loss/backward，训练时间和 timeout 风险都会显著放大。

## 为什么 Packed Row 有吸引力

packed row 的核心收益是减少 padding 浪费，提高 token 利用率。

不 packing 时，batch 往往要按最长样本 padding：

```text
sample A: 300 tokens + 2500 padding
sample B: 500 tokens + 2300 padding
sample C: 2800 tokens
sample D: 400 tokens + 2400 padding
```

packing 后，多个短样本可以拼到固定长度 row：

```text
[sample A 300][sample B 500][sample D 400][...][small padding]
```

它带来的收益包括：

- 真实 token 占比更高，GPU 算力浪费更少。
- 一条 packed row 中包含多个 response 区域，可采样的 anchor 候选更多。
- 固定 `pack_length` 后 batch shape 更稳定。
- 大量 anchors 可以更自然地组织成 dense tensor。

但代价也很明显：

- 必须维护 document boundary，防止样本之间 attention 串扰。
- `position_ids`、`document_mask`、`anchor_document_ids` 都要正确对齐。
- target hidden states 也要按 packed row 组织，不能简单按单样本读取。
- online-vLLM hidden-state server 当前接口更贴近单样本请求，packing 会牵涉数据准备、server 请求、训练 batch 三个层面。
- 一旦 mask 或 position 对齐出错，会直接污染训练信号，debug 成本高。

因此 packed row 是中长期优化方向，不适合作为当前 full 数据重训前的第一步改动。

## 当前主要瓶颈

### 1. 在线 hidden-state 获取慢

当前 `online-vllm` 每个样本都要请求 vLLM 生成 hidden states。full 数据约 135 万有效样本，4 卡训练时 step time 受 hidden-state 请求、vLLM 服务吞吐和训练卡负载共同影响。

### 2. Anchor 计算没有向量化

当前每个 anchor 单独执行 `_dflash_block_kl`，然后单独 backward。`max_anchors` 从 4 增到 8，训练信号翻倍，但计算也会显著增加；直接增到 128 不现实。

### 3. DDP 失败处理仍需改进

历史上出现过 vLLM hidden-state 请求超时，导致单个 rank skip sample，随后 DDP collective 顺序不一致并触发 NCCL timeout。

理想行为是：

- hidden-state fetch 失败时所有 rank 同步 skip；或
- fail-fast 让整个训练进程退出，然后从最近 checkpoint 恢复。

当前不应让某个 rank 独立跳过后继续训练。

## 短期取舍

当前主线目标是验证 full 数据是否能把 accept length 从 `~2.0` 继续推高。为了减少变量，主训练应优先保持与 500k 对照一致：

```text
max_anchors = 4
batch_size = 16
world_size = 4
block_size = 16
rollout_steps = 15
```

这样 full run 与 500k run 的主要变量只有数据规模，结果更容易解释。

不建议在 full 主训练中直接改成 `max_anchors=128`，原因是：

- 与 `tree_flash num_anchors=128` 口径不同。
- 当前实现会导致 per-rank anchors 从 64 增到 2048。
- online-vLLM 流程下 step time 和 timeout 风险会大幅上升。
- 会同时改变数据规模和 anchor 覆盖，难以判断收益来源。

## 建议实验顺序

### P0: 保留 full baseline

继续用 `max_anchors=4` 跑 full 数据，保存中间 checkpoint，并按固定 benchmark 配置测曲线。

建议 checkpoint：

```text
checkpoint-002000
checkpoint-005000
checkpoint-010000
checkpoint-021000  # 约 1 epoch
```

每次 benchmark 记录：

- `gsm8k accept length`
- `output TPS`
- `latency mean`
- `draft_tokens=8/16` 至少固定一个主配置

### P1: max_anchors=8 小规模消融

另开一个短 run，只改：

```text
max_anchors = 8
```

建议先跑：

```text
max_steps = 1000 或 2000
```

比较指标：

- step time 是否接近翻倍
- loss 是否更稳定或下降更快
- 同步 benchmark 的 accept length 是否更高
- vLLM timeout 是否更频繁

如果 `max_anchors=8` 的 accept 提升明显，再考虑 `max_anchors=16`。

### P2: 修复 DDP timeout / skip 逻辑

优先级高于 packing。需要保证 hidden-state fetch 失败不会让不同 rank 进入不同训练路径。

可选方案：

- rank 内失败后抛异常，整体退出，依赖 checkpoint resume。
- 通过 distributed all-reduce/all-gather 同步失败标记，全体 rank 一起 skip 当前 micro-step。
- 对 vLLM 请求增加更长 timeout 和更高 retries，但这只是缓解，不是根治。

### P3: Anchor 向量化

在不引入 packed row 的前提下，先把单样本内多个 anchors 组织成一个 anchor batch：

```text
current:
for anchor in anchors:
    forward(anchor)
    backward(anchor)

target:
forward(all_anchors_for_sample)
backward(one_loss)
```

预期收益：

- 增大 `max_anchors` 的成本更可控。
- 减少 Python loop 和 backward 次数。
- 保持数据格式和 online hidden-state 流程基本不变。

这是比 packed row 更低风险的工程优化。

### P4: Packed Row / Packed Hidden States

只有在以下条件满足后再考虑：

- 已确认更多 anchors 能显著提升 accept。
- `max_anchors=8/16` 的收益受限于训练吞吐。
- anchor 向量化仍不够。
- 有足够时间重构 data pipeline 和 hidden-state cache。

实现 packed row 时要同时设计：

- packed tokenized dataset
- document mask
- packed position ids
- response-only anchor sampling
- target hidden states 的 packed 生成或拼接方式
- verifier last layer 对齐
- benchmark 与训练 tokenization 的一致性校验

## 决策建议

当前阶段不建议停掉 `max_anchors=4` 的 full 主训练直接改 8 或 128。更稳妥的策略是：

```text
主线：max_anchors=4 跑 full baseline，得到数据规模收益曲线
支线：max_anchors=8 跑 1000-2000 step 消融
工程：优先修 DDP timeout/skip，再做 anchor 向量化
长期：只有在收益明确时再做 packed row
```

如果资源只够一条线，优先保留 full baseline。因为当前最重要的问题是判断全量数据能否突破 500k run 的平台期；anchor 数和 packing 都属于下一层优化变量。

## 后续记录模板

| run | data | max_anchors | steps | step time | accept length | TPS | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| full baseline | full | 4 | 2000 | 待填 | 待填 | 待填 | 待填 |
| anchor ablation | full | 8 | 2000 | 待填 | 待填 | 待填 | 待填 |
| anchor ablation | full | 16 | 2000 | 待填 | 待填 | 待填 | 待填 |

