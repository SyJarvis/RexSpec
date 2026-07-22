# 2026-07-15 RexSpec 与官方 DFlash 设计对比及实验路线

## 一句话摘要

当前 RexSpec DFlash 是“6 层 draft、BOS 兼作 MASK、draft context 包含当前 anchor hidden”的研究变体，并非官方 Qwen3-8B-DFlash 的严格复现。官方“5 层 draft、独立 MASK、每轮一次 target verify”的设计更偏向端到端推理效率；RexSpec 当前设计可能获得更强条件信息，但必须用额外 target forward 带来的延迟换取。现阶段应先建立官方推理契约 parity 和统一 benchmark，再决定是否保留 anchor-hidden 增强、增加 draft 深度或调整训练 loss。

## 背景

RexSpec 当前已经完成 Qwen3-8B DFlash 全量数据训练，并观察到：

- `max_anchors=8` 相比 `max_anchors=4` 在 step 1000 提供了更密集的训练监督。
- 固定 GSM8K benchmark 下，Accept length 从 `1.4650` 提升到 `1.6318`，Output TPS 从 `58.74` 提升到 `65.00`。
- A8 前 1000 step 的训练耗时约为 A4 的 `2.25×`，说明它提升的是单位 optimizer step 的效果，而非单位墙钟时间的效率。
- 随着训练继续，Accept length 仍在上升，但当前结果尚不能支持“线性 DFlash 最终可以达到平均接受 8 个 draft tokens”的判断。

在继续调整训练参数之前，需要先回答一个更基础的问题：

> 当前 RexSpec 实现与官方 DFlash 的模型、context、cache 和验证流水到底是否一致？如果不一致，哪种设计在相同硬件与 benchmark 下具有更好的端到端收益？

## 分析边界

本文区分三种不同层次的“对齐”：

1. **模型结构对齐**：draft 层数、target hidden 层、MASK token、KV injection 等一致。
2. **推理契约对齐**：anchor、context、position IDs、cache crop、target verify 次数和接受长度口径一致。
3. **训练 recipe 对齐**：数据处理、anchor 采样、loss、位置权重、优化器和训练步数一致。

目前可以通过官方 checkpoint 和参考代码核对前两项，但官方完整训练 recipe 尚未公开。因此后续建立的是：

```text
官方模型/推理契约 + RexSpec 训练目标
```

这可以称为 `official-parity` 或 `reference-contract parity`，但不应称为“官方训练严格复现”。

## 当前 RexSpec 设计

### 模型配置

当前 A8 checkpoint 的关键配置为：

```text
num_hidden_layers = 6
target_layer_ids = [1, 9, 17, 25, 33]
block_size = 16
mask_token_id = 151643
bos_token_id = 151643
```

这表示：

- draft 实际执行 6 个 decoder layers。
- target 提供 5 路 hidden features。
- verifier last hidden 是训练 teacher signal，不是第 6 个 draft layer。
- MASK 与 BOS 共用 token ID。

因此，“5 个 target hidden layers + verifier last hidden”不能解释为“推理时只有 5 个 draft layers”。`num_hidden_layers=6` 对应的就是 6 个实际 draft decoder layers。

### 训练 context

当前 `_dflash_block_kl()` 使用：

```text
ctx_len = anchor + 1
ctx_hidden = target_hidden[:ctx_len]
```

也就是说，训练 context 包含当前位置 `anchor` 的 target hidden。随后输入：

```text
[anchor token, MASK, MASK, ...]
```

并并行预测 anchor 后的多个位置。

### 推理流水

当前推理每轮执行：

```text
previous verify hidden
        |
        v
target(anchor)                 # 单独计算当前 anchor hidden
        |
        v
concat(previous hidden, anchor hidden)
        |
        v
draft(masked block)
        |
        v
target(draft suffix)           # 验证 draft tokens
        |
        v
accept/crop
```

这样做的动机是让训练和推理都能看到当前 anchor 的 target hidden，条件信息更完整。但代价是每轮被拆成两次 target forward：

1. `anchor_output = target(anchor)`
2. `output = target(draft_suffix)`

这两次调用存在严格的串行依赖，无法简单通过 draft prefetch 消除。

## 官方 Qwen3-8B-DFlash 设计

根据官方项目页、checkpoint 配置和参考 generation 实现，官方方案的关键特征是：

```text
num_hidden_layers = 5
block_size = 16
mask_token_id = 151669
target feature count = 5
```

### 独立 MASK token

官方使用独立的 `mask_token_id=151669`，而不是复用 BOS。

独立 MASK 的潜在优势：

- 明确表示“当前 token 未知，需要并行恢复”。
- 不会把 BOS 的预训练语义引入每一个待预测位置。
- 训练与推理使用同一噪声语义，更符合 block diffusion 的输入定义。

这并不能仅靠配置证明一定提高 Accept，但它是当前最需要隔离验证的结构变量之一。

### 5 层 draft

官方 Qwen3-8B checkpoint 使用 5 个 draft decoder layers。相比当前 6 层方案：

- draft layer 数减少约 `1/6`。
- 单次 block draft 的层计算量预期更低。
- 模型容量可能下降，Accept 也可能随深度下降。

官方项目页强调 acceptance 会随 draft depth 增加，但这不代表越深越好。最终应优化：

```text
每轮期望推进 token 数 / 每轮端到端耗时
```

而不是单独最大化 Accept length。

### anchor 与 target verify

官方参考推理倾向于使用上一次 prefill/verification 已经得到的 target features 作为 draft context，当前 anchor token 作为 block 的已知 token，但不额外获取其 target hidden 后再启动 draft。

其流水可抽象为：

```text
features from previous prefill/verify
        |
        v
draft(anchor + masked positions)
        |
        v
target verifies the block
        |
        v
accept/crop/update features
```

核心收益是每轮维持一次主要 target verification，不增加单独的 anchor target forward。

## 设计对比

### 1. 端到端推理效率

官方设计更有优势，原因包括：

- 5 层 draft 比当前 6 层更轻。
- 不需要在 draft 前单独执行 `target(anchor)`。
- target、draft、verify 的关键路径更短。
- 更适合融合到 SGLang 等生产推理后端。

当前 RexSpec 的异步 hidden-state prefetch 优化解决的是训练阶段在线取 hidden 的等待，不能消除推理阶段 `target(anchor) → draft → target(suffix)` 的串行依赖。

### 2. draft 条件信息

当前设计理论上更强：

- draft 可以看到当前 anchor 的 target hidden。
- draft 层数更多。
- target hidden context 与训练 anchor 定义直接对齐。

但这只是理论优势。只有满足下面条件时，额外 anchor hidden 才值得保留：

```text
额外 acceptance 带来的 target round 减少
>
额外 anchor target forward + 第 6 层 draft 的耗时
```

当前 step 1000 A8 的 Accept length 为 `1.6318`，尚未证明这一条件成立。

### 3. MASK 语义

官方独立 MASK 更符合 block diffusion 的建模假设。当前 BOS-mask 可能仍然可以训练，但存在两个问题：

- BOS embedding 带有已有语义，不是中性的未知 token 表示。
- 与官方 checkpoint 和参考实现不兼容，影响迁移和公平对照。

在没有反向实验证据前，应将官方独立 MASK 作为默认基线，BOS-mask 作为消融分支。

### 4. target hidden 层与 draft 层数

当前显式使用：

```text
target_layer_ids = [1, 9, 17, 25, 33]
```

这与 5 路 target feature 的设计一致，但与 6 个 draft layers 并不是一一对应关系。每个 draft layer 都可以接收融合后的 5 路 target features，因此：

- 5 路 target hidden 不限制 draft 只能有 5 层。
- 6 层在结构上可以工作。
- 但它已经偏离官方 checkpoint 的 5 层速度/质量取舍。

### 5. Accept length 口径

当前 RexSpec 明确区分：

```text
Accept length  = accepted draft tokens
Advance length = accepted draft tokens + verifier/bonus token
```

例如 Accept length 为 `1.63` 时，平均每轮实际前进约 `2.63` tokens。

后续对比官方数据前必须确认其论文或 benchmark 中的 `τ` 是：

- 仅 accepted draft tokens；还是
- 每轮总 advance tokens。

否则可能产生固定约 1 token 的口径偏差。

## 哪个设计更好

### 当前判断

若目标是固定硬件上的 **Output TPS**，官方设计目前更可能更好：

- target forward 次数更少；
- draft 更浅；
- 推理关键路径更短；
- 官方公开结果已经证明其结构可在优化后端上取得高吞吐。

若目标是研究“更强 target conditioning 是否能提高 Accept”，当前 anchor-hidden 设计仍有实验价值。但现有数据只证明增加 anchors 有效，尚未证明：

- 当前 anchor hidden 优于官方 context；
- 6 层优于 5 层的端到端收益；
- BOS-mask 不会限制 acceptance；
- 额外 target forward 能被 Accept 增益补偿。

因此后续主线建议采用：

```text
官方契约作为 baseline
当前设计作为 anchor-hidden enhanced branch
```

而不是继续默认当前设计更好。

## 对照实验总体原则

所有实验统一：

- Target：同一个 Qwen3-8B checkpoint。
- 数据集：同一份 GSM8K prompts，固定顺序与 prompt 数。
- Decoding：greedy，`temperature=0`。
- 输出上限：固定 `max_new_tokens`。
- 硬件：同一张 GPU，确认没有其他任务竞争。
- Backend：先用 Transformers 做结构对照；生产 TPS 另用 SGLang 对照。
- Warmup：每个配置执行相同 warmup。
- Draft length：至少测试 `8/12/16`。
- 质量：检查 speculative 输出与 target-only greedy 的一致性。
- 训练：固定数据顺序、seed、batch、anchors、总 LR schedule 和 checkpoint step。

特别注意：如果 parity 分支只计划观察 step 1000，不能因为设置 `max_steps=1000` 而改变 scheduler 的总周期。应保持与当前 A8 相同的 3-epoch LR schedule，在 checkpoint-1000 停止或评测。

## Phase 0：correctness gate

### 目标

先证明比较的是正确实现，而不是 cache 或指标错误。

### 必做检查

1. **Target-only greedy**
   - 同一 prompts 重复运行，输出 token 稳定。
   - 记录单独 target TPS。

2. **Lossless speculative equivalence**
   - speculative 与 target-only 的输出 token 应一致。
   - 如果 BF16 数值路径造成极少量分叉，需要单独记录，不能直接忽略。

3. **Cache/full-forward equivalence**
   - 短序列上比较 `use_cache=True/False` 的下一 token。
   - 对应位置 logits 和 hidden state 在容差内一致。

4. **Context equivalence**
   - 当前 full context 与 `cache + anchor hidden` 路径一致。
   - official-parity 的 previous-verify context 与参考实现一致。

5. **Crop equivalence**
   - 核对 `crop(start)` 和 `crop(start+1)` 分别对应的 cache 内容。
   - 核对 draft 与 target cache 的当前位置定义。

6. **Accept 口径**
   - 同时输出 accepted draft、advance length 和 target round 数。

## Phase 1：无需训练的官方 checkpoint 对照

### 对照组

```text
T0: target-only Qwen3-8B
O1: 官方 DFlash checkpoint + 官方 Transformers generation
O2: 官方 DFlash checkpoint + RexSpec official-parity generation
C1: 当前 RexSpec A8 checkpoint + 当前 generation
```

### 主要目的

- `O1 vs O2`：验证 RexSpec parity 推理是否正确。
- `O2 vs C1`：比较官方与当前设计的真实端到端差异。
- `T0 vs O1/O2/C1`：计算同硬件真实 speedup。

### 必须记录的指标

- Output TPS。
- Prefill 与 decode time。
- Accept length。
- Advance length。
- `P(accept >= k)`，`k=1...15`。
- 每个 draft position 的 top-1 match。
- target forward 次数 / output token。
- anchor forward、draft、verify 的分段延迟。
- GPU 显存峰值。
- 与 target-only greedy 的 token 一致率。

### 判断标准

如果 `O1` 与 `O2` 输出或 Accept 明显不一致，先修 parity，不进入训练对照。

## Phase 2：整体设计对照

用相同数据、seed、A8、batch 和 3-epoch LR schedule，从头训练：

```text
C-current:
6 layers
BOS-mask
include anchor hidden
current cache/position contract

P-parity:
5 layers
mask_token_id=151669
exclude current anchor hidden
official cache/position contract
```

在 step 500 和 step 1000 使用固定 benchmark。

这一步同时改变三个变量，不能用于严格归因，但可以快速回答：

> 官方契约整体是否值得替代当前主线？

如果 parity 在 step 1000 达到：

```text
TPS 更高
且 Accept 不明显退化
且质量保持 lossless
```

则后续主训练迁移到 parity。当前 A8 run 保留为 current-design baseline。

## Phase 3：单变量结构消融

以 `P-parity` 为共同起点，每次只改变一个变量。

### 实验 A：MASK token

```text
A0: independent MASK = 151669
A1: BOS as MASK = 151643
```

保持：

- 5 层；
- 不含当前 anchor hidden；
- 相同初始化 seed；
- 相同数据和 LR schedule。

判断独立 MASK 是否改善逐位置 top-1、Accept 和收敛速度。

### 实验 B：anchor hidden

```text
B0: context excludes current anchor hidden
B1: context includes current anchor hidden
```

保持：

- 5 层；
- 独立 MASK；
- 相同训练参数。

评测 B1 时必须把单独 `target(anchor)` 的耗时计入 TPS。只看 Accept 不足以判断 B1 更好。

建议额外计算：

```text
accept_gain_per_extra_anchor_ms
```

如果 B1 Accept 提升很小但 target latency 明显增加，则淘汰 anchor-hidden 路径。

### 实验 C：draft depth

```text
C0: 5 draft layers
C1: 6 draft layers
```

保持：

- 独立 MASK；
- 不含当前 anchor hidden；
- 其他配置完全相同。

同时比较：

- Accept 增量；
- draft latency 增量；
- Output TPS；
- 显存。

只有第 6 层提高的 Accept 足以降低 target round 数时，才保留 6 层。

## Phase 4：现有 A8 baseline 曲线

当前 A8 run 仍有价值，它代表 current-design 的训练曲线。

建议固定评测：

```text
checkpoint-006000
checkpoint-008000
checkpoint-010000
draft_tokens = 8, 12, 16
```

停止规则：

```text
连续两个 checkpoint:
Accept 增量 < 0.15
且 TPS 增量 < 5%
```

满足后停止继续依靠训练步数提升，不必盲目跑满 3 epochs。

现阶段不把平均 Accept 8 作为线性 DFlash 的近期目标。先验证能否稳定进入 `3–4`，并确认这一区间对应真实 TPS 增益。

## Phase 5：位置诊断与 loss 改进

只有 official-parity 主线确定后，才进行 loss 消融，避免结构和 loss 同时变化。

### 位置诊断

记录：

```text
P(accept >= 1)
P(accept >= 2)
...
P(accept >= 15)
```

并记录每个位置独立 top-1 match。两者含义不同：

- 独立 top-1 高但 survival 低：前部单点错误截断了整轮接受。
- 后部 top-1 本身低：长位置监督或模型条件能力不足。

### gamma 对照

当前 position loss：

```text
weight(position) = exp(-position / gamma)
gamma = 4
```

后部 token 权重衰减较快。建议从同一 parity checkpoint 分叉：

```text
L0: gamma=4, KL only
L1: gamma=8, KL only
```

先运行 500–1000 step。只有 gamma=8 明显改善后部 top-1 和 survival，才继续增大 gamma。

### KL + hard-token CE

如果 KL 持续下降，但 target greedy top-1 和 Accept 不明显改善，再测试：

```text
L2: gamma=8, KL + low-weight target-argmax CE
```

CE 的目的不是替代 KL，而是让训练目标与 greedy acceptance 更直接对齐。

## Phase 6：训练效率改进

结构正确后，再优化单位训练时间。

### DDP no_sync

当前每个 anchor 都单独 backward。可以让一个 optimizer step 中前面的 backward 使用 `no_sync()`，只在最后一次 backward 做 all-reduce。

验证：

- 单卡 loss/gradient 数值等价。
- 4 卡短跑无 NCCL 错误。
- step time 和通信占比下降。

### anchor chunk 向量化

将同一样本多个 anchors 按 chunk 组织：

```text
chunk_size = 1, 2, 4
```

比较：

- step time；
- 显存峰值；
- loss 数值；
- anchors/s。

在 A8 成本明显下降前，不建议继续扩大到 A16。

### hidden-state prefetch

保留当前 `prefetch_depth=3`。已有结果显示 prefetch 主要平滑 online-vLLM 尾延迟，不能解决 draft forward/backward 或推理 target 串行调用。

只有 fetch wait 再次成为 step time 的主要占比时，才继续增大队列或重构数据服务。

## Phase 7：架构升级条件

如果满足：

- correctness gate 全部通过；
- official-parity 实现正确；
- MASK、context、depth 已完成单变量实验；
- gamma 和 mixed loss 已进入平台；
- Accept 仍明显低于 `3–4`；

则问题更可能来自单次并行 block 中后续位置缺少显式 token-to-token 依赖，而不是训练数据或步数不足。

此时再评估：

1. **Markov/refine**
   - 让后续位置显式依赖第一轮 draft。
   - 用第二次轻量 refinement 换取更长 survival。

2. **SMFlash**
   - 借鉴 recurrent/refine 结构。
   - 重点评估 draft latency 是否足够低。

3. **DDTree**
   - 用多候选覆盖 target token。
   - 必须计入 tree verification 宽度，不能直接将 tree accept 与线性 Accept 比较。

这些架构仍以端到端 TPS 为最终指标。

## 推荐执行顺序

```text
P0  correctness gate
 |
 v
P1  official checkpoint: official generation vs RexSpec parity
 |
 v
P2  1000-step current vs parity 整体对照
 |
 v
P3  MASK / anchor hidden / depth 单变量消融
 |
 v
P4  gamma 与 KL+CE
 |
 v
P5  no_sync 与 anchor chunk
 |
 v
P6  必要时进入 Markov/refine、SMFlash 或 DDTree
```

## 决策规则

### 迁移到 official-parity 主线

满足以下条件：

- parity correctness 通过；
- step 1000 Accept 不明显低于 current design；
- 同硬件 Output TPS 更高；
- target forward 次数和分段延迟符合预期。

### 保留 anchor hidden

仅当：

- Accept 或 survival 有稳定、可重复的显著提升；
- 提升足以覆盖额外 target anchor forward；
- 最终 Output TPS 高于无 anchor-hidden 方案。

### 保留 6 层

仅当：

- 6 层相对 5 层提高的 Accept 能减少足够多的 target verification rounds；
- 最终 TPS 和显存仍优于 5 层方案。

### 转向新架构

当线性 parity 模型在正确实现和合理 loss 下进入平台，且 Accept 仍低于 `3–4` 时，不再通过增加 epochs、anchors 或 draft depth 追求平均 8 tokens。

## 成功标准

1. 官方 checkpoint 在官方 generation 和 RexSpec parity generation 上具有可解释的一致行为。
2. target-only 与 speculative 输出保持 lossless。
3. 得到 current design 与 official-parity 的同协议 1000-step 对照。
4. 分别得到 MASK、anchor hidden、5/6 层的单变量结论。
5. 能解释 TPS 差异来自：
   - Accept；
   - target forward 次数；
   - draft 深度；
   - cache/后端开销。
6. 线性 DFlash 阶段以 Accept `3–4` 为目标，并且必须伴随真实 TPS 增益。
7. 如果达不到目标，形成具有位置 survival 证据的架构升级结论。

## 参考

- [DFlash 官方项目页整理](../../../../docs/document/dflash/2026-07-15_DFlash官方项目页.md)
- [DFlash 官方项目](https://z-lab.ai/projects/dflash/)
- [DFlash 官方代码](https://github.com/z-lab/dflash)
- [Qwen3-8B-DFlash-b16 checkpoint](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16)
- [RexSpec DFlash 训练效率与 Anchor 设计取舍](./2026-07-13_DFlash训练效率与Anchor设计取舍.md)
- [max_anchors=4 与 8 的 step 1000 对比结果](../log/train/2026-07-14_max_anchors_4与8_step1000对比结果.md)
- `src/rexspec/models/dflash/qwen3/generation.py`
- `src/rexspec/train/dflash.py`
