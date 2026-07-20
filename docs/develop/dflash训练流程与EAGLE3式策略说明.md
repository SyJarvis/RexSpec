# DFlash 训练流程与 EAGLE3 式策略说明

本文说明 RexSpec 当前 DFlash 训练闭环的设计：训练主体仍然是 DFlash draft model，但训练数据、loss 和 rollout 策略借鉴了 EAGLE3 的若干思想。

参考资料：

- EAGLE-3 论文：<https://arxiv.org/abs/2503.01840>
- EAGLE 官方仓库：<https://github.com/SafeAILab/EAGLE>
- DFlash 官方仓库：`lib/dflash`

## 当前推荐流程（2026-07-20）

根因验证完成后，Qwen3-8B DFlash Base 的推荐流程更新为：

```text
OpenPerfectBlend 原始对话
  -> prepare_data.py：套 chat template 并 tokenize
  -> generate_target_continuations.py：保留 prompt，由 Qwen3-8B greedy
     重新生成 assistant continuation
  -> 启动修复后的 vLLM hidden-extraction server
  -> train.py --training-mode online-vllm：训练时逐 batch 在线抽取
     target hidden states
  -> 只训练 DFlash Base draft model
```

需要严格区分两类“在线”：

- continuation generation：训练前离线执行一次，结果持久化并在三个 epoch 中复用；
- target signal extraction：训练时在线执行，每个 batch 实时获取 hidden states。

### 原始数据与 target-generated 数据的区别

`prepare_data.py` 只负责格式化和分词。它生成的：

```text
input_ids = prompt tokens + 数据集原始 assistant tokens
```

Qwen3-8B 对该序列抽取 hidden states 时采用 teacher forcing。hidden states 虽然来自
Qwen3-8B，但 assistant token 轨迹仍来自原始数据集，并不是 Qwen3-8B 自己的回答。

`generate_target_continuations.py` 读取上述 Arrow 后：

1. 根据 `prompt_len` 保留 prompt token；
2. 丢弃原始 assistant continuation；
3. 使用 Qwen3-8B greedy generation 生成新 continuation；
4. 保持原 `prompt_len`，写入新的 Arrow。

因此 target-generated 数据是：

```text
input_ids = 原 prompt tokens + Qwen3-8B 自生成 assistant tokens
```

这样训练上下文更接近 target model 自己在推理时访问的轨迹。2048 条 matched-prompts
消融中，target-generated continuation 将 GSM8K Average Accept Length 从
`0.5751` 提升到 `1.0789`，因此完整重训采用这一数据 recipe。

### 当前在线训练入口

生成完成后，`train.py` 本身不需要为 target-generated 数据修改。相对于修复后的
原始在线训练命令，只需将：

```text
--tokenized
```

改为：

```text
cache/train/dflash/qwen3_8b_target_generated_full/tokenized.arrow
```

并使用新的 `--output-dir`、`--hidden-states-dir` 和 WandB run name，避免覆盖旧实验。
其余关键合同保持不变：

```text
--dflash-variant dflash_base
--training-mode online-vllm
--target-layer-ids 1,9,17,25,33
--include-verifier-last-layer
--dflash-decay-gamma 4
```

hidden-extraction server 必须使用修复后的实现：

- prefix caching 关闭；
- chunked prefill 关闭；
- DFlash layer IDs 到 vLLM auxiliary IDs 的 `+1` 映射正确；
- verifier 使用 post-final-RMSNorm hidden states；
- 返回 hidden token 数必须与输入 token 数相同。

本节是当前推荐的完整重训路径。下文的 `prepare -> offline extract -> train` 三阶段说明
保留为历史实现和离线 cache 备选路径，不代表当前完整训练使用离线 hidden cache。

## 1. 目标

当前目标不是实现 EAGLE3，也不是替换 DFlash 架构，而是训练一个适配 Qwen3-8B target model 的 DFlash draft model。

训练闭环需要满足：

```text
原始数据集
  -> tokenize 成统一训练样本
  -> 冻结 target model，离线抽取 target hidden states 和 target logits
  -> 用 DFlash draft model 做 training-time 多步 rollout
  -> 用 target logits 的概率分布监督 draft logits
  -> 保存 draft checkpoint
  -> 后续接入 benchmark 验证 acceptance / TPS / quality
```

当前默认示例：

```text
target model: Qwen/Qwen3-8B
dataset:      mlabonne/open-perfectblend
draft model:  Qwen3DFlashDraftModel
```

## 2. 三阶段脚本

训练被拆成三个独立阶段，避免把数据处理、target signal 生成和训练逻辑混在一起。

### 2.1 数据准备

入口：

```bash
python scripts/prepare_data.py \
  --dataset mlabonne/open-perfectblend \
  --tokenizer Qwen/Qwen3-8B \
  --max-samples 1000
```

输出：

```text
cache/train/dflash/qwen3_8b_open_perfectblend/
├── tokenized.arrow
└── tokenized.manifest.json
```

每条样本包含：

```text
sample_id
source
input_ids
prompt_len
metadata
```

这里的 `prompt_len` 是 assistant 回复开始前的 token 边界。训练时只对 assistant 区间采样 anchor，避免把用户 prompt 当作要学习的回复 token。

### 2.2 Target Signal 抽取

入口：

```bash
python scripts/extract_hidden_states.py \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend/tokenized.arrow \
  --target-model Qwen/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --backend transformers \
  --device cuda
```

输出：

```text
cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden/
├── manifest.json
├── index.jsonl
└── shards/
    ├── sample-000000.pt
    ├── sample-000001.pt
    └── ...
```

每个 shard 当前保存：

```text
target_hidden
verifier_last_hidden
```

`target_hidden` 是从 target model 的多层 hidden states 中选取并拼接得到的 DFlash 条件特征。`verifier_last_hidden` 是 target model 最终 hidden states，训练时通过冻结的 target `lm_head` 构造 teacher logits。

当前 `--backend sglang` 只是预留参数。标准 SGLang/OpenAI-compatible HTTP API 默认不返回逐层 hidden states，因此目前实际可用路径是 `--backend transformers`。如果后续要用 SGLang 生成训练信号，需要在 SGLang 服务端增加自定义 endpoint 或 trace provider，把指定层 hidden states 返回或落盘。

### 2.3 DFlash 训练

入口：

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
  --target-model Qwen/Qwen3-8B \
  --rollout-steps 4 \
  --dflash-decay-gamma 4.0 \
  --warmup-steps 100 \
  --epochs 5 \
  --device cuda
```

可选 DeepSpeed ZeRO-2：

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
  --target-model Qwen/Qwen3-8B \
  --deepspeed-zero2 \
  --device cuda
```

输出：

```text
outputs/train/dflash_qwen3_8b_open_perfectblend/
├── train_config.json
├── train_log.jsonl
├── checkpoint-000500/
└── final/
```

本地日志默认开启，不依赖 wandb 或网络。每个 optimizer step 会向 `train_log.jsonl` 追加一行 JSON，包含：

```text
step
max_steps
epoch
step_in_epoch
steps_per_epoch
loss
learning_rate
samples
anchors
elapsed_sec
samples_per_sec
rollout_steps
dflash_decay_gamma
cuda_memory_allocated_gb
cuda_max_memory_allocated_gb
```

训练启动时会使用 `rich` 打印基础参数摘要，包括 target model、cache/output 路径、样本数、`steps_per_epoch`、最终 `max_steps`、draft 层数、target layer ids、block/rollout 配置和优化器关键参数。运行前需要先安装 `requirements.txt` 中的依赖。

如果需要 wandb，可以显式打开：

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
  --target-model Qwen/Qwen3-8B \
  --wandb-project rexspec-dflash \
  --wandb-run-name qwen3_8b_openperfectblend_softce \
  --device cuda
```

wandb 只镜像本地日志中的指标；本地 `train_log.jsonl` 仍然是主记录。

## 3. DFlash 训练主体

当前训练主体是 RexSpec 中的：

```text
Qwen3DFlashDraftModel
```

也就是 DFlash 架构本身不变。它的核心输入仍然是：

```text
target_hidden
noise_embedding
position_ids
```

训练时 target model 被冻结，只提供：

```text
input embedding
lm_head
target hidden states
target logits
```

这点很重要：训练目标不是更新 target model，而是让 DFlash draft model 更接近 target model 的 token 分布。

## 4. 当前训练样本构造

对一条 tokenized 样本：

```text
input_ids = [prompt tokens..., assistant tokens...]
prompt_len = assistant 开始位置
```

训练时在 assistant 区间采样 anchor：

```text
anchor >= prompt_len - 1
anchor + rollout_steps < seq_len
anchor + block_size <= seq_len
```

对每个 anchor，构造一个 DFlash block：

```text
draft_ids = [anchor_token, mask, mask, ..., mask]
```

其中：

```text
target_hidden = hidden states up to anchor
noise_embedding = embedding(draft_ids)
position_ids = context positions + draft block positions
```

然后让 DFlash draft model 预测后续 token 的分布。

## 5. KL 分布监督

早期最小闭环使用 hard CE：

```text
loss = CE(draft_logits, ground_truth_token_id)
```

现在使用 teacher distribution 做 KL：

```text
teacher_logits = lm_head(verifier_last_hidden)
teacher_probs = softmax(teacher_logits)
student_log_probs = log_softmax(draft_logits)
loss = KL(teacher_probs || student_probs)
```

这样做的原因：

1. teacher logits 包含完整分布信息，不只是一个 argmax token。
2. speculative decoding 的接受率取决于 draft distribution 和 target distribution 的接近程度。
3. hard label 会把 target 对多个合理 token 的不确定性压成单点标签，信息损失更大。
4. soft label 更接近“拟合 target model 行为”，而不只是拟合数据集 token。

这也是我们从 EAGLE3-style recipe 中借鉴的核心训练目标之一：让 draft 直接拟合 target 的 token 概率分布。

## 6. DFlash block 训练

普通单步训练只优化：

```text
prefix -> draft token 1
```

但 DFlash 推理时是围绕一个 anchor 生成一个 draft block：

```text
anchor -> [draft token 1, draft token 2, draft token 3, ...]
```

因此训练也按 block 对齐，而不是把 DFlash 退化成普通 next-token LM。

当前训练中模拟这个过程：

```text
input = anchor token embedding + mask embeddings
output positions 1..N predict token anchor+1..anchor+N
```

## 7. Block 内 loss 权重

当前总 loss：

```text
position 0 = anchor，不训练
position 1 = 1
position 2+ = exp(-(pos - 1) / gamma)
```

默认：

```text
rollout_steps = 4
dflash_decay_gamma = 4.0
```

为什么 block 后续位置权重衰减：

1. 越靠后的 draft position 通常越难被 target 接受。
2. speculative decoding 中前几个 token 的接受率更关键。
3. 这和 speculators DFlash 的 block-position decay 对齐。

## 8. 优化器与调度

当前默认：

```text
optimizer = AdamW
learning_rate = 3e-4
weight_decay = 0.01
scheduler = WarmupDecayLR
epochs = 5
warmup_steps = 100
min_lr_ratio = 0.1
```

WarmupDecayLR 的逻辑：

```text
warmup 阶段:
  lr 从接近 0 线性升到 learning_rate

decay 阶段:
  lr 从 learning_rate 线性降到 learning_rate * min_lr_ratio
```

默认按 epoch 推导训练步数：

```text
steps_per_epoch ≈ 有效样本数 / batch_size
max_steps = epochs * steps_per_epoch
```

如果显式传入 `--max-steps`，则使用指定 step 数覆盖 epoch 推导。

为什么这样做：

1. DFlash draft 是随机初始化/部分新初始化的小模型，早期梯度容易不稳定。
2. KL 使用完整 vocab distribution，梯度比 hard CE 更密。
3. DFlash block 内多个位置同时训练，warmup 可以降低训练初期爆炸风险。
4. decay 可以在后期减小参数震荡。

DeepSpeed ZeRO-2 是可选路径：

```text
--deepspeed-zero2
```

它用于多卡/大 batch 训练时降低 optimizer state 和 gradient 的显存压力。当前不是默认依赖；未安装 `deepspeed` 时会明确报错。

## 9. EAGLE3 是怎么做的

根据 EAGLE-3 论文和官方仓库，EAGLE3 相比早期 EAGLE 的关键变化是：

1. 早期 EAGLE 在 feature level 做 autoregression，预测 target model 的 top-layer feature，再通过 target LM head 得到 token distribution。
2. EAGLE3 移除了 feature prediction constraint，不再要求 draft 输出拟合 target top-layer feature。
3. EAGLE3 改为 direct token prediction，让 draft 直接服务 token 预测目标。
4. EAGLE3 使用 low / middle / high 多层 target features 的融合，而不是只依赖 top-layer feature。
5. EAGLE3 提出 training-time test，在训练阶段模拟推理时的多步递归生成，让 draft 适应自己上一步输出带来的分布偏移。
6. EAGLE3 仍可结合 EAGLE2 的 dynamic draft tree，用于推理阶段提高候选利用率。

论文中强调的动机是：如果只训练单步，模型在第 2 步、第 3 步看到的输入分布会和训练时不同；training-time test 通过把模拟推理步骤放进训练过程，缓解这个 mismatch。

## 10. 我们借鉴了 EAGLE3 什么

RexSpec 当前 DFlash 训练借鉴的是训练 recipe，而不是模型架构。

借鉴点：

| EAGLE3 思想 | RexSpec DFlash 中的对应做法 |
| --- | --- |
| target model 冻结 | 训练时冻结 Qwen3-8B，只训练 DFlash draft |
| 使用多层 target features | `target_hidden` 从多层 hidden states 选取并拼接 |
| 不做 feature regression | 当前 loss 不要求 draft hidden 拟合 target hidden |
| direct token prediction | draft hidden 过 target lm_head 得到 token logits |
| 拟合 target token 分布 | 使用 frozen target `lm_head` 构造 teacher logits 并做 KL |
| training-time test | 借鉴其“训练形态贴近推理形态”的思想，落到 DFlash block 训练 |
| 后续位置衰减 | 使用 DFlash block-position decay |
| 工程训练配置 | AdamW + warmup decay + 可选 ZeRO-2 |

这些点的目标一致：提高 draft distribution 和 target distribution 的接近程度，尤其是递归生成多步时的稳定性。

## 11. 哪些是我们自己的设计

我们没有照搬 EAGLE3，而是在 DFlash 架构约束下做了适配。

### 11.1 模型仍然是 DFlash

EAGLE3 的 draft model 是它自己的 autoregression head / decoder 设计。RexSpec 当前仍使用：

```text
Qwen3DFlashDraftModel
```

DFlash 的输入结构、block drafting 逻辑、后续 speculative integration 方向都保持不变。

### 11.2 训练信号服务于 DFlash block

EAGLE3 强调 feature fusion 后的 token prediction。RexSpec 当前则把多层 hidden states 作为 DFlash 的 `target_hidden` 条件输入。

也就是说：

```text
EAGLE3:
  multi-layer features -> fused feature -> EAGLE3 draft

RexSpec DFlash:
  multi-layer hidden states -> DFlash target_hidden -> Qwen3DFlashDraftModel
```

### 11.3 不缓存完整 target logits

当前缓存 `verifier_last_hidden`，训练时通过 frozen target `lm_head` 生成 teacher logits。

优点：

```text
磁盘占用低于完整 logits cache
和 speculators/EAGLE3 hidden-state cache 路线一致
训练时仍能得到完整 teacher distribution
```

缺点：

```text
训练时需要加载 target lm_head
不能完全避免 vocab 维度计算
```

后续如果 I/O 和计算仍然太重，可以再研究 top-k teacher distribution：

```text
target_topk_indices
target_topk_logits
```

这样会更接近工程可扩展版本。

### 11.4 当前按 DFlash block 对齐训练

当前训练不再把 DFlash 当成递归 token generator 来做 soft embedding rollout，而是按 DFlash 的 anchor block 结构训练：

```text
input = anchor embedding + mask embeddings
output position 1..N -> token anchor+1..anchor+N
```

block 内 position 0 是 anchor，不参与 loss；后续位置使用 DFlash decay：

```text
position 1 = 1
position 2+ = exp(-(pos - 1) / gamma)
```

### 11.5 当前不是 tree training

EAGLE3 可结合 EAGLE2 dynamic draft tree。RexSpec 当前 DFlash 训练还是线性 block rollout，没有训练 tree candidate。

这是有意选择：

```text
先验证 DFlash block draft 训练闭环
再考虑 DDTree / TreeFlash / tree-aware loss
```

## 12. 为什么不是直接实现 EAGLE3

原因很明确：

1. 项目当前 benchmark 和 speculative path 重点是 DFlash。
2. DFlash 已经有 Qwen3 model adapter 和 generation loop。
3. 直接切 EAGLE3 会引入新的模型结构、推理路径、tree verifier 和 serving 适配。
4. 当前目标是训练能接入现有 DFlash benchmark 的 draft checkpoint。

所以当前路线是：

```text
保留 DFlash 架构
吸收 EAGLE3 的训练策略
用 benchmark 验证是否提升 DFlash acceptance 和 throughput
```

## 13. 当前限制

### 13.1 SGLang hidden states 尚未接入

`scripts/extract_hidden_states.py --backend sglang` 当前不可用。标准 SGLang/OpenAI API 不返回逐层 hidden states。

要支持 SGLang，需要：

```text
1. 在 SGLang server 增加 hidden/logits extraction endpoint
2. 或者在 SGLang 内部写 trace provider 直接落盘
3. 保证 layer ids、dtype、tokenizer、chat template 与训练 manifest 一致
```

### 13.2 完整 logits cache 占用很大

完整 logits shape：

```text
[seq_len, vocab_size]
```

对 Qwen3-8B 这类模型，vocab 很大，长序列和大数据集会造成明显磁盘压力。

后续优先优化方向：

```text
top-k logits cache
按 shard 合并存储
safetensors / mmap
压缩 dtype
```

### 13.3 训练还没有端到端大模型验证

当前已经做过：

```text
python -m py_compile ...
脚本 --help smoke check
```

但还没有在 GPU 环境中完整跑：

```text
prepare -> extract -> train -> benchmark
```

真正判断训练策略是否有效，需要看：

```text
training loss
draft token KL
benchmark acceptance_rate
avg_acceptance_length
output_tps
quality score / task accuracy
```

## 14. 推荐的下一步

第一阶段建议只跑小样本 smoke test：

```bash
python scripts/prepare_data.py \
  --dataset mlabonne/open-perfectblend \
  --tokenizer Qwen/Qwen3-8B \
  --max-samples 32
```

```bash
python scripts/extract_hidden_states.py \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend/tokenized.arrow \
  --target-model Qwen/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --backend transformers \
  --device cuda \
  --max-samples 32
```

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
  --target-model Qwen/Qwen3-8B \
  --rollout-steps 4 \
  --max-steps 20 \
  --device cuda
```

确认能训练后，再扩大：

```text
32 samples -> 1k samples -> 10k samples -> full dataset
```

每次扩大都应该同时记录：

```text
loss 曲线
checkpoint
benchmark metrics
显存
磁盘
单 step 时间
```

这样可以判断当前 EAGLE3-style DFlash training recipe 是否真的提高 DFlash 的推理接受率，而不是只让训练 loss 下降。
