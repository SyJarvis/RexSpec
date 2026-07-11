# DFlash 数据准备与 Target Signal 抽取说明

本文只说明 DFlash 训练前的两件事：

```text
1. 数据准备：raw dataset -> tokenized.arrow
2. Target Signal 抽取：tokenized.arrow -> target_hidden + verifier_last_hidden cache
```

训练本身见：

```text
docs/develop/dflash训练流程与EAGLE3式策略说明.md
```

## 1. 为什么要拆成两个阶段

DFlash 训练需要 target model 的中间信号：

```text
target_hidden
verifier_last_hidden
```

这些信号生成成本高，尤其是 Qwen3-8B 这类模型。把它们离线缓存有几个好处：

1. 训练失败时不用重新跑 target forward。
2. 可以反复试不同 draft 训练策略。
3. 数据、target signal、draft training 三个问题可以独立排查。
4. benchmark 对比更稳定，因为训练数据和 teacher signal 是固定的。

所以当前闭环是离线训练：

```text
raw dataset
  -> tokenized.arrow
  -> target_hidden + verifier_last_hidden cache
  -> train DFlash draft
```

## 2. 数据准备

入口脚本：

```text
scripts/prepare_data.py
```

默认配置：

```text
dataset:   mlabonne/open-perfectblend
split:     train
tokenizer: Qwen/Qwen3-8B
output_dir: cache/train/dflash/qwen3_8b_open_perfectblend
```

推荐先跑小样本：

```bash
python scripts/prepare_data.py \
  --dataset mlabonne/open-perfectblend \
  --tokenizer Qwen/Qwen3-8B \
  --max-samples 32
```

扩大样本：

```bash
python scripts/prepare_data.py \
  --dataset mlabonne/open-perfectblend \
  --tokenizer Qwen/Qwen3-8B \
  --max-samples 1000
```

## 3. 输入数据假设

当前实现优先支持 ShareGPT/OpenAI chat 风格数据。

`mlabonne/open-perfectblend` 的样本中主要依赖：

```text
conversations
source
```

`conversations` 中每轮可以是：

```json
{"from": "human", "value": "..."}
{"from": "gpt", "value": "..."}
```

也可以是：

```json
{"role": "user", "content": "..."}
{"role": "assistant", "content": "..."}
```

脚本会统一归一化为：

```text
system / user / assistant
```

当前训练只使用最后一轮 assistant 回复：

```text
prompt_messages = 最后一轮 assistant 之前的所有消息
full_messages   = prompt_messages + 最后一轮 assistant
```

然后分别 tokenize：

```text
prompt_ids = tokenizer.apply_chat_template(prompt_messages, add_generation_prompt=True)
input_ids  = tokenizer.apply_chat_template(full_messages, add_generation_prompt=False)
```

`prompt_len` 用于标记 assistant 回复开始位置。

## 4. tokenized.arrow 格式

输出目录：

```text
cache/train/dflash/qwen3_8b_open_perfectblend/
├── tokenized.arrow
└── tokenized.manifest.json
```

每行字段：

```text
sample_id
source
input_ids
prompt_len
metadata
```

字段含义：

| 字段 | 含义 |
| --- | --- |
| `sample_id` | 样本 ID。没有原始 ID 时用 dataset 名和 row index 生成 |
| `source` | 原始数据来源 |
| `input_ids` | 完整 prompt + assistant 回复 token |
| `prompt_len` | assistant 回复开始边界 |
| `metadata` | JSON 字符串，记录 dataset、split、row index |

为什么保存 `prompt_len`：

```text
训练时只在 assistant 区间采样 anchor
避免把用户 prompt token 当作需要预测的回复 token
```

## 5. tokenized.manifest.json

manifest 记录数据生成配置：

```json
{
  "created_at": 0,
  "kind": "rexspec.dflash.tokenized",
  "args": {
    "dataset": "mlabonne/open-perfectblend",
    "split": "train",
    "tokenizer": "Qwen/Qwen3-8B",
    "max_samples": 32,
    "max_length": 4096,
    "seed": 42,
    "enable_thinking": false
  },
  "num_samples": 32
}
```

这个文件后续用于检查：

```text
dataset 是否一致
tokenizer 是否一致
chat template 是否一致
样本数量是否符合预期
```

## 6. Target Signal 抽取

入口脚本：

```text
scripts/extract_hidden_states.py
```

推荐先跑小样本：

```bash
python scripts/extract_hidden_states.py \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend/tokenized.arrow \
  --target-model Qwen/Qwen3-8B \
  --backend transformers \
  --device cuda \
  --max-samples 32
```

默认输出：

```text
cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden/
├── manifest.json
├── index.jsonl
└── shards/
    ├── sample-000000.pt
    ├── sample-000001.pt
    └── ...
```

## 7. 当前 backend 状态

当前可用：

```text
--backend transformers
```

即在本地进程加载 target model：

```text
AutoModelForCausalLM.from_pretrained(...)
output_hidden_states=True
```

当前不可用：

```text
--backend sglang
```

原因是标准 SGLang/OpenAI-compatible HTTP API 默认不返回逐层 hidden states。DFlash 训练需要：

```text
selected target hidden states
target logits
```

如果后续要支持 SGLang，需要在 SGLang 服务端增加专门的训练信号导出能力，例如：

```text
1. 自定义 endpoint：输入 input_ids，返回 hidden/logits 或直接落盘
2. 内部 trace provider：在 forward 后保存指定 layer hidden states
3. 与 RexSpec cache manifest 对齐 layer ids、dtype、tokenizer、chat template
```

## 8. target_hidden 怎么来

DFlash draft 不直接使用 target model 的全部 hidden states，而是选取若干层并拼接。

如果显式传入 `--target-layer-ids`，则直接使用这组 layer ids。否则 layer ids 由：

```text
build_target_layer_ids(num_target_layers, num_draft_layers)
```

生成。

以 Qwen3-8B、`--target-layer-ids 1,9,17,25,33` 为例，会选取 5 个 low/middle/high target hidden states。未显式指定时，Qwen3-8B、`num_draft_layers=6` 会默认生成 `[1, 7, 14, 20, 27, 33]`。

抽取逻辑：

```text
target output.hidden_states
  -> select layer ids
  -> concat on hidden dimension
  -> target_hidden
```

shape 概念上是：

```text
target_hidden: [seq_len, num_selected_layers * hidden_size]
```

这个 `target_hidden` 会在训练时作为 DFlash 的条件输入。

## 9. teacher logits 怎么来

target forward 会缓存两类 hidden states：

```text
target_hidden
verifier_last_hidden
```

其中 `target_hidden` 是 DFlash 条件特征；`verifier_last_hidden` 是 target model 最终 hidden states，训练时再通过冻结的 target `lm_head` 构造 teacher logits：

```text
teacher_logits = lm_head(verifier_last_hidden)
```

这样不需要离线保存完整 vocab logits。训练时使用 teacher logits 的分布做 KL 监督：

```text
teacher_probs = softmax(teacher_logits)
student_log_probs = log_softmax(draft_logits)
loss = KL(teacher_probs || student_probs)
```

为什么不只保存 token labels：

1. token label 只保存一个正确 token。
2. teacher logits 的完整分布包含 target 对多个候选 token 的偏好。
3. speculative decoding 的接受率更依赖 draft 分布是否接近 target 分布。
4. soft label 更接近“拟合 target model 行为”。

## 10. shard 格式

每个 shard 是一个 `.pt` 文件：

```text
shards/sample-000000.pt
```

内容：

```python
{
    "target_hidden": Tensor[seq_len, hidden_width],
    "verifier_last_hidden": Tensor[seq_len, hidden_size],
}
```

`index.jsonl` 负责把样本元信息和 shard 对上：

```json
{
  "sample_id": "...",
  "input_ids": [1, 2, 3],
  "prompt_len": 128,
  "hidden_path": "shards/sample-000000.pt"
}
```

训练脚本读取：

```text
index.jsonl
  -> input_ids / prompt_len / hidden_path
  -> load shard
  -> target_hidden + verifier_last_hidden
```

## 11. manifest.json

Target Signal cache 的 manifest 记录：

```text
kind
args
num_samples
signal_fields
target_layer_ids
hidden_size
num_target_layers
vocab_size
```

示例：

```json
{
  "kind": "rexspec.dflash.target_hidden",
  "signal_fields": ["target_hidden", "verifier_last_hidden"],
  "target_layer_ids": [1, 9, 17, 25, 33],
  "hidden_size": 4096,
  "num_target_layers": 36,
  "vocab_size": 151936
}
```

后续训练应该检查这些信息，确认：

```text
target model 匹配
target_layer_ids 匹配
hidden_width 匹配 DFlash config
vocab_size 匹配 target lm_head
```

训练脚本未显式传入 `--target-layer-ids` 时，会优先使用 cache `manifest.json` 中保存的 `target_layer_ids`；如果 manifest 不存在该字段，才退回到按 `num_draft_layers` 均匀生成。

## 12. 为什么不保存完整 logits

早期闭环可以直接缓存 `target_logits`，但这会带来很高的磁盘和 I/O 成本。当前实现改为缓存 `verifier_last_hidden`，训练时用 frozen target `lm_head` 现场还原 teacher logits。

优点：

```text
磁盘占用明显下降
target signal 更接近 speculators/EAGLE3 的官方路径
仍然可以训练时得到完整 teacher distribution
```

缺点：

```text
训练时需要加载 frozen target lm_head
teacher logits 计算从数据准备阶段转移到训练阶段
```

粗略估算：

```text
seq_len * vocab_size * dtype_bytes
```

例如：

```text
4096 tokens * 150k vocab * 2 bytes ≈ 1.2GB / sample
```

实际数据长度可能更短，但完整 logits 依然是当前最大的存储风险。

## 13. 后续压缩方向

全量训练前，建议优先考虑 top-k teacher cache：

```text
target_topk_indices: [seq_len, k]
target_topk_logits:  [seq_len, k]
```

例如：

```text
k = 32 或 64
```

训练时只在 top-k distribution 上计算 distillation loss，或者把 top-k 近似还原成稀疏 teacher distribution。

其他优化：

```text
safetensors shard
mmap
多个样本合并成大 shard
按 seq_len bucketing
只保存 assistant 区间 logits
只保存 rollout 可用位置 logits
```

## 14. 常见问题

### 14.1 是否需要启动 SGLang

当前不需要。

这条命令：

```bash
python scripts/extract_hidden_states.py \
  --backend transformers
```

会直接用 Transformers 本地加载 target model。

### 14.2 为什么不直接训练时在线跑 target

可以做，但不建议作为第一版。

在线 target 训练会同时引入：

```text
target forward 成本
训练吞吐匹配
服务超时
batching
cache 一致性
重试
分布式同步
```

离线 cache 更容易定位问题。

### 14.3 `prompt_len` 不准会怎样

如果 `prompt_len` 不准，训练会把 prompt token 或 assistant token 边界弄错。

表现可能是：

```text
loss 异常
draft 学会复述用户输入
benchmark acceptance 很差
```

所以准备数据后应该抽样 decode 检查。

### 14.4 hidden layer ids 改了是否要重抽 cache

需要。

`target_hidden` 是按指定 layer ids 拼接出来的。改变 `num_draft_layers` 或 `target_layer_ids` 后，旧 cache 不再匹配。

## 15. 推荐 smoke test

第一步：

```bash
python scripts/prepare_data.py \
  --dataset mlabonne/open-perfectblend \
  --tokenizer Qwen/Qwen3-8B \
  --max-samples 32
```

第二步：

```bash
python scripts/extract_hidden_states.py \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend/tokenized.arrow \
  --target-model Qwen/Qwen3-8B \
  --backend transformers \
  --device cuda \
  --max-samples 32
```

检查：

```text
target_hidden/manifest.json
target_hidden/index.jsonl
target_hidden/shards/*.pt
```

第三步：

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
  --target-model Qwen/Qwen3-8B \
  --rollout-steps 4 \
  --max-steps 20 \
  --log-every 1 \
  --device cuda
```

如果 smoke test 通过，再扩大到：

```text
1000 samples
10000 samples
full dataset
```

每次扩大都记录：

```text
cache 大小
抽取速度
训练 step 时间
显存
loss
benchmark acceptance
benchmark TPS
```
