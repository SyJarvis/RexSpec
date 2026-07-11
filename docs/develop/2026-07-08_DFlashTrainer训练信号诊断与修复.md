# DFlash Trainer 训练信号诊断与修复

## 背景

在线训练 5k `open-perfectblend` 后，Transformers 本地 speculative eval 能跑通，但效果不理想：

```text
Accept length: 0.244
Output TPS:    55.579 tok/s
```

这说明推理链路不是完全坏的，draft model 也不是完全不工作，但 acceptance 太低，无法带来稳定加速。进一步看训练日志，KL loss 下降后停在较高位置，说明 draft 对 target 分布拟合不足。

本次重点检查了三个 trainer 问题：

1. `max_anchors=1` 是否写死。
2. `batch_size` 是否只是梯度累积。
3. teacher/student logits 是否对齐。

## 1. `max_anchors=1` 写死问题

### 原问题

原 trainer 中有硬编码：

```python
max_anchors = 1
```

这意味着每条样本每次只采一个 token anchor。假设：

```text
rollout_steps = 4
batch_size = 1
```

那么每个 optimizer step 只有：

```text
1 sample * 1 anchor * 4 positions = 4 个 token-level loss
```

训练信号太少，梯度噪声很大。

### 正确理解

token anchor 是样本内部的训练起点，不是 target hidden layer anchor。一条样本应该可以采多个 anchor：

```text
sample
  anchor_1 -> 预测后续 N 个 token
  anchor_2 -> 预测后续 N 个 token
  anchor_3 -> 预测后续 N 个 token
  ...
```

例如：

```text
block_size = 16
rollout_steps = 15
anchor = 100
```

训练目标是：

```text
draft position 0  -> input_ids[101]
draft position 1  -> input_ids[102]
...
draft position 14 -> input_ids[115]
```

如果同一条样本再采 `anchor = 180`，则继续训练：

```text
draft position 0  -> input_ids[181]
draft position 1  -> input_ids[182]
...
draft position 14 -> input_ids[195]
```

### 已修改

新增参数：

```python
TrainDFlashArgs.max_anchors: int = 4
```

CLI 新增：

```bash
--max-anchors
```

现在 `_train_sample()` 使用：

```python
anchors = _sample_anchor_positions(
    prompt_len,
    seq_len,
    args.block_size,
    args.rollout_steps,
    args.max_anchors,
)
```

同时 rich 参数表会打印：

```text
max_anchors
```

## 2. `batch_size` 的语义

### 当前语义

当前 RexSpec trainer 的 `batch_size` 不是 PyTorch DataLoader 的真实 batch size，而是梯度累积步数：

```text
每处理 1 条样本，累积一次梯度
pending >= batch_size 时，做一次 optimizer.step()
```

代码逻辑：

```python
pending += 1
if pending >= args.batch_size:
    clip_grad_norm
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    global_step += 1
```

所以：

```text
batch_size = 8
```

表示每 8 条样本做一次 optimizer step。

### 对 steps_per_epoch 的影响

现在：

```text
steps_per_epoch = ceil(有效样本数 / batch_size)
max_steps = ceil(epochs * steps_per_epoch)
```

例如 4779 条样本：

```text
batch_size = 1 -> steps_per_epoch = 4779
batch_size = 8 -> steps_per_epoch = 598
```

如果每条样本采多个 anchors，则每个 optimizer step 的 token-level 训练信号约为：

```text
batch_size * max_anchors * rollout_steps
```

例如：

```text
batch_size = 4
max_anchors = 8
rollout_steps = 15
```

则每个 optimizer step 约有：

```text
4 * 8 * 15 = 480 个 token-level loss
```

比原来的：

```text
1 * 1 * 4 = 4 个 token-level loss
```

稳定很多。

### 已修改

多个 anchors 时，梯度缩放已改为：

```python
scaled_loss = loss / (args.batch_size * len(anchors))
```

这样开大 `--max-anchors` 不会把梯度直接放大 `len(anchors)` 倍。

返回日志里的 loss 也改成该样本多个 anchors 的均值：

```python
return {
    "loss": sum(losses) / max(len(losses), 1),
    "anchors": float(len(anchors)),
}
```

## 3. teacher/student 对齐问题

### 原问题

原代码：

```python
student_logits = lm_head(draft_hidden[:, 1 : train_steps + 1, :])
teacher_logits = lm_head(verifier_last_hidden[anchor : anchor + train_steps].unsqueeze(0))
```

这里跳过了 `draft_hidden[:, 0]`。

但 DFlash block 的语义应该是：

```text
draft_hidden[0] -> 预测 input_ids[anchor + 1]
draft_hidden[1] -> 预测 input_ids[anchor + 2]
...
```

DeepSpec / DSpark 的逻辑也是用 draft block 的第 0 个输出预测 `anchor + 1`。

### 已修改

现在改为：

```python
train_steps = min(
    args.rollout_steps,
    args.block_size,
    id_tensor.shape[0] - anchor - 1,
)

student_logits = lm_head(draft_hidden[:, :train_steps, :])
teacher_logits = lm_head(
    verifier_last_hidden[anchor : anchor + train_steps].unsqueeze(0)
)
```

这个对齐关系是：

```text
draft_hidden[0] -> teacher hidden at anchor     -> predicts token anchor+1
draft_hidden[1] -> teacher hidden at anchor+1   -> predicts token anchor+2
draft_hidden[2] -> teacher hidden at anchor+2   -> predicts token anchor+3
...
```

这和 causal LM 的 hidden/logits 对齐方式一致：

```text
hidden[t] 经过 lm_head 后预测 token[t+1]
```

## 4. 在线 hidden 长度容错

在线 vLLM 训练还遇到过某些样本 `hidden_states` 长度比 `input_ids` 短的问题，导致 RoPE shape mismatch。

当前 trainer 已做保护：

```python
signal_len = min(seq_len, int(hidden.shape[0]), int(verifier_last_hidden.shape[0]))
if signal_len < args.block_size + 1:
    return None
if signal_len != seq_len:
    seq_len = signal_len
    id_tensor = id_tensor[:signal_len]
    hidden = hidden[:signal_len]
    verifier_last_hidden = verifier_last_hidden[:signal_len]
```

这属于在线训练容错：保证 `input_ids`、`target_hidden`、`verifier_last_hidden` 使用同一段有效长度。

## 5. 当前建议训练命令

保守版：

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-generate delete \
  --output-dir outputs/train/dflash_qwen3_8b_open_perfectblend_5k_online_v2 \
  --batch-size 8 \
  --max-anchors 4 \
  --epochs 5 \
  --device cuda
```

更强训练信号版：

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-generate delete \
  --output-dir outputs/train/dflash_qwen3_8b_open_perfectblend_5k_online_v3 \
  --batch-size 4 \
  --max-anchors 8 \
  --rollout-steps 15 \
  --block-size 16 \
  --epochs 5 \
  --device cuda
```

## 6. 当前判断

之前 acceptance 低，不应该只归因于“数据不够”。至少有两个训练实现问题会显著影响结果：

1. 每条样本只采 1 个 anchor，训练信号太少。
2. student logits 跳过了 draft block 第 0 个输出，teacher/student 对齐偏了一位。

因此下一轮训练应使用修复后的 trainer，并至少关注：

- train loss 是否明显低于上一版。
- `train_log.jsonl` 中 `anchors` 是否大于 1。
- speculative eval 的 `avg_acceptance_length` / `Accept length` 是否从 `0.244` 明显上升。

如果修复后 acceptance 仍低，再考虑进一步对齐 DeepSpec：

- 支持 CE-only loss。
- 增加更多 anchors。
- 增加数据量。
- 对比 `block_size=7` / `block_size=16`。
- 检查 target layer ids 和 mask token id 是否完全匹配目标模型配置。

