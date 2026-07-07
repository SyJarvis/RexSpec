# RexSpec DFlash 训练说明

## 安装

```bash
pip install -r requirements.txt
pip install -e .
```

## 准备 tokenized 数据

```bash
python scripts/prepare_data.py \
  --dataset mlabonne/open-perfectblend \
  --tokenizer /workspace/research/models/Qwen3-8B \
  --output-dir cache/train/dflash/qwen3_8b_open_perfectblend_5k \
  --max-samples 5000
```

输出：

```text
cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow
```

## 在线训练

在线训练不预先保存完整 hidden-state cache。训练时 `train.py` 请求 vLLM 生成当前样本的 hidden states，读完后可以立即删除，适合存储空间有限的机器。

### 1. 启动 vLLM hidden-state server

```bash
python scripts/launch_vllm.py /workspace/research/models/Qwen3-8B \
  --hidden-states-path /tmp/rexspec_vllm_hidden_states \
  --target-layer-ids 1 9 17 25 33 \
  --include-last-layer \
  -- --port 8000
```

说明：

- `--target-layer-ids 1 9 17 25 33` 是 draft conditioning layers。
- `--include-last-layer` 会额外 append target model 最后一层 hidden state，用于 verifier teacher logits。
- vLLM 端是空格分隔；训练端是逗号分隔。

### 2. 启动在线训练

```bash
python scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /workspace/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-generate delete \
  --output-dir outputs/train/dflash_qwen3_8b_open_perfectblend_5k_online \
  --epochs 5 \
  --device cuda
```

`--on-generate delete` 会在训练进程读完 vLLM 返回的 safetensors 后删除临时 hidden states 文件。

如果希望第一个 epoch 生成 hidden states，后续 epoch 复用，可以改成：

```bash
--on-generate cache \
--hidden-states-dir /tmp/rexspec_vllm_hidden_states_cache
```

这会占用额外存储空间。

## 离线训练

如果存储空间足够，也可以先抽取完整 hidden-state cache。

### 1. 抽取 target hidden states

```bash
python scripts/extract_hidden_states.py \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /workspace/research/models/Qwen3-8B \
  --output-dir cache/train/dflash/qwen3_8b_open_perfectblend_5k/target_hidden \
  --target-layer-ids 1,9,17,25,33 \
  --backend transformers \
  --device cuda
```

### 2. 训练 draft model

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend_5k/target_hidden \
  --target-model /workspace/research/models/Qwen3-8B \
  --output-dir outputs/train/dflash_qwen3_8b_open_perfectblend_5k_offline \
  --epochs 5 \
  --device cuda
```

## 训练步数

默认按 epoch 推导 optimizer step：

```text
steps_per_epoch = ceil(有效样本数 / batch_size)
max_steps = ceil(epochs * steps_per_epoch)
```

默认 `epochs=5`。如果显式传 `--max-steps`，则 `max_steps` 覆盖 epoch 推导，适合 smoke test。

## 评测

Transformers 本地 speculative eval：

```bash
python -m rexspec.benchmark \
  --backend transformers \
  --model /workspace/research/models/Qwen3-8B \
  --spec-algo dflash \
  --spec-model outputs/train/dflash_qwen3_8b_open_perfectblend_5k_online/final \
  --dataset gsm8k \
  --num-prompts 16 \
  --max-new-tokens 256 \
  --draft-tokens 16 \
  --device cuda \
  --output-dir outputs/benchmark/qwen3_8b_dflash_transformers_local
```

Baseline 对照：

```bash
python -m rexspec.benchmark \
  --backend transformers \
  --model /workspace/research/models/Qwen3-8B \
  --dataset gsm8k \
  --num-prompts 16 \
  --max-new-tokens 256 \
  --device cuda \
  --output-dir outputs/benchmark/qwen3_8b_baseline_transformers_local
```

重点看：

- `output_tps`
- `latency_mean`
- `avg_acceptance_length` / `accept_length`

