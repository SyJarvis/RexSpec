# RexSpec

RexSpec 是一个面向 speculative decoding 的训练、推理和评测框架。当前主线是 DFlash：支持为 Qwen3 target model 准备训练数据、抽取 target hidden states、训练 DFlash draft model，并通过 Transformers / vLLM / SGLang 相关入口做 benchmark。

## 当前状态

已实现：

- Qwen3 DFlash draft model。
- DFlash 离线训练闭环：数据 tokenization、target hidden-state cache、draft model 训练。
- 显式 `target_layer_ids` 配置；未显式指定时按 `num_draft_layers` 均匀选取 target layers。
- 训练默认按 epoch 推导 step 数，默认 `epochs=5`。
- 训练启动参数摘要和 JSONL 本地日志。
- 本地 Transformers backend。
- vLLM OpenAI-compatible backend。
- SGLang HTTP benchmark backend。
- YAML/JSON eval config 加载。
- benchmark 数据加载、请求级 metrics 聚合、baseline/speculative 对比。

暂未完整实现：

- SGLang 侧 hidden states 导出。标准 SGLang/OpenAI-compatible API 默认不返回逐层 hidden states，目前训练数据抽取使用 Transformers。
- DDTree / TreeFlash 训练。
- vLLM API 未返回 acceptance trace 时的 token-level acceptance 解析。
- 自动质量评分 / benchmark accuracy。

## 安装

建议先安装依赖，再以 editable 模式安装 RexSpec：

```bash
cd /workspace/research/projects/RexSpec
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` 包含训练和评测常用依赖：

```text
PyYAML
datasets
huggingface_hub
modelscope
pyarrow
rich
torch
transformers
tqdm
```

## DFlash Draft Model 训练

训练分三步：

```text
原始 ShareGPT-style 数据
  -> tokenized.arrow
  -> target_hidden cache
  -> DFlash draft checkpoint
```

默认示例：

```text
target model: Qwen/Qwen3-8B
dataset:      mlabonne/open-perfectblend
target layers: [1, 9, 17, 25, 33]
```

### 1. 准备 tokenized 数据

```bash
python scripts/prepare_data.py \
  --dataset mlabonne/open-perfectblend \
  --tokenizer Qwen/Qwen3-8B \
  --output-dir cache/train/dflash/qwen3_8b_open_perfectblend \
  --max-samples 1000
```

输出：

```text
cache/train/dflash/qwen3_8b_open_perfectblend/
├── tokenized.arrow
└── tokenized.manifest.json
```

每条样本包含 `input_ids`、`prompt_len`、`sample_id` 等字段。`prompt_len` 用来区分 prompt 和 assistant 回复，训练时只在 assistant 区间采样 token anchor。

### 2. 抽取 target hidden states

```bash
python scripts/extract_hidden_states.py \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend/tokenized.arrow \
  --target-model Qwen/Qwen3-8B \
  --output-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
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

每个 shard 保存：

```text
target_hidden
verifier_last_hidden
```

含义：

- `target_hidden`：按 `target_layer_ids` 选取 target model 多层 hidden states 后 concat，用作 DFlash draft model 的条件输入。
- `verifier_last_hidden`：target model 最终 hidden state，训练时通过冻结的 target `lm_head` 生成 teacher logits。

`manifest.json` 会保存 `target_layer_ids`。训练阶段如果不传 `--target-layer-ids`，会优先读取这个 manifest 中的配置。

如果不传 `--target-layer-ids`，代码会按：

```text
build_target_layer_ids(num_target_layers, num_draft_layers)
```

均匀生成 target layers。例如 Qwen3-8B、`num_draft_layers=6` 默认得到：

```text
[1, 7, 14, 20, 27, 33]
```

### 3. 训练 draft model

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
  --target-model Qwen/Qwen3-8B \
  --output-dir outputs/train/dflash_qwen3_8b_open_perfectblend \
  --epochs 5 \
  --device cuda
```

如果 `target_hidden/manifest.json` 中有 `target_layer_ids`，这里不需要重复传。若显式传入 `--target-layer-ids`，训练脚本会检查它是否和 cache manifest 一致。

输出：

```text
outputs/train/dflash_qwen3_8b_open_perfectblend/
├── train_config.json
├── train_log.jsonl
├── checkpoint-000500/
└── final/
```

最终可用于推理和评测的 draft checkpoint 是：

```text
outputs/train/dflash_qwen3_8b_open_perfectblend/final
```

### vLLM 在线训练

在线训练不再预先落盘 `target_hidden/` cache，而是在训练时请求 vLLM 生成 hidden states。vLLM 需要用项目内的启动脚本，并且 `--target-layer-ids` 必须和训练脚本一致：

```bash
python scripts/launch_vllm.py Qwen/Qwen3-8B \
  --hidden-states-path /tmp/rexspec_hidden_states \
  --target-layer-ids 1 9 17 25 33 \
  --include-last-layer \
  -- --port 8000
```

训练：

```bash
python scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend/tokenized.arrow \
  --target-model Qwen/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --output-dir outputs/train/dflash_qwen3_8b_open_perfectblend_online \
  --epochs 5 \
  --device cuda
```

`--on-generate delete` 会在读完 vLLM 返回的 safetensors 后删除临时文件；`--on-generate cache --hidden-states-dir ...` 会把 `hs_N.safetensors` 缓存下来，后续 epoch 可以复用。

当前 KL 训练需要 verifier last hidden states，因此 vLLM 端需要保留最后一层。`launch_vllm.py` 默认 `--include-last-layer`，训练端默认 `--include-verifier-last-layer`。

### 训练步数

默认按 epoch 推导：

```text
steps_per_epoch = ceil(有效样本数 / batch_size)
max_steps = ceil(epochs * steps_per_epoch)
```

默认：

```text
epochs = 5
batch_size = 1
```

如果显式传 `--max-steps`，则使用指定 step 数覆盖 epoch 推导：

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
  --target-model Qwen/Qwen3-8B \
  --max-steps 1000 \
  --device cuda
```

### 训练日志

训练启动时会打印一张 `rich` 表格，包含：

```text
target_model
cache_dir
output_dir
samples
batch_size
epochs
steps_per_epoch
max_steps
num_draft_layers
target_layers
block_size
rollout_steps
learning_rate
warmup_steps
dtype
device
```

每个 optimizer step 会向 `train_log.jsonl` 写入一行 JSON，包含：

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

可选开启 wandb：

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend/target_hidden \
  --target-model Qwen/Qwen3-8B \
  --wandb-project rexspec-dflash \
  --wandb-run-name qwen3_8b_openperfectblend \
  --device cuda
```

本地 `train_log.jsonl` 始终是主日志。

### Smoke Test 示例

只抽 2 条样本：

```bash
python scripts/extract_hidden_states.py \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_smoke/tokenized.arrow \
  --target-model /workspace/research/models/Qwen3-8B \
  --output-dir cache/train/dflash/qwen3_8b_open_perfectblend_smoke/target_hidden \
  --target-layer-ids 1,9,17,25,33 \
  --backend transformers \
  --device cuda \
  --max-samples 2
```

默认 5 epochs 训练：

```bash
python scripts/train.py \
  --data-dir cache/train/dflash/qwen3_8b_open_perfectblend_smoke/target_hidden \
  --target-model /workspace/research/models/Qwen3-8B \
  --output-dir outputs/train/dflash_smoke \
  --device cuda
```

如果有效样本数是 2、`batch_size=1`，则：

```text
steps_per_epoch = 2
max_steps = 10
```

## 训练机制概览

当前 DFlash trainer 的核心逻辑：

- 冻结 target model。
- 使用 target embedding 和 target `lm_head`。
- 只训练 canonical `DFlashDraftModel`。
- `target_hidden` 来自多个 target middle layers。
- `verifier_last_hidden` 过 target `lm_head` 得到 teacher logits。
- draft hidden 过同一个 target `lm_head` 得到 student logits。
- loss 使用 KL 分布监督。

训练时每条样本会在 assistant 区间采样 token anchor，构造：

```text
draft_ids = [anchor_token, mask, mask, ..., mask]
```

然后训练 DFlash block 内后续 token 分布。注意这里的 token anchor 和 EAGLE-3 中的 hidden-state anchor layers 是两个概念。

## 本地 Transformers 评测

运行 target-only baseline：

```bash
python scripts/eval.py run \
  --config configs/eval/qwen3_8b_transformers_baseline.yaml \
  --mode baseline
```

运行 DFlash speculative eval：

```bash
python scripts/eval.py run \
  --config configs/eval/qwen3_8b_dflash_transformers.yaml \
  --mode speculative
```

## vLLM 评测

启动 target-only vLLM：

```bash
export MODEL_DIR=/data/models/Qwen3-8B

CUDA_VISIBLE_DEVICES=6,7 vllm serve "$MODEL_DIR" \
  --port 8000 \
  --data-parallel-size 2 \
  --trust-remote-code \
  --gpu-memory-utilization 0.45 \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 32768
```

运行 baseline eval：

```bash
python scripts/eval.py \
  --config configs/eval/qwen3_8b_vllm_baseline.yaml \
  --mode baseline
```

启动带 DFlash 的 vLLM：

```bash
export MODEL_DIR=/data/models/Qwen3-8B
export DRAFT_DIR=outputs/train/dflash_qwen3_8b_open_perfectblend/final

CUDA_VISIBLE_DEVICES=6,7 vllm serve "$MODEL_DIR" \
  --served-model-name qwen3-8b-dflash \
  --port 8000 \
  --data-parallel-size 2 \
  --trust-remote-code \
  --gpu-memory-utilization 0.45 \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 32768 \
  --speculative-config '{
    "model": "'$DRAFT_DIR'",
    "method": "dflash",
    "num_speculative_tokens": 15
  }'
```

运行 speculative eval：

```bash
python scripts/eval.py \
  --config configs/eval/qwen3_8b_dflash_vllm_compare.yaml \
  --mode speculative
```

## HTTP Benchmark

对运行中的 SGLang server 做 benchmark：

```bash
python -m rexspec.benchmark \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model Qwen/Qwen3.5-35B-A3B \
  --dataset gsm8k \
  --num-prompts 128 \
  --concurrency 1 \
  --enable-thinking
```

对运行中的 vLLM OpenAI-compatible server 做 benchmark：

```bash
python -m rexspec.benchmark \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3.5-35B-A3B \
  --dataset gsm8k \
  --num-prompts 128 \
  --concurrency 8 \
  --enable-thinking
```

输出默认写到：

```text
outputs/benchmark/
```

包含：

```text
config.json
metrics.json
results.jsonl
```

## 结果对比

对比已完成的 baseline 和 speculative eval：

```bash
python scripts/eval.py compare-results \
  --baseline-dir outputs/eval/qwen3_8b_vllm_baseline \
  --speculative-dir outputs/eval/qwen3_8b_dflash_vllm_compare \
  --output-dir outputs/eval/qwen3_8b_baseline_vs_dflash
```

输出：

```text
outputs/eval/qwen3_8b_baseline_vs_dflash/
└── comparison.json
```

## 主要目录

```text
scripts/
├── prepare_data.py
├── extract_hidden_states.py
├── train.py
└── eval.py

src/rexspec/
├── data/
├── train/
├── models/dflash/
├── backends/
├── benchmark/
└── eval/

configs/eval/
docs/
outputs/
cache/
```

关键模块：

- `rexspec.data.dflash`：DFlash 数据准备和 hidden-state cache。
- `rexspec.train.dflash`：DFlash 离线训练器。
- `rexspec.models.dflash`：DFlash 模型、layer 选择和 generation 逻辑。
- `rexspec.backends`：Transformers、vLLM、SGLang backend。
- `rexspec.eval`：评测、metrics、结果对比。

## 注意事项

- 训练数据抽取目前使用 `--backend transformers`。
- `--backend sglang` 在 hidden-state extraction 中仍是预留参数，因为标准 SGLang API 不暴露逐层 hidden states。
- 训练 cache 的 `target_layer_ids` 必须和训练时 draft config 匹配。
- 如果重新选择 `target_layer_ids`，需要重新抽取 target hidden states。
- `target_layer_ids=[1,9,17,25,33]` 中的 33 是 high anchor layer，不是 verifier；verifier 使用的是 target model 最终 hidden state。
