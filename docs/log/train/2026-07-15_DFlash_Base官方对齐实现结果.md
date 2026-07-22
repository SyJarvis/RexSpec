# 2026-07-15 DFlash Base 官方对齐实现结果

> Legacy record: the isolated implementation described below became canonical `dflash` on 2026-07-22; its old namespace no longer exists.

## 一句话摘要

已在 `src/rexspec/reference/dflash_base/` 建立与现有 `dflash` 完全分离的官方契约实现。本地官方 Qwen3-8B-DFlash-b16 checkpoint 可无转换加载，官方 generation 与 `dflash_base` 在 GPU parity gate 中输出 token 和逐轮 Advance length 完全一致。固定 GSM8K 128 prompts 初测中，官方 `dflash_base` 达到 draft-only Accept `5.037`、Advance `6.037`、Output TPS `268.519`，明显高于当前 A8 step 4000 的 Accept `2.060`、Advance `3.060`、Output TPS `59.420`。

## 对应设计

- [RexSpec 与官方 DFlash 设计对比及实验路线](../../design/2026-07-15_RexSpec与官方DFlash设计对比及实验路线.md)
- [DFlash 官方项目页整理](../../../../../docs/document/dflash/2026-07-15_DFlash官方项目页.md)

## 实现边界

本次实现分为两部分：

1. **可严格对齐的模型与推理**
   - 5 个 draft layers。
   - `mask_token_id=151669`。
   - target layers `[1, 9, 17, 25, 33]`。
   - block size 16。
   - 每轮一次 full-block target verify。
   - target/draft cache 按官方位置契约 crop。

2. **训练近似**
   - 官方训练 recipe 尚未发布。
   - 继续复用 RexSpec 的 KL、position decay、anchor sampling、online-vLLM、DDP、resume 和 WandB。
   - 训练 context 调整为在当前 anchor 前结束，以匹配官方推理中“不额外执行 `target(anchor)`”的契约。
   - 因此称为 `dflash_base parity training`，不称为官方训练复现。

## 新增目录

```text
src/rexspec/reference/
└── dflash_base/
    ├── config.py
    ├── qwen3/
    │   ├── model.py
    │   ├── generation.py
    │   └── training.py
    └── inference/
        ├── adapter.py
        └── runner.py
```

现有路径保持不变：

```text
src/rexspec/models/dflash/
src/rexspec/speculative/dflash/
```

## 命名与隔离

- 当前研究实现：`dflash`
- 官方契约参考实现：`dflash_base`
- 推理 runner：`dflash_base`
- 训练参数：`--dflash-variant dflash_base`
- checkpoint metadata：`dflash_config.variant=dflash_base`
- 模型 architecture：`DFlashBaseDraftModel`

加载时会校验：

- draft layers 必须为 5。
- MASK 必须为 151669。
- target layer IDs 必须为 `[1, 9, 17, 25, 33]`。
- block size 必须为 16。
- 当前 `dflash` 训练不能恢复 `dflash_base` checkpoint。

## Correctness 验证

### 官方 checkpoint 加载

本地 checkpoint：

```text
/home/runke.zhong/research/models/Qwen3-8B-DFlash-b16
```

结果：

```text
DFlashBaseDraftModel
draft layers = 5
block size = 16
mask token = 151669
missing/unexpected weights = none
```

checkpoint 共 58 个 tensor groups，约 2.0 GB，可由新模型类直接加载，不需要 key rename 或格式转换。

### 官方 O1 与 dflash_base O2 parity

运行：

```bash
CUDA_VISIBLE_DEVICES=5 \
REXSPEC_RUN_DFLASH_BASE_PARITY=1 \
PYTHONPATH=src \
python -m pytest tests/test_dflash_base_parity.py -q
```

结果：

```text
1 passed
```

验证内容：

- 官方 source `dflash_generate()` 与 `dflash_base_generate()` greedy output token 完全一致。
- 两者逐轮 Advance length 列表完全一致。
- 使用同一个 target、prompt、temperature 和 stop token。

### Target-only token equivalence

单个固定 prompt、32 个新 token 的 GPU gate 中：

```text
official O1 = dflash_base O2 = target-only
```

但在完整 GSM8K 128 prompts、BF16 + SDPA 下，严格 token equivalence 没有通过：

```text
dflash_base vs target-only exact prompts = 41 / 128 = 32.03%
common token prefix ratio = 50.34%

current dflash vs target-only exact prompts = 47 / 128 = 36.72%
common token prefix ratio = 53.00%
```

第一条不一致样本中，两条路径仍得到相同 GSM8K 最终答案，但中间措辞从较早位置开始变化。由于 O1 与 O2 已逐 token 对齐，这不是 `dflash_base` 移植误差，而是官方 full-block target verify 与 Transformers sequential `generate()` 在 BF16/SDPA 下的数值路径差异。

因此需要修正“lossless”的使用范围：

- 在精确算术下，speculative verification 不改变 target 分布。
- 在当前 BF16 kernel 下，full-block 与逐 token forward 的微小 logits 差异可以改变 greedy argmax，随后轨迹分叉。
- 在解决或接受该数值口径之前，不应宣称本地 Transformers benchmark 达到逐 token 100% lossless。
- 这项 gate 不阻止验证 O1/O2 官方实现 parity，但会阻止直接启动长期 parity training。

补充复测已经确认该差异主要是有限精度数值路径，而不是算法写回错误。对首个发生 BF16 分叉的 GSM8K prompt 使用 FP32 + SDPA：

```text
target-only output tokens = 297
dflash_base output tokens = 297
exact prompt match = 100%
common token prefix = 100%
```

同一 prompt 使用 BF16 时会分叉；改用 BF16 eager attention 仍会分叉。因此当前证据指向 BF16 block-vs-sequential reduction 差异，而不只是 SDPA backend。

### 单元测试

覆盖：

- 官方 config contract。
- `dflash_base` runner registry。
- 每轮只执行一次 full-block target verify。
- draft-only Accept 与 Advance 分开统计。
- training context 截止到 anchor 前。
- benchmark config 正确选择 `dflash_base`。

聚焦测试结果：

```text
13 passed
```

项目 `tests/` 结果：

```text
31 passed
1 skipped
1 failed
```

失败项为已有 `tests/test_dflash_generation.py` 的当前 `dflash` fake generation 期望不一致；该失败在本次工作前已经存在。为保证两条实现隔离，本次没有修改当前 `dflash` 的 generation 或测试口径。

## 推理 Benchmark

固定条件：

- Target：`/home/runke.zhong/research/models/Qwen3-8B`
- Dataset：GSM8K，128 prompts
- Greedy：temperature 0
- `max_new_tokens=1024`
- `draft_tokens=16`
- Transformers + SDPA + BF16
- 单张 NVIDIA RTX 6000D
- concurrency 1

### Target-only

结果文件：

```text
outputs/benchmark/target_only_gsm8k_128/metrics.json
```

结果：

```text
Output tokens: 39555
Output TPS: 40.844
Latency mean: 7.566 s
Latency p50: 7.208 s
Latency p95: 12.440 s
```

### 官方 dflash_base

结果文件：

```text
outputs/benchmark/dflash_base_official_gsm8k_128/metrics.json
```

结果：

```text
Output tokens: 40638
Output TPS: 268.519
Latency mean: 1.182 s
Latency p50: 0.970 s
Latency p95: 2.330 s
Accept length: 5.037
Advance length: 6.037
```

### 当前 RexSpec A8 step 4000

结果文件：

```text
outputs/benchmark/dflash_current_a8_step4000_gsm8k_128/metrics.json
```

结果：

```text
Output tokens: 39570
Output TPS: 59.420
Latency mean: 5.203 s
Latency p50: 4.574 s
Latency p95: 8.529 s
Accept length: 2.060
Advance length: 3.060
```

### 初步对比

相同 benchmark 下：

```text
dflash_base / current TPS = 4.52×
dflash_base / target-only TPS = 6.57×
current / target-only TPS = 1.45×
Accept 增量 = +2.98 draft tokens
Advance 增量 = +2.98 tokens
mean latency 降低约 77.3%
```

这里的 `6.57×` 高于官方博客 GSM8K 的 `5.20×`，不能直接视为超过官方结果。当前 target-only Transformers baseline 出现了 attention-mask warning，且本地软件版本、GPU 和计时协议与官方不同。可靠结论是同一套本地 harness 内 `dflash_base` 明显优于 current；跨环境 speedup 仍需用官方指定版本和 SGLang 复测。

差异不能只归因于 5/6 层或 MASK。官方 checkpoint 同时包含不同训练数据、训练 recipe 和推理契约。但结果已经证明：

1. 官方博客中的高 acceptance 在本地 Transformers 路径可复现。
2. 当前约 2 tokens 并不是 Qwen3-8B DFlash 的模型上限。
3. 当前实现额外 `target(anchor)`、BOS-mask 和训练 recipe 都需要进入受控消融。
4. 后续应优先训练 `dflash_base` parity 分支，而不是继续假设当前结构只能达到 3–4。

其中第 4 点需要先完成 BF16 target-only 质量/数值口径确认；当前只完成了 1-step 训练 smoke，没有启动 step 500/1000 长训练。

## 训练路径 Smoke Test

使用在线 vLLM hidden-state server 运行：

```text
variant = dflash_base
num_draft_layers = 5
mask_token_id = 151669
target_layer_ids = [1, 9, 17, 25, 33]
batch_size = 1
max_anchors = 1
rollout_steps = 3
max_steps = 1
```

结果：

```text
step = 1
loss = 13.1769
step compute time ≈ 1.7 s
final save completed
```

checkpoint 和 trainer state 均成功写出。该 smoke checkpoint 约占 7.9 GB，其中 optimizer state 约 4.0 GB；验证完成后已删除临时大文件。

## 使用方式

### 官方 checkpoint benchmark

```bash
CUDA_VISIBLE_DEVICES=5 \
HF_DATASETS_OFFLINE=1 \
PYTHONPATH=src \
python -m rexspec.benchmark \
  --backend transformers \
  --model /home/runke.zhong/research/models/Qwen3-8B \
  --dataset gsm8k \
  --spec-algo dflash_base \
  --spec-model /home/runke.zhong/research/models/Qwen3-8B-DFlash-b16 \
  --num-prompts 128 \
  --max-new-tokens 1024 \
  --draft-tokens 16 \
  --device cuda \
  --dtype bfloat16 \
  --attention-backend sdpa
```

### parity training

在现有训练命令上增加：

```bash
--dflash-variant dflash_base
```

未显式覆盖时会使用：

```text
num_draft_layers = 5
mask_token_id = 151669
target_layer_ids = [1, 9, 17, 25, 33]
```

现有不带 `--dflash-variant` 的命令仍使用：

```text
dflash
num_draft_layers = 6
mask_token_id = 151643
```

## 后续实验

下一阶段先处理 correctness gate：

1. 对 128 prompts 同时计算 GSM8K accuracy，区分“token 不同但答案等价”和质量回退。
2. 对齐官方论文/benchmark 对 lossless 的实际数值精度与后端定义。
3. 决定正式 benchmark 使用 BF16 质量等价口径，还是增加 FP32 token-exact correctness gate。

gate 结论明确后，再从头训练 `dflash_base` parity：

- 训练配置与当前 A8 保持相同数据、seed、batch、anchors 和 3-epoch scheduler。
- 在 step 500 和 step 1000 benchmark。
- 不使用 `max_steps=1000` 改变总 LR schedule；保持完整 scheduler，在 checkpoint 处评测。
- 对比：
  - 当前 A8 step 500/1000。
  - `dflash_base` parity step 500/1000。
  - 官方 pretrained checkpoint。

得到 parity 训练结果后，再依次进行：

1. 独立 MASK vs BOS-mask。
2. 不含 vs 包含当前 anchor hidden。
3. 5 层 vs 6 层。
4. gamma 4 vs 8。

