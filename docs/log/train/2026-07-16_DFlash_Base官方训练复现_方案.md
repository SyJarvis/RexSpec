# 2026-07-16 DFlash Base 官方训练复现方案

> Legacy record: `dflash_base` was promoted to the canonical `dflash` contract on 2026-07-22.

## 目标

在已经完成官方模型与推理契约对齐的 `dflash_base` 路径上，从头训练 Qwen3-8B DFlash draft，逐步逼近官方 `Qwen3-8B-DFlash-b16` 的训练结果。

阶段目标：

```text
短期：step 500/1000 至少达到当前 RexSpec A8 同步数水平
中期：Accept length 稳定进入 3–4
参考上界：官方 checkpoint Accept 5.037 / Advance 6.037
```

最终目标是复现训练过程，而不是只复现 checkpoint 推理。

## 对应文档

- [DFlash Base 官方对齐实现结果](./2026-07-15_DFlash_Base官方对齐实现结果.md)
- [RexSpec 与官方 DFlash 设计对比及实验路线](../../design/2026-07-15_RexSpec与官方DFlash设计对比及实验路线.md)
- [扩数据全量重训方案](./2026-07-11_扩数据全量重训_方案.md)
- [DFlash 官方项目页整理](../../../../../docs/document/dflash/2026-07-15_DFlash官方项目页.md)
- [DFlash 官方仓库 README](../../../../dflash/acceleration/dflash/README.md)

## 复现边界

### 官方已经披露或可由 checkpoint 验证

以下内容可以严格对齐：

| 项目 | 官方 Qwen3-8B-DFlash-b16 |
|---|---|
| target | Qwen3-8B |
| draft layers | 5 |
| target hidden layers | `[1, 9, 17, 25, 33]` |
| block size | 16 |
| speculative tokens | 15 |
| denoising steps | 1 |
| MASK token | `151669` |
| target embedding / LM head | 与 target 共享 |
| target conditioning | 多层 hidden concat + projection |
| KV injection | 注入每一个 draft layer |
| draft attention | non-causal block attention |
| inference anchor contract | 不额外执行 `target(anchor)` |
| target verification | 每轮一次 full-block verify |
| draft cache | 按官方 `crop(start)` 契约 |

这些内容已经由 `src/rexspec/reference/dflash_base/` 实现，并通过本地官方 checkpoint parity test。

### 官方尚未披露

官方 README 当前仍明确写着：

> We will also open-source the training recipe soon.

因此以下内容不能声称已经官方对齐：

- Qwen3-8B 使用的具体训练数据。
- continuation 是否由 target 自己生成。
- anchor 数量与采样策略。
- hard-label CE、soft-label KL 或两者混合方式。
- 各 block position 的 loss 权重。
- optimizer、学习率、warmup 和 scheduler。
- global batch、训练步数与 epoch 数。
- 是否使用 packed sequences。
- 是否存在 curriculum 或多阶段训练。

本文对这些项目采用 RexSpec 暂定值，并通过受控消融逐步逼近。实验记录中必须使用“官方契约训练复现”或“parity training”，不能写成“官方 recipe 严格复现”。

## 当前 dflash_base 训练实现

训练 block：

```text
target hidden context: tokens [0, anchor)
draft input: [anchor_token, MASK × 15]
draft output: 15 个位置并行预测
teacher: target verifier last hidden → shared LM head
loss: forward KL
```

关键区别：

```text
current dflash:
context 包含 anchor hidden
推理需要额外 target(anchor)

dflash_base:
context 截止到 anchor 前
推理每轮只有一次 full-block target verify
```

当前训练 loss 为 RexSpec 近似：

```text
KL(target distribution || draft distribution)
position_weight(i) = exp(-(i - 1) / gamma)
default gamma = 4
```

`gamma=4` 会明显降低长位置权重。它不是已确认的官方设置，后续必须进行位置权重消融。

## 数据策略

### Phase A：现有数据，先隔离结构变量

第一轮继续使用：

```text
cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow
```

原因：

- 数据、seed、batch、anchors 与当前 A8 run 一致。
- 只切换模型结构、MASK 和 context 契约。
- 能直接判断 current design 与 `dflash_base` design 的差异。

这一轮不是数据复现，而是结构 parity baseline。

### Phase B：loss 与位置权重

若 Phase A 可以正常收敛，但 Accept 仍明显低于官方，则从相同初始化、相同数据顺序做：

```text
B0: KL, gamma=4
B1: KL, gamma=8
B2: KL, uniform position weight
B3: KL + low-weight target-argmax CE
```

每个分支先训练 500–1000 step，不同时改变其他配置。

### Phase C：target-generated continuation

现有 OpenPerfectBlend response 不一定与 Qwen3-8B greedy continuation 一致。若训练 token 与 target 自己的生成轨迹不一致，draft 会同时面对：

- 数据中的 ground-truth token。
- target 在这些位置上的实际分布。
- benchmark 中 target greedy trajectory。

因此后续需要构造：

```text
OpenPerfectBlend prompts
        ↓
Qwen3-8B greedy generation, enable_thinking=False
        ↓
target-generated continuation dataset
        ↓
dflash_base parity training
```

Phase C 与 Phase A 使用相同样本数和训练步数，验证 trajectory alignment 是否是官方高 Accept 的关键来源。

## 训练前 Correctness Gate

### 1. 官方 O1/O2 parity

```bash
cd /home/runke.zhong/research/projects/rexspec

CUDA_VISIBLE_DEVICES=5 \
REXSPEC_RUN_DFLASH_BASE_PARITY=1 \
PYTHONPATH=src \
python -m pytest tests/test_dflash_base_parity.py -q
```

要求：

```text
official generation == dflash_base generation
逐轮 Advance length 完全一致
```

### 2. BF16 数值口径

已知：

- FP32 + SDPA 的首个分叉样本可达到 target-only token exact。
- BF16 下 full-block verify 与 sequential generate 可能因数值误差产生 greedy 分叉。
- 这不是 O1/O2 移植误差。

训练 benchmark 统一使用 BF16，但必须同时记录：

- GSM8K 最终答案 accuracy。
- output token 数。
- Accept / Advance。
- 不只使用逐 token exact match 判定质量。

### 3. 环境检查

```bash
nvidia-smi
curl -s http://localhost:8100/v1/models
```

确认：

- GPU 0 上的 vLLM target server 正常。
- GPU 1–4 没有其他高利用率任务。
- endpoint 模型为 `/home/runke.zhong/research/models/Qwen3-8B`。
- hidden-state server 使用 `[1,9,17,25,33,36]`，其中 36 是 verifier last hidden。

## 启动 vLLM Hidden-State Server

如果 8100 服务未运行：

```bash
cd /home/runke.zhong/research/projects/rexspec
conda activate vllm_develop

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/launch_vllm.py \
  /home/runke.zhong/research/models/Qwen3-8B \
  --hidden-states-path /home/runke.zhong/research/projects/rexspec/outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/tmp_hidden \
  --target-layer-ids 1 9 17 25 33 \
  --include-last-layer \
  -- --port 8100
```

启动后验证：

```bash
curl -s http://localhost:8100/v1/models
```

## Phase A 从头训练命令

使用 4 张训练卡，GPU 0 留给 vLLM：

```bash
cd /home/runke.zhong/research/projects/rexspec
conda activate vllm_develop

CUDA_VISIBLE_DEVICES=1,2,3,4 PYTHONPATH=src torchrun \
  --nproc_per_node=4 \
  --master_port=29546 \
  scripts/train.py \
  --dflash-variant dflash_base \
  --training-mode online-vllm \
  --tokenized /home/runke.zhong/research/projects/rexspec/cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8100/v1 \
  --on-generate delete \
  --hidden-states-dir outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/tmp_hidden \
  --output-dir outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card \
  --num-draft-layers 5 \
  --mask-token-id 151669 \
  --block-size 16 \
  --rollout-steps 15 \
  --batch-size 16 \
  --max-anchors 8 \
  --epochs 3 \
  --learning-rate 3e-4 \
  --weight-decay 0.01 \
  --warmup-steps 100 \
  --min-lr-ratio 0.1 \
  --dflash-decay-gamma 4 \
  --save-every 500 \
  --prefetch-depth 3 \
  --dtype bfloat16 \
  --device cuda \
  --seed 42 \
  --request-timeout 300 \
  --max-retries 5 \
  --log-every 10 \
  --wandb-project rexspec-dflash \
  --wandb-run-name dflash_base_qwen3_8b_open_perfectblend_full_a8_4card
```

### 为什么保留 `epochs=3`

当前 A8 run 也使用 3-epoch scheduler。Phase A 需要在 step 500/1000 与 current A8 做同步数比较，因此总 LR schedule 必须一致。

不要使用：

```text
--max-steps 1000
```

因为当前 scheduler 按 `max_steps` 计算衰减，设置为 1000 会让 step 1000 的学习率接近最低值，无法与现有 run 公平比较。

训练到 checkpoint-001000 后可以手动停止进程，完成 benchmark 后再决定是否恢复。

## 断点续训命令

假设从 step 1000 恢复：

```bash
cd /home/runke.zhong/research/projects/rexspec
conda activate vllm_develop

CUDA_VISIBLE_DEVICES=1,2,3,4 PYTHONPATH=src torchrun \
  --nproc_per_node=4 \
  --master_port=29546 \
  scripts/train.py \
  --dflash-variant dflash_base \
  --training-mode online-vllm \
  --tokenized /home/runke.zhong/research/projects/rexspec/cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8100/v1 \
  --on-generate delete \
  --hidden-states-dir outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/tmp_hidden \
  --output-dir outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card \
  --resume outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/checkpoint-001000 \
  --num-draft-layers 5 \
  --mask-token-id 151669 \
  --block-size 16 \
  --rollout-steps 15 \
  --batch-size 16 \
  --max-anchors 8 \
  --epochs 3 \
  --learning-rate 3e-4 \
  --weight-decay 0.01 \
  --warmup-steps 100 \
  --min-lr-ratio 0.1 \
  --dflash-decay-gamma 4 \
  --save-every 500 \
  --prefetch-depth 3 \
  --dtype bfloat16 \
  --device cuda \
  --seed 42 \
  --request-timeout 300 \
  --max-retries 5 \
  --log-every 10 \
  --wandb-project rexspec-dflash \
  --wandb-run-name dflash_base_qwen3_8b_open_perfectblend_full_a8_4card \
  --wandb-run-id <首次运行的run_id> \
  --wandb-resume must
```

恢复时必须保持：

- `dflash_variant=dflash_base`
- world size = 4
- batch size = 16
- max anchors = 8
- epochs = 3
- 数据路径与 seed 不变

## 固定 Benchmark

### step 500

```bash
cd /home/runke.zhong/research/projects/rexspec

CUDA_VISIBLE_DEVICES=5 HF_DATASETS_OFFLINE=1 PYTHONPATH=src \
python -m rexspec.benchmark \
  --backend transformers \
  --model /home/runke.zhong/research/models/Qwen3-8B \
  --dataset gsm8k \
  --spec-algo dflash_base \
  --spec-model outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/checkpoint-000500 \
  --num-prompts 128 \
  --concurrency 1 \
  --max-new-tokens 1024 \
  --temperature 0.0 \
  --top-p 1.0 \
  --draft-tokens 16 \
  --dtype bfloat16 \
  --attention-backend sdpa \
  --device cuda \
  --cache-dir cache \
  --output-dir outputs/benchmark/_accept_curve_dflash_base_a8_4card/checkpoint-000500
```

### step 1000

把上述命令中的：

```text
checkpoint-000500
```

替换为：

```text
checkpoint-001000
```

输出到：

```text
outputs/benchmark/_accept_curve_dflash_base_a8_4card/checkpoint-001000
```

### draft tokens sweep

主指标固定 `draft_tokens=16`。确认 checkpoint 后，再补：

```text
draft_tokens = 8, 12, 16
```

用于寻找最佳实际 TPS，不使用不同 draft length 的 Accept 直接比较收敛。

## 对照组

### Current A8

| step | Accept | Advance | TPS |
|---:|---:|---:|---:|
| 1000 | 1.632 | 2.632 | 65.00 |
| 2000 | 1.795 | 2.795 | 74.28 |
| 4000 | 2.060 | 3.060 | 80.36 |
| 5500 | 2.181 | 3.181 | 83.77 |
| 8000 | 2.254 | 3.254 | 85.33 |

### 官方 pretrained checkpoint

同一套本地 GSM8K 128 benchmark：

```text
Accept = 5.037
Advance = 6.037
Output TPS = 268.519
```

官方 pretrained checkpoint 只作为能力上界，不是 step 1000 的直接目标，因为其数据和训练预算未知。

## Step 500/1000 判定规则

每个 checkpoint 记录：

- train loss。
- learning rate。
- 累计训练时间。
- Accept length。
- Advance length。
- acceptance rate。
- Output TPS。
- latency mean / P50 / P95。
- output tokens。
- GSM8K accuracy。
- 如已接入，记录 `P(accept >= k)` 和逐位置 top-1。

### 继续训练

满足以下条件时继续到 step 2000/4000：

```text
step 1000 Accept >= 1.6
且 TPS >= 65
且 step 500 → 1000 仍明显增长
且 GSM8K accuracy 无回退
```

### 暂停并调整 loss/data

出现以下情况时，不直接长训：

```text
step 1000 Accept < 1.4
或 TPS 明显低于 current A8 step 1000
或 loss 下降但长位置 top-1 不提升
或 GSM8K accuracy 明显回退
```

优先检查：

1. context 是否严格截止到 anchor 前。
2. MASK 是否为 151669。
3. teacher logits 与 token 位置是否错一位。
4. position IDs 是否与官方推理一致。
5. gamma=4 是否过度压低后部位置。
6. 数据 continuation 是否偏离 target greedy trajectory。

### 分支停止规则

连续两个 checkpoint 同时满足：

```text
Accept 增量 < 0.15
TPS 增量 < 5%
```

停止该分支，不再通过增加 epochs 解决。

## 第一轮推荐决策

第一轮只运行 Phase A：

```text
数据：现有 OpenPerfectBlend full
variant：dflash_base
layers：5
MASK：151669
anchors：8
loss：KL, gamma=4
scheduler：3 epochs
决策 checkpoint：500 / 1000
```

不要在第一轮同时修改：

- gamma。
- CE 权重。
- anchors。
- batch size。
- target-generated 数据。

Phase A 的作用是确认官方结构/推理契约能否在现有训练框架中正常学习。得到 step 1000 结果后，再决定进入 Phase B 还是 Phase C。

## 风险

1. **这不是完整官方 recipe**：官方训练配置尚未发布。
2. **数据可能是最大差异**：现有 response 未必来自 Qwen3-8B。
3. **gamma 未对齐**：当前长位置监督衰减较快。
4. **A8 训练成本高**：当前逐 anchor backward，step time 较长。
5. **checkpoint 占用大**：draft 权重约 2 GB，optimizer state 约 4 GB；每个完整 checkpoint 约 6 GB。
6. **BF16 token exact**：full-block 与 sequential target 可能发生数值分叉，应以最终任务质量同时把关。

## 预期产出

第一轮训练完成后创建：

```text
docs/log/train/2026-07-XX_DFlash_Base_step500与1000_结果.md
```

至少回答：

1. `dflash_base` 是否能在当前 KL 训练下正常收敛。
2. step 1000 是否优于 current A8 step 1000。
3. 官方高 Accept 的主要缺口更可能来自结构、loss 还是数据。
4. 下一步应进入 gamma/CE 消融，还是优先构造 target-generated continuation。
