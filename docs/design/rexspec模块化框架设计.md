# RexSpec 模块化框架设计

## 1. 目标

RexSpec 是面向推测解码方法研发的训练与评估框架。框架目标是为不同形态的 speculative decoding 方法提供统一的数据处理、target signal 获取、训练、评估、benchmark 与产物管理能力，使方法作者只需要实现方法本身，而不需要重复构建训练脚本、评估脚本、指标统计和实验管理基础设施。

RexSpec 支持的方法形态包括外置 draft model、hidden-state predictor、tree/path candidate、backend-native speculator、规则型 baseline，以及与 target 模型结构耦合的 integrated predictor。

核心目标：

- 降低新方法接入成本。
- 统一训练和评估协议。
- 统一 target signal 与 cache 管理。
- 统一 benchmark、trace、metrics 与 artifact 输出。
- 支持方法间横向对比和参数 sweep。
- 保持算法实现与框架运行时解耦。

## 2. 范围

RexSpec 覆盖以下能力：

| 能力 | 说明 |
| --- | --- |
| 方法接入 | 定义统一 Method Plugin 契约，支持训练、评估和 benchmark 扩展 |
| 数据处理 | 数据集读取、清洗、tokenization、packing、batch 构造 |
| Target Signal | 从 target 模型生成 logits、hidden states、teacher distribution、acceptance labels |
| Signal Cache | target signal 离线缓存、索引、校验、复用和分片 |
| 训练 | 通用 trainer、方法自定义 loss、checkpoint、resume、分布式训练 |
| 评估 | target-only baseline、speculative generation、trace 采集、质量评估 |
| Benchmark | 多方法、多 checkpoint、多参数、多数据集批量评测 |
| 报告 | metrics、trace、comparison、leaderboard、artifact manifest |

RexSpec 不承担在线推理服务职责，不规定 checkpoint 的 serving 格式，不绑定单一推理后端。服务化部署由 vLLM、SGLang、Transformers runtime 或下游系统负责。

## 3. 设计原则

| 原则 | 含义 |
| --- | --- |
| 方法插件化 | 新增方法通过 Method Plugin 接入，不新增专用训练或评估主流程 |
| 能力声明驱动 | 方法通过 capability 声明训练和评估依赖，运行时据此构建 pipeline |
| 统一运行时 | 数据、训练、评估、benchmark、报告由框架统一编排 |
| 算法边界清晰 | 框架定义协议和生命周期，不干预方法内部的 candidate 构造和 verifier 逻辑 |
| Target signal 标准化 | 不同方法共享统一 signal 表达、cache manifest 和兼容性校验 |
| 评估可复现 | 每次评估保存 config、模型版本、数据版本、trace、metrics 和 artifacts |
| 训练评估闭环 | 训练 proxy metrics 与评估 acceptance、speedup、quality 可关联分析 |
| 后端可替换 | Transformers、vLLM、SGLang 等后端通过统一 backend contract 接入 |

## 4. 总体架构

```text
Recipe / Config
      │
      ▼
Experiment Runtime
      │
      ├── Method Registry ──► Method Plugin
      │                         ├── Model
      │                         ├── Loss
      │                         ├── Data Adapter
      │                         ├── Train Hooks
      │                         └── Eval Runner
      │
      ├── Data Pipeline ──► Target Signal Provider ──► Signal Cache
      │
      ├── Training Runtime ──► Checkpoints / Train Metrics
      │
      └── Evaluation Runtime ──► Traces / Metrics / Comparison
```

系统分层：

| 层 | 职责 |
| --- | --- |
| Entry Layer | CLI 与 Python API，负责解析命令和配置 |
| Config Layer | recipe schema、默认值、override、校验 |
| Registry Layer | method、backend、target provider、loss、metric 注册与解析 |
| Method Layer | 方法能力声明、模型、loss、data adapter、runner |
| Data Layer | dataset、tokenizer、packing、batch、collator |
| Signal Layer | target signal 生成、cache 读写、manifest 校验 |
| Runtime Layer | training runtime、evaluation runtime、benchmark runtime |
| Report Layer | metrics、trace、artifact、comparison、leaderboard |

依赖规则：

- Entry Layer 不直接依赖具体方法实现。
- Runtime 只通过 registry 和 contract 调用方法。
- Method Plugin 不拥有通用训练循环和 benchmark 调度逻辑。
- TargetSignalProvider 只负责生成或读取 signal，不参与 loss 计算。
- Signal Cache 只负责数据持久化、索引和兼容性校验。
- Report Layer 不反向依赖训练或评估执行逻辑。

## 5. 核心概念

| 概念 | 定义 |
| --- | --- |
| Target Model | 被加速的大模型，提供原始自回归分布和 verifier 能力 |
| Draft Model | 外置轻量候选生成模型 |
| Predictor | 预测 future token、hidden state 或 candidate structure 的模块 |
| Candidate | 方法提出的待验证 token 结构 |
| Verifier | 使用 target 模型验证 candidate 并决定接受长度的过程 |
| Method Plugin | 一个推测解码方法的完整接入单元 |
| Target Signal | 训练方法所需的 target 输出、hidden states、logits、标签和验证信号 |
| Signal Cache | 可复用的 target signal 离线缓存 |
| Eval Trace | 记录每个请求或每个 step 的 proposal、acceptance、latency 和质量信息 |
| Recipe | 一次训练、评估或 benchmark 的完整可复现配置 |
| Artifact | checkpoint、cache shard、trace、metrics、report 等运行产物 |

## 6. Method Plugin

Method Plugin 是 RexSpec 的核心扩展单元。每个方法通过插件声明能力、配置、训练组件和评估组件。

推荐目录结构：

```text
src/rexspec/methods/<method_name>/
├── __init__.py
├── method.py
├── config.py
├── model.py
├── data.py
├── loss.py
├── metrics.py
├── runner.py
└── tests/
```

最小评估插件需要实现：

```text
method.py
runner.py
```

完整训练插件需要实现：

```text
method.py
config.py
model.py
data.py
loss.py
runner.py
```

### 6.1 Method 定义

```text
SpeculationMethod
  name
  family
  candidate_type
  capabilities
  config_schema
  build_model(config)
  build_data_adapter(config)
  build_loss(config)
  build_train_hooks(config)
  build_eval_runner(config)
```

`family` 取值：

| family | 说明 |
| --- | --- |
| external_drafter | 外置 draft 或 predictor |
| integrated_predictor | 与 target 结构耦合的 predictor |
| backend_native | vLLM、SGLang 等后端原生 speculator |
| rule_based | n-gram、prompt lookup 等规则方法 |
| oracle | 上界或诊断用方法 |

`candidate_type` 取值：

| candidate_type | 说明 |
| --- | --- |
| block | 线性 token block |
| tree | 树状候选 |
| path | 多路径候选 |
| hybrid | block、tree、path 的组合 |
| native | 后端内部候选结构 |

### 6.2 Capability

方法通过 capability 声明运行时依赖。

| capability | 含义 |
| --- | --- |
| requires_target_tokens | 需要 target token label |
| requires_target_logits | 需要 target logits |
| requires_target_hidden_states | 需要 target hidden states |
| requires_teacher_distribution | 需要 teacher distribution |
| requires_acceptance_labels | 需要 verifier 产生的 acceptance label |
| supports_online_training | 支持训练时在线生成 target signal |
| supports_offline_training | 支持从 cache 读取 target signal |
| supports_hybrid_training | 支持 cache miss 在线补写 |
| supports_evaluation | 支持 RexSpec 本地评估循环 |
| supports_backend_native_eval | 支持读取后端原生 speculative trace |
| shares_target_kv_cache | 与 target 共享或复用 KV cache |

运行时根据 capability 构造 data pipeline、target signal provider、cache reader 和 evaluator。

## 7. Candidate 契约

Candidate 是方法和 verifier 之间的标准交互对象。

```text
Candidate
  prompt_id
  input_ids
  candidate_ids
  candidate_type
  scores
  positions
  metadata
```

不同 candidate 类型扩展不同结构：

| 类型 | 必需字段 |
| --- | --- |
| BlockCandidate | anchor token、block ids、block size |
| TreeCandidate | nodes、edges、parent ids、path scores |
| PathCandidate | path ids、path scores、path masks |
| HybridCandidate | 子 candidate 列表和组合策略 |
| NativeCandidate | 后端 trace id 和原生 metadata |

Verifier 输出统一为：

```text
VerificationResult
  accepted_ids
  accepted_length
  rejected_ids
  target_ids
  target_logits
  target_hidden_states
  step_latency
  metadata
```

## 8. 数据与 Target Signal

训练数据经 Data Pipeline 统一处理为 model-agnostic batch，再由方法 data adapter 转换为 method-specific batch。

```text
Raw Dataset
  → Dataset Reader
  → Tokenizer
  → Packing
  → Base Batch
  → TargetSignalProvider
  → MethodDataAdapter
  → Method Batch
```

标准 Base Batch：

```text
input_ids
labels
loss_mask
attention_mask
position_ids
sequence_ids
metadata
```

标准 Target Signal：

```text
target_logits
target_hidden_states
target_layer_ids
teacher_distribution
next_token_labels
future_token_labels
acceptance_labels
verification_stats
metadata
```

TargetSignalProvider 类型：

| Provider | 用途 |
| --- | --- |
| TransformersTargetProvider | 本地加载 target 生成 signal |
| CacheTargetProvider | 从离线 cache 读取 signal |
| VLLMHiddenStateProvider | 通过 vLLM `extract_hidden_states` + KV connector 在线生成 hidden states |
| HybridTargetProvider | cache hit 读取，cache miss 在线生成并补写 |
| BackendTraceProvider | 从 vLLM、SGLang 等后端读取 trace |

当前 DFlash 在线训练使用 `VLLMHiddenStateProvider` 形态：

```text
tokenized.arrow
  → train.py 请求 vLLM OpenAI-compatible /v1/completions
  → vLLM ExampleHiddenStatesConnector 写入 hs_*.safetensors
  → train.py 读取 hidden_states / token_ids
  → target_hidden = hidden_states[:, :-1].flatten(1)
  → verifier_last_hidden = hidden_states[:, -1]
  → 读完删除或缓存 safetensors
```

约束：

- vLLM 端通过 `scripts/launch_vllm.py` 启动。
- `--target-layer-ids` 在 vLLM 端和训练端必须一致。
- vLLM 端 `--include-last-layer` 会额外 append target 最后一层 hidden state。
- 训练端 `--include-verifier-last-layer` 表示当前 loss 需要 verifier last hidden states。
- 当前 DFlash KL 训练依赖 `verifier_last_hidden` 生成 teacher logits，因此在线训练默认必须包含最后一层。

## 9. Signal Cache

Signal Cache 用于复用昂贵的 target forward 结果。cache 必须具备可复现性和兼容性校验能力。

目录结构：

```text
cache/<cache_name>/
├── manifest.json
├── index.jsonl
├── stats.json
└── shards/
    ├── shard-00000.safetensors
    ├── shard-00001.safetensors
    └── ...
```

Manifest 字段：

```text
cache_id
rexspec_version
created_at
target_model
target_revision
tokenizer
chat_template
dataset
split
sample_hash
packing_policy
sequence_length
signal_fields
layer_ids
dtypes
shapes
shard_format
checksum
compatible_methods
```

Cache 策略：

| 策略 | 说明 |
| --- | --- |
| offline | 训练前完整生成 cache |
| online | 训练时实时生成 signal |
| hybrid | 优先读取 cache，miss 时生成并写入 |
| streaming | 按 shard 流式生成和消费 |

当前已落地的 DFlash 训练策略：

| 策略 | RexSpec 参数 | 行为 |
| --- | --- | --- |
| offline | `scripts/train.py --data-dir <target_hidden>` | 从 `extract_hidden_states.py` 生成的 `target_hidden/` 读取 `.pt` shard |
| online-vllm | `scripts/train.py --training-mode online-vllm` | 从 `tokenized.arrow` 读取 token ids，训练时请求 vLLM 生成临时 hidden states |

在线模式的临时文件策略：

| 参数 | 行为 |
| --- | --- |
| `--on-generate delete` | 读取 safetensors 后删除，最省存储 |
| `--on-generate cache --hidden-states-dir <dir>` | 将 `hs_N.safetensors` 缓存下来，后续 epoch 可复用 |

## 10. 训练运行时

Training Runtime 负责构建训练闭环。方法只提供模型、loss、batch adapter 和 hook，通用训练过程由框架执行。

训练流程：

```text
TrainRecipe
  → Config Validation
  → MethodRegistry.resolve()
  → DataPipeline.build()
  → TargetSignalProvider.build()
  → Method.build_model()
  → Method.build_data_adapter()
  → Method.build_loss()
  → Trainer.build()
  → Train Loop
  → Checkpoint / Metrics / Artifact
```

训练循环：

```text
for batch in dataloader:
    signals = target_provider.get_batch_signals(batch)
    method_batch = method.data_adapter(batch, signals)
    outputs = method.model(method_batch)
    loss, metrics = method.loss(outputs, method_batch)
    trainer.step(loss)
    reporter.log(metrics)
```

Trainer 基础能力：

| 能力 | 说明 |
| --- | --- |
| Optimizer / Scheduler | optimizer、learning rate schedule、warmup |
| Mixed Precision | fp16、bf16、fp32 |
| Gradient Accumulation | 大 batch 等效训练 |
| Distributed Training | DDP、FSDP、ZeRO |
| Checkpoint | 定期保存、best checkpoint、resume |
| Eval Hook | 训练期间周期性评估 |
| Logging | step metrics、epoch metrics、artifact manifest |
| Failure Recovery | 中断恢复和不完整产物清理 |

通用 loss 组件：

| Loss | 用途 |
| --- | --- |
| NextTokenCELoss | next-token prediction |
| FutureTokenCELoss | future-token prediction |
| KLDistillationLoss | target distribution 蒸馏 |
| HiddenStateRegressionLoss | hidden state 预测或对齐 |
| AcceptanceAwareLoss | acceptance label 监督 |
| TreePathLoss | tree/path candidate 监督 |
| AuxiliaryNtpLoss | integrated predictor 的 NTP 保持项 |

## 11. 评估运行时

Evaluation Runtime 负责在统一请求集上评估 target-only baseline 和 speculative method。

评估流程：

```text
EvalRecipe
  → Config Validation
  → MethodRegistry.resolve()
  → Backend.build()
  → BenchmarkDataset.load()
  → Baseline Generation
  → Speculative Generation
  → Trace Collection
  → Metric Aggregation
  → Report Generation
```

本地评估循环：

```text
prefill target
method.init_context()

while not finished:
    candidate = method.propose(context)
    verification = target.verify(candidate)
    method.update(context, verification)
    trace.append(candidate, verification)
```

backend-native 方法评估流程：

```text
send request to backend
collect generated output
collect backend speculative trace
normalize trace
aggregate metrics
```

统一评估结果：

```text
GenerationResult
  prompt_id
  text
  finish_reason
  latency_s
  prompt_tokens
  output_tokens
  total_tokens
  output_token_ids
  backend_metrics
  trace
  artifacts
```

Trace 结构：

```text
EvalTrace
  prompt_id
  method_name
  target_model
  candidate_type
  proposed_tokens
  accepted_tokens
  rejected_tokens
  steps
  per_step
  latency_s
  metrics_source
```

## 12. Benchmark

Benchmark Runtime 在统一配置下批量调度评估任务。

支持维度：

| 维度 | 示例 |
| --- | --- |
| Dataset | GSM8K、HumanEval、UltraChat、自定义 JSONL |
| Method | DFlash、EAGLE、tree method、n-gram |
| Checkpoint | 多个 draft checkpoint |
| Parameter | block size、tree width、temperature、top-p |
| Backend | Transformers、vLLM、SGLang |
| Model | 不同 target model |

Benchmark 输出：

```text
benchmark/<suite_name>/
├── suite_config.json
├── runs/
│   ├── <run_id>/
│   └── ...
├── comparison.json
├── leaderboard.json
└── report.md
```

核心指标：

| 指标 | 含义 |
| --- | --- |
| acceptance_rate | accepted draft tokens / proposed draft tokens |
| avg_acceptance_length | 每个 verify step 平均接受 draft token 数 |
| avg_advance_length | 每个 step 平均前进 token 数 |
| output_tps | 输出 token 吞吐 |
| total_tps | prompt + output token 吞吐 |
| latency_mean / p50 / p95 | 请求级延迟 |
| time_to_first_token | 首 token 延迟 |
| speedup_vs_baseline | 相对 target-only baseline 加速比 |
| quality_score | 任务质量分数 |
| benchmark_accuracy | benchmark 任务准确率 |

## 13. 配置体系

配置以 recipe 为中心，分为 train、eval、benchmark 三类。

TrainRecipe：

```yaml
project:
  name: dflash_qwen3_train
  output_dir: outputs/train/dflash_qwen3
  seed: 42

target:
  backend: transformers
  model: /models/Qwen3-8B
  dtype: bfloat16
  target_layers: [1, 9, 17, 25, 33]

method:
  name: dflash
  family: external_drafter
  candidate_type: block
  config:
    block_size: 16
    num_draft_layers: 6

data:
  dataset: /data/train.jsonl
  tokenizer: /models/Qwen3-8B
  max_length: 4096
  packing: packed

signal:
  mode: offline
  cache_dir: cache/qwen3_gsm8k_hidden

training:
  batch_size: 8
  gradient_accumulation_steps: 4
  learning_rate: 3.0e-4
  max_steps: 10000
```

当前脚本化训练入口等价配置：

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

配套 vLLM hidden-state server：

```bash
python scripts/launch_vllm.py /workspace/research/models/Qwen3-8B \
  --hidden-states-path /tmp/rexspec_vllm_hidden_states \
  --target-layer-ids 1 9 17 25 33 \
  --include-last-layer \
  -- --port 8000
```

EvalRecipe：

```yaml
project:
  name: dflash_qwen3_eval
  output_dir: outputs/eval/dflash_qwen3
  seed: 42

backend:
  type: transformers
  target_model: /models/Qwen3-8B
  draft_model: outputs/train/dflash_qwen3/checkpoints/best
  dtype: bfloat16

method:
  name: dflash
  family: external_drafter
  candidate_type: block
  runner: rexspec.methods.dflash.runner:DFlashRunner
  config:
    block_size: 16

benchmark:
  name: gsm8k
  path: /data/gsm8k_eval.jsonl
  max_samples: 256

generation:
  max_tokens: 1024
  temperature: 0.0
  top_p: 1.0
```

## 14. 运行产物

训练产物：

```text
outputs/train/<run_name>/
├── config.json
├── manifest.json
├── metrics.jsonl
├── checkpoints/
│   ├── step-0001000/
│   └── best/
├── eval/
└── artifacts/
```

评估产物：

```text
outputs/eval/<run_name>/
├── config.json
├── metrics.json
├── baseline_results.jsonl
├── speculative_results.jsonl
├── traces.jsonl
├── comparison.json
└── artifacts/
```

产物 manifest：

```text
run_id
recipe_hash
rexspec_version
method_name
method_version
target_model
target_revision
draft_checkpoint
dataset
backend
created_at
artifacts
metrics
```

## 15. 新方法接入流程

新增方法的标准流程：

1. 创建 Method Plugin。
2. 定义 method metadata、family、candidate_type 和 capabilities。
3. 实现训练所需的 model、data adapter 和 loss。
4. 实现评估所需的 runner 或 backend trace normalizer。
5. 编写 train recipe 和 eval recipe。
6. 运行 contract tests。
7. 运行 training smoke test。
8. 运行 eval smoke test。
9. 加入 benchmark suite。

评估优先接入路径：

```text
runner.py
  → SpeculativeRunner.start()
  → SpeculativeRunner.generate()
  → GenerationResult / EvalTrace
```

训练完整接入路径：

```text
method.py
  → capability declaration
data.py
  → MethodDataAdapter
model.py
  → MethodModel
loss.py
  → MethodLoss
runner.py
  → EvalRunner
```

## 16. First-party 方法

RexSpec first-party 方法作为标准插件实现。

| 方法 | family | candidate_type | 主要信号 |
| --- | --- | --- | --- |
| DFlash | external_drafter | block | 多层 target hidden states、verifier last hidden、teacher logits |
| EAGLE-like | external_drafter | block | hidden states、teacher distribution |
| DDTree / TreeFlash | external_drafter | tree | path labels、acceptance labels、logits |
| Small Draft LM | external_drafter | block | token labels、teacher distribution |
| MTP | integrated_predictor | block | future token labels、auxiliary NTP |
| n-gram | rule_based | block | 无训练信号 |

## 17. API 稳定性边界

稳定 API：

- Method Plugin metadata。
- Capability schema。
- Candidate / VerificationResult。
- Target Signal schema。
- SpeculativeRunner。
- GenerationResult / EvalTrace / EvalMetrics。
- Recipe schema。
- Artifact manifest。

内部 API：

- 具体 trainer 实现。
- 分布式策略实现。
- cache shard 物理布局。
- backend 私有参数适配。
- first-party 方法内部模型结构。

## 18. 里程碑

| 阶段 | 目标 |
| --- | --- |
| M1 | 稳定评估 contract，支持自定义 runner 接入和 DFlash first-party 评估 |
| M2 | 支持 benchmark matrix、quality scoring、comparison report |
| M3 | 支持 TargetSignalProvider、offline signal cache 和 vLLM 在线 hidden-state provider |
| M4 | 支持 external drafter 训练闭环，DFlash 支持 offline / online-vllm 两种训练模式 |
| M5 | 支持 tree/path candidate 与 acceptance-aware training |
| M6 | 支持 integrated predictor 训练与评估 |
