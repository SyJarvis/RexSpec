# Qwen3.5-35B-A3B DFlash 在 Transformers 后端的接入与问题定位

## 目标

在 RexSpec 的 Transformers 后端（`rexspec/backends/transformers.py` + `rexspec/models/dflash/qwen3/`）上跑通 `Qwen3.5-35B-A3B`（target）+ `Qwen3.5-35B-A3B-DFlash`（draft）的 DFlash 推测解码，并能通过 `python -m rexspec.benchmark --backend transformers --spec-algo dflash` 拿到非零 acceptance。

## 背景：两个模型的架构事实

### Target：`Qwen3.5-35B-A3B`（多模态混合线性注意力 MoE）

- `model_type: qwen3_5_moe`，`architectures: ["Qwen3_5MoeForConditionalGeneration"]`（多模态 VL，带 `vision_config`）
- 40 层 `layer_types`：`linear_attention` 为主，每 4 层插一层 `full_attention`（full 在 idx 3,7,11,...,39）
- 线性注意力参数：`linear_key_head_dim=128`、`linear_num_key_heads=16`、`linear_num_value_heads=32`、`linear_value_head_dim=128`、`linear_conv_kernel_dim=4`
- MoE：`num_experts=256`、`num_experts_per_tok=8`、`moe_intermediate_size=512`（A3B = 激活 3B）
- 全注意力：`num_attention_heads=16`、`num_key_value_heads=2`、`head_dim=256`、mRoPE（`partial_rotary_factor=0.25`、`mrope_interleaved=true`、`rope_theta=1e7`）
- checkpoint key 布局：`model.language_model.*` + `model.visual.*` + `lm_head.*` + `mtp.*`
- 权重类层级：`ForConditionalGeneration` → `.model`(`Qwen3_5MoeModel`: `visual` + `language_model`) → `.language_model`(`Qwen3_5MoeTextModel`: `embed_tokens`/`layers`/`norm`/`rotary_emb`)

### Draft：`Qwen3.5-35B-A3B-DFlash`（qwen3 风格 6 层联合注意力）

- `model_type: qwen3`（注意：不是 qwen3_5_moe），`architectures: ["DFlashDraftModel"]`
- 6 层纯 softmax（`sliding_attention`×5 + `full_attention`×1），`hidden_size=2048`，385.9M 参数
- `dflash_config`: `block_size=16`、`mask_token_id=248077`、`target_layer_ids=[1,6,11,16,22,27,32,37]`、`num_target_layers=40`
- 无 `embed_tokens`/`lm_head`（复用 target 的）
- 关键模块：`fc: Linear(16384→2048)`（8 层 target 隐藏态拼接投影）+ `hidden_norm`；`Qwen3DFlashAttention` 为**非因果联合注意力**，K/V = `[target_hidden; noise_embedding]` 拼接

## 已完成的接入改动（最小适配，不回归 qwen3 路径）

### 1. `block_size` 链路（本就接通，未改动）

`--draft-tokens` → `benchmark.py:86` `MethodConfig(config={"block_size": ...})` → `evaluator.py:115` 透传 `method_config` → `transformers.py:111` `block_size = method_config.get("block_size") or draft.block_size` → `dflash_generate(block_size=...)`。`block_size` 是运行时外部参数，`draft.block_size` 仅兜底默认。

### 2. Draft `block_size` 加载修复（`qwen3/model.py:52`）

`config.json` 的 `block_size` 在 8B-b16 是顶层、在 35B-A3B 在 `dflash_config` 内。改为 `dflash_config` 优先 + 顶层兜底，与同文件 `target_layer_ids`/`mask_token_id` 的取法一致。

### 3. Target 加载类分派（`transformers.py` start()）

`AutoModelForCausalLM` 会把 qwen3_5_moe 映射到 `Qwen3_5MoeForCausalLM`（文本版，期望 `model.embed_tokens.*` key），与多模态 checkpoint 的 `model.language_model.*` key 不匹配。改为按 `config.architectures` 分派：`*ConditionalGeneration` 走 `AutoModelForImageTextToText`（映射到 `Qwen3_5MoeForConditionalGeneration`，key 完全匹配），其余仍走 `AutoModelForCausalLM`。

### 4. `embed_tokens` 路径架构感知（`generation.py`）

`target.model.embed_tokens` → `getattr(target.model, "language_model", target.model).embed_tokens`。qwen3 走 `model.embed_tokens`，qwen3_5_moe 走 `model.language_model.embed_tokens`。`target.lm_head` 两者均顶层，不变。

### 5. Target hybrid KV cache（`generation.py`）

`Qwen3_5MoeTextModel.forward` 在 `use_cache and past_key_values is None` 时自建 `DynamicCache(config=self.config)`（hybrid 感知）。原代码外部建 `DynamicCache()`（无 config）导致 `has_previous_state()` 报错。改为首次传 `None`，从 `output.past_key_values` 捕获复用。draft cache 不动（纯 qwen3 softmax）。

## 验证结果

- 加载：target 1026 shards + draft 69 shards 全部加载，无 key 不匹配、无 OOM（单卡 ≥80GB bf16）。
- 运行：speculative 32 tokens 生成完成，无崩溃。
- Target baseline：输出连贯（如 "Thinking Process: 1. Analyze the Request..."）→ target forward / hidden_states / logits 正常。
- **Acceptance ≈ 0.7%**（`avg_advance_length ≈ 1.03`，每步基本只前进 1 个 target posterior token，draft 提议几乎全被拒）。
- attn backend 对 acceptance 无影响（eager / sdpa 均试，均 ≈0）。

## 已排除的根因

| 嫌疑 | 结论 |
|---|---|
| `--draft-tokens → block_size` 未接通 | 排除（链路完整） |
| Target forward / hidden_states / logits 坏 | 排除（baseline 连贯） |
| Draft 权重加载错位 | 排除（69/69 无缺漏） |
| `extract_context_feature` 的 `offset=1` 对 qwen3_5_moe 不成立 | 排除（output-capturing 把 embed 作 `hidden_states[0]`，共 41 个，与 qwen3 一致） |
| `embed_tokens`/`lm_head` 路径错 | 排除（已修，路径正确） |
| Target hybrid KV cache 报错 | 排除（已修） |
| 缺 `flash-linear-attention`/`causal-conv1d` | 排除（只影响 target 线性注意力速度，有 torch fallback，target baseline 已正常） |
| attn backend（sdpa）对 draft 联合注意力不兼容 | 排除（eager 同样 ≈0） |

## 待定位的根因

根因 narrowed 到：**draft forward 对 qwen3_5_moe 的 `target_hidden` 产出了错误 logits**。候选断点：

- **(A) `target_hidden` 内容分布**：层 index 虽对，但 draft 的 `fc`/`hidden_norm` 输入是否与训练时见到的 qwen3_5_moe 隐藏态分布一致（归一化、拼接顺序、数值范围）。需验证。
- **(B) Draft 联合注意力 + KV cache 逻辑**：`Qwen3DFlashAttention` 的 K/V = `[k_ctx; k_noise]` 拼接后整体进 cache，`past_key_values_draft.crop(start)` 对 ctx/noise 混排的语义在多模态 target 下是否错位。需验证。
- **(C) `block_output_ids` 构造 / `[:, -block_size+1:]` 切片边界**：在 qwen3_5_moe 下 position 对齐是否正确。
- **(D) RoPE / position_ids 对齐**：draft 用标准 qwen3 RoPE（theta=1e7），target 用 mRoPE（partial_rotary 0.25、interleaved）。draft 只用自己的 RoPE，但 position 区间 `[past_kv_len : start+block_size]` 与 target 的位置编排是否一致需确认。

## 定位方案（下一步）

Instrument 第一个 draft block，并排打印：

1. **draft 提议**：`argmax(draft_logits)` 的 15 个 token（及是否退化：全 mask / 全同 token / NaN）。
2. **target 贪心对照**：对同 15 个位置逐位 AR `target(...)` 取 argmax，得到 target 期望的 15 个 token。
3. **发散点**：从第几位开始不一致；若 draft 整体退化 → 倾向 (A)/(B)；若仅位置错位 → 倾向 (C)/(D)。

附带采集：`target_hidden` 的 shape/dtype/数值范围（min/mean/max）、`fc` 输出范围、`draft_logits` 是否含 NaN/Inf。

实现形式：临时探针脚本，加载一次 target+draft，只跑 prefill + 1 个 block，打印对照，不进入完整 generation 循环。

## 备注：dflash 官方对 Transformers 后端的支持范围

dflash 官方 README 的 Transformers 段注明 "Only Qwen3 and LLaMA-3.1 models support the Transformers backend"。Qwen3.5-35B-A3B（qwen3_5_moe）官方只走 SGLang / vLLM。rexspec 的 Transformers 后端是 lib/dflash transformers 后端的移植，继承了同一未接线范围——但这不代表做不通，只代表需要自行接线 qwen3.5 target 的 draft 集成（即本文档"待定位"部分）。rexspec 的 `vllm.py` 后端已有 `speculative_config` 透通，`sglang.py` 为骨架，`benchmark.py --backend` 暂只暴露 `transformers`。
