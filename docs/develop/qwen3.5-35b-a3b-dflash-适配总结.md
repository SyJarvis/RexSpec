# Qwen3.5-35B-A3B DFlash 适配：代码变更与问题解决

## 目标

在 RexSpec Transformers 后端上跑通 `Qwen3.5-35B-A3B`（target，多模态混合线性注意力 MoE）+ `Qwen3.5-35B-A3B-DFlash`（draft，6 层 qwen3 风格联合注意力）的 DFlash 推测解码，通过 `run_target_only_check` 一致性校验，并拿到非零 acceptance。

## 架构背景

| | Target `Qwen3.5-35B-A3B` | Draft `Qwen3.5-35B-A3B-DFlash` |
|---|---|---|
| model_type | `qwen3_5_moe` | `qwen3` |
| architectures | `Qwen3_5MoeForConditionalGeneration` | `DFlashDraftModel` |
| 层结构 | 40 层 hybrid（`linear_attention` 为主，idx 3/7/.../39 为 `full_attention`） | 6 层纯 softmax（sliding×5 + full×1） |
| 注意力 | full 用 mRoPE（partial_rotary 0.25, interleaved）；linear 用 GatedDeltaNet（conv_kernel=4） | 标准 qwen3 RoPE |
| MoE | 256 experts / 8 active / 3B 激活 | 无 |
| checkpoint key | `model.language_model.*` + `model.visual.*` + `lm_head.*` + `mtp.*` | 无 `embed_tokens`/`lm_head`（复用 target） |
| 参数 | 35B (bf16) | 385.9M |

关键差异：Qwen3.5-MoE 是**多模态混合注意力 MoE**，checkpoint key 布局与纯文本 qwen3 不同，hybrid cache 不能用普通 KV-cache crop 回滚。

---

## 新增代码清单

### 1. `rexspec/models/dflash/qwen3_moe/`（全新模块，660+32 行）

独立于通用 qwen3 DFlash 路径，专门处理 qwen3_5_moe 的 hybrid cache。

**`model.py`**：

| 组件 | 行号 | 作用 |
|---|---|---|
| `_decode_mode` | 37–62 | 上下文管理器：decode 阶段切换 MoE experts kernel（`grouped_mm`→`batched_mm`），退出还原。对齐 HF `generate` 的 `_optimize_model_for_decode` 行为 |
| `Qwen35MoeDFlashStats` | 65–76 | acceptance/advance 统计 dataclass |
| `Qwen35MoeDFlashResult` | 79–89 | 生成结果 dataclass |
| `VerifyBlockResult` | 92–98 | 单次 verify block 返回 dataclass |
| `Qwen35MoeTargetVerifier` | 101–222 | **核心验证器**：只前进 target cache、不回滚。`prefill()` 预填 prompt + 取首 token + 提取 target hidden；`verify()` 逐 token 验证 draft 提议；`_commit_token()` 单步 target forward + 更新 hybrid cache |
| `dflash_generate_qwen35_moe()` | 253–373 | DFlash 生成主循环：prefill → draft 提议 block → target 逐 token verify → 更新 hidden → 循环。decode 循环包在 `_decode_mode` 中 |
| `greedy_target_generate_ar()` | 381–430 | AR 贪心生成（prefill + 单 token decode 循环），decode 循环包在 `_decode_mode` 中 |
| `run_target_only_check()` | 473–502 | **一致性校验**：对比 AR 贪心 vs `target.generate()` 的逐 token 输出，不匹配则 abort |
| `main()` / CLI | 505–631 | 独立可运行的 CLI 入口（`--target-only-check` 等参数） |

**`__init__.py`**：懒加载导出上述公共 API。

### 2. `rexspec/backends/transformers.py`（适配改动）

| 改动 | 位置 | 说明 |
|---|---|---|
| Target 加载类分派 | `start()` :56–66 | 按 `config.architectures` 分派：`*ConditionalGeneration` → `AutoModelForImageTextToText`（key 匹配），其余 → `AutoModelForCausalLM` |
| model_type 探测 | `start()` :58–60 | 缓存 `target_model_type`、`target_text_model_type`、`target_architecture` 供 verifier 分派用 |
| Verifier 自动分派 | `_use_qwen35_moe_verifier()` :215–229 | `verifier="auto"` 时按 model_type/architecture 自动选择 qwen3_5_moe 验证器 |
| Speculative 分支 | `generate_speculative()` :136–158 | qwen3_5_moe 路径：先跑 `run_target_only_check`（可选），再跑 `dflash_generate_qwen35_moe` |

### 3. `scripts/benchmark.py`（新增参数）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--dflash-verifier` | `auto` | `auto`/`qwen3_block`/`qwen35_moe_ar` 三选一 |
| `--target-only-check-tokens` | `0` | >0 时在 DFlash 生成前跑 N token 的 AR vs HF 一致性校验 |

### 4. `rexspec/models/dflash/qwen3/model.py`（通用路径修复）

| 改动 | 说明 |
|---|---|
| `block_size` 加载 | `dflash_config` 优先 + 顶层兜底（35B-A3B 的 block_size 在 `dflash_config` 内，8B-b16 在顶层） |
| `embed_tokens` 路径 | `getattr(target.model, "language_model", target.model).embed_tokens`——qwen3 走 `model.embed_tokens`，qwen3_5_moe 走 `model.language_model.embed_tokens` |

### 5. `rexspec/models/dflash/qwen3/generation.py`（hybrid cache 修复）

`Qwen3_5MoeTextModel.forward` 在 `use_cache and past_key_values is None` 时自建 `DynamicCache(config=self.config)`（hybrid 感知，按 layer_types 创建 `LinearAttentionLayer`/`DynamicLayer`）。原代码外部建无 config 的 `DynamicCache()` 导致 `has_previous_state()` 报错。改为首次传 `None`，从 `output.past_key_values` 捕获复用。

---

## 遇到的问题与解决

### 问题 1：Target 加载 key 不匹配

**现象**：`AutoModelForCausalLM` 把 qwen3_5_moe 映射到 `Qwen3_5MoeForCausalLM`（文本版），期望 `model.embed_tokens.*` key，但 checkpoint 是 `model.language_model.*`，权重加载报 key mismatch。

**解决**：按 `config.architectures` 分派——`*ConditionalGeneration` 走 `AutoModelForImageTextToText`，映射到 `Qwen3_5MoeForConditionalGeneration`，key 完全匹配。

### 问题 2：`embed_tokens` 路径不存在

**现象**：DFlash 生成调用 `target.model.embed_tokens(block_ids)`，但 qwen3_5_moe 的 embed_tokens 在 `target.model.language_model.embed_tokens`。

**解决**：`getattr(target.model, "language_model", target.model).embed_tokens`，两架构兼容。

### 问题 3：Hybrid KV cache 报错 `has_previous_state()`

**现象**：外部创建 `DynamicCache()`（无 config）传入，`has_previous_state()` 报错——因为 cache 没有按 layer_types 创建 `LinearAttentionLayer`，线性注意力层找不到 conv/recurrent state。

**解决**：首次 forward 传 `past_key_values=None`，让 `Qwen3_5MoeTextModel.forward` 内部自建 `DynamicCache(config=self.config)`（hybrid 感知），之后从 `output.past_key_values` 捕获复用。

### 问题 4：Draft `block_size` 加载位置不同

**现象**：8B-b16 的 `block_size` 在 config 顶层，35B-A3B 在 `dflash_config` 内，统一取法取不到。

**解决**：`dflash_config` 优先 + 顶层兜底，与 `target_layer_ids`/`mask_token_id` 取法一致。

### 问题 5：`run_target_only_check` 失败——AR 与 HF generate 输出发散

**现象**：benchmark 跑到 sample 16 时 abort：

```
RuntimeError: Qwen3.5-MoE target-only verifier check failed:
ar_generated=[1206, 7995, 279, 6966, 11044, 279, 28282, ...]
hf_generated=[1206, 7995, 279, 6966, 11044,  11,   567, ...]
```

前 5 token 一致，step 5 处 AR 选 `279`（logit 28.375）、HF 选 `11`（logit 28.25），两者仅差 0.125。之后序列彻底发散。

**定位过程**（逐项排除）：

| 嫌疑 | 验证方法 | 结论 |
|---|---|---|
| position_ids（2D vs 4D mRoPE） | hook 打印完整 4D 值对比 | **排除**——text-only 下 4 维值完全相同 |
| attention_mask（None vs growing ones） | `create_causal_mask` 返回值对比 | **排除**——mask tensor 逐元素相同 |
| cache_position（传 vs 不传） | A/B 对照 | **排除**——输出不变 |
| logits_to_keep（prefill 1 vs decode 0） | 对照 | **排除**——只影响切片不影响值 |
| 非确定性 kernel（GPU 随机性） | AR/HF 各跑 3 次 | **排除**——两者各自确定性，但互不一致 |
| **MoE experts kernel** | hook `_optimize_model_for_decode` | **命中** |

**根因**：HF `generate` 的 `_sample` 循环在每次 decode forward 前调用 `with self._optimize_model_for_decode():`（`generation/utils.py:2749`），将 `config._experts_implementation` 从 `"grouped_mm"` 切到 `"batched_mm"`。两个 kernel 数学等价但 bfloat16 浮点累加顺序不同，结果差零点几个 ULP。`greedy_target_generate_ar` 和 `Qwen35MoeTargetVerifier` 的 decode 循环没有做这个切换，从头到尾用 `grouped_mm`，导致 AR 与 HF 在 MoE 层产生微小数值差异，累积几步后翻转 argmax。

```
HF generate:      [1206, 7995, 279, 6966, 11044,  11,  567, 1144]  ← batched_mm decode
AR (no switch):   [1206, 7995, 279, 6966, 11044, 279, 28282, 628]  ← grouped_mm decode  ✗
AR (switch MoE):  [1206, 7995, 279, 6966, 11044,  11,  567, 1144]  ← batched_mm decode  ✓
```

**解决**：新增 `_decode_mode` 上下文管理器（`model.py:37–62`），复刻 `_optimize_model_for_decode` 的切换逻辑（`grouped_mm`→`batched_mm`，退出还原），包住 `greedy_target_generate_ar` 和 `dflash_generate_qwen35_moe` 的 decode while 循环。对非 MoE 模型（无 `_experts_implementation` 属性）自动降级为 no-op，不影响 qwen3 dense 路径。

**验证**：原先失败的 prompt 现在通过校验：

```
match: True
ar: [1206, 7995, 279, 6966, 11044, 11, 567, 1144, 310, 10724, 279, 4499, 11044, 364, 1754, 7384]
hf: [1206, 7995, 279, 6966, 11044, 11, 567, 1144, 310, 10724, 279, 4499, 11044, 364, 1754, 7384]
```

---

## 影响范围

`_decode_mode` 的 MoE kernel 切换问题不是 Qwen3.5-MoE 独有——任何满足以下条件的 MoE 模型 + 手写 decode 循环都会触发：

1. transformers 5.x + `config._experts_implementation == "grouped_mm"` 默认
2. 代码绕过 `generate()` 手动做单 token target forward

后续如接 DeepSeek-V3 等 MoE target，只要也走 `grouped_mm`，同样的 `_decode_mode` 包一层即可，不需逐模型改。

## 仍待解决

`run_target_only_check` 通过后，DFlash acceptance 仍 ≈0.7%（`avg_advance_length ≈ 1.03`），draft 提议几乎全被拒。根因 narrowed 到 draft forward 对 qwen3_5_moe 的 `target_hidden` 产出错误 logits，候选断点（`target_hidden` 分布对齐 / draft 联合注意力 KV cache 逻辑 / 切片边界 / RoPE 位置对齐）见 `docs/develop/qwen3.5-35b-a3b-dflash-transformers-接入与问题定位.md` "待定位的根因"节。
