# 2026-07-11 DFlash accept length 偏低根因诊断

## 一句话摘要

DFlash 推理 accept length 卡在 ~1.0 的根因仍指向**训练/推理 context hidden 语义不一致**，但 2026-07-11 的 context equivalence 追加诊断把问题进一步收窄：不是 draft KV cache 丢历史，而是**当前 anchor 位置的 target hidden 是否参与 draft 计算**与训练不一致。训练用 `0..anchor` 的完整 context hidden；当前推理 cache 路径等价于只预填 `0..anchor-1`，缺少 anchor hidden。

## 对应方案

- 前序：[[2026-07-10_DFlash_target生成轨迹诊断实验方案]]
- 本文推翻了 7-10 文档的核心假设（continuation 不贴近），给出了实测证据和新根因。

## 背景

最新 benchmark（`final` checkpoint + GSM8K + draft-tokens=16）：

```
Accept length: 0.982
Output TPS:    79.94 tok/s
```

7-10 文档已记录 `checkpoint-006000` 在 draft=8 下 GSM8K 0.961、train-in 0.631，并设计了「用 Qwen3-8B 重新生成 target continuation 续训 200 step」的诊断实验。

## 7-10 实验结论（已完成）

target-generated 续训实验**已跑，accept length 没有明显提升**。

这排除了「训练 continuation 与 target greedy 轨迹不贴近」这个假设。结合 train-in 数据（模型见过的 prompt）accept 也只有 0.63，证据指向**训练 loss 能降、但推理时 draft 预测被拒**，典型的 train/inference mismatch。

## 关键代码事实

`Accept length` 字段定义（`src/rexspec/models/dflash/qwen3/generation.py:160`）：

```python
avg_acceptance_length = accepted_draft_tokens / num_steps
```

是**每个 verify step 平均被接受的 draft token 数**（不含 bonus token），不是接受率。`draft-tokens=16` 时理论上限是 15。0.982 意味着平均每步只接受不到 1 个 draft token，实际前进 ~1.98 token/step，speculative 几乎没带来加速。

dense Qwen3-8B 在 benchmark 走的生成路径是 `dflash_generate`（`adapters/qwen3.py:35` → `generation.py`）。

## 诊断过程与证据

四轮逐步收敛的诊断，每轮都用受控实验排除一个假设。

### 第 1 轮：mismatch 假设的提出与验证

**假设**：推理时 draft 的 context 被截断、且用 KV cache 增量，与训练（全量 context、无 cache）不一致。

**测量**（同一批 GSM8K 风格 prompt，block_size=16）：

| 指标 | 值 |
|---|---:|
| 训练式输入（全量 context、无 cache）draft top-1 acc | **0.276** |
| 真实推理（`dflash_generate`）avg accept length | 1.001 |

**意外结果**：训练式 acc 也只有 0.276，并没有远高于推理。原 mismatch 假设（context 截断）**被初步推翻**——draft 在训练式输入下单步预测命中率本身就低。结论转向「draft 训练质量」。

### 第 2 轮：按 block 内位置拆分

**测量**（训练式输入，draft top-1 acc 按 block suffix 位置）：

| 位置 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9-15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| acc | **0.886** | 0.695 | 0.511 | 0.402 | 0.297 | 0.228 | 0.172 | 0.136 | 0.09-0.13 |

**关键发现**：draft **第一个 token 命中率高达 88.6%**，第 2-3 个 token 仍有 0.51-0.70，第 5 个以后崩塌。draft 学得很好，多步预测能力随位置指数衰减。

这一轮推翻了「draft 没学会」的判断，并暴露出真正矛盾：**pos1 命中率 0.886，但真实推理 accept length（block=2）只有 0.579**——同样的 draft、同样的 anchor，命中率差 30 个点。

### 第 3 轮：block_size 扫描

**测量**（`dflash_generate` 真实推理，同一批 4 个 prompt）：

| block_size | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| avg accept length | **0.579** | 1.191 | 1.364 | 1.233 |

**反常结果**：block_size=2（最短）反而最差。若根因是「block 太大、多步预测难」，block_size=2 应最好。这个反常曲线是 context 不一致的典型特征。

### 第 4 轮：context 语义比对（初步定位根因）

精读训练与推理两处 draft 的 context 构造：

**训练**（`src/rexspec/train/dflash.py:602-603`）：

```python
ctx_len = anchor + 1
ctx_hidden = target_hidden[:ctx_len]   # 位置 0..anchor，完整真实序列 hidden
```

draft 看到从位置 0 到 anchor 的**完整真实 token hidden**（prompt + 所有历史）。

**推理**（`src/rexspec/models/dflash/qwen3/generation.py:132`）：

```python
target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)[:, :acceptance_length+1, :]
```

当时的初步判断是：draft 只看到**上一步 block 里被接受的那 acceptance_length+1 个（通常 1-2 个）token 的 hidden**，prompt 和所有更早生成 token 的 context hidden 完全丢失。

这个判断在方向上抓到了 train/inference context mismatch，但粒度过粗。后续第 5 轮实验修正了“历史完全丢失”的说法。

### 第 5 轮：context equivalence 诊断（修正定位）

追加脚本：`scripts/diagnose_dflash_context_equivalence.py`，结果见：

- `docs/bug/2026-07-11_dflash_context_equivalence_诊断结果.md`

同一个 anchor 下比较三种 draft logits：

| 对比 | max_abs | mean_abs | top1 匹配 |
|---|---:|---:|---:|
| `no_anchor_vs_cache_prefix` | **0.000000** | **0.000000** | **15/15** |
| `full_ctx_vs_no_anchor` | 15.4375 | 0.7604 | 6/15 |
| `full_ctx_vs_cache_prefix` | 15.4375 | 0.7604 | 6/15 |

结论：

- `no_anchor_vs_cache_prefix` bit 级一致，说明 draft KV cache 增量路径没有丢历史，cache 预填 `0..anchor-1` 与无 cache 的 `0..anchor-1` 完全等价。
- `full_ctx_vs_no_anchor` 差异很大，说明影响 logits 的关键变量是 **anchor hidden state**。
- 因此原第 4 轮“prompt 和更早 token context hidden 完全丢失”的表述应修正为：历史 hidden 通过 draft KV cache 保留下来了；真正缺失/不一致的是当前 anchor token 的 target hidden。

## 根因

**推理时 draft 的 context hidden 与训练语义不一致**，更精确地说是 anchor hidden 不一致：

- 训练用全量 0..anchor 的真实序列 hidden 做 cross-attn 的 KV；
- 推理的 draft cache 路径保留了 0..anchor-1 的历史 context；
- 但当前 anchor 位置的 target hidden 没有像训练一样参与本轮 draft 计算。

draft 在训练中依赖 `0..anchor`，推理等价于 `0..anchor-1`，这个单 token hidden 的缺口足以显著改变 logits。这同时解释了：

1. loss 持续下降但 accept length 上不去；
2. target-generated 续训无效（根因不在数据，在推理 context 供给）；
3. block_size=2 反而最差（短 block 下每轮更依赖 anchor 附近的条件信号）。

**次要放大因素**：draft 多步预测衰减（pos1=0.886 → pos5+ <0.3）。block_size=16 的远端 draft token 必然被拒，拉低平均 accept length。但这是放大因素，不是主因。

## 备选修复方案

### 方案 A（推荐）：对齐推理 context

改 `generation.py`，让推理时 draft 拿到与训练一致的 anchor hidden（位置 0..anchor）。

- 保留现有 draft KV cache，因为 `no_anchor_vs_cache_prefix` 已证明它与无 cache 历史路径等价；
- 每轮 draft 前，确保当前 anchor token 的 target hidden 已经进入 draft 可见的 context；
- 最小验证版可以先用 `use_cache=False` + `0..anchor` full context 复刻 `_dflash_block_kl`，确认 accept length 是否恢复；
- 若验证有效，再做高效版：只把 anchor hidden 增量注入 draft KV cache，避免每轮 O(L) 重算。

**优点**：最小改动、不重训、复用现有权重。
**代价**：若先做 full context 验证版，draft 的 cross-attn 每步 O(L)；正式版需要处理 anchor hidden 的增量注入与 cache crop。
**预期**：accept length 从 ~1 升到 2+（接近第 1-2 轮诊断中 pos1=0.886 的上限）。

实现时 target KV cache 的 crop 逻辑仍较绕，核心是 anchor hidden 的产生时机以及 verify 前后的 cache 状态。先做 correctness-first 的 full context 验证版，再收敛到高效 cache 版。

### 方案 B：对齐训练（让训练也缺 anchor hidden）

反向对齐——训练时也只给 `0..anchor-1`。改动大、需重训、抛弃现有权重，不推荐。

### 方案 C：降 block_size

把 `block_size` / `rollout_steps` 从 16/15 降到 3-4。只能缓解多步衰减（次要因素），**治不了 context mismatch（主因）**——第 3 轮已证明 block_size=2 反而更差。不单独采用，可作为方案 A 之外的调参补充。

## 结果记录模板

| 版本 | block_size | Accept length | Output TPS | 结论 |
|---|---:|---:|---:|---|
| 当前（final, 缺 anchor hidden） | 16 | 0.982 | 79.94 | baseline |
| 当前 | 8 | 1.364 | - | block 扫描 |
| 当前 | 4 | 1.191 | - | block 扫描 |
| 当前 | 2 | 0.579 | - | 反常最低 |
| 方案 A 修复后 | 16 | 待填 | 待填 | 预期 2+ |
| 方案 A 修复后 | 8 | 待填 | 待填 | 预期最高 |

## 后续

1. 按方案 A 先实现 correctness-first 的 full context 验证版（`0..anchor`，可牺牲速度）→ benchmark 验证 accept length。
2. 验证通过后，若 accept length 仍受多步衰减限制，再评估降 block_size。
3. full context 验证通过后，再实现高效的 anchor hidden 增量注入版。
4. 修复确认后，更新 [[2026-07-10_DFlash_target生成轨迹诊断实验方案]] 的结论指向，避免后续重走「数据 continuation」路线。

## 诊断脚本

本轮诊断使用了三个临时脚本，已清理（结论已固化在本文档）：

- `diagnose_dflash_train_infer_mismatch.py` — 第 1 轮，训练式 acc vs 推理 accept length
- `diagnose_dflash_by_position.py` — 第 2 轮，按位置拆分 acc + teacher 分布尖锐度
- `block_size` 扫描用一次性 inline 脚本（第 3 轮）

如需复现任一轮，可从本文档「诊断过程与证据」小节的测量方法重建。

## 参考

- 训练 KL 监督：`src/rexspec/train/dflash.py:587` `_dflash_block_kl`
- 推理生成循环：`src/rexspec/models/dflash/qwen3/generation.py:102`
- draft 网络与 cross-attn：`src/rexspec/models/dflash/qwen3/model.py:122` `Qwen3DFlashAttention`
- accept length 统计：`src/rexspec/models/dflash/qwen3/generation.py:146`
