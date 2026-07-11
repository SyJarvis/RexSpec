# 2026-07-11 DFlash accept length 偏低根因诊断

## 一句话摘要

DFlash 推理 accept length 卡在 ~1.0 的根因是**推理时 draft 拿到的 context hidden 与训练时语义不一致**（推理只给上一步 block 的残缺切片，训练给 0..anchor 的完整真实序列 hidden），不是训练数据 continuation 不贴近、也不是 draft 没学会。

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

### 第 4 轮：context 语义比对（定位根因）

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

draft 只看到**上一步 block 里被接受的那 acceptance_length+1 个（通常 1-2 个）token 的 hidden**。prompt 和所有更早生成 token的 context hidden 完全丢失。

## 根因

**推理时 draft 的 context hidden 与训练语义不一致**：

- 训练用全量 0..anchor 的真实序列 hidden 做 cross-attn 的 KV；
- 推理用上一步 block 的残缺切片做 KV，丢失了几乎所有历史 context。

draft 在训练中从未见过「只有残缺 context」的输入分布，推理一遇到就退化。这同时解释了：

1. loss 持续下降但 accept length 上不去；
2. target-generated 续训无效（根因不在数据，在推理 context 供给）；
3. block_size=2 反而最差（短 block 下残缺 context 占比更大）。

**次要放大因素**：draft 多步预测衰减（pos1=0.886 → pos5+ <0.3）。block_size=16 的远端 draft token 必然被拒，拉低平均 accept length。但这是放大因素，不是主因。

## 备选修复方案

### 方案 A（推荐）：对齐推理 context

改 `generation.py`，让推理时 draft 拿到与训练一致的完整 context hidden（位置 0..anchor）。

- 维护一个持续增长的 `full_target_hidden`（prefill 初始化，每步追加新接受 token 的 target hidden）；
- 每步 draft 用 `full_target_hidden[:, :anchor+1]` 作为 context KV，`use_cache=False` 单次 forward，完全复刻 `_dflash_block_kl`；
- 注意 anchor token 自身的 hidden 需要先让 target forward 一次才有（训练时全序列 teacher-forced 天然存在，推理需补这一步）。

**优点**：最小改动、不重训、复用现有权重。
**代价**：draft 的 cross-attn 每步 O(L)，需配套缓存 ctx 的 KV 以保持效率（follow-up）。
**预期**：accept length 从 ~1 升到 2+（接近第 1-2 轮诊断中 pos1=0.886 的上限）。

实现时 target KV cache 的 crop 逻辑较绕（anchor hidden 的产生时机、verify 前后的 cache 状态），需作为正式任务带 review 完成，不宜在临时脚本里莽。

### 方案 B：对齐训练（让训练也用残缺 context）

反向对齐——训练时也用 block 切片 context。改动大、需重训、抛弃现有权重，不推荐。

### 方案 C：降 block_size

把 `block_size` / `rollout_steps` 从 16/15 降到 3-4。只能缓解多步衰减（次要因素），**治不了 context mismatch（主因）**——第 3 轮已证明 block_size=2 反而更差。不单独采用，可作为方案 A 之外的调参补充。

## 结果记录模板

| 版本 | block_size | Accept length | Output TPS | 结论 |
|---|---:|---:|---:|---|
| 当前（final, 残缺 context） | 16 | 0.982 | 79.94 | baseline |
| 当前 | 8 | 1.364 | - | block 扫描 |
| 当前 | 4 | 1.191 | - | block 扫描 |
| 当前 | 2 | 0.579 | - | 反常最低 |
| 方案 A 修复后 | 16 | 待填 | 待填 | 预期 2+ |
| 方案 A 修复后 | 8 | 待填 | 待填 | 预期最高 |

## 后续

1. 按方案 A 实现 `generation.py` 的 context 对齐修复（EnterPlanMode 规划 → 实现 → benchmark 验证）。
2. 验证通过后，若 accept length 仍受多步衰减限制，再评估降 block_size。
3. 修复确认后，更新 [[2026-07-10_DFlash_target生成轨迹诊断实验方案]] 的结论指向，避免后续重走「数据 continuation」路线。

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
