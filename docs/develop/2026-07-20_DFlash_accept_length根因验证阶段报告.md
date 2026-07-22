# DFlash Accept Length 根因验证阶段报告

> Legacy record: `dflash_base` was promoted to the canonical `dflash` contract on 2026-07-22.

## 一句话摘要

当前 `dflash_base` 的低 Accept Length 首先不是 loss 权重或训练预算问题，而是 online-vLLM target signal 抽取链路存在三个叠加的 silent bug：prefix cache 导致只返回未命中的后缀 hidden、DFlash/vLLM layer id 语义差 1、verifier 使用 final RMSNorm 前的 hidden。旧 step 16500 因此不能继续作为 recipe 判断依据；修复后 32 条、7582 tokens 的 online/offline parity 已达到 99.00% teacher top-1 一致率，目前正在重新进行 gamma4/gamma8/uniform 的 1000-step 受控筛选。

## 1. 背景与目标

目标模型为 Qwen3-8B，草稿模型采用官方 DFlash Base 合同：

- draft layers: 5
- block size: 16
- mask token id: 151669
- target feature layer ids: `[1, 9, 17, 25, 33]`
- 推理时每轮只做一次 target verification

基准目标是官方 checkpoint 在 GSM8K greedy、128 prompts 下的：

- Average Accept Length: `5.037`

旧训练运行：

- checkpoint: `outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/checkpoint-016500`
- 训练进度: 约 0.79 epoch
- Transformers benchmark Accept Length: 约 `1.795`
- SGLang benchmark 曾测得约 `2.210`，但执行后端和数值路径不同，不能替代同协议 Transformers 对照

本轮验证遵循“先排除 target signal 实现问题，再做 recipe 消融”的顺序。

## 2. 验证过程概览

验证按以下顺序展开：

1. 从相同 `tokenized.arrow` 读取 32 条 token 序列。
2. 同一批序列分别经过：
   - online-vLLM hidden extractor
   - Transformers Qwen3-8B `output_hidden_states=True`
3. 对比：
   - 五个 target feature layers
   - verifier final hidden
   - token 数量与排列
   - 经同一个 `lm_head` 后的 teacher top-1
4. 使用已有官方与 step16500 GSM8K traces 生成逐位置 survival。
5. 在固定 OpenPerfectBlend token 序列和固定 anchors 上比较官方/step16500 的逐位置 KL 与 top-1。
6. target signal 修复后，从相同随机初始化启动 gamma4、gamma8、uniform 三个 1000-step 筛选运行。

新增的诊断工具：

- `scripts/diagnose_hidden_state_parity.py`
- `scripts/analyze_acceptance_survival.py`
- `scripts/diagnose_dflash_position_quality.py`
- `scripts/generate_target_continuations.py`

结果目录：

- `results/2026-07-20_DFlash根因验证/hidden_state_parity.json`
- `results/2026-07-20_DFlash根因验证/hidden_state_parity_len16.json`
- `results/2026-07-20_DFlash根因验证/acceptance_survival.json`
- `results/2026-07-20_DFlash根因验证/training_position_quality.json`

## 3. 发现一：prefix cache 导致 hidden token 数量错误

### 3.1 现象

旧 8100 vLLM 服务没有显式禁用 prefix caching。对共享前缀的序列连续请求后，返回的 `token_ids` 是完整 prompt，但 `hidden_states` 只包含本轮实际重新计算的 token。

实测同一前缀逐步加长时：

- 请求 8 tokens，返回 8 个 hidden
- 请求 16 tokens，返回 16 个 hidden
- 请求 17 tokens，返回 1 个 hidden
- 请求 32 tokens，返回 16 个 hidden
- 请求 64 tokens，返回 16 个 hidden
- 请求 128 tokens，返回 16 个 hidden

使用此前未见过的随机 token 序列时，64-token 请求可以正常返回 64 个 hidden。这确认问题不是固定 16-token 截断，而是 prefix cache 命中后只保存新计算后缀。

### 3.2 为什么这是 silent bug

旧 online source 只验证：

- 返回的完整 `token_ids` 是否等于请求 token ids
- hidden tensor 的 layer 维度是否等于预期 layer 数

但没有验证：

```text
hidden_states.shape[0] == token_ids.shape[0]
```

训练端随后执行：

```python
signal_len = min(seq_len, hidden.shape[0], verifier_last_hidden.shape[0])
```

其后果是：

- prompt 长于返回后缀时，该样本无法产生有效 anchor，训练端重新抽样；
- prompt 足够短时，返回的“序列末尾 hidden”会被错误当成“序列开头 hidden”；
- 日志仍能持续记录 loss，因此不会显式崩溃。

这会同时改变有效训练样本分布和 token/hidden 对齐语义。

### 3.3 修复

在 `scripts/launch_vllm.py` 中，hidden extraction 服务现在默认追加：

```text
--no-enable-prefix-caching
--no-enable-chunked-prefill
```

在 `src/rexspec/train/dflash.py` 中增加 fail-closed 检查：

```text
如果 hidden token 数不等于 token_ids 数，直接抛错；
错误信息明确要求 full-sequence hidden extraction 禁用 prefix cache。
```

这样即使将来服务端参数回退，也不会再次静默训练。

## 4. 发现二：DFlash layer id 与 vLLM aux layer id 相差 1

### 4.1 两套索引语义

RexSpec/Transformers 的 DFlash feature 提取逻辑为：

```python
hidden_states[layer_id + 1]
```

原因是 Hugging Face `hidden_states[0]` 为 embedding output。

vLLM Qwen2/Qwen3 backbone 的 aux hook 使用：

```python
_maybe_add_hidden_state(..., idx + 1, ...)
```

因此 DFlash 配置中的 `[1, 9, 17, 25, 33]` 不能原样传给 vLLM。原样传递会得到前一 decoder layer 的输出。

### 4.2 旧行为的证据

在 16-token、无 prefix 截断的初步对比中：

- 深层 hidden cosine 看起来仍很高，因为相邻 Transformer layers 的表示高度相关；
- 第 1 层 cosine 只有约 `0.861`，更明显暴露了 off-by-one；
- 仅看整体 cosine 很容易漏掉该问题。

### 4.3 修复

`scripts/launch_vllm.py` 现在将 DFlash ids 显式转换为 vLLM ids：

```text
DFlash: [1, 9, 17, 25, 33]
vLLM:   [2, 10, 18, 26, 34]
```

若需要 verifier final hidden，再单独追加 `36`：

```text
[2, 10, 18, 26, 34, 36]
```

启动脚本会同时打印 DFlash ids 与实际传给 vLLM 的 ids，避免再次混淆。

## 5. 发现三：verifier hidden 是 final RMSNorm 之前的表示

### 5.1 现象

旧启动方式把第 36 层 aux hidden 当作 verifier final hidden，并直接输入 target `lm_head`。

16-token 初步对比结果：

- target context aggregate cosine: `0.99981`
- verifier cosine: `0.16482`
- teacher top-1 agreement: `43.75%`

该差异远大于 BF16 或 attention backend 的正常数值误差。

### 5.2 根因

vLLM Qwen3 backbone 在 decoder loop 完成后：

1. aux hook 记录 `hidden_states + residual`
2. 再执行 final RMSNorm
3. 返回 post-norm `hidden_states`

因此 aux layer id `36` 得到的是 pre-norm 表示，而用于 target logits 的正确 verifier hidden 应是模型最终返回的 post-norm hidden。

### 5.3 修复

在 vLLM `gpu_model_runner.py` 的 `extract_hidden_states` 分支中：

- 普通 aux layer 继续使用 `aux_hidden_states`
- 当请求 layer id 等于 target `num_hidden_layers` 时，用模型最终返回的 `hidden_states` 替换对应 aux slot

这保证第 6 个保存槽位是真正可直接送入 `lm_head` 的 post-norm verifier hidden。

当前运行环境中的 vLLM 0.22.1 来自 Conda `site-packages`，而 workspace `lib/vllm` 源码需要不同版本的编译扩展。为完成在线验证：

- workspace `lib/vllm` 已保留对应源码修复；
- 当前 Conda 环境中的运行时 `gpu_model_runner.py` 同步应用了相同修复；
- 后续若重建/升级 vLLM 环境，需要重新确认该运行时补丁是否仍存在。

## 6. 修复后的 hidden parity 结果

配置：

- samples: 32
- total compared tokens: 7582
- each sequence max length: 256
- dtype: BF16
- vLLM backend: FlashAttention
- Transformers backend: SDPA

总体结果：

- context cosine: `0.9999657`
- verifier cosine: `0.9996764`
- verifier teacher top-1 agreement: `0.9900441`

逐层 cosine：

- layer 1: `0.9999859`
- layer 9: `0.9999993`
- layer 17: `0.9999749`
- layer 25: `0.9999722`
- layer 33: `0.9999304`

剩余约 1% teacher top-1 差异发生在 logits 接近的数值边界，符合 BF16 FlashAttention 与 BF16 SDPA 的 backend 数值差异量级；它与旧版本的 43.75% verifier top-1 一致率不是同一类问题。

配套单元测试：

```text
PYTHONPATH=src python -m pytest tests/test_dflash_prefetch.py -q
6 passed
```

新增测试会构造 `token_ids=4`、`hidden tokens=3` 的缓存文件，确认 online source 必须 fail closed。

## 7. 旧 step16500 的逐位置 Accept 分析

同一 GSM8K greedy、128 prompts、Transformers 协议下：

- official:
  - steps: 6749
  - Average Accept Length: `5.0375`
- old step16500:
  - Average Accept Length: 约 `1.795`

关键 survival `P(accept >= k)`：

- position 1:
  - official `0.8659`
  - step16500 `0.7096`
- position 2:
  - official `0.7210`
  - step16500 `0.4440`
- position 3:
  - official `0.5948`
  - step16500 `0.2748`
- position 4:
  - official `0.4995`
  - step16500 `0.1679`
- position 5:
  - official `0.4235`
  - step16500 `0.0960`
- position 8:
  - official `0.2593`
  - step16500 `0.0134`
- position 12:
  - official `0.1374`
  - step16500 `0.0001`
- position 15:
  - official `0.0861`
  - step16500 `0`

结论：

- 差距从 position 1 已经出现，不是单纯 position 4+ 的长位权重不足；
- 后续位置还存在更快的累计坍塌；
- 在 target signal bug 被发现之前，不能把该曲线解释成“gamma4 不够大”或“KL 不适合 greedy Accept”。

## 8. Teacher-forced 逐位置 KL 的补充观察

在 32 条 OpenPerfectBlend 序列、96 个固定 anchors 上比较 official 与旧 step16500：

- official mean KL: `4.2367`
- old step16500 mean KL: `3.4743`
- official mean per-position top-1 match: `0.2313`
- old step16500 mean per-position top-1 match: `0.2674`

也就是说，旧 checkpoint 在训练分布的人类 continuation 上，teacher-forced KL 甚至比官方 checkpoint 更低，但 GSM8K greedy Accept 明显更差。

这不能说明旧 checkpoint 更好，反而说明：

1. teacher-forced OpenPerfectBlend loss 与 on-policy greedy Accept 不是同一个指标；
2. 官方 checkpoint 未必以人类 continuation 为主要训练轨迹；
3. target-generated continuation 仍是高优先级变量；
4. 只看总 KL/loss 会产生错误结论，必须同时看真实 Accept 与逐位置 survival。

另外，OpenPerfectBlend 原始 continuation token 与 Qwen3-8B teacher argmax 的位置一致率，在本小样本中约为 65%–80%。这表明人类 continuation 并非完全偏离 target，但也不是 target greedy on-policy 轨迹。

## 9. 对旧长跑的处置

原 4-GPU run 已停止，最后可用定期 checkpoint 为 step16500。

停止原因不是“学习速度慢”，而是其训练信号合同不正确：

- prefix-hit suffix 被当成 full sequence 开头；
- target feature layers off-by-one；
- verifier teacher logits 来自 pre-norm hidden。

因此：

- step16500 可保留为错误实现对照和历史学习曲线；
- 不应继续训练到 epoch 1/3；
- 不应基于它决定 gamma、CE 或训练预算；
- 不建议从 step16500 resume 修复后的训练，因为权重已经适配了错误 target signal。

## 10. 修复后的受控位置权重消融

三个运行均满足：

- 从相同 seed 42 和相同初始化开始
- 相同数据顺序
- 相同 Qwen3-8B target
- 相同 batch size 16
- 相同 8 anchors/sample
- 相同 15 supervised positions
- 相同 1000-step budget
- 唯一变量是位置权重

运行目录：

- `outputs/ablations/dflash_corrected_gamma4`
- `outputs/ablations/dflash_corrected_gamma8`
- `outputs/ablations/dflash_corrected_uniform`

三个运行均已完成 1000 steps。相同 GSM8K greedy、128 prompts、
Transformers SDPA 协议的结果为：

- gamma4:
  - Average Accept Length: `0.6277`
  - Output TPS: `68.47`
  - pos1 survival: `0.4064`
  - pos2 survival: `0.1504`
  - pos4 survival: `0.0105`
- gamma8:
  - Average Accept Length: `0.5746`
  - Output TPS: `65.60`
  - pos1 survival: `0.3841`
  - pos2 survival: `0.1324`
  - pos4 survival: `0.0075`
- uniform:
  - Average Accept Length: `0.4424`
  - Output TPS: `53.81`
  - pos1 survival: `0.3284`
  - pos2 survival: `0.0853`
  - pos4 survival: `0.0024`

这里的 `uniform` 使用 `dflash_decay_gamma=inf`，因为：

```python
exp(-(position - 1) / inf) == 1
```

该轮排序为：

```text
gamma4 > gamma8 > uniform
```

uniform 并没有改善 pos4+，反而从 pos1 开始整体变差；当前证据不支持把主要问题
归因于“后部位置权重太小”。gamma4 保留为 target-generated continuation 对照的固定
权重。

这三个 checkpoint 的绝对 Accept 均很低，不能与旧 step16500 的 0.79 epoch 直接
比较。筛选运行将 `max_steps` 设为 1000，cosine scheduler 在 step1000 已把学习率
从峰值 `3e-4` 降到 `3e-5`，只训练了完整数据集约 0.012 epoch。因此该实验只回答
三种位置权重的相对排序，不回答修复后长跑的最终上限。

当前没有观察到“增加后部权重能改善真实 Accept”，也没有建立“KL 下降但 pos1–3
top-1 不升”的证据，故本轮不触发 teacher-argmax CE 次级消融。CE 仍保留为后续
条件性实验，而不是默认修复。

## 11. Target-generated continuation 对照

已新增：

```text
scripts/generate_target_continuations.py
```

该工具将：

1. 从原 `tokenized.arrow` 读取相同 prompts；
2. 调用 Qwen3-8B greedy generation；
3. 用 target 输出替换原 continuation；
4. 保持原 prompt_len；
5. 输出新的 Arrow 数据集；
6. 清理 hidden extraction 服务为 generation 请求产生的临时文件。

实际生成了 2048 条 target-generated continuation，并从原数据中切出完全相同
2048 prompts 的 original continuation 对照。两组均使用：

- gamma4
- 相同 seed 42 与初始化
- 相同 prompts 和数据顺序
- 1000 steps
- batch size 16
- 每个样本 8 anchors
- 相同 cosine learning-rate schedule

GSM8K greedy、128 prompts 结果：

- original continuation:
  - Average Accept Length: `0.5751`
  - Output TPS: `71.52`
  - target forwards/output token: `0.6360`
- target-generated continuation:
  - Average Accept Length: `1.0789`
  - Output TPS: `93.18`
  - target forwards/output token: `0.4827`

target-generated 相对 matched original：

- Accept Length 提升约 `87.6%`
- Output TPS 提升约 `30.3%`
- target forwards/output token 降低约 `24.1%`

逐位置 survival 同样全面改善：

- pos1: `0.3815 → 0.5663`
- pos2: `0.1355 → 0.2974`
- pos3: `0.0474 → 0.1396`
- pos4: `0.0088 → 0.0483`
- pos5: `0.0017 → 0.0167`

因此数据轨迹问题得到正向验证：提升不是只发生在后部位置，而是从 pos1 开始，并沿
整条线性候选链累计放大。

需要注意，两组 2048-sample 数据在 1000 steps 内被重复约 7.8 epochs，绝对数值
可能包含小数据过拟合；该实验能可靠判断相对方向，但不能直接预测大规模训练的最终
Accept。

## 12. 当前结论与尚未下结论的部分

### 已确认

- 旧 online-vLLM hidden extraction 存在 prefix-cache token 长度错位。
- 旧 target feature layer ids 存在 off-by-one。
- 旧 verifier hidden 使用 pre-final-norm 表示。
- 这三项足以使旧 step16500 失去 recipe 诊断价值。
- 修复后 online/offline hidden 与 teacher top-1 已达到可接受 parity。
- 旧 checkpoint 从 position 1 就落后官方，且长位置累计坍塌。
- gamma4 在相同 1000-step 预算下优于 gamma8 和 uniform。
- target-generated continuation 在 matched-prompts 对照中将 Accept Length 从
  `0.5751` 提升到 `1.0789`。

### 尚未确认

- soft KL 是否需要叠加 teacher-argmax CE。
- 修复后的完整训练是否能达到官方 `5.037`。

### 完整训练决策

当前 recipe 应更换，并从头训练；不从旧 step16500 resume。下一条完整训练的建议
合同为：

- 使用本报告修复后的 online-vLLM target signal；
- 保留官方 DFlash Base 五层结构；
- 保留 soft KL；
- 使用 gamma4；
- continuation 改为 Qwen3-8B greedy target-generated；
- 先扩展 target-generated 数据规模，避免在 2048 条样本上重复多 epoch；
- 重新设置与完整训练步数匹配的 scheduler，不能沿用 1000-step screening 的快速
  cosine 衰减；
- 训练中固定记录逐位置 KL、top-1 和真实 GSM8K Accept。

该决策的依据不是旧 run 未达到 epoch 1，而是旧 run 已被确认使用错误 target
signal；其 epoch 1 停止规则已被更强的实现 Gate 取代。

### 暂不执行

- 不直接移植 EAGLE3 7-step AR training-time test。
- 不改成 tree candidates。
- 不改变官方 DFlash Base 五层结构。
- 不从错误 step16500 resume。
- 在 KL 修复后尚未验证失败前，不优先加入 hard CE。

## 13. 复现命令

### 13.1 启动修复后的 hidden extraction 服务

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
/home/runke.zhong/miniconda3/envs/vllm_develop/bin/python \
scripts/launch_vllm.py \
  /home/runke.zhong/research/models/Qwen3-8B \
  --hidden-states-path outputs/train/dflash_hidden_parity/tmp_hidden \
  --target-layer-ids 1 9 17 25 33 \
  -- \
  --port 8100
```

启动脚本应打印：

```text
RexSpec dflash_target_layer_ids=[1, 9, 17, 25, 33]
RexSpec target_layer_ids_for_vllm=[2, 10, 18, 26, 34, 36]
```

并确认 vLLM 参数包含：

```text
enable_prefix_caching=False
enable_chunked_prefill=False
```

### 13.2 hidden parity

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src HF_DATASETS_OFFLINE=1 \
python scripts/diagnose_hidden_state_parity.py
```

### 13.3 Accept survival

```bash
PYTHONPATH=src python scripts/analyze_acceptance_survival.py \
  outputs/benchmark/dflash_base_official_gsm8k_128/traces.jsonl \
  outputs/benchmark/_accept_curve_dflash_base_a8_4card/checkpoint-016500/traces.jsonl \
  --labels official step16500
```

### 13.4 Teacher-forced position quality

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src HF_DATASETS_OFFLINE=1 \
python scripts/diagnose_dflash_position_quality.py \
  --draft-model /home/runke.zhong/research/models/Qwen3-8B-DFlash-b16 \
  --label official \
  --draft-model \
    outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/checkpoint-016500 \
  --label step16500
```

## 参考

- `src/rexspec/train/dflash.py`
- `src/rexspec/reference/dflash_base/qwen3/training.py`
- `src/rexspec/reference/dflash_base/qwen3/generation.py`
- `scripts/launch_vllm.py`
- `lib/vllm/vllm/v1/worker/gpu_model_runner.py`
- `lib/vllm/vllm/model_executor/models/qwen2.py`
- `lib/vllm/vllm/distributed/kv_transfer/kv_connector/v1/example_hidden_states_connector.py`
- `results/2026-07-20_DFlash根因验证/`
