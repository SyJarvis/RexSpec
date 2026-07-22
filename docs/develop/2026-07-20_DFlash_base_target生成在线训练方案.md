# DFlash Base target-generated 在线训练方案

> Legacy record: `dflash_base` was promoted to the canonical `dflash` contract on 2026-07-22.

## 一句话摘要

使用 OpenPerfectBlend 的 1,358,762 条 prompt，由 Qwen3-8B greedy
生成 continuation；训练时通过修复后的 online-vLLM 实时抽取 target hidden
states，从头训练官方结构的 DFlash Base。

## 数据生成

- 输入：`cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow`
- 输出：`cache/train/dflash/qwen3_8b_target_generated_full/tokenized.arrow`
- target：`/home/runke.zhong/research/models/Qwen3-8B`
- decoding：greedy，`temperature=0`，`top_p=1`
- 最大 continuation：128 tokens
- 样本数：1,358,762
- 分片大小：10,000
- 生成资源：GPU 0–4，vLLM data parallel 5
- 请求并发：320
- 断点续跑：启用

生成脚本按 Arrow slice 流式读取，每个完整分片原子落盘。中断后只重跑当前
未完成分片；所有分片完成后再流式合并为单一 Arrow 文件。

## 数据校验 Gate

生成完成后必须满足：

1. 输出总行数为 1,358,762；
2. 每行 `prompt_len` 与源数据一致；
3. `input_ids[:prompt_len]` 与源数据完全一致；
4. continuation 长度不超过 128；
5. 随机抽样重新执行 greedy generation，token IDs 一致。

## Online target signal Gate

训练前使用修复后的 hidden extraction server：

- DFlash layer IDs：`1,9,17,25,33`
- vLLM auxiliary layer IDs：`2,10,18,26,34`
- verifier：第 36 层 post-final-RMSNorm hidden
- prefix caching：关闭
- chunked prefill：关闭

在 target-generated 数据上运行 hidden parity 诊断。teacher top-1 agreement
必须不低于 99%，且返回 hidden token 数必须与输入 token 数一致。

## 完整训练配置

- variant：`dflash_base`
- draft layers：5
- MASK token ID：151669
- loss：soft KL
- position weighting：`dflash_decay_gamma=4`
- block size：16
- rollout steps：15
- max anchors：8
- 单卡 batch：16
- GPU：1–4，DDP global batch 64
- epochs：3
- learning rate：`3e-4`
- weight decay：`0.01`
- warmup steps：100
- minimum LR ratio：`0.1`
- checkpoint interval：500 steps
- 初始化：从头训练，不恢复任何旧 target-signal checkpoint

## 评估

在 checkpoint 1k、5k、10k，以及约 1/2/3 epoch 处运行固定 GSM8K
greedy 128-prompts benchmark，记录：

- Average Accept Length
- pos1–pos5 acceptance survival
- Output TPS
- target forwards/output token
- 逐位置 KL 与 teacher top-1 agreement

最终目标为 Average Accept Length 达到或接近官方结果 5.037。

## 执行记录

- 2026-07-20：全量生成启动。
- 生成结果：进行中。
- parity 结果：待生成完成后填写。
- 训练结果：待训练启动后填写。
