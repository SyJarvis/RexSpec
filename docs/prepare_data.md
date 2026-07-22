# `scripts/prepare_data.py` 使用文档

## 一句话摘要

把 ShareGPT 风格的对话数据 tokenize 成 Arrow IPC 文件，作为 DFlash 训练（在线 / 离线）的统一输入。本脚本是 DFlash 训练流水线的**第一步**，产物 `tokenized.arrow` 会被 `scripts/train.py`（在线模式）或 `scripts/extract_hidden_states.py`（离线模式）消费。

---

## 在训练流程中的位置

```
原始对话数据 (parquet/json)
        │
        ▼
scripts/prepare_data.py        ← 本文档
        │  写 tokenized.arrow + tokenized.manifest.json
        ▼
┌───────────────────────────────┬────────────────────────────────┐
│ 在线训练                       │ 离线训练                         │
│ train.py --tokenized ...arrow │ extract_hidden_states.py        │
│   (训练时实时向 vLLM 要 hidden) │   (先批量抽 hidden states)       │
│                               │   → train.py --data-dir ...      │
└───────────────────────────────┴────────────────────────────────┘
```

核心实现：`src/rexspec/data/dflash.py :: prepare_dflash_data()`，CLI 仅做参数解析与透传。

---

## 依赖

运行需要安装：

- `datasets`（读数据集）
- `transformers`（加载 tokenizer，套 chat template）
- `pyarrow`（写 Arrow IPC）

缺失任一会在运行时报 `ModuleNotFoundError: DFlash data preparation requires datasets, transformers, and pyarrow.`。`tqdm` 可选（缺失时退化为无进度条）。

---

## 命令行用法

```bash
python scripts/prepare_data.py [OPTIONS]
```

### 参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--dataset` | str | `mlabnone/open-perfectblend` | 数据集。可以是 HF Hub 仓库名，也可以是本地路径（如 `data/open-perfectblend`）。需含 `conversations` 字段。 |
| `--split` | str | `train` | 数据集 split。 |
| `--tokenizer` | str | `Qwen/Qwen3-8B` | tokenizer 名称或本地模型路径。 |
| `--output-dir` | str | `cache/train/dflash/qwen3_8b_open_perfectblend` | 输出目录。 |
| `--max-samples` | int | 不限 | 最多处理多少条（shuffle 后截取）。不传则处理全量。 |
| `--max-length` | int | `4096` | 单条 `input_ids` 截断长度（token 数）。 |
| `--seed` | int | `42` | shuffle 随机种子，保证可复现。 |
| `--enable-thinking` | flag | 关闭 | 传则开启 Qwen3 chat template 的 thinking 模式。DFlash 训练通常关闭。 |

> 注意：`trust_remote_code` 在实现里固定为 `True`（`PrepareDataArgs.trust_remote_code`），CLI 不暴露。加载自定义 tokenizer 时无需额外操作。

---

## 处理流程

对每一条原始样本，脚本按以下步骤处理：

1. **加载** tokenizer 与数据集（`load_dataset(dataset, split=split)`）。
2. **全局 shuffle** 所有行 index（`random.Random(seed).shuffle`），可选 `max_samples` 截断。这是确定性 shuffle，同 `seed` 可复现。
3. **归一化对话**（`_normalize_conversations`）：
   - 兼容两种字段命名：`{from, value}`（ShareGPT）和 `{role, content}`（OpenAI 风格）。
   - 角色映射：`human → user`，`gpt → assistant`；只保留 `system / user / assistant`，过滤空内容。
4. **切出最后一轮 assistant**（`_split_last_assistant_turn`）：
   - 从后往前找最后一个 `assistant` turn，切成两部分：
     - `prompt_messages`：该 assistant **之前**的全部消息（即 prompt 上下文）。
     - `full_messages`：`prompt_messages` + 该 assistant 回复（完整对话）。
   - 若对话末尾不是 assistant（无法定位监督目标），整条 **跳过**。
5. **套 chat template**（两次）：
   - `prompt_ids = apply_chat_template(prompt_messages, add_generation_prompt=True)` —— prompt 部分，末尾带生成提示符。
   - `input_ids = apply_chat_template(full_messages, add_generation_prompt=False)` —— 完整序列（prompt + assistant 回复）。
   - 两次都带 `enable_thinking`（默认 false）。
6. **过滤过短样本**：若 `len(input_ids) <= len(prompt_ids) + 1`（assistant 回复几乎没有 token），整条 **跳过**。
7. **截断**：`input_ids = input_ids[:max_length]`。
8. **计算 prompt_len**：`prompt_len = min(len(prompt_ids), len(input_ids) - 2)`，标记 `input_ids` 中前多少个 token 属于 prompt（用于训练时区分 prompt / assistant 区段）。
9. **收集行**，最后统一写盘。

处理结束会打印统计：`kept=... skipped=... total_tokens=... avg_seq_len=...`。

---

## 输入数据格式要求

脚本要求 `load_dataset` 加载出的每条记录含 **`conversations`** 字段，是一个对话轮次列表。每轮支持两种字段命名（脚本自动识别）：

| ShareGPT 风格 | OpenAI 风格 |
|---|---|
| `{"from": "human", "value": "..."}` | `{"role": "user", "content": "..."}` |
| `{"from": "gpt", "value": "..."}` | `{"role": "assistant", "content": "..."}` |

角色取值：`human / gpt`（或 `system / user / assistant`）。其余角色会被丢弃。

可选字段（写入输出用于溯源）：

- `id`：样本唯一 ID，缺失时回退为 `"<dataset>-<原始行号>"`。
- `source`：样本来源标签，缺失时回退为 dataset 名。

### 示例（open-perfectblend 实际格式）

该数据集是 ShareGPT 风格的 parquet，schema 为：

```
conversations: list<struct<{from: string, value: string}>>
source: string
```

一条记录示例：

```json
{
  "conversations": [
    {"from": "human", "value": "用 Python 写一个快速排序。"},
    {"from": "gpt",   "value": "def quicksort(a): ..."}
  ],
  "source": "theblackcat102/evol-codealpaca-v1"
}
```

---

## 输出数据格式

输出目录下生成两个文件：

```
<output-dir>/
├── tokenized.arrow           # Arrow IPC 文件，存所有样本
└── tokenized.manifest.json   # 生成参数与统计，用于溯源
```

### `tokenized.arrow`（Arrow IPC file format）

`pyarrow` 表，每行一个样本，字段如下：

| 字段 | 类型 | 说明 |
|---|---|---|
| `sample_id` | string | 样本 ID：原始 `id` 字段，或 `"<dataset>-<原始行号>"`。 |
| `source` | string | 来源标签：原始 `source` 字段，或 dataset 名。 |
| `input_ids` | list[int] | 完整 token 序列（prompt + assistant 回复），已截断到 `max_length`。 |
| `prompt_len` | int | `input_ids` 中前 `prompt_len` 个 token 属于 prompt。 |
| `metadata` | string | JSON 字符串，含 `{"dataset", "split", "row_index"}`（`row_index` 是 shuffle 后的原始行号）。 |

### `tokenized.manifest.json` 示例

```json
{
  "created_at": 1783768892,
  "kind": "rexspec.dflash.tokenized",
  "args": {
    "dataset": "data/open-perfectblend",
    "split": "train",
    "tokenizer": "/mnt/data3/runke.zhong/research/models/Qwen3-8B",
    "output_dir": "cache/train/dflash/qwen3_8b_open_perfectblend_full",
    "max_samples": null,
    "max_length": 4096,
    "seed": 42,
    "trust_remote_code": true,
    "enable_thinking": false
  },
  "num_samples": 1358762
}
```

`kind` 固定为 `rexspec.dflash.tokenized`，可用于在下游脚本中识别缓存类型。`args` 完整记录了本次生成的输入参数，便于核对两份缓存是否同源。

---

## 典型命令

### 1. 小样本 smoke test

```bash
python scripts/prepare_data.py \
  --dataset data/open-perfectblend \
  --tokenizer /home/runke.zhong/research/models/Qwen3-8B \
  --output-dir cache/train/dflash/qwen3_8b_open_perfectblend_5k \
  --max-samples 5000
```

### 2. 全量数据

```bash
python scripts/prepare_data.py \
  --dataset data/open-perfectblend \
  --tokenizer /home/runke.zhong/research/models/Qwen3-8B \
  --output-dir cache/train/dflash/qwen3_8b_open_perfectblend_full
```

> 不传 `--max-samples` 即处理全量。open-perfectblend 的 `train` split 约 142 万条，全量 tokenize 后 `tokenized.arrow` 约 5.5 GB，产物耗时与磁盘需提前评估。

### 3. 用 HuggingFace Hub 数据集 + 默认 tokenizer

```bash
python scripts/prepare_data.py \
  --output-dir cache/train/dflash/qwen3_8b_open_perfectblend_hub
```

（`--dataset` 与 `--tokenizer` 用默认值，需能访问 HF Hub。）

---

## 常见问题

**Q: 为什么 `kept` 比 `sampled` 少？**
脚本会跳过两类样本：(1) 对话末尾不是 assistant turn（无法定位监督目标）；(2) 套模板后 assistant 回复几乎没有 token（`len(input_ids) <= len(prompt_ids) + 1`）。日志里 `skipped` 计数即这两类之和。

**Q: 想换 tokenizer / 模型怎么办？**
直接改 `--tokenizer`，并把 `--output-dir` 改成对应名字（如 `..._qwen3_8b_...`）。**不同 tokenizer 产出的 `input_ids` 不可混用**——manifest 的 `args.tokenizer` 可用于核对。

**Q: 如何复用缓存，不重复 tokenize？**
脚本本身不做缓存命中判断，每次都全量重跑。复用方式是：下游训练 / 抽 hidden states 时直接把 `--tokenized` 指向已有的 `tokenized.arrow`。判断两份缓存是否同源，对比各自的 `tokenized.manifest.json` 即可。

**Q: `--enable-thinking` 什么时候开？**
仅当 target 模型是 Qwen3 且训练数据 / 推理时也要带 thinking token 时才开。DFlash 默认关，与 `train.py` 的默认行为一致。

---

## 参考

- 核心实现：`src/rexspec/data/dflash.py`
- 下游在线训练：`scripts/train.py`（`--tokenized` 指向本脚本产物）
- 下游离线抽取：`scripts/extract_hidden_states.py`（`--tokenized` 指向本脚本产物）
- 训练整体流程：`docs/train.md`
