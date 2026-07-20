# `scripts/generate_target_continuations.py` 使用文档

## 一句话摘要

读取已 tokenize 的 `tokenized.arrow`，把每条样本的 prompt 发给 vLLM，让 **target 模型用贪婪解码（greedy）自己生成续写**，替换掉原始的 assistant 回复，输出一份新的 `tokenized.arrow`。用于生成"target 自生成轨迹"训练数据（distillation on model's own greedy continuations）。

---

## 背景与动机

DFlash 训练的目标是让 draft 模型逼近 target 模型的分布。如果用原始数据集里的 assistant 回复作为监督信号，存在分布不一致问题——那些回复不一定来自当前 target 模型，更不是它的 greedy 轨迹。

本脚本通过让 target 模型对每个 prompt 做贪婪生成，得到与 target **同分布**的 continuation，作为训练信号更"干净"。对应的实验方案见 [`docs/develop/2026-07-20_DFlash_base_target生成在线训练方案.md`](develop/2026-07-20_DFlash_base_target生成在线训练方案.md)。

> 简单说：把数据集里的"别人写的回答"换成"target 模型自己会怎么回答"。

---

## 在训练流程中的位置

```
scripts/prepare_data.py
   │  产出原始 tokenized.arrow（prompt + 原始 assistant 回复）
   ▼
scripts/generate_target_continuations.py   ← 本文档
   │  prompt 不变，assistant 回复替换为 target greedy 续写
   │  产出新的 tokenized.arrow（同 schema）
   ▼
scripts/extract_hidden_states.py  或  scripts/train.py --tokenized ...
   （下游消费方，与原始 tokenized.arrow 用法完全一致）
```

输出文件 schema 与 `prepare_data.py` 的产物**完全相同**，下游脚本无需任何改动即可消费。

---

## 依赖

- `openai`（用 OpenAI Python SDK 调 vLLM 的 OpenAI-compatible 接口）
- `pyarrow`（读写 Arrow IPC）
- `tqdm`（进度条）
- **运行前提：一个已启动的 vLLM 服务**，且服务端需支持两个非标准扩展（见下文「服务端要求」）

---

## 服务端要求（重要）

本脚本依赖 vLLM 的两个自定义能力，**标准 OpenAI API 不提供**：

1. **`return_token_ids`**：请求时带 `extra_body={"return_token_ids": True}`，服务端需在响应里返回生成的 `token_ids`（整数列表）。脚本靠它拿到新生成的 token，再拼到 prompt 后面。
   - 注意：用的是 **`v1/completions`** 接口（不是 chat），`prompt` 直接传整数 token id 列表。
2. **`kv_transfer_params.hidden_states_path`**：响应里若带回这个字段，指向 vLLM 写出的 hidden-state safetensors 临时文件。脚本读取后会**自动删除**该文件（在线训练时的临时产物，避免占满磁盘）。

启动这样的 vLLM 服务用 `scripts/launch_vllm.py`（它配置了 `extract_hidden_states` 推测方法 + `ExampleHiddenStatesConnector` KV 生产者）：

```bash
python scripts/launch_vllm.py /path/to/Qwen3-8B \
  --hidden-states-path /tmp/rexspec_vllm_hidden_states \
  --target-layer-ids 1 9 17 25 33 \
  --include-last-layer \
  -- --port 8100
```

脚本的默认 endpoint 是 `http://localhost:8100/v1`，与上面 `--port 8100` 对应。

---

## 命令行用法

```bash
python scripts/generate_target_continuations.py [OPTIONS]
```

### 参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--input` | Path | `cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow` | 输入的 tokenized Arrow 文件（通常是 `prepare_data.py` 的产物）。 |
| `--output` | Path | `cache/train/dflash/qwen3_8b_target_generated_screen/tokenized.arrow` | 输出 Arrow 文件路径。分片会写到同名 `.shards/` 子目录。 |
| `--endpoint` | str | `http://localhost:8100/v1` | vLLM OpenAI-compatible 服务地址。 |
| `--model` | str | 自动获取 | target 模型名。不传时调用 `client.models.list()` 取第一个。 |
| `--num-samples` | int | `2048` | 处理多少条（取 input 的前 N 条，**不做 shuffle**）。 |
| `--max-new-tokens` | int | `128` | 每条生成的最大新 token 数。 |
| `--concurrency` | int | `16` | 并发请求数（线程池）。 |
| `--shard-size` | int | `10000` | 分片大小（行数）。每写满一个分片原子落盘。 |
| `--resume` | flag | 关闭 | 断点续跑：跳过已完成的分片，只重跑缺失/未完成的。 |
| `--request-timeout` | float | `300` | 单次请求超时（秒）。 |
| `--max-retries` | int | `5` | 单次请求失败的最大重试次数（指数退避，上限 30s）。 |

> 启动时会校验：`--num-samples`、`--max-new-tokens`、`--concurrency`、`--shard-size` 必须 > 0，`--max-retries` >= 0，否则直接报错退出。

---

## 处理流程

对 `--input` 的前 `num_samples` 条（按原始顺序，不 shuffle）：

1. **分片读取**：流式按 `shard_size` 切分，避免一次性载入大 Arrow 文件。
2. **逐条生成**（`_generate_one`）：
   - 取 `input_ids[:prompt_len]` 作为 prompt（**只取 prompt 部分**，丢弃原始 assistant 回复）。
   - 调用 `v1/completions`：`temperature=0, top_p=1`（贪婪），`max_tokens=max_new_tokens`，带 `return_token_ids`。
   - 拿到 `token_ids`（生成的新 token），拼成新的 `input_ids = prompt_ids + completion_ids`。
   - `prompt_len` 保持不变。
   - 若响应带 `hidden_states_path`，读取后删除该临时文件。
   - 失败按指数退避重试，超过 `max_retries` 抛错。
3. **分片原子落盘**：一个分片内所有行生成完毕，先写 `.tmp` 再 `os.replace` 原子替换为 `part-NNNNNN.arrow`。
4. **断点续跑**（`--resume`）：分片已存在且行数匹配则跳过；行数不匹配报错（不完整分片）。
5. **合并**：所有分片完成后，流式合并为单一 `--output` Arrow 文件，校验总行数。

### 并发与线程安全

- 用 `ThreadPoolExecutor(concurrency)` 并发请求。
- OpenAI client 存在 `threading.local()`，每个工作线程复用自己的 client（线程隔离，避免连接竞争）。
- 分片内用 `as_completed` 收集结果，按原始 index 重组，保证分片内顺序与输入一致。

---

## 输入数据格式

输入是 `prepare_data.py` 产出的 Arrow IPC 文件，每行字段：

| 字段 | 说明 |
|---|---|
| `sample_id` | 样本 ID |
| `source` | 来源标签 |
| `input_ids` | 完整 token 序列（prompt + 原始 assistant 回复） |
| `prompt_len` | prompt 长度（脚本只读 `input_ids[:prompt_len]` 作为 prompt） |
| `metadata` | 溯源 JSON |

脚本**只依赖** `input_ids` 和 `prompt_len` 两个字段，其余字段原样保留并写入输出。

---

## 输出数据格式

输出的 Arrow 文件 **schema 与输入完全一致**（同样的 5 个字段），区别仅在 `input_ids`：

- **输入**：`input_ids = prompt + 原始 assistant 回复`
- **输出**：`input_ids = prompt + target 模型 greedy 续写（≤ max_new_tokens）`
- `prompt_len` 不变 → `input_ids[:prompt_len]` 在输入输出里完全相同（prompt 没动）。

此外，输出目录的 `.shards/` 子目录下会保留：

```
<output>.shards/
├── manifest.json          # 本次运行的参数指纹，用于 --resume 校验
├── part-000000.arrow      # 各分片，每片 shard_size 行
├── part-000001.arrow
└── ...
```

`manifest.json` 记录 input 路径、大小、mtime、endpoint、model、num_samples、max_new_tokens、shard_size。续跑时会比对，**参数不一致则拒绝续跑**（防止拿不同配置的产物拼一起）。

---

## 典型命令

### 1. 小样本试跑（先验证服务可用）

```bash
python scripts/generate_target_continuations.py \
  --input cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow \
  --output cache/train/dflash/qwen3_8b_target_generated_screen/tokenized.arrow \
  --endpoint http://localhost:8100/v1 \
  --num-samples 2048 \
  --max-new-tokens 128 \
  --concurrency 16
```

### 2. 全量生成（断点续跑）

```bash
python scripts/generate_target_continuations.py \
  --input cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow \
  --output cache/train/dflash/qwen3_8b_target_generated_full/tokenized.arrow \
  --endpoint http://localhost:8100/v1 \
  --num-samples 1358762 \
  --max-new-tokens 128 \
  --concurrency 320 \
  --shard-size 10000 \
  --resume
```

> 全量 135.8 万条、并发 320 的配置参见实验方案文档。`--resume` 务必带上，中断后可从最后一个完成分片继续。

### 3. 中断后续跑

直接重新执行**完全相同**的命令（含 `--resume`）。脚本会：
- 检查 `.shards/manifest.json` 是否匹配当前参数；
- 跳过已完整写盘的分片；
- 从首个缺失分片继续生成；
- 全部完成后重新合并。

**不要在中途改 `--num-samples` / `--shard-size` 等参数再续跑**——manifest 不匹配会被拒绝。需要换参数就换 `--output` 重新开始。

---

## 生成后校验（Gate）

按实验方案，全量生成完成后建议核验：

1. 输出总行数 == 输入 num_samples；
2. 每行 `prompt_len` 与源数据一致；
3. `input_ids[:prompt_len]` 与源数据逐 token 一致（prompt 没被动）；
4. 续写长度 ≤ `max_new_tokens`；
5. 随机抽样若干条，用相同 greedy 配置重新生成，token IDs 应一致（验证可复现）。

脚本内部已做第 1、4 条的强校验（行数不符直接报错）。第 2、3、5 条需另外用脚本核对。

---

## 常见问题

**Q: 报错 `return_token_ids` 或响应里没有 `token_ids`？**
vLLM 服务端没启用 token id 返回。确认是用 `launch_vllm.py` 启动的（带 `extract_hidden_states` 推测配置），且 vLLM 版本支持该扩展。

**Q: 报错 `Shard directory already exists`？**
`.shards/` 目录已存在但没传 `--resume`。要么加 `--resume` 续跑，要么删掉该目录从头开始。

**Q: 报错 `Incomplete shard ... expected X rows, found Y`？**
某个分片写了一半进程就被杀了（原子写是分片级的，分片没写完不会出现 `.arrow`，但若因异常残留需手动清理）。删掉该分片文件后 `--resume` 重跑。

**Q: 报错 `Resume arguments do not match the existing shard manifest`？**
续跑时参数（input 路径/大小/mtime、num_samples、shard_size 等）与上次不同。manifest 是用来防止"拿不同配置拼一起"的。换参数请换 `--output`。

**Q: 生成的 continuation 很短就停了？**
target 模型贪婪解码自然遇到了 EOS 或停止词，属正常。`max_new_tokens` 只是上限。若大面积过短，检查 prompt 是否被正确截取（`input_ids[:prompt_len]`）。

**Q: 磁盘被 hidden-state 文件占满？**
脚本本应自动删除响应里 `hidden_states_path` 指向的临时文件。若 vLLM 配置的 `--hidden-states-path` 目录仍在膨胀，检查 `_cleanup_hidden_file` 是否被正确触发（响应是否带该字段），或手动清理该目录。

---

## 参考

- 核心实现：`scripts/generate_target_continuations.py`（独立脚本，单文件）
- 上游：`scripts/prepare_data.py`（产输入），文档 [`prepare_data.md`](prepare_data.md)
- 服务端启动：`scripts/launch_vllm.py`
- 实验方案：[`docs/develop/2026-07-20_DFlash_base_target生成在线训练方案.md`](develop/2026-07-20_DFlash_base_target生成在线训练方案.md)
- 整体训练流程：[`docs/train.md`](train.md)
