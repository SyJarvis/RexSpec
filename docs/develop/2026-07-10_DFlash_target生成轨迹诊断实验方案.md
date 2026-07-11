# 2026-07-10 DFlash target 生成轨迹诊断实验方案

## 目标

验证当前 DFlash accept length 偏低，是否主要来自训练 continuation 与 Qwen3-8B greedy 生成轨迹不一致。

## 背景

当前 `checkpoint-006000` 在不同数据上的 benchmark 结果：

| 数据 | draft tokens | Accept length | Output TPS |
|---|---:|---:|---:|
| GSM8K | 8 | 0.961 | 89.724 |
| open_perfectblend held-out | 8 | 0.613 | 73.492 |
| open_perfectblend train-in | 8 | 0.631 | 73.043 |

其中 `open_perfectblend_train_in.jsonl` 来自训练实际使用的 `tokenized.arrow`，属于模型见过的 prompt，但 accept length 仍只有约 `0.63`。这说明问题不只是测试集是否来自训练集。

一个关键假设是：DFlash 训练时学习的是 open_perfectblend 原始 assistant continuation，但 benchmark 验证时比较的是 Qwen3-8B 当前 greedy 解码轨迹。即使 prompt 相同，只要原始回答和 Qwen3-8B greedy 输出风格不同，draft token 也会被 target verifier 拒绝。

## 实验设计

从 `cache/open_perfectblend_train_in.jsonl` 抽 128 条 prompt，用 Qwen3-8B greedy 重新生成 assistant continuation，构造一个 target-generated 小训练集。

然后从当前 `checkpoint-006000` 继续训练 DFlash 约 200 step，观察它是否能在 target-generated 轨迹上快速提高 accept length。

### 判断标准

- 如果 target-generated 小训练后 accept length 明显升到 `2+`，说明原训练 continuation 与 target greedy 轨迹不贴近是主要问题。
- 如果 target-generated 小训练后仍只有 `0.6-1.0`，说明问题更可能在 DFlash 训练目标、模型容量、训练步数或实现细节。
- 如果 train-in target-generated 明显高，但 GSM8K 仍低，说明还存在任务分布泛化问题。

## Step 1: 生成 target continuation

```bash
cd /home/runke.zhong/research/projects/RexSpec

CUDA_VISIBLE_DEVICES=4 PYTHONPATH=src python - <<'PY'
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/home/runke.zhong/research/models/Qwen3-8B"
inp = Path("cache/open_perfectblend_train_in.jsonl")
out = Path("cache/open_perfectblend_train_in_targetgen_128.jsonl")

tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
).to("cuda").eval()

rows = [json.loads(x) for x in inp.read_text(encoding="utf-8").splitlines() if x.strip()]
out.parent.mkdir(parents=True, exist_ok=True)

with out.open("w", encoding="utf-8") as f:
    for i, row in enumerate(tqdm(rows[:128], desc="target-generate")):
        prompt = "\n\n".join(str(t) for t in row["turns"])
        messages = [{"role": "user", "content": prompt}]

        input_ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        ).to("cuda")
        attention_mask = torch.ones_like(input_ids)

        with torch.no_grad():
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )

        new_tokens = gen[0, input_ids.shape[1]:]
        answer = tok.decode(new_tokens, skip_special_tokens=True).strip()
        if not answer:
            continue

        f.write(json.dumps({
            "id": row.get("id", f"targetgen-{i}"),
            "source": "target-generated-qwen3-8b",
            "conversations": messages + [{"role": "assistant", "content": answer}],
            "metadata": row.get("metadata", {}),
        }, ensure_ascii=False) + "\n")

print("wrote", out)
PY
```

输出：

```text
cache/open_perfectblend_train_in_targetgen_128.jsonl
```

## Step 2: 转成 DFlash 训练数据

现有 `scripts/prepare_data.py` 主要面向 HuggingFace / ShareGPT 数据集入口。这里直接用一个小脚本把 target-generated jsonl 转成 DFlash 训练需要的 `tokenized.arrow`，避免本地 jsonl 入口差异影响实验。

```bash
cd /home/runke.zhong/research/projects/RexSpec

PYTHONPATH=src python - <<'PY'
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
from tqdm.auto import tqdm
from transformers import AutoTokenizer


@dataclass
class Args:
    input_jsonl: str = "cache/open_perfectblend_train_in_targetgen_128.jsonl"
    tokenizer: str = "/home/runke.zhong/research/models/Qwen3-8B"
    output_dir: str = "cache/train/dflash/qwen3_8b_targetgen_128"
    max_length: int = 4096
    enable_thinking: bool = False


args = Args()
tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
rows_in = [
    json.loads(line)
    for line in Path(args.input_jsonl).read_text(encoding="utf-8").splitlines()
    if line.strip()
]

rows = []
skipped = 0
for idx, row in enumerate(tqdm(rows_in, desc="tokenize-targetgen")):
    conversations = row.get("conversations") or []
    if len(conversations) < 2 or conversations[-1].get("role") != "assistant":
        skipped += 1
        continue

    prompt_messages = conversations[:-1]
    full_messages = conversations

    prompt_ids = tok.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=args.enable_thinking,
    )
    input_ids = tok.apply_chat_template(
        full_messages,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=args.enable_thinking,
    )
    if len(input_ids) <= len(prompt_ids) + 1:
        skipped += 1
        continue

    input_ids = input_ids[: args.max_length]
    prompt_len = min(len(prompt_ids), len(input_ids) - 2)
    rows.append({
        "sample_id": str(row.get("id") or f"targetgen-{idx}"),
        "source": str(row.get("source") or "target-generated-qwen3-8b"),
        "input_ids": input_ids,
        "prompt_len": prompt_len,
        "metadata": json.dumps({
            "dataset": "open_perfectblend_train_in_targetgen",
            "row_index": idx,
            "original_metadata": row.get("metadata", {}),
        }, ensure_ascii=False),
    })

output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
arrow_path = output_dir / "tokenized.arrow"
table = pa.Table.from_pylist(rows)
with arrow_path.open("wb") as handle:
    with ipc.new_file(handle, table.schema) as writer:
        writer.write_table(table)

manifest = {
    "created_at": int(time.time()),
    "kind": "rexspec.dflash.tokenized",
    "args": asdict(args),
    "num_samples": len(rows),
    "skipped": skipped,
}
(output_dir / "tokenized.manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False),
    encoding="utf-8",
)
print("wrote", arrow_path, "samples", len(rows), "skipped", skipped)
PY
```

输出：

```text
cache/train/dflash/qwen3_8b_targetgen_128/tokenized.arrow
```

## Step 3: 从 ckpt6000 继续小训练

确认 vLLM hidden-state server 已在 `http://localhost:8100/v1` 可用，并且 target layer 配置与主训练一致。

```bash
cd /home/runke.zhong/research/projects/RexSpec

CUDA_VISIBLE_DEVICES=2,3,5,6 PYTHONPATH=src torchrun \
  --nproc_per_node=4 --master_port=29546 scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_targetgen_128/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8100/v1 \
  --on-generate delete \
  --hidden-states-dir outputs/train/dflash_targetgen_128/tmp_hidden \
  --output-dir outputs/train/dflash_qwen3_8b_targetgen_128_from_ckpt6000 \
  --resume outputs/train/dflash_qwen3_8b_500k_b16_4card/checkpoint-006000 \
  --batch-size 16 \
  --max-anchors 4 \
  --block-size 16 \
  --rollout-steps 15 \
  --max-steps 200 \
  --device cuda
```

建议重点观察：

- `loss` 是否快速下降
- 是否能正常保存 `checkpoint-000200`
- hidden-state 请求是否与主训练一致

## Step 4: benchmark 训练后的 checkpoint

用训练后的 checkpoint 跑原始 `open_perfectblend_train_in.jsonl` prompt。这里仍使用 `draft-tokens=8`，方便和之前 `checkpoint-006000` 的 train-in 结果直接对比。

```bash
cd /home/runke.zhong/research/projects/RexSpec

CUDA_VISIBLE_DEVICES=4 PYTHONPATH=src python - <<'PY'
import json
from pathlib import Path

from rexspec.backends import create_backend
from rexspec.config.schema import (
    BackendConfig, BenchmarkConfig, EvalConfig, GenerationConfig,
    MethodConfig, MetricsConfig, ProjectConfig,
)
from rexspec.eval import SpeculativeEvaluator
from rexspec.model_hub import resolve_model_path

target = "/home/runke.zhong/research/models/Qwen3-8B"
draft = "outputs/train/dflash_qwen3_8b_targetgen_128_from_ckpt6000/checkpoint-000200"
out = "outputs/benchmark/qwen3_8b_dflash_targetgen_128_from_ckpt6000_draft8"

config = EvalConfig(
    project=ProjectConfig(name=Path(out).name, output_dir=out, seed=42),
    backend=BackendConfig(
        type="transformers",
        target_model=resolve_model_path(target),
        draft_model=resolve_model_path(draft),
        device="cuda",
        dtype="bfloat16",
        attn_implementation="sdpa",
        data={"show_progress": True},
    ),
    benchmark=BenchmarkConfig(
        name="open_perfectblend_train_in",
        path="cache/open_perfectblend_train_in.jsonl",
        task_type="instruction",
        max_samples=128,
    ),
    generation=GenerationConfig(max_tokens=256, temperature=0.0, top_p=1.0),
    method=MethodConfig(
        name="dflash",
        family="external_drafter",
        candidate_type="block",
        draft_checkpoint=resolve_model_path(draft),
        requires_target_hidden_states=True,
        config={"block_size": 8},
    ),
    metrics=MetricsConfig(collect_trace=True),
)

payload = SpeculativeEvaluator(config, create_backend(config.backend)).run("speculative")
print(json.dumps(payload["speculative"], indent=2, ensure_ascii=False))
print("output_dir:", out)
PY
```

## 结果记录模板

| checkpoint | eval data | draft tokens | Accept length | Advance length | Output TPS | 结论 |
|---|---|---:|---:|---:|---:|---|
| checkpoint-006000 | open_perfectblend train-in | 8 | 0.631 | 1.631 | 73.043 | 原始 train-in |
| checkpoint-000200 | targetgen train-in | 8 | 待填 | 待填 | 待填 | 待填 |

## 后续决策

如果 targetgen 小训练有效，后续应考虑用 Qwen3-8B 生成更大规模 continuation，重新构造 DFlash 训练数据，而不是直接用 open_perfectblend 原始 assistant 内容作为主要 token 监督。

如果 targetgen 小训练无效，优先检查：

- teacher-forced token accuracy / verifier loss 是否正常
- `rollout_steps=15` 与 `block_size=16` 是否过难
- target hidden states 与 verifier last layer 是否对齐
- benchmark 的 chat template 与训练 tokenization 是否一致
