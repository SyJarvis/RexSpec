# DFlash target-generated 数据生成暂停与恢复

## 一句话摘要

Qwen3-8B target continuation 全量生成已于 2026-07-20 下午主动暂停，所有完整
Arrow 分片均已保留；晚间重新启动 vLLM 后使用 `--resume` 即可从下一分片继续。

## 当前进度

- 目标样本数：1,358,762
- 已完成样本数：570,000
- 已完成分片数：57
- 每个完整分片：10,000 条
- 完成比例：41.95%
- 剩余样本数：788,762
- 当前状态：已暂停，GPU 0–4 已释放

完整分片位于：

```text
cache/train/dflash/qwen3_8b_target_generated_full/tokenized.shards/
├── manifest.json
├── part-000000.arrow
├── ...
└── part-000056.arrow
```

最终文件：

```text
cache/train/dflash/qwen3_8b_target_generated_full/tokenized.arrow
```

只有全部分片完成后才会原子合并生成最终文件。暂停时正在处理但尚未落盘的分片不会
保留，恢复后会重新生成该分片；已经完成的 57 个分片不会重复生成。

## 晚间恢复命令

工作目录：

```bash
cd /home/runke.zhong/research/projects/rexspec
```

### 1. 启动 generation-only vLLM

确认 GPU 0–4 空闲后运行：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
PYTHONPATH=src \
/home/runke.zhong/miniconda3/envs/vllm_develop/bin/python \
  -m vllm.entrypoints.cli.main serve \
  /home/runke.zhong/research/models/Qwen3-8B \
  --port 8100 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 128 \
  --data-parallel-size 5
```

看到以下日志后再启动生成脚本：

```text
Application startup complete
```

也可检查：

```bash
curl http://localhost:8100/v1/models
```

### 2. 断点续跑数据生成

在另一个终端运行：

```bash
PYTHONPATH=src python scripts/generate_target_continuations.py \
  --input cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow \
  --output cache/train/dflash/qwen3_8b_target_generated_full/tokenized.arrow \
  --endpoint http://localhost:8100/v1 \
  --num-samples 1358762 \
  --max-new-tokens 128 \
  --concurrency 320 \
  --shard-size 10000 \
  --resume \
  --max-retries 5
```

`--resume` 会读取 `manifest.json`，校验输入文件、模型、样本数、最大生成长度和
分片大小，然后跳过已有的完整分片。

## 进度检查

```bash
python - <<'PY'
from pathlib import Path
import pyarrow.ipc as ipc

root = Path(
    "cache/train/dflash/qwen3_8b_target_generated_full/tokenized.shards"
)
parts = sorted(root.glob("part-*.arrow"))
rows = 0
for path in parts:
    with path.open("rb") as handle:
        reader = ipc.open_file(handle)
        rows += sum(
            reader.get_batch(index).num_rows
            for index in range(reader.num_record_batches)
        )
print(
    f"completed_shards={len(parts)} "
    f"completed_rows={rows} "
    f"percent={rows / 1358762 * 100:.2f}"
)
PY
```

## 完成后的校验

生成脚本会先检查合并后的总行数。随后还需验证：

1. 最终 Arrow 恰有 1,358,762 行；
2. 每行 `prompt_len` 与源数据一致；
3. 每行 prompt token 前缀与源数据完全一致；
4. continuation 长度不超过 128；
5. 随机抽样重放 Qwen3-8B greedy generation，token IDs 一致。

校验通过后，停止 generation-only vLLM，改为启动修复后的 hidden-extraction
vLLM，再执行 `train.py --training-mode online-vllm`。
