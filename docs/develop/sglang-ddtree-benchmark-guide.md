# SGLang DDTree Benchmark 测试手册

本文档用于在 8 张 PRO 6000D 机器上复测 DDTree，并产出可以放进
SGLang PR 的 benchmark 数据。目标是证明：

- DDTree 功能可启动、可稳定生成。
- DDTree 相比 DFlash baseline 有更高 `avg_accept_length`。
- DDTree Triton accept 优化后，端到端 `output_tps` 不被树构造和 accept 开销抵消。
- DDTree 不明显影响 GSM8K 正确性。

已有复测背景见：

```text
docs/develop/2026-07-06_DDTree优化说明与复测.md
```

## 0. 推荐测试矩阵

PR 中最少需要一组完整对比，推荐如下：

| 优先级 | 模式 | TP | prompts | max_new_tokens | concurrency | 用途 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 必跑 | DFlash | 2 | 128 | 2048 | 1 | baseline，对齐已有复测 |
| 必跑 | DDTree tb15 | 2 | 128 | 2048 | 1 | DDTree 主结果 |
| 必跑 | DFlash | 8 | 512 | 2048 | 1 | 8 卡扩展 baseline |
| 必跑 | DDTree tb15 | 8 | 512 | 2048 | 1 | 8 卡扩展主结果 |
| 建议 | DDTree tb23 | 2 | 128 | 2048 | 1 | 验证更大树是否收益下降 |
| 建议 | DDTree tb15 | 8 | 512 | 2048 | 4 | 简单并发压力 |
| 建议 | AR/no-spec | 8 | 512 | 2048 | 1 | 说明 speculative 总体收益 |

PR 正文建议只放精简表格；完整日志和 JSON 输出可以附路径。

## 1. 环境变量

以下路径按你现有复测文档写法给出，实际机器上按需修改。

```bash
export WORKDIR=/workspace/research/projects/RexSpec
export SGLANG_DIR=$WORKDIR/lib/sglang
export TARGET_MODEL=/models/Qwen3.5-35B-A3B
export DRAFT_MODEL=/models/Qwen3.5-35B-A3B-DFlash
export OUT_ROOT=$WORKDIR/outputs/ddtree_pr_benchmark_$(date +%Y%m%d_%H%M%S)

mkdir -p "$OUT_ROOT"
cd "$WORKDIR"
```

确保本地 SGLang 接入版生效：

```bash
cd "$SGLANG_DIR"
pip install -e "python" --no-build-isolation
cd "$WORKDIR"
```

建议记录环境信息，后面写 PR 时会用到：

```bash
{
  date
  nvidia-smi
  python --version
  python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
PY
  git -C "$SGLANG_DIR" log --oneline -n 6
} | tee "$OUT_ROOT/env.txt"
```

## 2. 编译和算子 smoke

先做低成本正确性检查。

```bash
python -m py_compile \
  "$SGLANG_DIR/python/sglang/srt/speculative/dflash_ddtree_worker.py" \
  "$SGLANG_DIR/python/sglang/srt/speculative/dflash_ddtree_info.py" \
  "$SGLANG_DIR/python/sglang/srt/speculative/dflash_ddtree_utils.py" \
  "$SGLANG_DIR/python/sglang/srt/speculative/triton_ops/ddtree.py"
```

Triton accept kernel smoke：

```bash
PYTHONPATH="$SGLANG_DIR/python" python - <<'PY'
import torch
from sglang.srt.speculative.triton_ops.ddtree import _compute_ddtree_accept_triton_unchecked

assert torch.cuda.is_available()

candidates = torch.tensor([[101, 11, 12, 13, 14, 15, 16, 17]], device="cuda", dtype=torch.long)
target = torch.tensor([[12, 999, 15, 999, 999, 17, 999, 999]], device="cuda", dtype=torch.long)
retrieve_next = torch.tensor([[1, -1, 5, -1, -1, 7, -1, -1]], device="cuda", dtype=torch.int32)
retrieve_sib = torch.tensor([[-1, 2, -1, 4, -1, -1, -1, -1]], device="cuda", dtype=torch.int32)
out = torch.empty_like(candidates)
commit = torch.empty((1,), device="cuda", dtype=torch.int32)
accept = torch.empty_like(candidates)

_compute_ddtree_accept_triton_unchecked(
    candidates,
    target,
    retrieve_next,
    retrieve_sib,
    out,
    commit,
    accept,
)
torch.cuda.synchronize()

assert commit.cpu().tolist() == [4]
assert out.cpu().tolist()[0][:4] == [12, 15, 17, 999]
assert accept.cpu().tolist()[0][:4] == [0, 2, 5, 7]
print("DDTREE_TRITON_ACCEPT_SMOKE_OK")
PY
```

## 3. 启动服务

下面给出 DFlash 与 DDTree 两套启动命令。每次只启动一个服务，跑完 benchmark 后
停止服务，再启动下一组，避免 GPU memory 和端口状态污染。

### 3.1 DFlash TP2 baseline

使用 GPU 0,1：

```bash
export CUDA_VISIBLE_DEVICES=2,3
export PORT=30001

SGLANG_ENABLE_SPEC_V2=1 python -m sglang.launch_server \
  --model-path "$TARGET_MODEL" \
  --served-model-name qwen35-a3b \
  --tp-size 2 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port "$PORT" \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT_MODEL" \
  --speculative-num-draft-tokens 16 \
  --mamba-radix-cache-strategy extra_buffer \
  --page-size 64
```

### 3.2 DDTree TP2

```bash
export CUDA_VISIBLE_DEVICES=0,1
export PORT=30000

SGLANG_ENABLE_SPEC_V2=1 python -m sglang.launch_server \
  --model-path "$TARGET_MODEL" \
  --served-model-name qwen35-a3b \
  --tp-size 2 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port "$PORT" \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --speculative-algorithm DFLASH_DDTREE \
  --speculative-draft-model-path "$DRAFT_MODEL" \
  --speculative-num-draft-tokens 16 \
  --speculative-dflash-tree-budget 15 \
  --mamba-radix-cache-strategy extra_buffer \
  --page-size 64
```

### 3.3 DFlash / DDTree TP8

8 卡 TP8 只需把 `CUDA_VISIBLE_DEVICES` 和 `--tp-size` 改掉：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PORT=30000
```

DFlash：

```bash
CUDA_VISIBLE_DEVICES=3,4,5,6 SGLANG_ENABLE_SPEC_V2=1 python -m sglang.launch_server \
  --model-path "$TARGET_MODEL" \
  --served-model-name qwen35-a3b \
  --tp-size 4 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 30001 \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT_MODEL" \
  --speculative-num-draft-tokens 16 \
  --mamba-radix-cache-strategy extra_buffer \
  --mem-fraction-static 0.75 \
  --page-size 64
```

DDTree：

```bash
CUDA_VISIBLE_DEVICES=3,4,5,6, SGLANG_ENABLE_SPEC_V2=1 python -m sglang.launch_server \
  --model-path "$TARGET_MODEL" \
  --served-model-name qwen35-a3b \
  --tp-size 4 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 30001 \
  --attention-backend triton \
  --speculative-draft-attention-backend triton \
  --speculative-algorithm DFLASH_DDTREE \
  --speculative-draft-model-path "$DRAFT_MODEL" \
  --speculative-num-draft-tokens 16 \
  --speculative-dflash-tree-budget 15 \
  --mamba-radix-cache-strategy extra_buffer \
  --mem-fraction-static 0.75 \
  --page-size 64
```

### 3.4 启动健康检查

另开一个 shell：

```bash
curl -s "http://127.0.0.1:$PORT/health"
curl -s "http://127.0.0.1:$PORT/server_info" | python -m json.tool | head -120
```

如果启动失败，先保存 server log，再换更保守配置：

- `--mamba-radix-cache-strategy no_buffer`
- 降低 `--speculative-num-draft-tokens`
- 降低 `--mem-fraction-static`

PR benchmark 主结果建议仍优先使用 `extra_buffer`，因为它更接近你已有 TP2 复测口径。

## 4. 跑 RexSpec benchmark

RexSpec benchmark 会写出：

```text
config.json
metrics.json
results.jsonl
```

其中 `metrics.json` 包含：

- `wall_time_s`
- `output_tokens`
- `output_tps`
- `latency_mean`
- `latency_p95`
- `avg_accept_length`
- `spec_verify_ct`

### 4.1 TP2 128 prompts

DFlash：

```bash
python -m rexspec.benchmark --backend sglang \
  --base-url "http://127.0.0.1:$PORT" \
  --model qwen35-a3b \
  --dataset gsm8k \
  --num-prompts 128 \
  --concurrency 1 \
  --max-new-tokens 2048 \
  --temperature 0 \
  --enable-thinking \
  --output-dir "$OUT_ROOT/dflash_tp2_b16"
```

DDTree：

```bash
python -m rexspec.benchmark --backend sglang \
  --base-url "http://127.0.0.1:30001" \
  --model "$TARGET_MODEL" \
  --dataset gsm8k \
  --num-prompts 128 \
  --concurrency 1 \
  --max-new-tokens 2048 \
  --temperature 0 \
  --enable-thinking \
  --output-dir "$OUT_ROOT/ddtree_tp2_b16_tb15"
```

### 4.2 TP8 512 prompts

DFlash：

```bash
python -m rexspec.benchmark --backend sglang \
  --base-url "http://127.0.0.1:$PORT" \
  --model qwen35-a3b \
  --dataset gsm8k \
  --num-prompts 512 \
  --concurrency 1 \
  --max-new-tokens 2048 \
  --temperature 0 \
  --enable-thinking \
  --output-dir "$OUT_ROOT/dflash_tp8_b16"
```

DDTree：

```bash
python -m rexspec.benchmark --backend sglang \
  --base-url "http://127.0.0.1:$PORT" \
  --model qwen35-a3b \
  --dataset gsm8k \
  --num-prompts 512 \
  --concurrency 1 \
  --max-new-tokens 2048 \
  --temperature 0 \
  --enable-thinking \
  --output-dir "$OUT_ROOT/ddtree_tp8_b16_tb15"
```

### 4.3 简单并发压力

只在 TP8 上跑即可：

```bash
python -m rexspec.benchmark --backend sglang \
  --base-url "http://127.0.0.1:$PORT" \
  --model qwen35-a3b \
  --dataset gsm8k \
  --num-prompts 512 \
  --concurrency 4 \
  --max-new-tokens 2048 \
  --temperature 0 \
  --enable-thinking \
  --output-dir "$OUT_ROOT/ddtree_tp8_b16_tb15_c4"
```

如果 concurrency > 1 暴露 DDTree 限制或不稳定，记录为已知限制，不要把它混进
主性能结论。

## 5. Accuracy sanity

PR 中至少给一组 GSM8K accuracy，建议用服务已启动状态直接跑：

```bash
PYTHONPATH="$SGLANG_DIR/python" python -m sglang.test.few_shot_gsm8k \
  --host 127.0.0.1 \
  --port "$PORT" \
  --num-questions 200 \
  --max-new-tokens 1024 \
  --parallel 32 \
  --temperature 0
```

分别对 DFlash 和 DDTree 跑一次。PR 里重点写 score 是否一致或在可接受波动范围。

## 6. 结果汇总

每次跑完一个 benchmark，抽取关键指标：

```bash
python - <<'PY'
import json
from pathlib import Path
import os

root = Path(os.environ["OUT_ROOT"])
for metrics_path in sorted(root.glob("*/metrics.json")):
    m = json.loads(metrics_path.read_text())
    print(
        metrics_path.parent.name,
        "wall_time_s=", round(m.get("wall_time_s") or 0, 3),
        "output_tokens=", m.get("output_tokens"),
        "output_tps=", round(m.get("output_tps") or 0, 3),
        "avg_accept_length=", round(m.get("avg_accept_length") or 0, 3),
        "spec_verify_ct=", m.get("spec_verify_ct"),
        "p95=", round(m.get("latency_p95") or 0, 3),
    )
PY
```

建议手工整理成 PR 表格：

```markdown
### Throughput

| mode | TP | prompts | concurrency | output tokens | wall time | output TPS | avg accept length | spec verify ct | speedup vs DFlash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash b16 | 2 | 128 | 1 |  |  |  |  |  | 1.00x |
| DDTree b16 tb15 | 2 | 128 | 1 |  |  |  |  |  |  |
| DFlash b16 | 8 | 512 | 1 |  |  |  |  |  | 1.00x |
| DDTree b16 tb15 | 8 | 512 | 1 |  |  |  |  |  |  |
```

speedup 计算：

```text
speedup_vs_dflash = ddtree_output_tps / dflash_output_tps
```

## 7. 复测规则

为了让数据更可信，建议：

- 每组至少跑 2 次；如果两次差异超过 3%，跑第 3 次。
- PR 表里填中位数，Notes 里说明取中位数。
- 每次切换 DFlash / DDTree 后重启 server。
- 不要在同一台机器上同时跑多个会争抢 GPU 的 benchmark。
- server 启动后先发一个小请求 warmup，再跑正式 benchmark。
- 保留 `$OUT_ROOT` 下全部 `metrics.json` 和 server log 路径。

warmup 请求：

```bash
curl -s "http://127.0.0.1:$PORT/generate" \
  -H "Content-Type: application/json" \
  -d '{"text":"The answer is","sampling_params":{"max_new_tokens":16,"temperature":0}}' \
  | head
```

## 8. PR 中建议写法

把最终数据放进 DDTree PR 的 `Validation` 段：

```markdown
## Validation

### Setup

- Hardware: 8 x NVIDIA RTX PRO 6000D
- Target model: Qwen3.5-35B-A3B
- Draft model: Qwen3.5-35B-A3B-DFlash
- Backend: SGLang, Triton attention
- Dataset: GSM8K
- Temperature: 0
- Max new tokens: 2048
- DFlash block size: 16
- DDTree tree budget: 15

### Throughput

<table here>

### Accuracy

| mode | TP | num questions | GSM8K score |
| --- | ---: | ---: | ---: |
| DFlash b16 | 8 | 200 |  |
| DDTree b16 tb15 | 8 | 200 |  |

### Notes

- DDTree uses fixed padded verify width: `num_draft_tokens = 1 + tree_budget`.
- The Triton accept kernel is enabled in the optimized DDTree path.
- Full raw outputs are under `<path-to-output-root>`.
```

## 9. 出问题时怎么定位

### 启动 OOM 或 Mamba cache 太小

优先按这个顺序降级：

1. `--mamba-radix-cache-strategy no_buffer`
2. `--speculative-num-draft-tokens 16 --speculative-dflash-tree-budget 15`
3. 降低 `--mem-fraction-static`
4. 降低 `--max-running-requests`

### DDTree 比 DFlash 慢

检查：

- `avg_accept_length` 是否明显高于 DFlash。
- `spec_verify_ct` 是否明显低于 DFlash。
- server log 中 `tree_accept` 是否已经是 Triton 快路径后的低耗时。
- 是否使用了 `tree_budget=23/31` 这类更大 verify width，导致 target verify 变慢。

### benchmark 指标为空

检查 `results.jsonl` 里的 `meta_info` 是否包含：

```text
spec_accept_length
spec_verify_ct
prompt_tokens
completion_tokens
```

如果没有，说明服务返回的 SGLang meta 信息不完整，需要先看 `/generate` 原始返回。
