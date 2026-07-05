# RexSpec

RexSpec is a lightweight inference and benchmark framework for speculative
decoding methods. The current scope is DFlash inference testing: local
Transformers demos, Transformers-backed benchmark runs, and vLLM serving
benchmarks.

## Current Status

Implemented:

- vLLM OpenAI-compatible backend.
- Local Transformers backend for target-only and DFlash runs.
- YAML/JSON eval config loading.
- JSONL benchmark loading, including local GSM8K benchmark data.
- Baseline and speculative evaluation loops.
- Request-level metrics aggregation, including TPS and DFlash acceptance stats
  when the backend exposes them.
- Completed-run comparison from two output directories.
- Qwen3 DFlash draft model and local DFlash generation loop.

Not implemented yet:

- Offline hidden-state precomputation.
- DDTree / TreeFlash training and local verifier adapters.
- Token-level acceptance trace parsing when vLLM does not return it in the API response.
- Quality scoring / benchmark accuracy.

## Architecture

```text
scripts/eval.py
  -> rexspec.config
  -> rexspec.eval.SpeculativeEvaluator
  -> rexspec.backends.TransformersBackend | VLLMBackend
  -> outputs/eval/*
```

Main modules:

- `rexspec.config`: eval schema and config loader.
- `rexspec.backends`: backend contracts, local Transformers backend, and vLLM implementation.
- `rexspec.eval.benchmark`: benchmark JSONL loading.
- `rexspec.eval.evaluator`: baseline/speculative evaluation orchestration.
- `rexspec.eval.metrics`: latency, TPS and speedup metrics.
- `rexspec.eval.compare`: compare completed baseline and speculative runs.
- `rexspec.models.dflash`: shared DFlash utilities, Qwen3 draft model, and generation loop.

The local Transformers path uses one RexSpec DFlash generation loop:
`rexspec.models.dflash.qwen3.generation.dflash_generate`. The vLLM path remains
the production serving benchmark path and uses a vLLM server started with
`--speculative-config`.

## Environment

Use the existing speculators environment:

```bash
cd /home/tpc/Documents/nano-dflash/RexSpec
source /home/tpc/Documents/nano-dflash/speculators_venv/bin/activate
pip install -e .
```

Install RexSpec in editable mode before running scripts or demos. The scripts
import the installed package and do not modify `sys.path`.

## Local Transformers Quick Benchmark

Run baseline generation without a draft model:

```bash
python baseline_demo.py \
  --target-model /data/models/Qwen3-8B \
  --prompt "Write a quicksort in Python." \
  --max-new-tokens 512
```

Run DFlash generation with the local draft model:

```bash
python demo.py \
  --target-model /data/models/Qwen3-8B \
  --draft-model /home/tpc/Documents/nano-dflash/RexSpec/Qwen3-8B-DFlash-b16 \
  --prompt "Write a quicksort in Python." \
  --max-new-tokens 512
```

Both scripts print generated tokens, elapsed seconds, and TPS. The DFlash script
also prints verify steps, accepted/proposed draft tokens, acceptance rate, and
average acceptance/advance length.

## Local Transformers Eval

Run target-only baseline:

```bash
python scripts/eval.py run \
  --config configs/eval/qwen3_8b_transformers_baseline.yaml \
  --mode baseline
```

Run DFlash speculative eval:

```bash
python scripts/eval.py run \
  --config configs/eval/qwen3_8b_dflash_transformers.yaml \
  --mode speculative
```

## vLLM Baseline Evaluation

Start target-only vLLM:

```bash
export MODEL_DIR=/data/models/Qwen3-8B

CUDA_VISIBLE_DEVICES=6,7 vllm serve "$MODEL_DIR" \
  --port 8000 \
  --data-parallel-size 2 \
  --trust-remote-code \
  --gpu-memory-utilization 0.45 \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 32768
```

Run RexSpec baseline eval:

```bash
python scripts/eval.py \
  --config configs/eval/qwen3_8b_vllm_baseline.yaml \
  --mode baseline
```

Outputs:

```text
outputs/eval/qwen3_8b_vllm_baseline/
├── baseline_results.jsonl
├── config.json
├── metrics.json
└── traces.jsonl
```

## DFlash Evaluation

Stop the target-only server, then start vLLM with DFlash:

```bash
export MODEL_DIR=/data/models/Qwen3-8B
export DRAFT_DIR=/home/tpc/Documents/nano-dflash/RexSpec/Qwen3-8B-DFlash-b16

CUDA_VISIBLE_DEVICES=6,7 vllm serve "$MODEL_DIR" \
  --served-model-name qwen3-8b-dflash \
  --port 8000 \
  --data-parallel-size 2 \
  --trust-remote-code \
  --gpu-memory-utilization 0.45 \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 32768 \
  --speculative-config '{
    "model": "'$DRAFT_DIR'",
    "method": "dflash",
    "num_speculative_tokens": 15
  }'
```

The DFlash config uses `target_model: qwen3-8b-dflash`, matching
`--served-model-name`.

Run speculative eval:

```bash
python scripts/eval.py \
  --config configs/eval/qwen3_8b_dflash_vllm_compare.yaml \
  --mode speculative
```

Outputs:

```text
outputs/eval/qwen3_8b_dflash_vllm_compare/
├── config.json
├── metrics.json
├── speculative_results.jsonl
└── traces.jsonl
```

## Comparing Completed Runs

Use `compare-results` after running baseline and DFlash separately:

```bash
python scripts/eval.py compare-results \
  --baseline-dir outputs/eval/qwen3_8b_vllm_baseline \
  --speculative-dir outputs/eval/qwen3_8b_dflash_vllm_compare \
  --output-dir outputs/eval/qwen3_8b_baseline_vs_dflash
```

Output:

```text
outputs/eval/qwen3_8b_baseline_vs_dflash/
└── comparison.json
```

Current GSM8K 16-sample result:

```text
baseline output_tps:    75.38 tok/s
DFlash output_tps:     185.48 tok/s
speedup_vs_baseline:     2.46x
latency_mean reduction: 59.58%
```

`acceptance_rate` is currently `null` because the vLLM OpenAI-compatible response
does not expose DFlash acceptance statistics. DFlash is still active when vLLM is
started with `SpeculativeConfig(method='dflash', num_spec_tokens=15)`, and the
speedup confirms that the speculative backend path is being used.

## CLI Summary

Run an HTTP benchmark against a running SGLang server:

```bash
python -m rexspec.benchmark --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --model Qwen/Qwen3.5-35B-A3B \
  --dataset gsm8k \
  --num-prompts 128 \
  --concurrency 1 \
  --enable-thinking
```

This writes `config.json`, `metrics.json`, and `results.jsonl` under
`outputs/benchmark/` unless `--output-dir` is provided.

Run an HTTP benchmark against a running vLLM OpenAI-compatible server:

```bash
python -m rexspec.benchmark --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3.5-35B-A3B \
  --dataset gsm8k \
  --num-prompts 128 \
  --concurrency 8 \
  --enable-thinking
```

Run a local Transformers baseline benchmark:

```bash
python -m rexspec.benchmark --backend transformers \
  --model Qwen/Qwen3-8B \
  --dataset gsm8k \
  --num-prompts 16 \
  --max-new-tokens 1024
```

Run a local Transformers DFlash benchmark:

```bash
python -m rexspec.benchmark --backend transformers \
  --model Qwen/Qwen3-8B \
  --spec-algo dflash \
  --spec-model z-lab/Qwen3-8B-DFlash-b16 \
  --dataset gsm8k \
  --num-prompts 16 \
  --max-new-tokens 1024
```

Run an eval config:

```bash
python scripts/eval.py run \
  --config configs/eval/qwen3_8b_vllm_baseline.yaml \
  --mode baseline
```

The legacy form is also supported:

```bash
python scripts/eval.py \
  --config configs/eval/qwen3_8b_vllm_baseline.yaml \
  --mode baseline
```

Compare existing outputs:

```bash
python scripts/eval.py compare-results \
  --baseline-dir outputs/eval/qwen3_8b_vllm_baseline \
  --speculative-dir outputs/eval/qwen3_8b_dflash_vllm_compare \
  --output-dir outputs/eval/qwen3_8b_baseline_vs_dflash
```
