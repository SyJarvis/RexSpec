Local Transformers baseline
```
cd /home/tpc/Documents/nano-dflash/RexSpec

python baseline_demo.py \
  --target-model /data/models/Qwen3-8B \
  --prompt "Write a quicksort in Python." \
  --max-new-tokens 512
```

Local Transformers DFlash
```
cd /home/tpc/Documents/nano-dflash/RexSpec

python demo.py \
  --target-model /data/models/Qwen3-8B \
  --draft-model /home/tpc/Documents/nano-dflash/RexSpec/Qwen3-8B-DFlash-b16 \
  --prompt "Write a quicksort in Python." \
  --max-new-tokens 512
```

Local Transformers eval
```
python scripts/eval.py run \
  --config configs/eval/qwen3_8b_transformers_baseline.yaml \
  --mode baseline

python scripts/eval.py run \
  --config configs/eval/qwen3_8b_dflash_transformers.yaml \
  --mode speculative
```

vLLM baseline
```
CUDA_VISIBLE_DEVICES=6,7 vllm serve "$MODEL_DIR"   --port 8000   --data-parallel-size 2   --trust-remote-code   --gpu-memory-utilization 0.45   --max-model-len 8192   --max-num-seqs 16   --max-num-batched-tokens 32768
```

vLLM DFlash
```
export HF_ENDPOINT=https://hf-mirror.com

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