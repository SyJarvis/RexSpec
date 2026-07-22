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

```
CUDA_VISIBLE_DEVICES=1,2,3,4 PYTHONPATH=src torchrun   --nproc_per_node=4   --master_port=29546   scripts/train.py   --dflash-variant dflash_base   --training-mode online-vllm   --tokenized /home/runke.zhong/research/projects/rexspec/cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow   --target-model /home/runke.zhong/research/models/Qwen3-8B   --target-layer-ids 1,9,17,25,33   --include-verifier-last-layer   --vllm-endpoint http://localhost:8100/v1   --on-generate delete   --hidden-states-dir outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/tmp_hidden   --output-dir outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card   --num-draft-layers 5   --mask-token-id 151669   --block-size 16   --rollout-steps 15   --batch-size 16   --max-anchors 8   --epochs 3   --learning-rate 3e-4   --weight-decay 0.01   --warmup-steps 100   --min-lr-ratio 0.1   --dflash-decay-gamma 4   --save-every 500   --prefetch-depth 3   --dtype bfloat16   --device cuda   --seed 42   --request-timeout 300   --max-retries 5   --log-every 10   --wandb-project rexspec-dflash   --wandb-run-name dflash_base_qwen3_8b_open_perfectblend_full_a8_4card
```


```
cd /home/runke.zhong/research/projects/rexspec

CUDA_VISIBLE_DEVICES=1,2,3,4 PYTHONPATH=src torchrun \
  --nproc_per_node=4 \
  --master_port=29546 \
  scripts/train.py \
  --dflash-variant dflash_base \
  --training-mode online-vllm \
  --tokenized /home/runke.zhong/research/projects/rexspec/cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8100/v1 \
  --on-generate delete \
  --hidden-states-dir outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/tmp_hidden \
  --output-dir outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card \
  --resume outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/checkpoint-016500 \
  --num-draft-layers 5 \
  --mask-token-id 151669 \
  --block-size 16 \
  --rollout-steps 15 \
  --batch-size 16 \
  --max-anchors 8 \
  --epochs 3 \
  --learning-rate 3e-4 \
  --weight-decay 0.01 \
  --warmup-steps 100 \
  --min-lr-ratio 0.1 \
  --dflash-decay-gamma 4 \
  --save-every 500 \
  --prefetch-depth 3 \
  --dtype bfloat16 \
  --device cuda \
  --seed 42 \
  --request-timeout 300 \
  --max-retries 5 \
  --log-every 10 \
  --wandb-project rexspec-dflash \
  --wandb-run-name dflash_base_qwen3_8b_open_perfectblend_full_a8_4card
```

```
export HF_ENDPOINT=https://hf-mirror.com
```