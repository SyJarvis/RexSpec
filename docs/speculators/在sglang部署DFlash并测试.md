sglang benchmark

```
docker exec -it \
  -e CUDA_VISIBLE_DEVICES=7 \
  -e PYTHONPATH=/workspace/research/projects/rexspec/lib/sglang/python \
  sglang-mtp-benchmark bash
```

```
python -m sglang.launch_server \
  --model-path /workspace/research/models/Qwen3-8B \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /workspace/research/projects/rexspec/outputs/train/dflash_base_qwen3_8b_original_corrected/checkpoint-003000-sglang \
  --speculative-num-draft-tokens 16 \
  --tp-size 1 \
  --dtype bfloat16 \
  --attention-backend flashinfer \
  --speculative-draft-attention-backend flashinfer \
  --page-size 64 \
  --mem-fraction-static 0.8 \
  --trust-remote-code \
  --host 127.0.0.1 \
  --port 30001
```

```
curl -sf http://127.0.0.1:30001/health && echo READY
```

```
cd /home/runke.zhong/research/projects/rexspec

PYTHONPATH=src python -m rexspec.benchmark \
  --backend sglang \
  --base-url http://127.0.0.1:30001 \
  --model /home/runke.zhong/research/models/Qwen3-8B \
  --dataset gsm8k \
  --num-prompts 128 \
  --concurrency 1 \
  --max-new-tokens 2048 \
  --temperature 0 \
  --output-dir outputs/benchmark/dflash_original_corrected_ckpt3000_tp1_b16
```

## transformers benchmark

```

```