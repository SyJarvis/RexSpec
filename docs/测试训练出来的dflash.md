
```
SGLANG_ENABLE_SPEC_V2=1 \
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 \
CUDA_VISIBLE_DEVICES=6 \
python -m sglang.launch_server \
  --model-path /home/runke.zhong/research/models/Qwen3-8B \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /home/runke.zhong/research/projects/rexspec/outputs/train/dflash_base_qwen3_8b_open_perfectblend_full_a8_4card/checkpoint-003000-sglang \
  --speculative-num-draft-tokens 16 \
  --tp-size 1 \
  --dtype bfloat16 \
  --speculative-draft-attention-backend flashinfer \
  --attention-backend flashinfer \
  --page-size 64 \
  --mem-fraction-static 0.8 \
  --trust-remote-code \
  --host 127.0.0.1 \
  --port 30001
```