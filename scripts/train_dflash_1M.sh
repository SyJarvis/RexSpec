#!/usr/bin/env bash
# ===========================================================================
# DFlash 全量重训启动脚本（142 万 open-perfectblend，1 epoch，4 卡）
# 方案文档: docs/log/train/2026-07-11_扩数据全量重训_方案.md
#
# 对照 run: outputs/train/dflash_qwen3_8b_500k_b16_4card/final (50万/1epoch/accept≈2.057)
# 本脚本变量 = 数据规模 50万→全量；其余超参严格对齐对照 run 的 train_config.json
#
# 用法:
#   bash scripts/train_dflash_1M.sh                 # 从头训
#   RESUME=<ckpt_dir> bash scripts/train_dflash_1M.sh   # 断点续训
# ===========================================================================

set -euo pipefail

# ---------- 可配置变量（按需改） ----------
# 训练用 4 张卡。注意避开 GPU 0（vLLM target 服务占着）。
# 若与 mumax3 抢卡，可改成空闲的其它 4 张。
GPUS="${GPUS:-1,2,3,4}"
export CUDA_VISIBLE_DEVICES="$GPUS"

# 环境（显式解释器，避免 conda activate 依赖当前 shell）
PY="${PY:-/home/runke.zhong/miniconda3/envs/vllm_develop/bin/python}"
TORCHRUN="${TORCHRUN:-/home/runke.zhong/miniconda3/envs/vllm_develop/bin/torchrun}"

# 数据 / 输出
TOKENIZED="${TOKENIZED:-cache/train/dflash/qwen3_8b_open_perfectblend_full/tokenized.arrow}"
TARGET_MODEL="${TARGET_MODEL:-/home/runke.zhong/research/models/Qwen3-8B}"   # 与 vLLM(8100) 同路径
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train/dflash_qwen3_8b_1M_b16_4card}"
VLLM_ENDPOINT="${VLLM_ENDPOINT:-http://localhost:8100/v1}"
WANDB_PROJECT="${WANDB_PROJECT:-rexspec-dflash}"
RUN_NAME="${RUN_NAME:-qwen3_8b_1M_b16_4card}"

# 断点续训（可选）：RESUME=<checkpoint dir> 启用
RESUME="${RESUME:-}"

# ---------- 前置检查 ----------
echo "================ 前置检查 ================"
echo "[GPUS] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[PY]   $PY"
echo "[vLLM] 探测 $VLLM_ENDPOINT ..."
if curl -sf --max-time 8 "${VLLM_ENDPOINT%/v1}/v1/models" >/dev/null 2>&1; then
    echo "      vLLM 可用 ✓"
else
    echo "      ⚠️  vLLM 不可达！online-vllm 模式必须先在 8100 起好 target 服务。"
    echo "      （如确认在跑可忽略此告警，但训练会卡在抽 hidden states）"
fi
echo "[DATA] $TOKENIZED"
if [ ! -f "$TOKENIZED" ]; then
    echo "      ⚠️  tokenized.arrow 不存在 —— 先跑 scripts/prepare_data.py（全量）。"
    echo "      若你确认路径不对，用 TOKENIZED=<path> 覆盖。"
    exit 1
fi
echo "[OUT]  $OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

RESUME_ARG=""
if [ -n "$RESUME" ]; then
    echo "[RESUME] 从 $RESUME 续训"
    RESUME_ARG="--resume $RESUME"
fi
echo "=========================================="

# ---------- 启动训练 ----------
# torchrun 通过环境变量传 rank/world_size；train.py 接收 --local_rank 兼容。
# NPROC = GPUS 里的卡数
NPROC=$(echo "$GPUS" | awk -F',' '{print NF}')

echo "[$(date '+%F %T')] 启动 DFlash 全量训练 | nproc=$NPROC"
exec "$TORCHRUN" --nproc_per_node="$NPROC" scripts/train.py \
    --tokenized "$TOKENIZED" \
    --target-model "$TARGET_MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --training-mode online-vllm \
    --vllm-endpoint "$VLLM_ENDPOINT" \
    --hidden-states-dir "$OUTPUT_DIR/tmp_hidden" \
    --include-verifier-last-layer \
    --on-generate delete \
    --num-draft-layers 6 \
    --target-layer-ids 1,9,17,25,33 \
    --block-size 16 \
    --mask-token-id 151643 \
    --batch-size 16 \
    --epochs 1.0 \
    --learning-rate 3e-4 \
    --weight-decay 0.01 \
    --warmup-steps 100 \
    --min-lr-ratio 0.1 \
    --save-every 2000 \
    --rollout-steps 15 \
    --max-anchors 4 \
    --dflash-decay-gamma 4.0 \
    --dtype bfloat16 \
    --device cuda \
    --seed 42 \
    --log-every 10 \
    --wandb-project "$WANDB_PROJECT" \
    --wandb-run-name "$RUN_NAME" \
    $RESUME_ARG
