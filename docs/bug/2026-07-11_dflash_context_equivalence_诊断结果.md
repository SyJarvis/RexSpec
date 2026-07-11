# 2026-07-11 DFlash Draft Context Equivalence 诊断结果

## 对应方案

`scripts/diagnose_dflash_context_equivalence.py` —— 比较 DFlash draft 在训练式上下文（full context）与推理式上下文下的 logits，定位训练/推理 context mismatch 主因。

## 执行环境与命令

- 环境：`conda env: vllm_develop`（transformers 5.10.2, torch 2.11.0+cu130）
- rexspec：已 `pip install -e .` 装入该环境
- GPU：`CUDA_VISIBLE_DEVICES=1`（NVIDIA RTX 6000D）
- 命令：

```bash
python scripts/diagnose_dflash_context_equivalence.py \
    --target-model /mnt/data3/runke.zhong/research/models/Qwen3-8B \
    --draft-model outputs/train/dflash_qwen3_8b_500k_b16_4card/final \
    --block-size 16 \
    --anchor-offset 4 \
    --dtype bfloat16 \
    --device cuda
```

> 注：命令原始写法里 `--target-model /path/to/Qwen3-8B`、`--draft-model /path/to/dflash/final` 是占位符，上述为实际解析后的路径。

## 执行过程（踩坑记录）

1. **首次重装 rexspec** —— 按要求先 `pip install -e .` 装入 `vllm_develop`（之前用 `PYTHONPATH=src` 临时绕过）。
2. **修了一个脚本 bug** —— 首跑挂在：
   ```
   RuntimeError: Inference tensors cannot be saved for backward.
   ```
   根因：脚本 4 处 `@torch.inference_mode()` 下 `greedy_extend` 返回的 tensor 进入 `main()` 的 autograd 路径。修复：将 `scripts/diagnose_dflash_context_equivalence.py` 中 4 处 `@torch.inference_mode()` 全部改为 `@torch.no_grad()`。改后通过。

## 结果

prompt_len=14, anchor=18（offset 4）, block_size=16, anchor_token=`Question`(id=14582)

| 对比 | max_abs | mean_abs | top1 匹配 |
|---|---|---|---|
| `no_anchor_vs_cache_prefix` | **0.000000** | **0.000000** | **15/15** |
| `full_ctx_vs_no_anchor` | 15.4375 | 0.7604 | 6/15 |
| `full_ctx_vs_cache_prefix` | 15.4375 | 0.7604 | 6/15 |

### 原始 JSON

```json
{
  "prompt_len": 14,
  "anchor": 18,
  "anchor_offset": 4,
  "block_size": 16,
  "anchor_token_id": 14582,
  "anchor_token": "Question",
  "comparisons": {
    "full_ctx_vs_no_anchor": {
      "max_abs": 15.4375,
      "mean_abs": 0.7603957056999207,
      "top1_match": 6,
      "num_positions": 15,
      "left_top1": [25, 220, 17, 374, 198, 264, 198, 220, 220, 220, 220, 220, 220, 220, 151645],
      "right_top1": [3405, 220, 387, 264, 264, 220, 220, 220, 220, 220, 220, 220, 271, 271, 271]
    },
    "no_anchor_vs_cache_prefix": {
      "max_abs": 0.0,
      "mean_abs": 0.0,
      "top1_match": 15,
      "num_positions": 15,
      "left_top1": [3405, 220, 387, 264, 264, 220, 220, 220, 220, 220, 220, 220, 271, 271, 271],
      "right_top1": [3405, 220, 387, 264, 264, 220, 220, 220, 220, 220, 220, 220, 271, 271, 271]
    },
    "full_ctx_vs_cache_prefix": {
      "max_abs": 15.4375,
      "mean_abs": 0.7603957056999207,
      "top1_match": 6,
      "num_positions": 15,
      "left_top1": [25, 220, 17, 374, 198, 264, 198, 220, 220, 220, 220, 220, 220, 220, 151645],
      "right_top1": [3405, 220, 387, 264, 264, 220, 220, 220, 220, 220, 220, 220, 271, 271, 271]
    }
  }
}
```

## 判读（对照脚本说明的规则）

- ✅ `no_anchor_vs_cache_prefix` 为 0 且 top1 全匹配 → **draft KV cache 增量路径没问题，没丢历史**。
- ⚠️ `full_ctx_vs_no_anchor` / `full_ctx_vs_cache_prefix` 差异大（max 15.4、top1 仅 6/15）→ **训练/推理主要差在 anchor hidden**。
- ❌ `no_anchor_vs_cache_prefix` 不是差异大 → **不是 cache 增量路径本身的 bug**。

## 结论

Context mismatch 的主因是 **anchor hidden state**，而非 draft cache 丢历史或增量路径 bug。cache 路径与无 cache 路径在 bit 级完全一致（验证了推理实现是干净的）；真正影响 draft 输出的是 **anchor 位置的 target hidden 是否参与计算** —— 对应 DFlash 训练用 full context、推理时 anchor hidden 供给方式不同这一差异点。

## 后续

- 排查方向聚焦到：推理路径里 anchor 位置 hidden state 的获取/注入方式是否与训练一致。
- 可考虑追加诊断：固定其它条件，单独逐步注入 anchor hidden，量化每个位置 hidden 的贡献。
