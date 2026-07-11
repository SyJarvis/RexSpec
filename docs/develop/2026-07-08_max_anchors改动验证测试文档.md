# 2026-07-08 DFlash `max_anchors` 改动验证测试文档

## 一句话摘要

验证 doc fix #1（`max_anchors` 从写死的 1 改为可配置，默认 4）在编译、逻辑、单卡在线训练、两卡 DDP、DeepSpeed 四条路径上都正确、且不触发分布式死锁。

## 背景

之前 draft model accept length 只有 0.244（欠拟合），根因之一是每条样本只取 1 个 anchor、训练信号太少。本次改动把 anchor 数量做成可配置（`--max-anchors`，默认 4），并保证每条可训练样本**恒定产生 `max_anchors` 个 anchor**，从而每步 backward 次数固定，兼容 DDP / DeepSpeed。

涉及改动文件：

- `src/rexspec/train/dflash.py`
- `scripts/train.py`

## 环境约定（先确认）


| 项                             | 值                                                                  |
| ----------------------------- | ------------------------------------------------------------------ |
| 训练/推理 conda 环境                | `vllm_develop`（同时装了 `torch` + `vllm` + 可 import `rexspec`）         |
| 训练脚本                          | `scripts/train.py`                                                 |
| tokenized 数据                  | `cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow` |
| target model                  | `/home/runke.zhong/research/models/Qwen3-8B`                       |
| 已在跑的 vLLM hidden-state server | `http://localhost:8000/v1`（GPU 0）                                  |


统一进入项目目录：

```bash
cd /home/runke.zhong/research/projects/RexSpec
PY=/home/runke.zhong/miniconda3/envs/vllm_develop/bin/python
```

> 说明：所有命令都用 `PYTHONPATH=src` 让 `rexspec` 可被 import。GPU 1–6 当前空闲，可按需替换 `CUDA_VISIBLE_DEVICES`。

---

## 测试 1：编译检查

**目的**：改动后语法正确、无 SyntaxWarning。

```bash
$PY -m py_compile src/rexspec/train/dflash.py scripts/train.py && echo "COMPILE_OK"
```

**通过标准**：输出 `COMPILE_OK`，且**没有**任何 `SyntaxWarning`。

---

## 测试 2：`_sample_anchor_positions` 逻辑单测

**目的**：确认候选充足/不足/为空三种情况下，anchor 数量恒定（保证分布式 backward 次数一致）。

```bash
PYTHONPATH=src $PY - <<'EOF'
import random
from rexspec.train.dflash import _sample_anchor_positions as f

random.seed(0)
# 候选充足 -> 恰好 max_anchors 个且互不相同
r = f(prompt_len=5, seq_len=100, block_size=8, rollout_steps=4, max_anchors=4)
assert len(r) == 4 and len(set(r)) == 4, ("abundant", r)

# 候选不足 -> 有放回补齐到 max_anchors
r2 = f(prompt_len=5, seq_len=12, block_size=8, rollout_steps=4, max_anchors=4)
assert len(r2) == 4, ("padded", r2)

# 无候选 -> 返回 []（按无效样本处理）
r3 = f(prompt_len=50, seq_len=10, block_size=8, rollout_steps=4, max_anchors=4)
assert r3 == [], ("empty", r3)

print("abundant", r, "| few", r2, "| empty", r3)
print("LOGIC_OK")
EOF
```

**通过标准**：输出 `LOGIC_OK`（无 AssertionError）。`few` 一行应出现重复值（如 `[4,4,4,4]`），说明有放回补齐生效。

---

## 测试 3：CLI 与默认值检查

**目的**：`--max-anchors` 已注册、默认值为 4、可覆盖。

```bash
# 3a. help 里能看到 --max-anchors
PYTHONPATH=src $PY scripts/train.py --help 2>&1 | grep -iE "rollout-steps|max-anchors"

# 3b. 数据类默认 4、可覆盖
PYTHONPATH=src $PY - <<'EOF'
import dataclasses
from rexspec.train.dflash import TrainDFlashArgs
d = {x.name: x.default for x in dataclasses.fields(TrainDFlashArgs)}
print("default max_anchors =", d["max_anchors"])
a = TrainDFlashArgs(tokenized="x", target_model="y", target_layer_ids=[1], cache_dir="c", max_anchors=8)
print("override max_anchors =", a.max_anchors)
EOF
```

**通过标准**：help 输出中出现 `--max-anchors`；打印 `default max_anchors = 4` 和 `override max_anchors = 8`。

---

## 测试 4：单卡在线训练 smoke（核心）

**目的**：端到端跑 2 步，确认 summary 打印 `max_anchors=4`、`train_log.jsonl` 中每步 `anchors == 4`、loss 正常、可正常保存。

> 前提：`http://localhost:8000/v1` 的 vLLM 服务健康。先确认：
>
> ```bash
> curl -s -o /dev/null -w "vllm 8000: %{http_code}\n" http://localhost:8000/v1/models
> ```
>
> 返回 `200` 再继续。

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-generate delete \
  --output-dir outputs/train/smoke_max_anchors \
  --max-steps 2 \
  --max-anchors 4 \
  --batch-size 1 \
  --device cuda
```

检查日志：

```bash
cat outputs/train/smoke_max_anchors/train_log.jsonl
```

**通过标准**：

- summary 表格里有一行 `max_anchors │ 4`。
- `train_log.jsonl` 两行都包含 `"anchors": 4`、`"world_size": 1`，`loss` 为正常有限值（约 10~13）。
- 结尾打印 `done steps=2 ... final=outputs/train/smoke_max_anchors/final`。

清理：

```bash
rm -rf outputs/train/smoke_max_anchors
```

---

## 测试 5：两卡 DDP smoke（验证不死锁）

**目的**：确认多 anchor 下每 rank backward 次数一致，DDP 不死锁；只有 rank0 落盘。

> 用两张空闲卡（这里用 GPU 2,3），vLLM 仍复用 8000。

```bash
CUDA_VISIBLE_DEVICES=2,3 torchrun \
  --nproc_per_node=2 --master_port=29540 scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-generate delete \
  --output-dir outputs/train/smoke_max_anchors_ddp \
  --max-steps 2 \
  --max-anchors 4 \
  --batch-size 1 \
  --save-every 1 \
  --device cuda
```

检查：

```bash
cat outputs/train/smoke_max_anchors_ddp/train_log.jsonl
ls outputs/train/smoke_max_anchors_ddp
```

**通过标准**：

- 进程正常结束（**不卡住**）；若卡死超过 2~3 分钟无进展即为失败（死锁）。
- `train_log.jsonl` 中 `"world_size": 2`，`anchors` 为全局汇总值（应为 `4 * world_size = 8`）。
- 只有 rank0 写出 `train_log.jsonl` / `checkpoint-`* / `final`（不出现重复目录）。

清理：

```bash
rm -rf outputs/train/smoke_max_anchors_ddp
```

---

## 测试 6：DeepSpeed ZeRO-2 GAS 对齐（可选）

**目的**：确认梯度累积步数 = `batch_size * max_anchors`，与循环内真实 backward 次数一致。

**静态检查**（不跑训练，快速）：

```bash
PYTHONPATH=src $PY - <<'EOF'
import inspect, re
from rexspec.train import dflash
src = inspect.getsource(dflash._init_deepspeed_zero2)
line = [l for l in src.splitlines() if "gradient_accumulation_steps" in l][0]
print(line.strip())
assert "batch_size * args.max_anchors" in line, line
print("GAS_OK")
EOF
```

**通过标准**：打印的行为 `"gradient_accumulation_steps": max(1, args.batch_size * args.max_anchors),`，输出 `GAS_OK`。

（如需实跑：`deepspeed --num_gpus=2 scripts/train.py --deepspeed-zero2 ... --max-anchors 4 --batch-size 1`，默认 GAS=4，与循环内 4 次 backward 后一次 `step()` 对齐。）

---

## 结果记录模板


| 测试              | 结果              | 备注         |
| --------------- | --------------- | ---------- |
| 1 编译            | ☐ PASS / ☐ FAIL |            |
| 2 逻辑单测          | ☐ PASS / ☐ FAIL |            |
| 3 CLI/默认值       | ☐ PASS / ☐ FAIL |            |
| 4 单卡 smoke      | ☐ PASS / ☐ FAIL | `anchors`= |
| 5 两卡 DDP        | ☐ PASS / ☐ FAIL | 是否死锁=      |
| 6 DeepSpeed GAS | ☐ PASS / ☐ FAIL |            |


## 正式训练

上面 6 项 smoke 全部 PASS 后，用下面的配置起正式训练。目标是把 accept length 从上一版的 `0.244` 拉起来。

> 关键语义：每个 optimizer step 的 token-level 信号量 = `batch_size * max_anchors * rollout_steps`。
> 上一版是 `1 * 1 * 4 = 4`，信号太少、梯度噪声大，是欠拟合主因。

统一前置：

```bash
cd /home/runke.zhong/research/projects/RexSpec
PY=/home/runke.zhong/miniconda3/envs/vllm_develop/bin/python
# 先确认 8000 端口 vLLM 健康
curl -s -o /dev/null -w "vllm 8000: %{http_code}\n" http://localhost:8000/v1/models
```

### 方案 A：保守版（单卡，先跑通看趋势）

每步信号 `8 * 4 * 4 = 128`，相对上一版提升 32 倍，训练更稳。推荐先跑这个确认 loss 明显下降。

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-generate cache \
  --hidden-states-dir outputs/train/dflash_qwen3_8b_online_v2/online_hidden_states_cache \
  --output-dir outputs/train/dflash_qwen3_8b_online_v2 \
  --batch-size 8 \
  --max-anchors 4 \
  --rollout-steps 4 \
  --epochs 5 \
  --device cuda
```

> 多 epoch 用 `--on-generate cache` 复用第一轮生成的 hidden states，后续 epoch 不再重复请求 vLLM，明显更快（代价是额外磁盘占用）。磁盘紧张就换回 `--on-generate delete`。

### 方案 B：更强训练信号版（单卡）

每步信号 `4 * 8 * 15 = 480`，anchor 更密、rollout 更长，拟合能力更强，但单步更慢。

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=src $PY scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-generate cache \
  --hidden-states-dir outputs/train/dflash_qwen3_8b_online_v3/online_hidden_states_cache \
  --output-dir outputs/train/dflash_qwen3_8b_online_v3 \
  --batch-size 4 \
  --max-anchors 8 \
  --rollout-steps 15 \
  --block-size 16 \
  --epochs 5 \
  --device cuda
```

### 方案 C：多卡 DDP 加速（推荐正式跑）

vLLM 占 GPU 0，训练用 GPU 2,3 两卡 DDP。有效全局 batch = `batch_size * world_size = 8 * 2 = 16`，每卡处理不重叠的样本 shard，日志/checkpoint 只在 rank0 落盘。

```bash
CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=src \
  /home/runke.zhong/miniconda3/envs/vllm_develop/bin/torchrun \
  --nproc_per_node=2 --master_port=29541 scripts/train.py \
  --training-mode online-vllm \
  --tokenized cache/train/dflash/qwen3_8b_open_perfectblend_5k/tokenized.arrow \
  --target-model /home/runke.zhong/research/models/Qwen3-8B \
  --target-layer-ids 1,9,17,25,33 \
  --include-verifier-last-layer \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-generate cache \
  --hidden-states-dir outputs/train/dflash_qwen3_8b_online_ddp/online_hidden_states_cache \
  --output-dir outputs/train/dflash_qwen3_8b_online_ddp \
  --batch-size 8 \
  --max-anchors 4 \
  --rollout-steps 4 \
  --epochs 5 \
  --device cuda
```

> 在线模式下每个 rank 只对自己的样本 shard 请求 vLLM，天然分摊生成压力。

### 训练过程监控

另开一个终端观察 loss 与 anchors：

```bash
cd /home/runke.zhong/research/projects/RexSpec
# 实时看最新几步（把 v2 换成你实际的 output-dir 名）
tail -f outputs/train/dflash_qwen3_8b_online_v2/train_log.jsonl
```

盯三件事：

- `anchors` 应为 `max_anchors`（单卡）或 `max_anchors * world_size`（多卡汇总）。
- `loss` 应比上一版明显更低、且随 step 稳定下降（上一版停在 ~4.7 nats 高位不动 = 欠拟合）。
- 显存（`cuda_max_memory_allocated_gb`）不 OOM。

GPU 占用：

```bash
nvidia-smi
```

### 训练完 benchmark 对比 accept length

训练产物在 `<output-dir>/final`。用 speculative eval 对比 accept length 是否从 `0.244` 上升：

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=src $PY -m rexspec.benchmark \
  --backend transformers \
  --model /home/runke.zhong/research/models/Qwen3-8B \
  --spec-algo dflash \
  --spec-model outputs/train/dflash_qwen3_8b_online_v2/final \
  --dataset gsm8k \
  --num-prompts 16 \
  --max-new-tokens 256 \
  --draft-tokens 16 \
  --device cuda \
  --output-dir outputs/benchmark/dflash_qwen3_8b_online_v2
```

**关注指标**：

- `Accept length` / `avg_acceptance_length`：应明显高于 `0.244`。
- `Output TPS`：accept length 上去后吞吐应提升。

> 注意：benchmark 用另一张卡（这里 GPU 4），避免和 vLLM(GPU 0)/训练卡冲突。

### 判定标准


| 指标                        | 上一版     | 本轮目标                         |
| ------------------------- | ------- | ---------------------------- |
| train loss 末值             | ~4.7 停滞 | 明显更低且持续下降                    |
| `train_log.jsonl` anchors | 1       | = `max_anchors`(×world_size) |
| Accept length             | 0.244   | 明显 > 0.244                   |


若 loss 下降但 accept length 仍低，再按诊断文档第 6 节继续：CE-only loss、加 anchors、加数据量、对比 `block_size=7/16`、核对 target layer ids / mask token id 是否与目标模型配置完全一致。

## 后续

- 正式训练结果按 CLAUDE.md 规范归档到 `documents/实验记录/实验结果/`，并回填本文档「判定标准」表。
- 若某方案效果好，将其命令固化进 `docs/train.md`。

