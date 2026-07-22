# 2026-07-14 online hidden-state 异步预取优化结果

## 一句话摘要

当前同步获取 hidden states 的 A8 训练在稳定的 100 step 窗口内平均耗时为 37.70 秒/step；异步预取实现已准备好，正式训练从 checkpoint 重启并积累 100 个稳定 step 后，用相同方法补充优化后耗时和节省比例。

## 背景

online-vLLM 训练原先按以下顺序串行执行：

```text
请求并加载当前样本 hidden states
→ 使用当前样本完成 8 anchors 训练
→ 请求下一个样本 hidden states
```

训练 draft 时 target vLLM GPU 经常空闲，因此可以在训练当前样本时，由后台线程顺序预取后续样本的 hidden states。

## 优化设计

- 每个 DDP rank 使用一个后台 worker。
- 默认 `prefetch_depth=2`，按原数据顺序预取到 CPU。
- 主训练线程消费时才把 hidden states 传到对应训练 GPU。
- `--prefetch-depth 0` 保留原同步行为。
- 只有实际被主线程消费的样本才计入 checkpoint 的 `consumed_samples_per_rank`；尚在预取队列中的样本不会导致 resume 跳过数据。

## 耗时计算方法

WandB 已经逐 step 记录累计的 `elapsed_sec`，因此：

```text
step_time[n] = elapsed_sec[n] - elapsed_sec[n-1]
```

对比规则：

- Run：[`xcat1t9a`](https://wandb.ai/jarvisshangye-nvidia/rexspec-dflash/runs/xcat1t9a)
- 使用相同的 A8、batch size 16、4 卡训练配置。
- 每组取 100 个稳定、连续 step。
- 排除进程启动/恢复边界。
- 排除 checkpoint 保存后的首个 step，因为保存时间会落入下一个 step 的 `elapsed_sec` 差分。
- WandB 结果用本地 `train_log.jsonl` 交叉校验。

## 改进前基线

数据窗口：step 1257–1356，共 100 step。该窗口不跨越 checkpoint 保存点。

| 指标 | 同步获取 hidden states |
|---|---:|
| Mean | 37.697 s/step |
| P50 | 36.568 s/step |
| P95 | 45.666 s/step |
| Min | 30.792 s/step |
| Max | 48.961 s/step |

WandB 与本地日志计算结果完全一致。

## 改进后结果

等待正式任务从 checkpoint 使用 `--prefetch-depth 2` 重启，并积累至少 100 个稳定 step 后填写。

| 指标 | 同步获取 | 异步预取 | 变化 |
|---|---:|---:|---:|
| Mean | 37.697 s/step | 待测 | 待测 |
| P50 | 36.568 s/step | 待测 | 待测 |
| P95 | 45.666 s/step | 待测 | 待测 |

节省比例计算：

```text
每 step 节省秒数 = 37.697 - after_mean
节省比例 = (37.697 - after_mean) / 37.697 × 100%
```

## 使用方式

从新代码生成的 checkpoint 恢复时，训练命令增加：

```bash
--prefetch-depth 2
```

如果要回退到原同步路径：

```bash
--prefetch-depth 0
```
