#!/usr/bin/env python
"""从 train_log.jsonl 画训练 loss / 学习率曲线。

dflash 训练每个 step 往 train_log.jsonl 追加一行 JSON，本脚本读取它，
画两张子图（共享 step 轴）：
  - loss：原始 step 级（浅色）+ EMA 平滑线（深色）
  - learning rate：原始曲线
loss 与 lr 量纲差很多个数量级，按规范不做成双轴，而是上下两个子图，
共享 x 轴方便对照 lr schedule 对 loss 的影响。

用法:
    python scripts/plot_train_log.py                          # 自动取 outputs/train/ 下最新的 log
    python scripts/plot_train_log.py --log PATH/TO/train_log.jsonl
    python scripts/plot_train_log.py --log ... --smooth 100   # 调 EMA 窗口
    python scripts/plot_train_log.py --log ... --out fig.png  # 指定输出
默认把 PNG 写到 train_log.jsonl 同目录下的 train_plots.png。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_log(path: Path) -> pd.DataFrame:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # 训练进行中最后一行可能没写完，跳过
                continue
    if not rows:
        raise SystemExit(f"未读取到任何有效记录: {path}")
    df = pd.DataFrame(rows)
    if "step" not in df.columns:
        raise SystemExit(f"log 缺少 step 字段: {path}")
    df = df.sort_values("step").reset_index(drop=True)
    return df


def find_latest_log(root: Path) -> Path:
    candidates = sorted(root.glob("**/train_log.jsonl"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit(f"在 {root} 下没找到 train_log.jsonl")
    return candidates[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, help="train_log.jsonl 路径；不给则自动取最新的")
    ap.add_argument("--out", type=Path, help="输出 PNG 路径；默认写到 log 同目录 train_plots.png")
    ap.add_argument("--smooth", type=int, default=200, help="loss 的 EMA span（默认 200）")
    ap.add_argument("--trend", type=int, default=200, help="分桶中位数趋势线的桶大小（默认 200）")
    args = ap.parse_args()

    log_path = args.log or find_latest_log(Path("outputs/train"))
    out_path = args.out or (log_path.parent / "train_plots.png")
    smooth = max(2, args.smooth)

    df = load_log(log_path)
    print(f"读取 {len(df)} 条记录，step {int(df['step'].min())}..{int(df['step'].max())}")

    df["loss_ema"] = df["loss"].ewm(span=smooth, adjust=False).mean()

    run_name = log_path.parent.name
    max_step = int(df["max_steps"].iloc[0]) if "max_steps" in df.columns else None
    progress = f"{int(df['step'].max())}/{max_step}" if max_step else f"{int(df['step'].max())}"

    fig, (ax_loss, ax_lr) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )

    # ---- loss ----
    ax_loss.plot(df["step"], df["loss"], color="#1f77b4", alpha=0.12, linewidth=0.7, label="loss (raw)")
    ax_loss.plot(df["step"], df["loss_ema"], color="#1f77b4", linewidth=1.5, label=f"loss (EMA span={smooth})")
    # 分桶中位数趋势线：对尖刺鲁棒，最能看清真实走向
    bkt = max(10, args.trend)
    trend = df.assign(_b=df["step"] // bkt * bkt).groupby("_b")["loss"].median().sort_index()
    ax_loss.plot(trend.index, trend.values, color="#d62728", linewidth=2.6, label=f"loss (median / {bkt} steps)", zorder=3)
    finite = df["loss"].replace([float("inf"), -float("inf")], pd.NA).dropna()
    if len(finite):
        ax_loss.set_ylim(bottom=max(0, finite.min() * 0.9))
    ax_loss.set_ylabel("loss")
    ax_loss.set_title(f"{run_name}  (step {progress})", loc="left", fontsize=12)
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(loc="upper right", framealpha=0.9)

    # ---- learning rate ----
    ax_lr.plot(df["step"], df["learning_rate"], color="#ff7f0e", linewidth=1.6)
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("step")
    ax_lr.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"已写出 -> {out_path}")


if __name__ == "__main__":
    main()
