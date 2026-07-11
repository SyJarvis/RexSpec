#!/usr/bin/env python3
"""从 open-perfectblend 训练集中随机抽样，导出为 cache 下的测试 jsonl。

输出格式与 cache/gsm8k.jsonl 一致：每行 {"turns": [user_turn_1, user_turn_2, ...]}，
其中 turns 收集该样本 conversations 中所有 from=="human" 的 value（保留全部 human 轮次）。

用法:
    python scripts/sample_open_perfectblend.py --n 128 --seed 42 \
        --out cache/open_perfectblend_test.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SRC = REPO / "data" / "open-perfectblend" / "data" / "train-*.parquet"
DEFAULT_OUT = REPO / "cache" / "open_perfectblend_test.jsonl"


def human_turns(conversations: list[dict]) -> list[str]:
    """提取所有 human 轮次的 value，跳过空串。"""
    turns = []
    for c in conversations:
        if c.get("from") != "human":
            continue
        value = (c.get("value") or "").strip()
        if value:
            turns.append(value)
    return turns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="输入 parquet glob（默认 open-perfectblend）")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出 jsonl 路径")
    ap.add_argument("--n", type=int, default=128, help="抽样条数")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    ap.add_argument("--include-source", action="store_true", help="额外写入 source 字段便于排查")
    args = ap.parse_args()

    files = sorted(glob.glob(args.src))
    if not files:
        raise SystemExit(f"找不到匹配的 parquet 文件: {args.src}")

    rng = random.Random(args.seed)

    # 流式读取全部行，保留 (file_idx, row_idx) 以便用两段 reservoir indexing 抽样，
    # 同时丢弃没有 human 轮次的样本。
    total = 0
    valid_indices: list[tuple[int, int]] = []
    for fi, f in enumerate(files):
        rows = pq.read_table(f, columns=["conversations", "source"]).to_pylist()
        for ri, row in enumerate(rows):
            if human_turns(row["conversations"]):
                valid_indices.append((fi, ri))
            total += 1
        print(f"扫描分片 {Path(f).name}: 累计 {total} 行，有效 {len(valid_indices)} 条")

    n = min(args.n, len(valid_indices))
    if n < args.n:
        print(f"⚠ 有效样本数 {len(valid_indices)} < 请求数 {args.n}，实际抽取 {n} 条")

    picks = set(rng.sample(range(len(valid_indices)), n))

    # 按文件分组，避免重复读整张表。
    by_file: dict[int, list[int]] = {}
    for k in picks:
        fi, ri = valid_indices[k]
        by_file.setdefault(fi, []).append(ri)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as out:
        for fi in sorted(by_file):
            rows = pq.read_table(files[fi], columns=["conversations", "source"]).to_pylist()
            for ri in sorted(by_file[fi]):
                row = rows[ri]
                record = {"turns": human_turns(row["conversations"])}
                if args.include_source:
                    record["source"] = row.get("source")
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    print(f"\n完成: 共写入 {written} 条 -> {out_path}")


if __name__ == "__main__":
    main()
