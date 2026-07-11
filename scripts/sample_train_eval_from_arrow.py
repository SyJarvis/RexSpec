#!/usr/bin/env python3
"""从 DFlash 训练用的 tokenized.arrow 中抽样，重建训练内 eval 集（jsonl）。

诊断用途：第一层 eval —— "模型有没有记住/学会训练分布"。
直接读取训练时实际喂入的样本（cache/.../open_perfectblend_500k/tokenized.arrow，
478,072 条），用 input_ids[:prompt_len] 还原 prompt，保证与训练的 prompt 切分、
source 配比、长度过滤 100% 一致。

输出格式与 cache/gsm8k.jsonl 一致：每行 {"turns": [<完整 prompt 文本>]}，
turns 单个元素即训练实际输入的完整 prompt（含多轮对话历史）。

用法:
    python scripts/sample_train_eval_from_arrow.py \
        --arrow cache/train/dflash/qwen3_8b_open_perfectblend_500k/tokenized.arrow \
        --tokenizer /home/runke.zhong/research/models/Qwen3-8B \
        --n 128 --seed 42 --out cache/open_perfectblend_train_in.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.ipc as ipc


def read_arrow(path: Path):
    with path.open("rb") as handle:
        return ipc.open_file(handle).read_all()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arrow", required=True, help="训练用 tokenized.arrow 路径")
    ap.add_argument("--tokenizer", required=True, help="tokenizer 路径（用于 decode）")
    ap.add_argument("--out", required=True, help="输出 jsonl 路径")
    ap.add_argument("--n", type=int, default=128, help="抽样条数")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（与训练采样无关，仅控制本次抽样）")
    ap.add_argument("--include-meta", action="store_true", help="额外写入 source/row_index/prompt_len 便于排查")
    args = ap.parse_args()

    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise SystemExit("需要 transformers：pip install transformers") from exc

    table = read_arrow(Path(args.arrow))
    n_total = table.num_rows
    print(f"读取训练 arrow: {args.arrow}  共 {n_total} 条训练样本")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    n = min(args.n, n_total)
    rng = random.Random(args.seed)
    picks = sorted(rng.sample(range(n_total), n))

    # 一次性转 pylist 再按下标取，避免逐行 slice。
    rows = table.take(picks).to_pylist()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for r in rows:
            ids = r["input_ids"]
            prompt_len = int(r["prompt_len"])
            prompt_text = tokenizer.decode(ids[:prompt_len], skip_special_tokens=True)
            record = {"turns": [prompt_text]}
            if args.include_meta:
                meta = {}
                try:
                    meta = json.loads(r.get("metadata") or "{}")
                except json.JSONDecodeError:
                    meta = {}
                record["source"] = r.get("source")
                record["row_index"] = meta.get("row_index")
                record["prompt_len"] = prompt_len
                record["total_len"] = len(ids)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"完成: 写入 {n} 条训练内样本 -> {out_path}")


if __name__ == "__main__":
    main()
