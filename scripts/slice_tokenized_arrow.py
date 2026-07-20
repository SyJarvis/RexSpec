#!/usr/bin/env python3
"""Write the first N rows of a tokenized Arrow dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--num-samples", type=int, required=True)
    args = parser.parse_args()

    batches: list[pa.RecordBatch] = []
    num_rows = 0
    with args.input.open("rb") as handle:
        with ipc.open_file(handle) as reader:
            schema = reader.schema
            for batch_index in range(reader.num_record_batches):
                remaining = args.num_samples - num_rows
                if remaining <= 0:
                    break
                batch = reader.get_batch(batch_index).slice(0, remaining)
                batches.append(batch)
                num_rows += batch.num_rows

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        with ipc.new_file(handle, schema) as writer:
            for batch in batches:
                writer.write_batch(batch)
    print(f"Wrote {num_rows} rows to {args.output}")


if __name__ == "__main__":
    main()
