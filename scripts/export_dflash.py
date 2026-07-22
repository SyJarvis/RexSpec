#!/usr/bin/env python3
"""Export a canonical DFlash inference artifact for SGLang and vLLM."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


EXPECTED_TARGET_LAYERS = [1, 9, 17, 25, 33]
INFERENCE_PATTERNS = (
    "*.safetensors",
    "*.safetensors.index.json",
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _copy_or_link(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def export_checkpoint(source: Path, output: Path) -> None:
    config_path = source / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint config: {config_path}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    dflash_config = config.get("dflash_config") or {}
    errors = []
    if config.get("num_hidden_layers") != 5:
        errors.append(f"num_hidden_layers={config.get('num_hidden_layers')!r}, expected 5")
    if dflash_config.get("mask_token_id") != 151669:
        errors.append(
            f"mask_token_id={dflash_config.get('mask_token_id')!r}, expected 151669"
        )
    if dflash_config.get("block_size") != 16:
        errors.append(f"block_size={dflash_config.get('block_size')!r}, expected 16")
    if dflash_config.get("target_layer_ids") != EXPECTED_TARGET_LAYERS:
        errors.append(
            f"target_layer_ids={dflash_config.get('target_layer_ids')!r}, "
            f"expected {EXPECTED_TARGET_LAYERS}"
        )
    if dflash_config.get("variant") not in {None, "dflash", "dflash_base"}:
        errors.append(f"unsupported variant={dflash_config.get('variant')!r}")
    if errors:
        raise ValueError(
            "Checkpoint does not implement the canonical DFlash contract:\n- "
            + "\n- ".join(errors)
        )

    output.mkdir(parents=True)
    copied: set[str] = set()
    for pattern in INFERENCE_PATTERNS:
        for source_path in source.glob(pattern):
            if source_path.name in copied:
                continue
            _copy_or_link(source_path, output / source_path.name)
            copied.add(source_path.name)
    if not any(name.endswith(".safetensors") for name in copied):
        shutil.rmtree(output)
        raise FileNotFoundError(f"No safetensors weights found in {source}")

    config["architectures"] = ["DFlashDraftModel"]
    config["block_size"] = dflash_config["block_size"]
    dflash_config["variant"] = "dflash"
    config["dflash_config"] = dflash_config
    (output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Exported backend-neutral DFlash artifact: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Source RexSpec checkpoint")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory (default: <checkpoint>-inference)",
    )
    args = parser.parse_args()
    source = args.checkpoint.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output
        else source.with_name(f"{source.name}-inference")
    )
    export_checkpoint(source, output)


if __name__ == "__main__":
    main()
