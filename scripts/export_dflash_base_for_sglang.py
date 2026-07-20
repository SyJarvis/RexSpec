#!/usr/bin/env python3
"""Export a RexSpec dflash_base checkpoint for SGLang."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


EXPECTED_TARGET_LAYERS = [1, 9, 17, 25, 33]


def _copy_or_link(source: str, destination: str) -> str:
    """Hard-link checkpoint files, falling back to a regular copy."""
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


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
    if errors:
        raise ValueError("Checkpoint does not match the Qwen3-8B DFlash base contract:\n- " + "\n- ".join(errors))

    shutil.copytree(source, output, copy_function=_copy_or_link)
    output_config_path = output / "config.json"
    output_config_path.unlink()
    config["architectures"] = ["DFlashDraftModel"]
    config["block_size"] = dflash_config["block_size"]
    output_config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Exported SGLang checkpoint: {output}")
    print('architectures: ["DFlashDraftModel"]')


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a RexSpec Qwen3-8B dflash_base checkpoint for SGLang."
    )
    parser.add_argument("checkpoint", type=Path, help="Source RexSpec checkpoint")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory (default: <checkpoint>-sglang)",
    )
    args = parser.parse_args()

    source = args.checkpoint.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output
        else source.with_name(f"{source.name}-sglang")
    )
    export_checkpoint(source, output)


if __name__ == "__main__":
    main()
