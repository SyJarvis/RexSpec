#!/usr/bin/env python
"""Launch vLLM for RexSpec online hidden-state training."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings


def main() -> None:
    args, vllm_args = _parse_args()
    if "--" in vllm_args:
        vllm_args.remove("--")

    try:
        from transformers import AutoConfig
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("scripts/launch_vllm.py requires `transformers`.") from exc

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if hasattr(config, "text_config"):
        config = config.text_config
    num_hidden_layers = int(config.num_hidden_layers)

    target_layer_ids, vllm_layer_ids = _resolve_target_layer_ids(
        target_layer_ids=args.target_layer_ids,
        num_hidden_layers=num_hidden_layers,
        include_last_layer=args.include_last_layer,
    )

    speculative_config = {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {
            "hf_config": {"eagle_aux_hidden_state_layer_ids": vllm_layer_ids},
        },
    }
    kv_transfer_config = {
        "kv_connector": "ExampleHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"shared_storage_path": args.hidden_states_path},
    }

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        args.model,
        "--speculative_config",
        json.dumps(speculative_config),
        "--kv_transfer_config",
        json.dumps(kv_transfer_config),
        *vllm_args,
    ]
    if "--no-enable-chunked-prefill" not in cmd:
        cmd.append("--no-enable-chunked-prefill")
    if (
        "--enable-prefix-caching" not in cmd
        and "--no-enable-prefix-caching" not in cmd
    ):
        cmd.append("--no-enable-prefix-caching")

    print("Running command:")
    print(" ".join(cmd))
    print(f"RexSpec dflash_target_layer_ids={target_layer_ids}")
    print(f"RexSpec target_layer_ids_for_vllm={vllm_layer_ids}")

    if not args.dry_run:
        os.execvp(cmd[0], cmd)  # noqa: S606


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Launch vLLM with hidden-state extraction enabled for RexSpec online training.",
        usage=(
            "launch_vllm.py [-h] MODEL [--hidden-states-path PATH] "
            "[--target-layer-ids IDS [IDS ...]] -- *VLLM_ARGS"
        ),
    )
    parser.add_argument("model", help="Target model path or Hugging Face id.")
    parser.add_argument(
        "--hidden-states-path",
        default="/tmp/rexspec_vllm_hidden_states",
        help="Directory where vLLM writes hidden-state safetensors.",
    )
    parser.add_argument(
        "--target-layer-ids",
        type=int,
        nargs="+",
        help=(
            "Space-separated target hidden layer ids for draft conditioning. "
            "Use the same ids in scripts/train.py --target-layer-ids."
        ),
    )
    parser.add_argument(
        "--include-last-layer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append num_hidden_layers for verifier hidden states. Default: true.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the vLLM command without executing it.")
    return parser.parse_known_args()


def _resolve_target_layer_ids(
    *,
    target_layer_ids: list[int] | None,
    num_hidden_layers: int,
    include_last_layer: bool,
) -> tuple[list[int], list[int]]:
    if target_layer_ids is None:
        target_layer_ids = [2, num_hidden_layers // 2, num_hidden_layers - 3]
        warnings.warn(
            f"No --target-layer-ids provided; using EAGLE-3-style defaults {target_layer_ids}. "
            "Pass explicit ids for reproducible RexSpec training.",
            stacklevel=2,
        )
    else:
        target_layer_ids = list(target_layer_ids)

    if any(layer_id < 0 or layer_id >= num_hidden_layers for layer_id in target_layer_ids):
        raise ValueError(
            "DFlash target layer ids must be in "
            f"[0, {num_hidden_layers - 1}], got {target_layer_ids}."
        )
    vllm_layer_ids = [layer_id + 1 for layer_id in target_layer_ids]
    if include_last_layer:
        vllm_layer_ids.append(num_hidden_layers)
    return target_layer_ids, vllm_layer_ids


if __name__ == "__main__":
    main()
