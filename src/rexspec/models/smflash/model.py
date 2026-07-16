"""SMFlash draft model — compressed hidden size + semi-autoregressive block drafting.

This is the *main-line* design: a drop-in compressed variant of the original
DFlash draft model (`rexspec.models.dflash.qwen3`). The only thing it changes
relative to the original is the draft hidden size — everything else (training
contract, generation contract, the semi-AR attention structure) is kept
identical so the existing trainer (`rexspec.train.dflash._dflash_block_kl`) and
generation code (`rexspec.models.dflash.qwen3.generation.dflash_generate`) work
unchanged.

What "compressed" means here:
    config.hidden_size is the *draft* hidden size (e.g. 1536), not the target's
    (4096 for Qwen3-8B). The draft transformer runs entirely in this smaller
    space, and three bare Linear layers do the bridging:

        target space (4096) -> draft space (1536)  : noise_fc, fc
        draft space (1536)  -> target space (4096) : to_target

Semi-autoregressive structure (copied verbatim from the original DFlash):
    Q   comes from the block tokens only;
    K/V come from cat([context_condition, block_tokens]);
    attention_mask is None, so eager attention applies no causal mask — block
    tokens attend to each other bidirectionally, while only attending *to*
    (never from) the context condition. That is what makes this semi-AR.

Config convention (see make_smflash_config below):
    config.hidden_size          = draft_hidden_size     (e.g. 1536)
    config.num_hidden_layers    = draft_layers          (e.g. 5)
    config.num_attention_heads  = draft_heads           (e.g. 12)
    config.num_key_value_heads  = draft_kv_heads        (e.g. 4)
    config.intermediate_size    = draft_intermediate    (e.g. 4096)
    config.head_dim             = hidden_size // heads  (forced)
    config.block_size           = block_size            (e.g. 16)
    config.dflash_config = {
        "target_hidden_size": 4096,
        "target_layer_ids":   [1, 9, 17, 25, 33],
        "num_anchor_layers":  5,
        "block_size":         16,
        "mask_token_id":      <id>,
    }
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
from typing_extensions import Unpack
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    FlashAttentionKwargs,
    GradientCheckpointingLayer,
    Qwen3Config,
    Qwen3MLP,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)


# ---------------------------------------------------------------------------
# Helpers (mirrors rexspec.models.dflash.base, kept local to avoid coupling)
# ---------------------------------------------------------------------------


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """Choose approximately even target layers for the anchor condition.

    Matches `rexspec.models.dflash.base.build_target_layer_ids`: skip the very
    first and last few target layers, then spread evenly across depth.
    """
    if num_target_layers < 1:
        raise ValueError("num_target_layers must be >= 1.")
    if num_draft_layers < 1:
        raise ValueError("num_draft_layers must be >= 1.")
    if num_draft_layers == 1:
        return [num_target_layers // 2]

    start = 1
    end = max(start, num_target_layers - 3)
    span = end - start
    return [
        int(round(start + (idx * span) / (num_draft_layers - 1)))
        for idx in range(num_draft_layers)
    ]


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim: int = 1):
    """Apply RoPE to q and k. Same form as the original DFlash attention."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# Semi-autoregressive attention (compressed draft space)
# ---------------------------------------------------------------------------


class Qwen3SMFlashAttention(nn.Module):
    """Asymmetric semi-AR attention in the compressed draft hidden space.

    Q   : block tokens (hidden_states)            -> [B, q_len, num_q*head_dim]
    K/V : cat([context_condition, block tokens])  -> [B, ctx_len + q_len, num_kv*head_dim]

    attention_mask is passed straight through; the caller leaves it None during
    block drafting, which makes eager attention fully unmasked — i.e. block
    tokens attend bidirectionally to each other and to the context. This is the
    semi-autoregressive structure from the original DFlash, unchanged except
    that every projection now lives in draft_hidden_size instead of 4096.
    """

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        # In the compressed draft, head_dim must equal hidden_size // num_heads
        # so that q_proj(hidden_size -> num_heads*head_dim) is consistent.
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        if self.head_dim != config.hidden_size // config.num_attention_heads:
            raise ValueError(
                f"Compressed draft requires head_dim == hidden_size // num_attention_heads "
                f"(got head_dim={self.head_dim}, hidden_size={config.hidden_size}, "
                f"num_attention_heads={config.num_attention_heads}). "
                f"Fix draft_config.head_dim = {config.hidden_size // config.num_attention_heads}."
            )
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False

        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        layer_types = getattr(config, "layer_types", None)
        if (
            layer_types is not None
            and layer_idx < len(layer_types)
            and layer_types[layer_idx] == "sliding_attention"
        ):
            self.sliding_window = getattr(config, "sliding_window", None)
        else:
            self.sliding_window = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """hidden_states: [B, q_len, draft_hidden_size]; target_hidden: [B, ctx_len, draft_hidden_size]."""
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]

        q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, -1, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)  # [B, num_q, q_len, head_dim]

        # Asymmetric attention: K/V come from both context and block.
        k = self.k_proj(torch.cat([target_hidden, hidden_states], dim=1))
        v = self.v_proj(torch.cat([target_hidden, hidden_states], dim=1))
        k = k.view(bsz, ctx_len + q_len, -1, self.head_dim)
        v = v.view(bsz, ctx_len + q_len, -1, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)  # [B, num_kv, ctx_len+q_len, head_dim]

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)

        attn_fn: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attn_fn = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attn_fn(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Qwen3SMFlashDecoderLayer(GradientCheckpointingLayer):
    """Standard pre-norm decoder layer using Qwen3SMFlashAttention + Qwen3MLP."""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3SMFlashAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.FloatTensor]]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class SMFlashDraftModel(Qwen3PreTrainedModel):
    """Compressed semi-autoregressive DFlash draft model for Qwen3 targets.

    Convention:
        config.hidden_size                 : draft hidden size (e.g. 1536)
        config.dflash_config["target_hidden_size"] : target hidden size (e.g. 4096)

    The forward signature mirrors the original Qwen3DFlashDraftModel so that the
    existing trainer and generation code call it unchanged. Output is projected
    back to target_hidden_size so target.lm_head can be reused directly.
    """

    config_class = Qwen3Config
    _no_split_modules = ["Qwen3SMFlashDecoderLayer"]

    target_architecture = "qwen3"

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__(config)
        self.config = config
        dflash_cfg = getattr(config, "dflash_config", {}) or {}

        target_hidden_size = dflash_cfg.get("target_hidden_size", config.hidden_size)
        self.target_hidden_size = target_hidden_size

        self.target_layer_ids = dflash_cfg.get(
            "target_layer_ids",
            build_target_layer_ids(config.num_target_layers, config.num_hidden_layers),
        )
        self.block_size = dflash_cfg.get(
            "block_size", getattr(config, "block_size", None)
        )
        self.mask_token_id = dflash_cfg.get("mask_token_id", None)

        draft_hidden_size = config.hidden_size
        num_anchor_layers = len(self.target_layer_ids)

        # Bridge layers between target space and draft space — bare Linears,
        # matching the original DFlash `fc` style (no gating, no extra norms
        # beyond the shared hidden_norm).
        # Target condition: concat(anchor layers) [num_anchor*target_hidden] -> draft_hidden.
        self.fc = nn.Linear(num_anchor_layers * target_hidden_size, draft_hidden_size, bias=False)
        self.hidden_norm = Qwen3RMSNorm(draft_hidden_size, eps=config.rms_norm_eps)
        # Noise embedding: target_hidden -> draft_hidden.
        self.noise_fc = nn.Linear(target_hidden_size, draft_hidden_size, bias=False)
        # Output: draft_hidden -> target_hidden, so target.lm_head is reusable.
        self.to_target = nn.Linear(draft_hidden_size, target_hidden_size, bias=False)

        # Draft transformer — runs entirely in draft_hidden space.
        self.layers = nn.ModuleList(
            [Qwen3SMFlashDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(draft_hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

        self.post_init()

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Run one semi-AR block forward.

        Args:
            position_ids: [B, ctx_len + block_size] absolute positions of
                cat([context, block]).
            noise_embedding: [B, block_size, target_hidden_size] — the block's
                token embeddings (from target.model.embed_tokens).
            target_hidden: [B, ctx_len, num_anchor*target_hidden_size] — the
                concatenated anchor-layer hidden states used as the condition.
            attention_mask: passed through; None during block drafting gives the
                bidirectional-in-block semi-AR behavior.

        Returns:
            [B, block_size, target_hidden_size] — ready for target.lm_head.
        """
        # 1. Bridge into draft space.
        hidden_states = self.noise_fc(noise_embedding)                  # [B, block, draft]
        ctx = self.hidden_norm(self.fc(target_hidden))                  # [B, ctx,   draft]

        # 2. Draft transformer with semi-AR attention.
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=ctx,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        # 3. Bridge back to target space.
        hidden_states = self.norm(hidden_states)
        return self.to_target(hidden_states)                            # [B, block, target_hidden]


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------


def make_smflash_config(
    target_config: Qwen3Config,
    draft_hidden_size: int = 1536,
    draft_num_layers: int = 5,
    draft_num_attention_heads: int = 12,
    draft_num_key_value_heads: int = 4,
    draft_intermediate_size: int = 4096,
    block_size: int = 16,
    target_layer_ids: Optional[list[int]] = None,
    mask_token_id: Optional[int] = None,
) -> Qwen3Config:
    """Build a draft Qwen3Config from a target config without mutating it.

    Sets the compressed-draft convention: config.hidden_size is the draft hidden
    size, head_dim is forced to hidden_size // heads, and the bridge dimensions
    are recorded in dflash_config for the model to read back.
    """
    draft_config = Qwen3Config(**target_config.to_dict())

    target_hidden_size = target_config.hidden_size
    target_num_layers = target_config.num_hidden_layers

    draft_config.hidden_size = draft_hidden_size
    draft_config.num_hidden_layers = draft_num_layers
    draft_config.num_attention_heads = draft_num_attention_heads
    draft_config.num_key_value_heads = draft_num_key_value_heads
    draft_config.intermediate_size = draft_intermediate_size
    draft_config.block_size = block_size

    # head_dim must equal hidden_size // num_heads for the compressed projections.
    draft_config.head_dim = draft_hidden_size // draft_num_attention_heads

    # Match layer_types (and related) to the draft depth.
    if hasattr(draft_config, "layer_types") and draft_config.layer_types is not None:
        base_type = draft_config.layer_types[0] if len(draft_config.layer_types) > 0 else "full_attention"
        draft_config.layer_types = [base_type for _ in range(draft_num_layers)]

    if target_layer_ids is None:
        target_layer_ids = build_target_layer_ids(target_num_layers, draft_num_layers)

    draft_config.num_target_layers = target_num_layers
    draft_config.dflash_config = {
        "target_hidden_size": target_hidden_size,
        "target_layer_ids": target_layer_ids,
        "num_anchor_layers": len(target_layer_ids),
        "block_size": block_size,
        "mask_token_id": mask_token_id,
    }

    return draft_config


__all__ = [
    "SMFlashDraftModel",
    "Qwen3SMFlashAttention",
    "Qwen3SMFlashDecoderLayer",
    "build_target_layer_ids",
    "make_smflash_config",
]
