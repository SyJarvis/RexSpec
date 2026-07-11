"""
DFlash draft model with compressed hidden size + iterative block refinement.

This file is a complete, drop-in style implementation based on the uploaded
Qwen3 DFlash draft code.

Core changes compared with the original DFlashDraftModel:
1. config.hidden_size is treated as draft_hidden_size, not target_hidden_size.
2. target hidden states are compressed:
       concat(anchor target layers) -> draft_hidden_size
3. target token embeddings/noise embeddings are compressed:
       target_hidden_size -> draft_hidden_size
4. draft transformer runs in the smaller draft hidden space.
5. output is projected back:
       draft_hidden_size -> target_hidden_size
   so target.lm_head can still be reused.
6. block drafting supports iterative refinement before target verification.

Expected config convention:
    draft_config.hidden_size = draft_hidden_size, e.g. 1536
    draft_config.num_attention_heads = draft_heads, e.g. 12
    draft_config.num_key_value_heads = draft_kv_heads, e.g. 4
    draft_config.intermediate_size = draft_intermediate_size, e.g. 4096
    draft_config.num_hidden_layers = draft_layers, e.g. 5
    draft_config.block_size = block_size, e.g. 8

    draft_config.dflash_config = {
        "target_hidden_size": 6144,
        "target_layer_ids": [2, 18, 33],
        "mask_token_id": mask_token_id,
        "max_refine_steps": 3,
    }

Important:
    This code focuses on inference/model structure. Training loss is not included
    because the original uploaded code also focuses on generation and model forward.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Callable, Optional

import torch
from torch import nn
from typing_extensions import Unpack

from transformers import DynamicCache
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast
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
# Model utilities
# ---------------------------------------------------------------------------


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """
    Build default target layer ids for anchor hidden states.

    This mirrors the original DFlash helper: choose several target layers across
    the target model depth, skipping very early and very late layers.
    """
    if num_draft_layers == 1:
        return [num_target_layers // 2]

    start = 1
    end = num_target_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]


def extract_context_feature(
    hidden_states: list[torch.Tensor],
    layer_ids: Optional[list[int]],
) -> torch.Tensor:
    """
    Extract and concatenate target model hidden states from selected layers.

    HF returns hidden_states with an embedding offset, so layer k is usually
    hidden_states[k + 1].
    """
    if layer_ids is None:
        raise ValueError("layer_ids must not be None")

    offset = 1
    selected_states = [hidden_states[layer_id + offset] for layer_id in layer_ids]
    return torch.cat(selected_states, dim=-1)


def sample(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
    """
    Greedy sample when temperature == 0; multinomial sample otherwise.

    logits: [B, T, V]
    return: [B, T]
    """
    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)

    bsz, seq_len, vocab_size = logits.shape
    logits = logits.view(-1, vocab_size) / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(bsz, seq_len)


def _cuda_time() -> float:
    """CUDA-synchronized wall clock timing for profiling."""
    torch.cuda.synchronize()
    return time.perf_counter()


def _get_model_device(model: nn.Module) -> torch.device:
    """Robustly get device from HF model."""
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


# ---------------------------------------------------------------------------
# Rotary position embedding helper
# ---------------------------------------------------------------------------


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim: int = 1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# Compression modules
# ---------------------------------------------------------------------------


class GatedTargetHiddenCompressor(nn.Module):
    """
    Compress concatenated target hidden states.

    Input:
        target_hidden: [B, T_ctx, num_anchor_layers * target_hidden_size]

    Output:
        compressed: [B, T_ctx, draft_hidden_size]
    """

    def __init__(self, config: Qwen3Config, num_target_layers_used: int):
        super().__init__()
        dflash_cfg = getattr(config, "dflash_config", {}) or {}

        self.target_hidden_size = dflash_cfg.get("target_hidden_size", config.hidden_size)
        self.draft_hidden_size = config.hidden_size
        self.in_features = num_target_layers_used * self.target_hidden_size

        self.in_norm = Qwen3RMSNorm(self.in_features, eps=config.rms_norm_eps)
        self.value_proj = nn.Linear(self.in_features, self.draft_hidden_size, bias=False)
        self.gate_proj = nn.Linear(self.in_features, self.draft_hidden_size, bias=False)
        self.out_norm = Qwen3RMSNorm(self.draft_hidden_size, eps=config.rms_norm_eps)

    def forward(self, target_hidden: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(target_hidden)
        value = self.value_proj(x)
        gate = torch.sigmoid(self.gate_proj(x))
        return self.out_norm(value * gate)


class GatedNoiseCompressor(nn.Module):
    """
    Compress target token embeddings/noise embeddings.

    Input:
        noise_embedding: [B, T_block, target_hidden_size]

    Output:
        compressed: [B, T_block, draft_hidden_size]
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()
        dflash_cfg = getattr(config, "dflash_config", {}) or {}

        self.target_hidden_size = dflash_cfg.get("target_hidden_size", config.hidden_size)
        self.draft_hidden_size = config.hidden_size

        self.in_norm = Qwen3RMSNorm(self.target_hidden_size, eps=config.rms_norm_eps)
        self.value_proj = nn.Linear(self.target_hidden_size, self.draft_hidden_size, bias=False)
        self.gate_proj = nn.Linear(self.target_hidden_size, self.draft_hidden_size, bias=False)
        self.out_norm = Qwen3RMSNorm(self.draft_hidden_size, eps=config.rms_norm_eps)

    def forward(self, noise_embedding: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(noise_embedding)
        value = self.value_proj(x)
        gate = torch.sigmoid(self.gate_proj(x))
        return self.out_norm(value * gate)


class DraftToTargetProjector(nn.Module):
    """
    Project draft hidden states back to target hidden size.

    This allows us to keep using target.lm_head, so we do not modify the vocab
    head in this version.
    """

    def __init__(self, config: Qwen3Config):
        super().__init__()
        dflash_cfg = getattr(config, "dflash_config", {}) or {}

        self.draft_hidden_size = config.hidden_size
        self.target_hidden_size = dflash_cfg.get("target_hidden_size", config.hidden_size)

        self.norm = Qwen3RMSNorm(self.draft_hidden_size, eps=config.rms_norm_eps)
        self.proj = nn.Linear(self.draft_hidden_size, self.target_hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(hidden_states))


# ---------------------------------------------------------------------------
# Compressed DFlash attention and decoder layer
# ---------------------------------------------------------------------------


class Qwen3CompressedDFlashAttention(nn.Module):
    """
    DFlash attention in the compressed draft hidden space.

    Same basic idea as the original code:
        q comes from noisy/block hidden states;
        k/v come from concat(target_hidden_condition, noisy/block hidden states).

    Difference:
        both target_hidden and hidden_states are already projected into
        draft_hidden_size.
    """

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        # In the compressed draft we assume head_dim == hidden_size // num_heads,
        # because q_proj maps hidden_size -> num_heads * head_dim. If a target's
        # head_dim was copied through (GQA models often set head_dim explicitly
        # and != hidden/heads), the projections would silently disagree with
        # hidden_size. Make the assumption explicit and fail fast otherwise.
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
        if layer_types is not None and layer_idx < len(layer_types) and layer_types[layer_idx] == "sliding_attention":
            self.sliding_window = getattr(config, "sliding_window", None)
        else:
            self.sliding_window = None

    def _project_kv(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project hidden -> per-head K, V (normed, NOT rotated).

        Shared by the query forward (block tokens) and precompute_context_kv
        (context tokens). Returns [B, seq, num_kv_heads, head_dim].
        """
        bsz, seq = hidden.shape[:-1]
        num_kv_heads = self.num_key_value_heads
        k = self.k_proj(hidden).view(bsz, seq, num_kv_heads, self.head_dim)
        v = self.v_proj(hidden).view(bsz, seq, num_kv_heads, self.head_dim)
        k = self.k_norm(k)
        return k, v

    def precompute_context_kv(
        self,
        context_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Cache,
        cache_position: torch.LongTensor,
    ) -> None:
        """Project context tokens to K/V, apply their OWN RoPE, and write into
        the draft KV cache once. Mirrors DFlash's precompute_and_store_context_kv.

        Context tokens occupy absolute positions distinct from the query block,
        so they must be rotated with their own cos/sin BEFORE entering the cache.
        Once cached, query forwards read them back for free (no re-projection).

        Args:
            context_hidden: [B, T_ctx, draft_hidden_size] (already compressed).
            position_embeddings: (cos, sin) for the context positions.
            past_key_values: the persistent draft DynamicCache.
            cache_position: absolute positions of these context tokens.
        """
        k_ctx, v_ctx = self._project_kv(context_hidden)
        cos, sin = position_embeddings
        # apply_rotary_pos_emb expects [B, heads, seq, head_dim]; here we only
        # need to rotate k (q is irrelevant for cached context).
        _, k_ctx = apply_rotary_pos_emb(
            k_ctx.transpose(1, 2), k_ctx.transpose(1, 2), cos, sin
        )
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        past_key_values.update(k_ctx, v_ctx.transpose(1, 2), self.layer_idx, cache_kwargs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Query-only attention. Context K/V must already be in the cache (see
        precompute_context_kv). Historical K/V is read back via past_key_values."""
        bsz, q_len = hidden_states.shape[:-1]
        num_q_heads = self.num_attention_heads

        # Query-block projections only — no context re-projection here.
        q = self.q_proj(hidden_states).view(bsz, q_len, num_q_heads, self.head_dim)
        k, v = self._project_kv(hidden_states)
        q = self.q_norm(q)

        # RoPE on the block positions for both q and k.
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v.transpose(1, 2), self.layer_idx, cache_kwargs)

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


class Qwen3CompressedDFlashDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3CompressedDFlashAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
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


class FastFlashDraftModel(Qwen3PreTrainedModel):
    """
    Compressed hidden-size + iterative-refinement DFlash draft model.

    Convention:
        config.hidden_size: draft hidden size.
        config.dflash_config["target_hidden_size"]: target model hidden size.
    """

    config_class = Qwen3Config
    _no_split_modules = ["Qwen3CompressedDFlashDecoderLayer"]

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__(config)
        self.config = config
        dflash_cfg = getattr(config, "dflash_config", {}) or {}

        self.target_layer_ids = dflash_cfg.get(
            "target_layer_ids",
            build_target_layer_ids(config.num_target_layers, config.num_hidden_layers),
        )
        self.block_size = config.block_size
        self.mask_token_id = dflash_cfg.get("mask_token_id", None)
        self.max_refine_steps = int(dflash_cfg.get("max_refine_steps", 4))

        self.target_compressor = GatedTargetHiddenCompressor(config, len(self.target_layer_ids))
        self.noise_compressor = GatedNoiseCompressor(config)

        self.refine_step_embed = nn.Embedding(self.max_refine_steps, config.hidden_size)
        self.confidence_embed = nn.Linear(1, config.hidden_size, bias=False)

        self.layers = nn.ModuleList(
            [Qwen3CompressedDFlashDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.to_target_hidden = DraftToTargetProjector(config)

        # Confidence head is optional. In generate below, we use max-softmax
        # confidence from target.lm_head logits because it is directly tied to
        # the predicted token distribution. This head can be used for training.
        self.confidence_head = nn.Linear(config.hidden_size, 1, bias=False)

        self.post_init()

    def precompute_context_kv(
        self,
        context_hidden: torch.Tensor,
        ctx_position_ids: torch.LongTensor,
        past_key_values: Cache,
        target_hidden_is_compressed: bool = False,
    ) -> None:
        """Project incremental context hidden states to K/V and write them into
        the draft KV cache once, per layer. Mirrors DFlash's
        precompute_and_store_context_kv.

        This is the ONLY place context K/V is computed — the query forward reads
        it back from the cache. Call this before the first refine step of a block
        and whenever new confirmed tokens need to enter the cache.

        Args:
            context_hidden:
                [B, T_ctx, num_anchor*target_hidden_size] if not compressed,
                else [B, T_ctx, draft_hidden_size]. Incremental — only the
                tokens confirmed THIS step, not the full history (history is
                already in the cache).
            ctx_position_ids:
                [B, T_ctx] absolute positions of these context tokens.
            past_key_values: the persistent draft DynamicCache.
        """
        if not target_hidden_is_compressed:
            context_hidden = self.target_compressor(context_hidden)
        ctx_position_embeddings = self.rotary_emb(context_hidden, ctx_position_ids)
        ctx_len = ctx_position_ids.shape[1]
        cache_position = torch.arange(ctx_len, device=ctx_position_ids.device)
        for layer in self.layers:
            layer.self_attn.precompute_context_kv(
                context_hidden,
                ctx_position_embeddings,
                past_key_values,
                cache_position,
            )

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        refinement_step: int | torch.LongTensor = 0,
        suffix_confidence: Optional[torch.Tensor] = None,
        target_hidden_is_compressed: bool = False,
        return_confidence: bool = False,
        **kwargs,
    ):
        """
        Query-block forward. Historical context K/V is read from past_key_values
        (the draft KV cache); it is NOT re-projected here. Use precompute_context_kv()
        to write context K/V into the cache before the first refine step.

        Args:
            position_ids:
                [B, T_block] absolute positions of the block tokens.

            noise_embedding:
                [B, T_block, target_hidden_size]
                Usually from target.model.embed_tokens(block_output_ids).

            past_key_values:
                The persistent draft DynamicCache. Must already contain the
                context K/V (written by precompute_context_kv) for the block to
                attend over history.

            suffix_confidence:
                Optional [B, T_block]. Confidence conditioning for current
                block initialization. Use 1 for the first anchor token and
                previous suffix confidences for positions 1:.

        Returns:
            default:
                [B, T_block, target_hidden_size], directly usable by target.lm_head.
            if return_confidence=True:
                SimpleNamespace(hidden_states, draft_hidden_states, confidence_logits)
        """
        if noise_embedding is None:
            raise ValueError("noise_embedding is required")
        if past_key_values is None:
            raise ValueError(
                "past_key_values (draft KV cache) is required; context K/V must be "
                "precomputed into it via precompute_context_kv() before forward()."
            )

        bsz, seq_len = noise_embedding.shape[:2]
        device = noise_embedding.device

        hidden_states = self.noise_compressor(noise_embedding)

        # target_hidden is unused in the query forward — context K/V already
        # lives in the cache. We accept it only for API compatibility and to
        # allow the caller to pass it during precompute (handled separately).
        del target_hidden, target_hidden_is_compressed

        if isinstance(refinement_step, int):
            step_ids = torch.full((bsz, seq_len), refinement_step, dtype=torch.long, device=device)
        else:
            step_ids = refinement_step.to(device)
            if step_ids.dim() == 0:
                step_ids = step_ids.view(1, 1).expand(bsz, seq_len)
            elif step_ids.dim() == 1:
                step_ids = step_ids[:, None].expand(bsz, seq_len)

        step_ids = step_ids.clamp(0, self.max_refine_steps - 1)
        hidden_states = hidden_states + self.refine_step_embed(step_ids)

        if suffix_confidence is not None:
            conf = suffix_confidence.to(hidden_states.dtype).clamp(0, 1).unsqueeze(-1)
            hidden_states = hidden_states + self.confidence_embed(conf)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        draft_hidden = self.norm(hidden_states)
        target_space_hidden = self.to_target_hidden(draft_hidden)

        if not return_confidence:
            return target_space_hidden

        return SimpleNamespace(
            hidden_states=target_space_hidden,
            draft_hidden_states=draft_hidden,
            confidence_logits=self.confidence_head(draft_hidden).squeeze(-1),
        )

    @torch.inference_mode()
    def refine_block(
        self,
        target: nn.Module,
        draft_kv_cache: Cache,
        block_output_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        temperature: float = 0.0,
        refine_steps: int = 2,
        confidence_threshold: float = 0.8,
        keep_high_confidence: bool = True,
        early_stop: bool = True,
    ) -> tuple[torch.LongTensor, torch.Tensor]:
        """
        Iteratively refine the suffix positions in one draft block before target verification.

        The context K/V must ALREADY be in draft_kv_cache (written by
        precompute_context_kv in dflash_generate). Each refinement forward reads
        that context from the cache and writes the block's query K/V, then we
        crop the cache back to the context length so the next refine step starts
        clean (query K/V from one guess must not accumulate for the next).

        Args:
            draft_kv_cache:
                The persistent draft DynamicCache. Must hold exactly the context
                K/V on entry; it is restored to that length on exit.

            block_output_ids:
                [B, block_size]. Position 0 is the already sampled/current anchor
                token. Positions 1: are MASK tokens or previous draft guesses.

            position_ids:
                [B, block_size]. Absolute positions for this block.

            refine_steps:
                Upper bound on refinement rounds. 1 means ordinary one-pass
                block draft.

            keep_high_confidence:
                If True, high-confidence suffix tokens from previous refinement
                rounds are kept; low-confidence positions are rewritten.

            early_stop:
                If True, stop as soon as every suffix position already exceeds
                confidence_threshold — no need to spend another backbone forward
                on a block the model is already sure about. This makes the draft
                cost adaptive: easy blocks pay 1 step, hard blocks pay up to
                refine_steps.

        Returns:
            refined_block_output_ids:
                [B, block_size]
            suffix_confidence:
                [B, block_size - 1]
        """
        if refine_steps < 1:
            raise ValueError("refine_steps must be >= 1")

        bsz, block_len = block_output_ids.shape
        if block_len < 2:
            empty_conf = torch.empty((bsz, 0), device=block_output_ids.device, dtype=torch.float32)
            return block_output_ids, empty_conf

        # Context length currently in the cache. We crop back to this after each
        # refine forward so query K/V from one guess never accumulates for the next.
        ctx_len = draft_kv_cache.get_seq_length()

        suffix_confidence = None

        for step in range(refine_steps):
            noise_embedding = target.model.embed_tokens(block_output_ids)

            if suffix_confidence is None:
                full_confidence = None
            else:
                anchor_conf = torch.ones(
                    (bsz, 1),
                    dtype=suffix_confidence.dtype,
                    device=suffix_confidence.device,
                )
                full_confidence = torch.cat([anchor_conf, suffix_confidence], dim=1)

            out = self.forward(
                noise_embedding=noise_embedding,
                position_ids=position_ids,
                past_key_values=draft_kv_cache,
                use_cache=True,
                refinement_step=step,
                suffix_confidence=full_confidence,
                return_confidence=True,
                is_causal=False,
            )

            # Restore the cache to context-only: drop this guess's query K/V so
            # the next refine step re-reads the same context without stale rows.
            draft_kv_cache.crop(ctx_len)

            # Predict suffix tokens only. This follows the original DFlash
            # convention: block_output_ids[:, 0] is the anchor; positions 1:
            # are proposed by draft model.
            suffix_hidden = out.hidden_states[:, 1:, :]
            draft_logits = target.lm_head(suffix_hidden)
            probs = torch.softmax(draft_logits, dim=-1)
            new_confidence, _ = probs.max(dim=-1)
            new_suffix = sample(draft_logits, temperature)

            if step == 0 or suffix_confidence is None or not keep_high_confidence:
                block_output_ids[:, 1:] = new_suffix
            else:
                update_mask = suffix_confidence < confidence_threshold
                block_output_ids[:, 1:] = torch.where(update_mask, new_suffix, block_output_ids[:, 1:])

                # For positions kept from the previous round, keep the old
                # confidence; for rewritten positions, use new confidence.
                new_confidence = torch.where(update_mask, new_confidence, suffix_confidence)

            suffix_confidence = new_confidence

            # Adaptive early exit: if no position needs rewriting and we have
            # already done at least one pass, the block is settled — skip the
            # remaining (identical-cost) refinement forwards.
            if early_stop and step + 1 < refine_steps:
                if keep_high_confidence and (suffix_confidence >= confidence_threshold).all():
                    break

        return block_output_ids, suffix_confidence

    @torch.inference_mode()
    def spec_generate(
        self,
        target: nn.Module,
        input_ids: torch.LongTensor,
        max_new_tokens: int,
        stop_token_ids: Optional[list[int]],
        temperature: float,
        block_size: Optional[int] = None,
        mask_token_id: Optional[int] = None,
        refine_steps: int = 2,
        confidence_threshold: float = 0.8,
        keep_high_confidence: bool = True,
        early_stop: bool = True,
        return_stats: bool = False,
    ):
        self.eval()
        return dflash_generate(
            model=self,
            target=target,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_token_ids,
            temperature=temperature,
            block_size=block_size,
            mask_token_id=mask_token_id,
            refine_steps=refine_steps,
            confidence_threshold=confidence_threshold,
            keep_high_confidence=keep_high_confidence,
            early_stop=early_stop,
            return_stats=return_stats,
        )


# Backward-compatible alias if your old code imports DFlashDraftModel.
DFlashDraftModel = FastFlashDraftModel


# ---------------------------------------------------------------------------
# Generation with iterative refinement
# ---------------------------------------------------------------------------


@torch.inference_mode()
def dflash_generate(
    model: FastFlashDraftModel,
    target: nn.Module,
    input_ids: torch.LongTensor,
    max_new_tokens: int,
    stop_token_ids: Optional[list[int]],
    temperature: float,
    block_size: Optional[int] = None,
    mask_token_id: Optional[int] = None,
    refine_steps: int = 2,
    confidence_threshold: float = 0.8,
    keep_high_confidence: bool = True,
    early_stop: bool = True,
    return_stats: bool = False,
):
    """
    Speculative generation with compressed + refined DFlash draft model.

    Compared with the uploaded original generate function, the one-pass draft:
        noise_embedding -> model -> target.lm_head -> sample
    is replaced by:
        model.refine_block(... refine_steps=N ...)

    Target verification is kept the same:
        - feed the candidate block to target model with target KV cache
        - compute posterior
        - accept the longest matching prefix
        - write target correction token at first rejected position

    NOTE on sampling: temperature is restricted to [0.0, 1.0]. Verification
    currently uses exact token equality between draft and target argmax, which
    is only statistically correct under greedy decoding (temperature == 0).
    For 0 < temperature <= 1.0, a proper probabilistic rejection sampler
    (target vs draft probability ratio) is required — not yet implemented, so
    such temperatures are rejected here rather than silently producing biased
    samples.
    """
    if not (0.0 <= temperature <= 1.0):
        raise ValueError(
            f"temperature must be in [0.0, 1.0], got {temperature}."
        )
    if temperature > 1e-5:
        raise NotImplementedError(
            "dflash_generate currently only supports greedy decoding (temperature=0). "
            "Sampling (0 < temperature <= 1.0) needs a probabilistic rejection sampler "
            "that is not wired in yet."
        )

    device = _get_model_device(target)
    input_ids = input_ids.to(device)

    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    block_size = model.block_size if block_size is None else block_size
    mask_token_id = model.mask_token_id if mask_token_id is None else mask_token_id
    if mask_token_id is None:
        raise ValueError("mask_token_id must be provided either in config.dflash_config or function arg")

    output_ids = torch.full(
        (input_ids.shape[0], max_length + block_size),
        mask_token_id,
        dtype=torch.long,
        device=device,
    )
    position_ids = torch.arange(output_ids.shape[1], device=device).unsqueeze(0).expand(input_ids.shape[0], -1)

    past_key_values_target = DynamicCache()

    prefill_start = _cuda_time() if return_stats else None
    output = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_key_values_target,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=block_size > 1,
    )

    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = sample(output.logits, temperature)

    # Draft KV cache: mirrors DFlash's draft cache. Context K/V is precomputed
    # here (incremental writes); query forwards read history from it. We keep it
    # in lockstep with the target cache via crop() so the draft and target share
    # one absolute position space.
    past_key_values_draft = DynamicCache()

    if block_size > 1:
        # Seed the draft cache with the prefill's context K/V (positions 0..N-1).
        prefill_ctx_hidden = extract_context_feature(output.hidden_states, model.target_layer_ids)
        prefill_ctx_positions = position_ids[:, :num_input_tokens]
        model.precompute_context_kv(
            context_hidden=prefill_ctx_hidden,
            ctx_position_ids=prefill_ctx_positions,
            past_key_values=past_key_values_draft,
        )

    time_to_first_token = _cuda_time() - prefill_start if return_stats else None

    decode_start = _cuda_time() if return_stats else None
    acceptance_lengths: list[int] = []
    draft_refine_times: list[float] = []
    start = num_input_tokens

    while start < max_length:
        # Candidate block begins with the already available anchor token at output_ids[:, start].
        # Suffix positions are mask tokens initially, or leftover values in output_ids buffer.
        block_output_ids = output_ids[:, start : start + block_size].clone()
        block_position_ids = position_ids[:, start : start + block_size]

        if block_size > 1:
            draft_start = _cuda_time() if return_stats else None
            block_output_ids, suffix_confidence = model.refine_block(
                target=target,
                draft_kv_cache=past_key_values_draft,
                block_output_ids=block_output_ids,
                position_ids=block_position_ids,
                temperature=temperature,
                refine_steps=refine_steps,
                confidence_threshold=confidence_threshold,
                keep_high_confidence=keep_high_confidence,
                early_stop=early_stop,
            )
            if return_stats:
                draft_refine_times.append(_cuda_time() - draft_start)

        output = target(
            block_output_ids,
            position_ids=block_position_ids,
            past_key_values=past_key_values_target,
            use_cache=True,
            output_hidden_states=block_size > 1,
        )

        posterior = sample(output.logits, temperature)

        # Longest accepted suffix prefix.
        # block_output_ids[:, 1] is accepted if it equals posterior[:, 0], etc.
        if block_size > 1:
            acceptance_length = (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        else:
            acceptance_length = 0

        # Commit accepted part plus the anchor token at block_output_ids[:, 0].
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[:, : acceptance_length + 1]

        # Write target correction token at the first rejected position.
        # If all suffix tokens are accepted, posterior[:, acceptance_length] is the
        # next target token after the whole block.
        if start + acceptance_length + 1 < output_ids.shape[1]:
            output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]

        start += acceptance_length + 1
        past_key_values_target.crop(start)
        acceptance_lengths.append(acceptance_length + 1)

        if block_size > 1:
            # Append THIS round's accepted tokens' context K/V into the draft
            # cache, so next round's draft attends over the full confirmed
            # history. Accepted tokens are the block's first (acceptance_length + 1)
            # positions; their hidden states come from this round's target forward.
            accepted_len = acceptance_length + 1
            new_ctx_hidden = extract_context_feature(
                output.hidden_states, model.target_layer_ids
            )[:, :accepted_len, :]
            new_ctx_positions = block_position_ids[:, :accepted_len]
            model.precompute_context_kv(
                context_hidden=new_ctx_hidden,
                ctx_position_ids=new_ctx_positions,
                past_key_values=past_key_values_draft,
            )
            # Keep draft cache length in lockstep with the target cache: both
            # now hold exactly `start` confirmed tokens. (Replaces DFlash's
            # seq_lens gating — HF has no seq_lens, so crop is the equivalent.)
            past_key_values_draft.crop(start)

        if stop_token_ids is not None:
            generated = output_ids[:, num_input_tokens : min(start + 1, output_ids.shape[1])]
            if any(stop_token_id in generated for stop_token_id in stop_token_ids):
                break

    output_ids = output_ids[:, : min(start + 1, max_length)]

    if stop_token_ids is not None:
        stop_token_tensor = torch.tensor(stop_token_ids, device=output_ids.device)
        stop_token_indices = torch.isin(output_ids[0][num_input_tokens:], stop_token_tensor).nonzero(as_tuple=True)[0]
        if stop_token_indices.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + stop_token_indices[0] + 1]

    if not return_stats:
        return output_ids

    num_output_tokens = output_ids.shape[1] - num_input_tokens
    total_decode_time = _cuda_time() - decode_start
    return SimpleNamespace(
        output_ids=output_ids,
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        time_to_first_token=time_to_first_token,
        time_per_output_token=total_decode_time / max(num_output_tokens, 1),
        acceptance_lengths=acceptance_lengths,
        draft_refine_times=draft_refine_times,
        avg_acceptance_length=sum(acceptance_lengths) / max(len(acceptance_lengths), 1),
        avg_draft_refine_time=sum(draft_refine_times) / max(len(draft_refine_times), 1) if draft_refine_times else None,
    )


# ---------------------------------------------------------------------------
# Optional config helper
# ---------------------------------------------------------------------------


def make_compressed_dflash_config(
    target_config: Qwen3Config,
    draft_hidden_size: int = 1536,
    draft_num_layers: int = 5,
    draft_num_attention_heads: int = 12,
    draft_num_key_value_heads: int = 4,
    draft_intermediate_size: int = 4096,
    block_size: int = 8,
    target_layer_ids: Optional[list[int]] = None,
    mask_token_id: Optional[int] = None,
    max_refine_steps: int = 3,
) -> Qwen3Config:
    """
    Convenience helper to construct a draft config from a target Qwen3 config.

    This avoids mutating target_config. You can remove this helper if you already
    build draft config elsewhere.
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

    # Draft head_dim must equal hidden_size // num_attention_heads so that
    # q_proj(hidden_size -> num_heads*head_dim) is consistent. Always set it
    # explicitly, overriding any head_dim copied over from the target (which,
    # for GQA targets, is typically != hidden/heads).
    draft_config.head_dim = draft_hidden_size // draft_num_attention_heads

    # If layer_types exists, make it match draft depth.
    if hasattr(draft_config, "layer_types") and draft_config.layer_types is not None:
        base_type = draft_config.layer_types[0] if len(draft_config.layer_types) > 0 else "full_attention"
        draft_config.layer_types = [base_type for _ in range(draft_num_layers)]

    if target_layer_ids is None:
        target_layer_ids = build_target_layer_ids(target_num_layers, draft_num_layers)

    draft_config.num_target_layers = target_num_layers
    draft_config.dflash_config = {
        "target_hidden_size": target_hidden_size,
        "target_layer_ids": target_layer_ids,
        "mask_token_id": mask_token_id,
        "max_refine_steps": max_refine_steps,
    }

    return draft_config
