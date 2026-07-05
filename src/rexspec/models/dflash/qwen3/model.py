"""Qwen3-specific DFlash draft model adapter."""

from __future__ import annotations

from typing import Optional, Callable, Tuple
from typing_extensions import Unpack
import torch
import torch.nn as nn
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3PreTrainedModel,
    Qwen3RotaryEmbedding,
    Qwen3Config,
    Qwen3MLP,
    rotate_half,
    Qwen3RMSNorm,
    FlashAttentionKwargs,
    eager_attention_forward,
    ALL_ATTENTION_FUNCTIONS,
    GradientCheckpointingLayer
)
from transformers.cache_utils import Cache


from ..base import DFlashDraftInputs, DFlashDraftOutput, build_target_layer_ids


class Qwen3DFlashDraftModel(Qwen3PreTrainedModel):
    """DFlash draft model for Qwen3 target models.

    The shared DFlash algorithm contract lives in `rexspec.models.dflash.base`.
    This class is the integration point for the Qwen3-specific decoder layers,
    rotary embeddings, RMSNorm, and target embedding/lm-head sharing.
    """

    config_class = Qwen3Config
    _no_split_modules = ["Qwen3DFlashDecoderLayer"]

    target_architecture = "qwen3"

    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        # 主干网络  RMSNorm、DFlashAttention、residual、MLP、residual
        self.layers = nn.ModuleList(
            [Qwen3DFlashDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.target_layer_ids = self.config.dflash_config.get("target_layer_ids", build_target_layer_ids(config.num_target_layers, config.num_hidden_layers))
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.block_size = self.config.dflash_config.get(
            "block_size", getattr(self.config, "block_size", None)
        )
        self.mask_token_id = self.config.dflash_config.get("mask_token_id", None)
        self.post_init()
    
    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs
    ):
        hidden_states = noise_embedding
        target_hidden = self.hidden_norm(self.fc(target_hidden))
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=target_hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs
            )
        return self.norm(hidden_states)
        
    def forward_dflash(self, inputs: DFlashDraftInputs) -> DFlashDraftOutput:
        # raise NotImplementedError(
        #     "Qwen3 DFlash forward is not implemented yet. "
        #     "Use this adapter as the target for porting lib/dflash/dflash/model.py."
        # )
        hidden_states = self.forward(
            noise_embedding=inputs.noise_embedding,
            target_hidden=inputs.target_hidden_states,
            position_ids=inputs.position_ids,
            attention_mask=inputs.attention_mask,
            past_key_values=inputs.past_key_values,
            use_cache=inputs.use_cache,
        )
        return DFlashDraftOutput(hidden_states=hidden_states)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """
    Qwen3的旋转位置编码
    q: [batch_size, seq_len, head_dim]
    k: [batch_size, seq_len, head_dim]
    cos: [seq_len, head_dim]
    sin: [seq_len, head_dim]
    position_ids: [batch_size, seq_len]
    unsqueeze_dim: 1
    Returns:
        q_embed: [batch_size, seq_len, head_dim]
        k_embed: [batch_size, seq_len, head_dim]
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    # 获取q的seq_len长度
    q_len = q.size(-2)
    # R(x,m)=xcos(mθ)+rotate_half(x)sin(mθ)
    # -q_len: 表示只取cos和sin的最后q_len个元素
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class Qwen3DFlashAttention(nn.Module):
    """
    GQA 分组查询注意力
    QK-Norm QK进行RMSNorm归一化，防止训练后续梯度爆炸
    sliding_window 滑动窗口注意力，
    """
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False 
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
    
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
        """
        hidden_states: [bsz, q_len, hidden_size]
        """
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]
        q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, -1, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)  #  转置为 (bsz, num_heads, q_len, head_dim) 的标准注意力形状 
        # 非对称注意力，KV来自target_hidden和hidden_states，Q来自hidden_states
        k_ctx = self.k_proj(target_hidden)  # 交叉注意力
        k_noise = self.k_proj(hidden_states)  # 自注意力
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)
        k = torch.cat([k_ctx, k_noise], dim=1).view(bsz, ctx_len + q_len, -1, self.head_dim)
        v = torch.cat([v_ctx, v_noise], dim=1).view(bsz, ctx_len + q_len, -1, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        # 旋转位置编码 ,q: q_len, k: ctx_len + q_len
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        # kv cache
        if past_key_values is not None:
            cache_kwargs = {'sin': sin, 'cos': cos, 'cache_position': cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)
        # 选择注意力实现方式，默认使用eager_attention_forward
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
            **kwargs
        )
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

class Qwen3DFlashDecoderLayer(GradientCheckpointingLayer):
    """

    """
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3DFlashAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    
    def forward(
        self,
        target_hidden: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor]]]: 
        """
        hidden_states: [batch_size, seq_len, hidden_size]
        """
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
            **kwargs
        )[0]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states




__all__ = ["Qwen3DFlashDraftModel"]


if __name__ == "__main__":

    config = Qwen3Config.from_pretrained("Qwen/Qwen3-8B-DFlash-b16")
    # model = Qwen3DFlashDraftModel(config)
    # print(model)
    draft = Qwen3DFlashDraftModel.from_pretrained("Qwen/Qwen3-8B-DFlash-b16")
    print(draft)
    noise_embedding = torch.randn(1, 16, 4096)
    target_hidden = torch.randn(1, 64, 5 * 4096)
    position_ids = torch.randn(1, 16)
    hidden = draft(
        noise_embedding=noise_embedding,
        target_hidden=target_hidden,
        position_ids=position_ids
    )