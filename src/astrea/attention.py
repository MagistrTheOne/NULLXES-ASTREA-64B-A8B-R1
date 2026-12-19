import torch
from torch import nn
import torch.nn.functional as F

from .normalization import AstreaRMSNorm
from .rotary import AstreaRotaryEmbedding, apply_rotary_pos_emb


class AstreaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = AstreaRotaryEmbedding(
            self.head_dim, config.max_position_embeddings, config.rope_theta
        )
        self.dropout = config.attention_dropout

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, layer_idx=None):
        batch_size, seq_len, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if position_ids is None:
            start = 0
            if cache is not None and cache.key_cache[layer_idx] is not None:
                start = cache.key_cache[layer_idx].shape[2]
            position_ids = torch.arange(start, start + seq_len, device=hidden_states.device).unsqueeze(0)

        cos, sin = self.rotary_emb(position_ids, query.dtype)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        if cache is not None:
            key, value = cache.update(layer_idx, key, value)

        key = key.repeat_interleave(self.num_kv_groups, dim=1)
        value = value.repeat_interleave(self.num_kv_groups, dim=1)
        scores = torch.matmul(query, key.transpose(-1, -2)) / (self.head_dim ** 0.5)

        if attention_mask is not None:
            scores = scores + attention_mask
        else:
            causal_mask = torch.triu(
                torch.ones(seq_len, key.shape[-2], dtype=torch.bool, device=hidden_states.device),
                diagonal=key.shape[-2] - seq_len + 1,
            )
            scores = scores.masked_fill(causal_mask[None, None, :, :], torch.finfo(scores.dtype).min)

        weights = F.softmax(scores.float(), dim=-1).to(query.dtype)
        weights = F.dropout(weights, p=self.dropout, training=self.training)
        output = torch.matmul(weights, value)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(output), cache
