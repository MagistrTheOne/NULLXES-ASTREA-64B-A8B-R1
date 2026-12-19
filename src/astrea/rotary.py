import torch
from torch import nn


class AstreaRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 131072, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings
        self.dim = dim

    @torch.no_grad()
    def forward(self, position_ids, dtype):
        inv_freq = self.inv_freq.to(dtype=torch.float32)
        angles = position_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
        emb = torch.cat((angles, angles), dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    return (q * cos + rotate_half(q) * sin), (k * cos + rotate_half(k) * sin)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)
