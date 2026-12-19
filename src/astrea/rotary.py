import torch
from torch import nn


class AstreaRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 131072, base: float = 1000000.0, scale: float = 1.0):
        super().__init__()
        self.base = base
        self.scale = scale
        self.max_position_embeddings = max_position_embeddings
        self.dim = dim

    @torch.no_grad()
    def forward(self, position_ids, dtype):
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=position_ids.device, dtype=torch.float32) / self.dim))
        angles = (position_ids.float() / self.scale).unsqueeze(-1) * inv_freq.unsqueeze(0)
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
