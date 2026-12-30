"""The model: a GPT-style decoder with RoPE, RMSNorm and SwiGLU, plus a KV cache."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 1024
    max_len: int = 256
    layers: int = 6
    heads: int = 8
    dim: int = 256
    dropout: float = 0.1


class KVCache:
    """Keys and values already computed, for a fixed number of slots.

    One slot holds one sequence. Slots are independent: each can be at a
    different position, which is what makes continuous batching possible.
    """

    def __init__(self, cfg, slots, device, dtype):
        shape = (cfg.layers, slots, cfg.heads, cfg.max_len, cfg.dim // cfg.heads)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)

    def write(self, layer, slots, pos, k, v):
        # slots: (B, 1), pos: (B, T). Indexing puts (B, T) first, then heads.
        self.k[layer][slots, :, pos] = k.transpose(1, 2)
        self.v[layer][slots, :, pos] = v.transpose(1, 2)

    def read(self, layer, slots, length):
        rows = slots[:, 0]
        return self.k[layer][rows, :, :length], self.v[layer][rows, :, :length]


def rope_table(cfg):
    half = cfg.dim // cfg.heads // 2
    freq = 10000.0 ** (-torch.arange(half).float() / half)
    angle = torch.arange(cfg.max_len).float()[:, None] * freq
    return angle.cos(), angle.sin()


def rotate(x, cos, sin):
    """Rotate pairs of channels by an angle that depends on position."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        self.layer, self.heads, self.p = layer, cfg.heads, cfg.dropout
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x, cos, sin, mask, cache, slots, pos, length):
        B, T, C = x.shape
        q, k, v = (
            t.view(B, T, self.heads, C // self.heads).transpose(1, 2)
            for t in self.qkv(x).chunk(3, dim=-1)
        )
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache is not None:
            cache.write(self.layer, slots, pos, k, v)
            k, v = cache.read(self.layer, slots, length)
        scores = q @ k.transpose(-2, -1) * (C // self.heads) ** -0.5
        weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        weights = F.dropout(weights, self.p, self.training)
        return self.out((weights @ v).transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = (8 * cfg.dim // 3 + 31) // 32 * 32
        self.up = nn.Linear(cfg.dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.dim, bias=False)

    def forward(self, x):
        value, gate = self.up(x).chunk(2, dim=-1)
        return self.down(value * F.silu(gate))


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.scale * (x.pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt()


class Block(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        self.norm1, self.attn = RMSNorm(cfg.dim), Attention(cfg, layer)
        self.norm2, self.mlp = RMSNorm(cfg.dim), SwiGLU(cfg)
        self.p = cfg.dropout

    def forward(self, x, *args):
        x = x + F.dropout(self.attn(self.norm1(x), *args), self.p, self.training)
        return x + F.dropout(self.mlp(self.norm2(x)), self.p, self.training)


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.layers))
        self.norm = RMSNorm(cfg.dim)
        cos, sin = rope_table(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                # Layers that write into the residual stream start smaller.
                last = name.endswith(("out.weight", "down.weight"))
                nn.init.normal_(p, std=0.02 / ((2 * cfg.layers) ** 0.5 if last else 1))

    def forward(self, tokens, cache=None, slots=None, pos=None, length=None, last=None):
        """Return logits.

        Without a cache, tokens are whole sequences starting at position 0.
        With one, `pos` is each token's position, `slots` says which cache row
        each sequence uses, and `length` is how much of the cache to look at.
        `last` picks one time step per sequence, to skip unneeded logits.
        """
        B, T = tokens.shape
        if pos is None:
            pos = torch.arange(T, device=tokens.device).expand(B, T)
            length = T
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        # A token may look at itself and at earlier positions only.
        keys = torch.arange(length, device=tokens.device)
        mask = (keys[None, None] <= pos[:, :, None])[:, None]
        if slots is not None:
            slots = slots[:, None]
        x = F.dropout(self.embed(tokens), self.cfg.dropout, self.training)
        for block in self.blocks:
            x = block(x, cos, sin, mask, cache, slots, pos, length)
        x = self.norm(x)
        if last is not None:
            x = x[torch.arange(B, device=x.device), last]
        return x @ self.embed.weight.T  # output layer shares the embedding
