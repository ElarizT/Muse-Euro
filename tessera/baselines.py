"""Baselines: a standard pre-LN transformer (RoPE, as in modern LLMs) and a fixed-depth CNN."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_cache(n: int, dh: int, base: float = 10000.0, offset: int = 0):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2).float() / dh))
    t = torch.arange(offset, offset + n).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x: (B,h,N,dh)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, rope=None, causal=False, cache=None, attn_mask=None):
        B, N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if cache is not None:                       # incremental decoding
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
            causal = causal and N > 1
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal, attn_mask=attn_mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, d))
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    """Encoder (bidirectional) or decoder (causal) transformer over per-cell input codes.

    `extra` lets a task add continuous features to the token embedding (used for the
    variable names of the program task). `rope=False` gives a position-free set model.
    """

    def __init__(self, n_in, n_out, d=128, L=4, h=4, ff=512, causal=False, rope=True):
        super().__init__()
        self.d, self.h, self.causal, self.use_rope = d, h, causal, rope
        self.embed = nn.Embedding(n_in, d)
        self.blocks = nn.ModuleList([Block(d, h, ff) for _ in range(L)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)

    def forward(self, tokens, extra=None, caches=None, offset=0):
        x = self.embed(tokens)
        if extra is not None:
            x = x + extra
        rope = rope_cache(x.shape[1], self.d // self.h, offset=offset) if self.use_rope else None
        for i, blk in enumerate(self.blocks):
            x = blk(x, rope, self.causal, None if caches is None else caches[i])
        return self.head(self.ln(x))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def flops(self, N: int) -> int:
        """Forward FLOPs for a length-N sequence (matmuls + attention)."""
        d, L, ff = self.d, len(self.blocks), self.blocks[0].mlp[0].out_features
        per_tok = 2 * (3 * d * d + d * d + 2 * d * ff)
        return L * (N * per_tok + 2 * 2 * N * N * d) + 2 * N * d * self.head.out_features


class DeepCNN(nn.Module):
    """Fixed-depth residual CNN on a grid: depth (and receptive field) chosen at design time."""

    def __init__(self, n_in, n_out, width=48, L=20):
        super().__init__()
        self.embed = nn.Embedding(n_in, width)
        self.convs = nn.ModuleList([nn.Conv2d(width, width, 3, padding=1) for _ in range(L)])
        self.head = nn.Conv2d(width, n_out, 1)
        self.width, self.L = width, L

    def forward(self, x, H, W):
        B = x.shape[0]
        h = self.embed(x).view(B, H, W, -1).permute(0, 3, 1, 2)
        for conv in self.convs:
            h = h + conv(F.gelu(h))
        return self.head(F.gelu(h)).permute(0, 2, 3, 1).reshape(B, H * W, -1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def flops(self, N: int) -> int:
        return N * self.L * 2 * 9 * self.width * self.width
