# Adapted directly from official repository: https://github.com/sahilkhose/floodnet_vqa
# Pinned commit: baff897cb12a | License: Apache-2.0
# Source: Floodnet_simple_combination.ipynb (Cells 19, 20, 22, 25)
# Paper: Aditya Kane & Sahil Khose, "An Efficient Modern Baseline for FloodNet VQA" (arXiv:2205.15025)
#
# Minimal diff from upstream:
#   - Parameterized img_dim, txt_dim, num_classes (defaults match upstream: 1536, 1024, 56).
#   - Removed embedded notebook .fit()/.evaluate() methods (handled by repo's unified runner).
#   - Layer definitions, dimensions, dropout rates, and forward-pass equations are IDENTICAL to upstream.

from __future__ import annotations

import torch
import torch.nn as nn


class VQAModel(nn.Module):
    """Official Kane & Khose (2022) Concatenation baseline (Cell 19)."""

    def __init__(self, img_dim: int = 1536, txt_dim: int = 1024, num_classes: int = 56):
        super().__init__()
        self.linstack = nn.Sequential(
            nn.Linear(in_features=img_dim + txt_dim, out_features=1024),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=1024, out_features=512),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=512, out_features=256),
            nn.Linear(in_features=256, out_features=128),
            nn.Linear(in_features=128, out_features=num_classes),
        )

    def forward(self, batch):
        x = torch.concat([batch[0], batch[1]], dim=-1)
        x = self.linstack(x)
        return x


class VQAModelProduct(nn.Module):
    """Official Kane & Khose (2022) Element-wise Multiplication baseline (Cell 20: CNX-mul / R50-mul)."""

    def __init__(self, img_dim: int = 1536, txt_dim: int = 1024, num_classes: int = 56):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(in_features=img_dim, out_features=1024),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=1024, out_features=512),
        )
        self.txt = nn.Linear(in_features=txt_dim, out_features=512)
        self.linstack = nn.Sequential(
            nn.Linear(in_features=512, out_features=256),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=256, out_features=128),
            nn.Linear(in_features=128, out_features=num_classes),
        )

    def forward(self, batch):
        img = self.image(batch[0])
        txt = self.txt(batch[1])
        vec = img * txt
        x = self.linstack(vec)
        return x


class VQAModelAdd(nn.Module):
    """Official Kane & Khose (2022) Element-wise Addition baseline (Cell 22)."""

    def __init__(self, img_dim: int = 1536, txt_dim: int = 1024, num_classes: int = 56):
        super().__init__()
        self.image = nn.Sequential(
            nn.Linear(in_features=img_dim, out_features=1024),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=1024, out_features=512),
        )
        self.txt = nn.Linear(in_features=txt_dim, out_features=512)
        self.linstack = nn.Sequential(
            nn.Linear(in_features=512, out_features=256),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=256, out_features=128),
            nn.Linear(in_features=128, out_features=num_classes),
        )

    def forward(self, batch):
        img = self.image(batch[0])
        txt = self.txt(batch[1])
        vec = img + txt
        x = self.linstack(vec)
        return x


class AttentionBlock(nn.Module):
    """Official Kane & Khose (2022) AttentionBlock (Cell 25)."""

    def __init__(self, embed_dim: int = 512, num_heads: int = 4):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
        self.lnorm = nn.LayerNorm(embed_dim)
        self.feed_forward = nn.Linear(embed_dim, embed_dim)

    def forward(self, k, v, q):
        attn_output, attn_output_weights = self.multihead_attn(query=q, key=k, value=v)
        attn_output = self.lnorm(attn_output + q)
        attn_output = self.lnorm(self.feed_forward(attn_output) + attn_output)
        return attn_output


class VQAModelAttention(nn.Module):
    """Official Kane & Khose (2022) Attention baseline (Cell 25)."""

    def __init__(
        self,
        img_dim: int = 2048,
        txt_dim: int = 1024,
        num_classes: int = 56,
        embed_dim: int = 512,
        num_heads: int = 4,
        num_blocks: int = 1,
    ):
        super().__init__()
        self.attn = nn.ModuleList(
            [*(AttentionBlock(embed_dim=embed_dim, num_heads=num_heads) for _ in range(num_blocks))]
        )
        self.image = nn.Sequential(
            nn.Linear(in_features=img_dim, out_features=1024),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=1024, out_features=embed_dim),
        )
        self.txt = nn.Linear(in_features=txt_dim, out_features=embed_dim)
        self.linstack = nn.Sequential(
            nn.Linear(in_features=embed_dim, out_features=256),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=256, out_features=128),
            nn.Linear(in_features=128, out_features=num_classes),
        )

    def forward(self, batch):
        img = self.image(batch[0])
        txt = self.txt(batch[1])
        attn_output = img
        for layer in self.attn:
            attn_output = layer(k=attn_output, v=attn_output, q=txt)
        x = self.linstack(attn_output)
        return x
