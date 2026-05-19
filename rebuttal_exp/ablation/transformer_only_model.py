"""
Transformer-only ablation variant.

Drops the CNN tokeniser entirely. The input (B, 1, 19, 1000) is split into
non-overlapping time patches of 75 samples each (14 patches; final patch
zero-padded if necessary), every patch is flattened to a 19*75=1425-d
vector and linearly projected to emb_size=40 — no temporal nor spatial
inductive bias beyond patch boundaries.

The Transformer encoder and a similarly-sized FC head are kept so the only
thing changing between this variant and the full Conformer is the
tokeniser.

forward() returns (features, logits) to match Conformer's interface.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor


# -- minimal Transformer encoder copied verbatim from conformer_model.py --

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), 'b n (h d) -> b h n d', h=self.num_heads)
        keys = rearrange(self.keys(x), 'b n (h d) -> b h n d', h=self.num_heads)
        values = rearrange(self.values(x), 'b n (h d) -> b h n d', h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        scaling = self.emb_size ** 0.5
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.projection(out)


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size, num_heads=10, drop_p=0.5,
                 forward_expansion=4, forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p),
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion,
                                 drop_p=forward_drop_p),
                nn.Dropout(drop_p),
            )),
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size):
        super().__init__(*[TransformerEncoderBlock(emb_size) for _ in range(depth)])


# -- the variant itself --

class LinearPatchTokeniser(nn.Module):
    """
    (B, 1, 19, 1000) → (B, n_patches, emb_size) by non-overlapping time
    patches of `patch_len` samples, each flattened across (channel, time)
    and linearly projected to emb_size.
    """

    def __init__(self, n_channels=19, n_timepoints=1000, patch_len=75, emb_size=40):
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = math.ceil(n_timepoints / patch_len)
        self.pad = self.n_patches * patch_len - n_timepoints  # right-pad
        self.project = nn.Linear(n_channels * patch_len, emb_size)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, 1, C, T)
        x = x.squeeze(1)  # (B, C, T)
        if self.pad:
            x = F.pad(x, (0, self.pad))         # right-pad along time
        # split time into n_patches non-overlapping chunks
        x = rearrange(x, 'b c (n p) -> b n (c p)', p=self.patch_len)
        return self.project(x)                  # (B, n_patches, emb_size)


class TransformerOnly(nn.Module):
    """Linear tokeniser → TransformerEncoder×depth → FC head."""

    def __init__(self, emb_size=40, depth=6, n_classes=3,
                 n_channels=19, n_timepoints=1000, patch_len=75):
        super().__init__()
        self.tokeniser = LinearPatchTokeniser(
            n_channels=n_channels, n_timepoints=n_timepoints,
            patch_len=patch_len, emb_size=emb_size,
        )
        self.transformer = TransformerEncoder(depth=depth, emb_size=emb_size)
        flat_dim = self.tokeniser.n_patches * emb_size
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: Tensor):
        x = self.tokeniser(x)                      # (B, n_patches, emb)
        x = self.transformer(x)                    # (B, n_patches, emb)
        feats = x.contiguous().view(x.size(0), -1) # (B, n_patches * emb)
        logits = self.fc(feats)
        return feats, logits
