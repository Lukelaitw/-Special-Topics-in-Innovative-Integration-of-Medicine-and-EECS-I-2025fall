"""
CNN-only ablation variant.

Full EEG-Conformer = PatchEmbedding (CNN) → TransformerEncoder×6 → FC head.
This variant drops the Transformer entirely; the CNN's output goes straight
into the FC head with the same shape as in the full model so the FC
parameter count is identical.

forward() returns (features, logits) to match Conformer's interface, so the
existing training loop works unchanged.
"""
import torch.nn as nn
from einops.layers.torch import Rearrange
from torch import Tensor


class PatchEmbedding(nn.Module):
    """Same as Conformer's PatchEmbedding — kept here to keep this file self-contained."""

    def __init__(self, emb_size=40):
        super().__init__()
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (19, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.shallownet(x)
        x = self.projection(x)
        return x  # (B, 61, 40)


class CnnOnly(nn.Module):
    """CNN tokeniser → flatten → same FC head as Conformer (no Transformer)."""

    def __init__(self, emb_size=40, n_classes=3):
        super().__init__()
        self.patch = PatchEmbedding(emb_size=emb_size)
        # PatchEmbedding output is (B, 61, 40) → flatten to (B, 2440).
        # FC head identical to ClassificationHead.fc in the full Conformer.
        self.fc = nn.Sequential(
            nn.Linear(2440, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: Tensor):
        x = self.patch(x)                       # (B, 61, 40)
        feats = x.contiguous().view(x.size(0), -1)  # (B, 2440)
        logits = self.fc(feats)
        return feats, logits
