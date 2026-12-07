"""YOLOv11-RGBT adapters for HyperDet's cross-modal layers."""

import torch
from torch import nn

from CAH import CAH
from DCFA import DCFA


class HyperDetCAH(CAH):
    """Accept the two feature maps returned by the preceding DCFA layer."""

    def forward(self, features):
        return super().forward(features[0], features[1])


class FullPAD_Tunnel(nn.Module):
    """YOLOv13's gated aggregation-and-distribution residual."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, features):
        base, enhanced = features
        return base + self.gate * enhanced
