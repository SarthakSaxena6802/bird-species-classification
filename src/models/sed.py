"""Sound event detection: a timm CNN backbone + attention pooling over time.

forward(x) gives clip logits (the shared contract). frame_probs(x) gives, for every species, the
probability that it is calling at each time step (B, T', species), which powers the demo timeline.
Training uses only clip labels (we do not know when birds sing); attention learns where to look.
"""

import timm
import torch
from torch import nn

from src.models.factory import register


class SED(nn.Module):
    def __init__(self, backbone, num_classes=87, drop_rate=0.3, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                          global_pool="", in_chans=1)
        c = self.backbone.num_features
        self.drop = nn.Dropout(drop_rate)
        self.mix = nn.Linear(c, c)
        self.frame = nn.Linear(c, num_classes)
        self.att = nn.Linear(c, num_classes)

    def frame_logits(self, x):
        f = self.backbone.forward_features(x).mean(dim=2).transpose(1, 2)   # (B, T', C)
        f = torch.relu(self.mix(self.drop(f)))
        return self.frame(f), self.att(f)

    def forward(self, x):
        frame, att = self.frame_logits(x)
        return (torch.softmax(att, dim=1) * frame).sum(dim=1)

    def frame_probs(self, x):
        return torch.sigmoid(self.frame_logits(x)[0])


@register("sed_effnet_b0")
class SEDEffNetB0(SED):
    def __init__(self, num_classes=87, drop_rate=0.3, pretrained=True):
        super().__init__("efficientnet_b0", num_classes, drop_rate, pretrained)
