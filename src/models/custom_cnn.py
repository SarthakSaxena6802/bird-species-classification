"""Small CNN trained from scratch (the 'no pretraining' reference): 5 x [Conv-BN-ReLU-Pool-Dropout]."""

import torch
from torch import nn

from src.models.factory import register


def block(cin, cout, drop):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout(drop))


@register("custom_cnn")
class CustomCNN(nn.Module):
    def __init__(self, num_classes=87, drop_rate=0.3, pretrained=False):
        super().__init__()
        chans = [1, 32, 64, 128, 256, 256]
        self.features = nn.Sequential(*[block(a, b, 0.1) for a, b in zip(chans, chans[1:])])
        self.head = nn.Sequential(nn.Dropout(drop_rate), nn.Linear(chans[-1], num_classes))

    def forward(self, x):                      # (B, 1, mels, T) -> (B, num_classes) logits
        x = self.features(x).mean(dim=2)       # average over pitch -> (B, C, T')
        return self.head(x.amax(dim=2) + x.mean(dim=2))
