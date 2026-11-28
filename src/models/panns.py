"""PANNs CNN14 (pretrained on AudioSet, 2M sound clips) as a fine-tunable model.

Weights: Cnn14_mAP=0.431.pth from Zenodo (327 MB, downloaded once to the torch cache).
Our spectrograms have 128 mel bins (PANNs used 64), so the input BatchNorm is new; every
convolution and the 2048-d embedding layer are the pretrained ones. Heavy: train it on a GPU.
"""

import torch
import torch.nn.functional as F
from torch import nn

from src.models.factory import register

WEIGHTS_URL = "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth"


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

    def forward(self, x, pool):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, pool)


@register("panns_cnn14")
class Cnn14(nn.Module):
    def __init__(self, num_classes=87, drop_rate=0.5, pretrained=True, n_mels=128):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(n_mels)
        chans = [1, 64, 128, 256, 512, 1024, 2048]
        self.blocks = nn.ModuleList([ConvBlock(a, b) for a, b in zip(chans, chans[1:])])
        self.fc1 = nn.Linear(2048, 2048)
        self.drop = drop_rate
        self.fc_out = nn.Linear(2048, num_classes)
        if pretrained:
            self.load_audioset_weights()

    def load_audioset_weights(self):
        ckpt = torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu",
                                                  file_name="Cnn14_mAP=0.431.pth")
        state = ckpt.get("model", ckpt)
        renamed = {}
        for k, v in state.items():
            if k.startswith("conv_block"):
                i, rest = k[len("conv_block"):].split(".", 1)
                renamed[f"blocks.{int(i) - 1}.{rest}"] = v
            elif k.startswith("fc1."):
                renamed[k] = v
        missing = self.load_state_dict(renamed, strict=False)
        assert all(m.startswith(("bn0", "fc_out")) for m in missing.missing_keys), missing

    def forward(self, x):                                       # (B, 1, mels, T) -> logits
        x = self.bn0(x.transpose(1, 2)).transpose(1, 2)         # normalise every mel bin
        for i, b in enumerate(self.blocks):
            x = F.dropout(b(x, (2, 2) if i < 5 else (1, 1)), 0.2, self.training)
        x = x.mean(dim=2)                                       # over pitch -> (B, C, T')
        x = F.dropout(x.amax(dim=2) + x.mean(dim=2), self.drop, self.training)
        return self.fc_out(F.dropout(F.relu(self.fc1(x)), self.drop, self.training))
