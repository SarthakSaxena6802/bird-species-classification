"""Build any model from its name in the config.

Contract: model(x (B, 1, n_mels, T)) -> (B, 87) logits.

ImageNet models come from timm (resnet18, efficientnet_b0, ...). timm adapts the first
layer to 1-channel input and puts a new 87-output head on top.

Our own models (custom CNN, PANNs, SED) are added with @register("name") and then picked
with `model.name=<name>` like any timm model:

    @register("custom_cnn")
    class CustomCNN(nn.Module):
        def __init__(self, num_classes=87, drop_rate=0.0, pretrained=False): ...
"""

import timm

MODELS = {}


def register(name):
    def wrap(cls):
        MODELS[name] = cls
        return cls
    return wrap


def build_model(name, num_classes=87, pretrained=True, drop_rate=0.0):
    if name in MODELS:
        return MODELS[name](num_classes=num_classes, drop_rate=drop_rate, pretrained=pretrained)
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes,
                             in_chans=1, drop_rate=drop_rate)

from src.models import custom_cnn, panns, sed  # noqa: E402,F401  (registers our own models)
