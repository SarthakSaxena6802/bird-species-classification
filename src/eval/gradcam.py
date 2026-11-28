"""Grad-CAM: which part of the spectrogram made the model say 'this species is here'.

    python -m src.eval.gradcam --run outputs/effb0_cv --audio clip.wav [--species Carcan_song] [--out cam.png]

Works for any model in the factory: it hooks the last Conv2d layer (the last feature map before pooling).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import nn

from src.data.spectrogram import audio_to_spectrogram
from src.predict import BirdPredictor


def gradcam(model, x, class_idx=None):
    """x: (1, 1, mels, T) -> (heatmap (mels, T) in 0..1, class index used). Default: the top class."""
    layer = [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]
    store = {}

    def forward_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.update(grad=g))

    handle = layer.register_forward_hook(forward_hook)
    model.eval()
    try:
        with torch.enable_grad():
            logits = model(x.requires_grad_(False))
            idx = int(logits[0].argmax()) if class_idx is None else class_idx
            model.zero_grad()
            logits[0, idx].backward()
    finally:
        handle.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / cam.max().clamp(min=1e-8)).detach().numpy(), idx


def plot(spec, cam, title, hop_seconds):
    fig = Figure(figsize=(9, 4))
    ax = fig.subplots()
    extent = [0, spec.shape[-1] * hop_seconds, 0, spec.shape[-2]]
    ax.imshow(spec, origin="lower", aspect="auto", cmap="gray", extent=extent)
    ax.imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.45, extent=extent)
    ax.set(title=title, xlabel="Time (s)", ylabel="Mel band")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--species", default=None, help="species name (default: the most likely one)")
    p.add_argument("--out", default="gradcam.png")
    args = p.parse_args()

    predictor = BirdPredictor(args.run)
    cfg = predictor.cfg
    spec = audio_to_spectrogram(args.audio, cfg)
    idx = predictor.species.index(args.species) if args.species else None
    cam, idx = gradcam(predictor.models[0].cpu(), torch.from_numpy(spec)[None], idx)
    hop = cfg.audio.hop_length / cfg.audio.sample_rate
    fig = plot(spec[0], cam, f"Grad-CAM: {predictor.species[idx]}", hop)
    fig.savefig(Path(args.out), dpi=120)
    print(f"Saved {args.out} for {predictor.species[idx]}")


if __name__ == "__main__":
    main()
