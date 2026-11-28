"""Inference: predict(audio_path) -> {species: probability} (the shared contract).

    python -m src.predict path/to/clip.wav --run outputs/effb0_cv
    python -m src.predict --run outputs/effb0_cv --submission    # Kaggle CSV for the 1000 test clips

If the run folder holds several fold*.pt checkpoints, their predictions are averaged (ensemble).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.dataset import BirdDataset
from src.data.spectrogram import audio_to_spectrogram
from src.models.factory import build_model
from src.utils import get_device


class BirdPredictor:
    def __init__(self, run_dir):
        paths = sorted(Path(run_dir).glob("fold*.pt"))
        assert paths, f"No fold*.pt checkpoints in {run_dir}"
        self.device = get_device()
        self.models = []
        for path in paths:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            cfg = OmegaConf.create(ckpt["config"])
            model = build_model(cfg.model.name, cfg.num_classes, pretrained=False)
            model.load_state_dict(ckpt["model"])
            self.models.append(model.to(self.device).eval())
        self.cfg, self.species = cfg, ckpt["species"]

    @torch.no_grad()
    def predict_batch(self, x):
        """x: (B, 1, n_mels, T) -> probabilities (B, num_classes), averaged over checkpoints."""
        x = x.to(self.device)
        return torch.stack([torch.sigmoid(m(x)) for m in self.models]).mean(0).cpu().numpy()

    def predict(self, audio_path):
        spec = torch.from_numpy(audio_to_spectrogram(audio_path, self.cfg))[None]
        probs = self.predict_batch(spec)[0]
        return {self.species[i]: float(probs[i]) for i in np.argsort(-probs)}


def predict(audio_path, run_dir="outputs/efficientnet_b0"):
    """{species: probability}, highest first."""
    return BirdPredictor(run_dir).predict(audio_path)


def kaggle_submission(predictor, spec_dir):
    """Rows 'nips4b_birds_testfile0001.wav_classnumber_1,<prob>' for every test clip x species."""
    test_ids = sorted(p.stem for p in Path(spec_dir).glob("testfile*.npy"))
    loader = DataLoader(BirdDataset(test_ids, spec_dir=spec_dir,
                                    num_classes=predictor.cfg.num_classes), batch_size=64)
    probs = np.concatenate([predictor.predict_batch(x) for x, _ in loader])
    n = probs.shape[1]
    ids = [f"nips4b_birds_{fid}.wav_classnumber_{k}" for fid in test_ids for k in range(1, n + 1)]
    return pd.DataFrame({"ID": ids, "Probability": probs.ravel()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("audio", nargs="?", help="a .wav file")
    p.add_argument("--run", default="outputs/efficientnet_b0", help="run folder with fold*.pt")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--submission", action="store_true", help="write a Kaggle CSV for the test set")
    args = p.parse_args()

    predictor = BirdPredictor(args.run)
    if args.submission:
        out = Path(args.run) / "submission.csv"
        kaggle_submission(predictor, Path(predictor.cfg.paths.processed_dir) / "test").to_csv(
            out, index=False)
        print(f"Saved {out}")
    else:
        assert args.audio, "give an audio file or --submission"
        for name, prob in list(predictor.predict(args.audio).items())[:args.top]:
            print(f"{prob:6.3f}  {name}")


if __name__ == "__main__":
    main()
