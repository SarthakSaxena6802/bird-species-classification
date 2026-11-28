"""Inference from an exported ONNX bundle (model.onnx + meta.json). No torch needed.

    OnnxPredictor("model").predict("clip.wav") -> {species: probability}, highest first
"""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from omegaconf import OmegaConf

from src.data.spectrogram import audio_to_spectrogram


class OnnxPredictor:
    def __init__(self, bundle_dir, model_file="model.onnx"):
        d = Path(bundle_dir)
        meta = json.loads((d / "meta.json").read_text())
        self.species = meta["species"]
        self.cfg = OmegaConf.create({"audio": meta["audio"]})
        self.session = ort.InferenceSession(str(d / model_file), providers=["CPUExecutionProvider"])

    def run(self, spec):
        """spec: (1, n_mels, T) -> (probs (species,), frames (T', species) or None for non-SED models)."""
        out = self.session.run(None, {"spec": spec[None].astype(np.float32)})
        return out[0][0], (out[1][0] if len(out) > 1 else None)

    def predict_spec(self, spec):
        """spec: (1, n_mels, T) -> {species: probability}, highest first."""
        probs = self.run(spec)[0]
        return {self.species[i]: float(probs[i]) for i in np.argsort(-probs)}

    def predict(self, audio_path):
        return self.predict_spec(audio_to_spectrogram(audio_path, self.cfg))


@lru_cache(maxsize=1)
def get_predictor():
    """Shared by the API and the UI. Location: MODEL_DIR / MODEL_FILE (defaults: model/, model.onnx)."""
    return OnnxPredictor(os.environ.get("MODEL_DIR", "model"), os.environ.get("MODEL_FILE", "model.onnx"))
