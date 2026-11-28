"""Pipeline smoke test on tiny fake spectrograms (no real data needed)."""

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data.dataset import BirdDataset
from src.data.folds import make_folds
from src.eval.metrics import compute_metrics
from src.models.factory import build_model
from src.predict import BirdPredictor, kaggle_submission
from src.train import train
from src.train.losses import get_loss

N, C, MELS, T = 20, 87, 128, 64


def fake_world(tmp_path):
    rng = np.random.default_rng(0)
    y = (rng.random((N, C)) < 0.05).astype(int)
    y[:, :3] = rng.integers(0, 2, (N, 3))        # a few common species so AUC is defined
    ids = [f"trainfile{i + 1:03d}" for i in range(N)]
    for sub, names in (("train", ids), ("test", [f"testfile{i + 1:04d}" for i in range(3)])):
        (tmp_path / "processed" / sub).mkdir(parents=True)
        for n in names:
            np.save(tmp_path / "processed" / sub / f"{n}.npy",
                    rng.random((1, MELS, T)).astype(np.float32))
    labels = pd.DataFrame(y, index=pd.Index(ids, name="file_id"),
                          columns=[f"sp{i}" for i in range(C)])
    return labels


def test_folds_cover_every_clip(tmp_path):
    folds = make_folds(fake_world(tmp_path), 5, 42)
    assert len(folds) == N and sorted(folds["fold"].unique()) == [0, 1, 2, 3, 4]


def test_dataset_contract(tmp_path):
    labels = fake_world(tmp_path)
    cfg = load_config()
    ds = BirdDataset(labels.index, labels.to_numpy(), tmp_path / "processed" / "train",
                     train=True, aug_cfg=cfg.augment)
    x, y = ds[0]
    assert x.shape == (1, MELS, T) and x.dtype == torch.float32
    assert y.shape == (C,) and y.dtype == torch.float32


def test_model_loss_metrics():
    out = build_model("resnet18", C, pretrained=False)(torch.randn(2, 1, MELS, T))
    assert out.shape == (2, C)
    for name in ("bce", "focal"):
        assert torch.isfinite(get_loss(name)(out, torch.randint(0, 2, (2, C)).float()))
    y = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]])
    m = compute_metrics(y, y.astype(float))
    assert m["micro_auc"] == m["macro_auc"] == 1.0 and m["n_valid_species"] == 2


def test_train_predict_submission(tmp_path, monkeypatch):
    labels = fake_world(tmp_path)
    folds_csv = tmp_path / "folds.csv"
    make_folds(labels, 5, 42).to_csv(folds_csv, index=False)
    monkeypatch.setattr(train, "labels_from_config", lambda cfg: labels)

    cfg = load_config(overrides=[
        f"paths.processed_dir={(tmp_path / 'processed').as_posix()}",
        f"paths.folds_csv={folds_csv.as_posix()}",
        f"paths.output_dir={(tmp_path / 'outputs').as_posix()}",
        "model.name=resnet18", "model.pretrained=false", "train.epochs=1",
        "train.batch_size=4", "run_name=smoke"])
    train.train_fold(cfg, 0)

    run = tmp_path / "outputs" / "smoke"
    assert (run / "fold0.pt").exists() and (run / "oof_fold0.csv").exists()
    predictor = BirdPredictor(run)
    probs = predictor.predict_batch(torch.randn(2, 1, MELS, T))
    assert probs.shape == (2, C) and ((probs >= 0) & (probs <= 1)).all()
    sub = kaggle_submission(predictor, tmp_path / "processed" / "test")
    assert len(sub) == 3 * C and sub["ID"].iloc[0] == "nips4b_birds_testfile0001.wav_classnumber_1"
