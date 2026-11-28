"""Model zoo, Grad-CAM, MFCC baseline helpers and the comparison tools."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.baseline_mfcc import features, load_mfcc, rf_probs
from src.eval.compare import per_class, results_table
from src.eval.gradcam import gradcam
from src.models.factory import build_model

C, X = 87, torch.randn(2, 1, 128, 96)


@pytest.mark.parametrize("name", ["custom_cnn", "sed_effnet_b0", "panns_cnn14"])
def test_own_models_follow_the_contract(name):
    out = build_model(name, C, pretrained=False)(X)
    assert out.shape == (2, C)


def test_sed_frame_probs():
    probs = build_model("sed_effnet_b0", C, pretrained=False).eval().frame_probs(X)
    assert probs.shape[0] == 2 and probs.shape[2] == C and ((probs >= 0) & (probs <= 1)).all()


@pytest.mark.parametrize("name", ["custom_cnn", "resnet18"])
def test_gradcam(name):
    model = build_model(name, C, pretrained=False)
    cam, idx = gradcam(model, X[:1])
    assert cam.shape == (128, 96) and 0 <= cam.min() and cam.max() <= 1 and 0 <= idx < C
    cam2, idx2 = gradcam(model, X[:1], class_idx=5)
    assert idx2 == 5


def test_mfcc_loading_and_features(tmp_path):
    m = np.random.default_rng(0).standard_normal((17, 50))
    m[3, 10:12] = np.nan
    m[5, 0] = -np.inf
    path = tmp_path / "x.txt"
    np.savetxt(path, m)
    loaded = load_mfcc(path)
    assert np.isfinite(loaded).all() and np.isclose(loaded[3, 10], np.nanmin(m[3]))
    assert features(loaded).shape == (136,)


def test_rf_probs_handles_species_with_one_class():
    from sklearn.ensemble import RandomForestClassifier
    x = np.random.default_rng(0).random((30, 4))
    y = np.zeros((30, 3), int)
    y[:15, 0] = 1
    y[:, 2] = 1                                  # species 2 is always present, species 1 never
    p = rf_probs(RandomForestClassifier(10, random_state=0).fit(x, y), x)
    assert p.shape == (30, 3) and (p[:, 1] == 0).all() and (p[:, 2] == 1).all()


def test_compare_tools():
    rng = np.random.default_rng(0)
    labels = pd.DataFrame((rng.random((40, 4)) < 0.4).astype(int), columns=list("abcd"),
                          index=[f"c{i}" for i in range(40)])
    good = labels * 0.8 + 0.1 * rng.random((40, 4))
    bad = pd.DataFrame(rng.random((40, 4)), columns=labels.columns, index=labels.index)
    table = results_table({"good": good, "bad": bad}, labels)
    assert list(table["model"]) == ["good", "bad"]
    report = per_class(good, labels)
    assert set(report.columns) >= {"species", "auc", "ap", "best_f1"} and (report.auc > 0.9).all()
