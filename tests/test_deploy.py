"""ONNX export -> OnnxPredictor -> FastAPI -> UI, on a tiny random model (no training needed)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from src.config import load_config
from src.export_onnx import export_bundle
from src.models.factory import build_model
from src.onnx_predict import OnnxPredictor, get_predictor
from src.predict import BirdPredictor

C = 87


@pytest.fixture(params=["resnet18", "sed_effnet_b0"])
def bundle(request, tmp_path, monkeypatch):
    name = request.param
    cfg = load_config(overrides=[f"model.name={name}", "model.pretrained=false"])
    run = tmp_path / "run"
    run.mkdir()
    torch.manual_seed(0)
    torch.save({"model": build_model(name, C, pretrained=False).state_dict(),
                "config": OmegaConf.to_container(cfg), "species": [f"sp{i}" for i in range(C)],
                "fold": 0, "epoch": 1}, run / "fold0.pt")
    out = export_bundle(run, tmp_path / "model")
    monkeypatch.setenv("MODEL_DIR", str(out))
    get_predictor.cache_clear()
    yield run, out
    get_predictor.cache_clear()


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "clip.wav"
    sf.write(path, 0.1 * np.random.default_rng(0).standard_normal(2 * 44100).astype("f4"), 44100)
    return path


def test_onnx_matches_torch_on_a_real_wav(bundle, wav):
    run, out = bundle
    expected = BirdPredictor(run).predict(wav)
    got = OnnxPredictor(out).predict(wav)
    assert list(got) == list(expected)
    assert np.allclose(list(got.values()), list(expected.values()), atol=1e-4)


def test_api(bundle, wav):
    from api.main import app
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok", "n_species": C}

    with open(wav, "rb") as f:
        r = client.post("/predict?top_k=3", files={"file": ("clip.wav", f, "audio/wav")})
    body = r.json()
    assert r.status_code == 200 and len(body["top"]) == 3 and len(body["probabilities"]) == C
    probs = [t["probability"] for t in body["top"]]
    assert probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs)

    r = client.post("/predict", files={"file": ("bad.wav", b"not audio at all", "audio/wav")})
    assert r.status_code == 400
    with open(wav, "rb") as f:
        assert client.post("/predict?top_k=0", files={"file": ("c.wav", f)}).status_code == 422
    assert client.get("/ui/").status_code == 200
    root = client.get("/", follow_redirects=False)
    assert root.status_code in (302, 307) and root.headers["location"] == "/ui"


def test_health_503_when_model_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "nope"))
    get_predictor.cache_clear()
    from api.main import app
    assert TestClient(app).get("/health").status_code == 503
    get_predictor.cache_clear()


def test_ui_function_and_sed_timeline(bundle, wav):
    from app.app import run
    fig, top, timeline = run(str(wav))
    assert len(top) == 10 and fig is not None
    sed = (bundle[1] / "meta.json").exists() and OnnxPredictor(bundle[1]).run(
        np.zeros((1, 128, 501), "f4"))[1] is not None
    assert timeline.visible == sed               # only SED bundles show the timeline panel
    assert (timeline.value is not None) == sed


def test_streamlit_app_upload_and_errors(bundle, wav, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    APP = str(Path(__file__).resolve().parents[1] / "streamlit_app" / "app.py")

    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and at.title[0].value == "Bird species detector"

    at.file_uploader[0].upload("clip.wav", wav.read_bytes(), "audio/wav").run()
    assert not at.exception and not at.error
    has_timeline = OnnxPredictor(bundle[1]).run(np.zeros((1, 128, 501), "f4"))[1] is not None
    assert [s.value for s in at.subheader] == ["Spectrogram", "Most likely species"] + (
        ["When each top species calls"] if has_timeline else [])

    at.file_uploader[0].upload("bad.wav", b"not audio at all", "audio/wav").run()
    assert not at.exception and "Could not read this audio file" in at.error[0].value

    st.cache_resource.clear()
    monkeypatch.setenv("MODEL_DIR", str(wav.parent / "no-model-here"))
    monkeypatch.delenv("MODEL_URL_BASE", raising=False)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert "could not be loaded" in at.error[0].value
    st.cache_resource.clear()
