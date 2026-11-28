"""FastAPI service: POST /predict (audio file -> species probabilities), GET /health, UI at /ui
(and / redirects to the UI).

    uvicorn api.main:app --port 8000        # model bundle in ./model (or set MODEL_DIR)
"""

import os
import tempfile
from pathlib import Path

import gradio as gr
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse

from app.app import demo
from src.onnx_predict import get_predictor

MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Bird species classification")


def predictor_or_503():
    try:
        return get_predictor()
    except Exception as e:
        raise HTTPException(503, f"Model not loaded: {e}") from e


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui")


@app.get("/health")
def health():
    return {"status": "ok", "n_species": len(predictor_or_503().species)}


@app.post("/predict")
def predict(file: UploadFile = File(...), top_k: int = Query(5, ge=1, le=87)):
    predictor = predictor_or_503()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File larger than {MAX_BYTES // 2**20} MB")
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename or "").suffix or ".wav",
                                     delete=False) as f:
        f.write(data)
    try:
        probs = predictor.predict(f.name)
    except Exception as e:  # shortcut: any decode failure becomes 400, narrow if it hides bugs
        raise HTTPException(400, f"Could not read the audio file ({type(e).__name__}) {e}") from e
    finally:
        os.unlink(f.name)
    return {"top": [{"species": k, "probability": v} for k, v in list(probs.items())[:top_k]],
            "probabilities": probs}


app = gr.mount_gradio_app(app, demo, path="/ui")
