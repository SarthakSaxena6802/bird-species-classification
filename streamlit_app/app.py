"""Streamlit demo: upload a clip -> spectrogram + most likely species.

    streamlit run streamlit_app/app.py        (run it from the repository root)

The model is read from ./model (model.onnx + meta.json), or from MODEL_DIR if that is set. If the files
are missing they are downloaded from MODEL_URL_BASE (an environment variable or a Streamlit secret).
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # so `src` and `app` import, wherever the host starts us

import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from app.analysis import analyse  # noqa: E402
from src.model_download import ensure_model  # noqa: E402
from src.onnx_predict import OnnxPredictor  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024


def base_url():
    try:
        return st.secrets.get("MODEL_URL_BASE") or os.environ.get("MODEL_URL_BASE")
    except Exception:                            # no secrets file (running locally)
        return os.environ.get("MODEL_URL_BASE")


@st.cache_resource(show_spinner="Loading the model (the first start downloads it)...")
def load_predictor():
    return OnnxPredictor(ensure_model(os.environ.get("MODEL_DIR", ROOT / "model"), base_url()))


def probability_bars(probs, n=10):
    fig = Figure(figsize=(8, 3.5))
    ax = fig.subplots()
    names, values = list(probs)[:n][::-1], list(probs.values())[:n][::-1]
    ax.barh(names, values, color="tab:orange")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    fig.tight_layout()
    return fig


st.set_page_config(page_title="Bird species detector")
st.title("Bird species detector")
st.write("Upload a short wild recording. The model estimates how likely each of 87 birds, insects and "
         "frogs (NIPS4B dataset) is to be calling in it. Probabilities are per species and do not add up to 1.")

try:
    predictor = load_predictor()
except Exception as e:
    st.error(f"The model could not be loaded: {e}")
    st.stop()

upload = st.file_uploader("Bird recording (WAV, FLAC or OGG; up to 5 s is used)", type=["wav", "flac", "ogg"])
if upload is not None:
    if upload.size > MAX_BYTES:
        st.error(f"File larger than {MAX_BYTES // 2**20} MB.")
        st.stop()
    with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix or ".wav", delete=False) as f:
        f.write(upload.getvalue())
    try:
        spectrogram, probs, timeline = analyse(f.name, predictor)
    except Exception as e:
        st.error(f"Could not read this audio file ({type(e).__name__}).")
        st.stop()
    finally:
        os.unlink(f.name)

    st.audio(upload)
    st.subheader("Spectrogram")
    st.pyplot(spectrogram)
    st.subheader("Most likely species")
    st.pyplot(probability_bars(probs))
    if timeline is not None:                     # only SED models have a timeline
        st.subheader("When each top species calls")
        st.pyplot(timeline)
