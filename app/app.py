"""Gradio demo: upload or record a clip -> spectrogram + top species.

    python -m app.app            # then open http://127.0.0.1:7860
The same UI is mounted at /ui by the API (api/main.py).
"""

import gradio as gr
from matplotlib.figure import Figure

from src.data.spectrogram import audio_to_spectrogram
from src.onnx_predict import get_predictor


def run(audio_path):
    if audio_path is None:
        raise gr.Error("Upload or record an audio clip first.")
    predictor = get_predictor()
    a = predictor.cfg.audio
    spec = audio_to_spectrogram(audio_path, predictor.cfg)
    probs = predictor.predict_spec(spec)

    fig = Figure(figsize=(8, 3))
    ax = fig.subplots()
    ax.imshow(spec[0], origin="lower", aspect="auto", cmap="magma",
              extent=[0, spec.shape[-1] * a.hop_length / a.sample_rate, 0, a.n_mels])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel band")
    fig.tight_layout()
    return fig, dict(list(probs.items())[:10])


demo = gr.Interface(
    run,
    gr.Audio(type="filepath", label="Bird recording (up to 5 s is used)"),
    [gr.Plot(label="Spectrogram"), gr.Label(num_top_classes=10, label="Most likely species")],
    title="Bird species detector (NIPS4B, 87 classes)",
    description="Upload a short wild recording. The model estimates how likely each of 87 birds, "
                "insects and frogs is to be calling in it.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
