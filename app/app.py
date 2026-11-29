"""Gradio demo: upload or record a clip -> spectrogram + top species.

    python -m app.app            # then open http://127.0.0.1:7860
The same UI is mounted at /ui by the API (api/main.py).
"""

import gradio as gr
import numpy as np
from matplotlib.figure import Figure

from src.data.spectrogram import audio_to_spectrogram
from src.onnx_predict import get_predictor


def run(audio_path):
    if audio_path is None:
        raise gr.Error("Upload or record an audio clip first.")
    predictor = get_predictor()
    a = predictor.cfg.audio
    spec = audio_to_spectrogram(audio_path, predictor.cfg)
    probs_vec, frames = predictor.run(spec)
    probs = {predictor.species[i]: float(probs_vec[i]) for i in probs_vec.argsort()[::-1]}
    seconds = spec.shape[-1] * a.hop_length / a.sample_rate

    fig = Figure(figsize=(8, 3))
    ax = fig.subplots()
    ax.imshow(spec[0], origin="lower", aspect="auto", cmap="magma",
              extent=[0, seconds, 0, a.n_mels])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel band")
    fig.tight_layout()
    timeline = None
    if frames is not None:                      # SED model: when is each top species calling?
        timeline = Figure(figsize=(8, 3))
        ax = timeline.subplots()
        t = np.linspace(0, seconds, frames.shape[0])
        for name in list(probs)[:3]:
            ax.plot(t, frames[:, predictor.species.index(name)], label=name)
        ax.set(xlabel="Time (s)", ylabel="Probability calling", ylim=(0, 1))
        ax.legend()
        timeline.tight_layout()
    # The timeline panel is hidden unless the model can draw it (only SED models can).
    return fig, dict(list(probs.items())[:10]), gr.Plot(value=timeline, visible=timeline is not None)


demo = gr.Interface(
    run,
    gr.Audio(type="filepath", label="Bird recording (up to 5 s is used)"),
    [gr.Plot(label="Spectrogram"), gr.Label(num_top_classes=10, label="Most likely species"),
     gr.Plot(label="When each top species calls", visible=False)],
    title="Bird species detector (NIPS4B, 87 classes)",
    description="Upload a short wild recording. The model estimates how likely each of 87 birds, "
                "insects and frogs is to be calling in it.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
