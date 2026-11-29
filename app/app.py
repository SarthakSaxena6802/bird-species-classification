"""Gradio demo: upload or record a clip -> spectrogram + top species.

    python -m app.app            # then open http://127.0.0.1:7860
The same UI is mounted at /ui by the API (api/main.py).
"""

import gradio as gr

from app.analysis import analyse
from src.onnx_predict import get_predictor


def run(audio_path):
    if audio_path is None:
        raise gr.Error("Upload or record an audio clip first.")
    fig, probs, timeline = analyse(audio_path, get_predictor())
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
