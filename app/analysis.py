"""One audio file -> what the demos show: spectrogram figure, species probabilities, optional timeline.

Shared by the Gradio demo (app/app.py) and the Streamlit demo (streamlit_app/app.py).
"""

import numpy as np
from matplotlib.figure import Figure

from src.data.spectrogram import audio_to_spectrogram


def analyse(audio_path, predictor):
    """-> (spectrogram Figure, {species: probability} highest first, timeline Figure or None).

    The timeline (when each top species calls) exists only for SED models.
    """
    a = predictor.cfg.audio
    spec = audio_to_spectrogram(audio_path, predictor.cfg)
    probs_vec, frames = predictor.run(spec)
    probs = {predictor.species[i]: float(probs_vec[i]) for i in probs_vec.argsort()[::-1]}
    seconds = spec.shape[-1] * a.hop_length / a.sample_rate

    fig = Figure(figsize=(8, 3))
    ax = fig.subplots()
    ax.imshow(spec[0], origin="lower", aspect="auto", cmap="magma", extent=[0, seconds, 0, a.n_mels])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel band")
    fig.tight_layout()

    timeline = None
    if frames is not None:
        timeline = Figure(figsize=(8, 3))
        ax = timeline.subplots()
        t = np.linspace(0, seconds, frames.shape[0])
        for name in list(probs)[:3]:
            ax.plot(t, frames[:, predictor.species.index(name)], label=name)
        ax.set(xlabel="Time (s)", ylabel="Probability calling", ylim=(0, 1))
        ax.legend()
        timeline.tight_layout()
    return fig, probs, timeline
