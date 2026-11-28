import numpy as np
import soundfile as sf

from src.config import load_config
from src.data.spectrogram import audio_to_spectrogram, n_frames


def write(path, seconds, sr=44100, amp=0.1):
    sf.write(path, amp * np.random.default_rng(0).standard_normal(int(seconds * sr)).astype("f4"), sr)


def test_shape_range_and_exact_zero_padding(tmp_path):
    cfg = load_config()
    a = cfg.audio
    for seconds, amp in ((2.0, 0.1), (2.0, 0.001)):          # loud and quiet clip: padding must match
        write(tmp_path / "c.wav", seconds, amp=amp)
        spec = audio_to_spectrogram(tmp_path / "c.wav", cfg)
        real = 1 + int(seconds * a.sample_rate) // a.hop_length
        assert spec.shape == (1, a.n_mels, n_frames(cfg)) and spec.dtype == np.float32
        assert 0 <= spec.min() and spec.max() <= 1 and spec[..., :real].max() == 1.0
        assert (spec[..., real:] == 0).all()


def test_long_clip_is_cropped_and_silence_is_blank(tmp_path):
    cfg = load_config()
    write(tmp_path / "long.wav", 7.0)
    assert audio_to_spectrogram(tmp_path / "long.wav", cfg).shape[-1] == n_frames(cfg)
    sf.write(tmp_path / "silent.wav", np.zeros(44100, "f4"), 44100)
    assert audio_to_spectrogram(tmp_path / "silent.wav", cfg).max() == 0
