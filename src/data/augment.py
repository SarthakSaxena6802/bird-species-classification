"""Spectrogram augmentations, applied only while training (so the model can't just memorise clips)."""

import numpy as np


def time_shift(spec, rng):
    """Roll the clip in time by a random amount (a call can start anywhere)."""
    return np.roll(spec, rng.integers(spec.shape[-1]), axis=-1)


def spec_augment(spec, rng, freq_masks, freq_width, time_masks, time_width):
    """SpecAugment: blank out random pitch bands and time ranges."""
    spec = spec.copy()
    n_mels, n_frames = spec.shape[-2:]
    for _ in range(freq_masks):
        w = rng.integers(0, freq_width + 1)
        f0 = rng.integers(0, max(1, n_mels - w))
        spec[..., f0:f0 + w, :] = 0.0
    for _ in range(time_masks):
        w = rng.integers(0, time_width + 1)
        t0 = rng.integers(0, max(1, n_frames - w))
        spec[..., t0:t0 + w] = 0.0
    return spec


def augment(spec, cfg, rng):
    """cfg: the `augment` section of the config."""
    if cfg.time_shift:
        spec = time_shift(spec, rng)
    return spec_augment(spec, rng, cfg.freq_masks, cfg.freq_mask_width,
                        cfg.time_masks, cfg.time_mask_width)
