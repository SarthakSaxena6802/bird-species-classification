"""BirdDataset: one spectrogram + its 87-dim 0/1 label vector (the shared contract)."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.augment import augment


class BirdDataset(Dataset):
    """Returns (spectrogram (1, n_mels, T) float32, labels (num_classes,) float32).

    file_ids: clip ids, e.g. ["trainfile001", ...]
    labels:   array (len(file_ids), num_classes) of 0/1; None for the test set (zeros)
    spec_dir: folder with <file_id>.npy made by `python -m src.data.spectrogram`
    aug_cfg:  the `augment` config section; used only when train=True
    """

    def __init__(self, file_ids, labels=None, spec_dir="data/processed/train",
                 train=False, aug_cfg=None, num_classes=87, seed=42):
        self.file_ids = list(file_ids)
        if labels is None:
            labels = np.zeros((len(self.file_ids), num_classes))
        self.labels = np.asarray(labels, dtype=np.float32)
        self.spec_dir = Path(spec_dir)
        self.train = train
        self.aug_cfg = aug_cfg
        self.rng = np.random.default_rng(seed)

        missing = [f for f in self.file_ids if not (self.spec_dir / f"{f}.npy").exists()]
        assert not missing, (
            f"{len(missing)} spectrograms missing in {self.spec_dir} (e.g. {missing[0]}). "
            "Run `python -m src.data.spectrogram` first."
        )

    def __len__(self):
        return len(self.file_ids)

    def __getitem__(self, i):
        spec = np.load(self.spec_dir / f"{self.file_ids[i]}.npy")
        if self.train and self.aug_cfg is not None:
            spec = augment(spec, self.aug_cfg, self.rng)
        return torch.from_numpy(np.ascontiguousarray(spec)), torch.from_numpy(self.labels[i])
