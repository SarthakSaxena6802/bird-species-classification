"""Multi-label metrics."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_metrics(y_true, y_prob):
    """y_true, y_prob: (n_clips, n_species).

    micro_auc: AUC over all (clip, species) pairs, like the Kaggle leaderboard.
    macro_auc, map: averaged over species that have both present and absent clips in y_true
    (a species missing from a small fold has no defined AUC).
    """
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    positives = y_true.sum(axis=0)
    valid = (positives > 0) & (positives < len(y_true))
    return {
        "micro_auc": float(roc_auc_score(y_true.ravel(), y_prob.ravel())),
        "macro_auc": float(roc_auc_score(y_true[:, valid], y_prob[:, valid], average="macro")),
        "map": float(average_precision_score(y_true[:, valid], y_prob[:, valid], average="macro")),
        "n_valid_species": int(valid.sum()),
    }
