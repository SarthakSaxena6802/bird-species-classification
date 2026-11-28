"""Baseline: MFCC summary features + Random Forest / Logistic Regression, scored on the shared folds.

    python -m src.baseline_mfcc            # both models, 5-fold CV, writes outputs/baseline_rf, baseline_lr

Each clip's MFCC file (17 rows x N frames) becomes one row of numbers: mean, std, min and max of every
row and of its frame-to-frame change (17 x 4 x 2 = 136 features). The same outputs as the CNN runs are
written (oof_fold{k}.csv, cv_results.json), so src.eval.compare puts everything in one table.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data.labels import labels_from_config
from src.eval.metrics import compute_metrics

MFCC_DIR = "NIPS4B_BIRD_CHALLENGE_TRAIN_TEST_MFCC"


def load_mfcc(path):
    """(17, frames). NaN / -Inf frames (digital silence, e.g. trainfile060) become the row's minimum."""
    m = np.atleast_2d(np.loadtxt(path, dtype=np.float32))
    for row in m:
        finite = np.isfinite(row)
        row[~finite] = row[finite].min() if finite.any() else 0.0
    return m


def features(mfcc):
    delta = np.diff(mfcc, axis=1) if mfcc.shape[1] > 1 else np.zeros_like(mfcc)
    return np.concatenate([f(a, axis=1) for a in (mfcc, delta) for f in (np.mean, np.std, np.min, np.max)])


def feature_table(raw_dir, file_ids):
    paths = {p.name.split("_")[-1][:-4]: p for p in (Path(raw_dir) / MFCC_DIR / "train").glob("*.txt")}
    assert set(file_ids) <= set(paths), "MFCC files missing; check data/ (see README section 2)"
    return np.stack([features(load_mfcc(paths[f])) for f in file_ids])


def rf_probs(model, x):
    """RandomForest gives one (n, 2) array per species; a species with a single class in training is constant."""
    out = []
    for classes, p in zip(model.classes_, model.predict_proba(x)):
        out.append(p[:, 1] if len(classes) == 2 else np.full(len(x), float(classes[0])))
    return np.stack(out, axis=1)


MODELS = {
    "baseline_rf": (lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42), rf_probs),
    "baseline_lr": (lambda: make_pipeline(StandardScaler(), OneVsRestClassifier(
        LogisticRegression(C=0.1, max_iter=2000), n_jobs=-1)), lambda m, x: m.predict_proba(x)),
}


def main():
    cfg = load_config()
    labels = labels_from_config(cfg)
    folds = pd.read_csv(cfg.paths.folds_csv).set_index("file_id").loc[labels.index, "fold"].to_numpy()
    x, y = feature_table(cfg.paths.raw_dir, labels.index), labels.to_numpy()
    print(f"features {x.shape}, labels {y.shape}")

    for name, (make, probs_of) in MODELS.items():
        out = Path(cfg.paths.output_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        per_fold = []
        for k in range(cfg.cv.n_folds):
            val = folds == k
            model = make().fit(x[~val], y[~val])
            probs = probs_of(model, x[val])
            pd.DataFrame(probs, index=labels.index[val], columns=labels.columns).to_csv(out / f"oof_fold{k}.csv")
            per_fold.append(compute_metrics(y[val], probs))
        oof = pd.concat([pd.read_csv(out / f"oof_fold{k}.csv", index_col="file_id")
                         for k in range(cfg.cv.n_folds)])
        result = {"oof": compute_metrics(labels.loc[oof.index].to_numpy(), oof.to_numpy()), "folds": per_fold}
        (out / "cv_results.json").write_text(json.dumps(result, indent=2))
        print(name, {k: round(v, 4) for k, v in result["oof"].items()})


if __name__ == "__main__":
    main()
