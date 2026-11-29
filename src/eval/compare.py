"""Compare runs (CNNs, baselines), ensemble them, and find the weak species.

    python -m src.eval.compare                                   # table of every run in outputs/
    python -m src.eval.compare --ensemble effb0_cv sed_cv        # average those runs' predictions
                                                                 # (repeat --ensemble for several ensembles)
    python -m src.eval.compare --per-class effb0_cv              # per-species AUC / AP / best F1
    python -m src.eval.compare --write docs/results.md           # save the table as markdown
    python -m src.eval.compare --readme README.md                # put the table into the README results block

Scores are out-of-fold: each clip is predicted by a model that never saw it in training.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.config import load_config
from src.data.labels import labels_from_config
from src.eval.metrics import compute_metrics

README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def load_oof(run_dir):
    """All out-of-fold probabilities of a run: DataFrame (clip x species), sorted by clip."""
    parts = sorted(Path(run_dir).glob("oof_fold*.csv"))
    assert parts, f"No oof_fold*.csv in {run_dir}"
    return pd.concat([pd.read_csv(p, index_col="file_id") for p in parts]).sort_index()


def complete_runs(output_dir, n_folds):
    return sorted(d.name for d in Path(output_dir).iterdir()
                  if d.is_dir() and len(list(d.glob("oof_fold*.csv"))) == n_folds)


def results_table(oofs, labels):
    rows = []
    for name, oof in oofs.items():
        m = compute_metrics(labels.loc[oof.index].to_numpy(), oof.to_numpy())
        rows.append({"model": name, "micro_auc": m["micro_auc"], "macro_auc": m["macro_auc"], "map": m["map"]})
    return pd.DataFrame(rows).sort_values("micro_auc", ascending=False).reset_index(drop=True)


def update_readme(path, table_md):
    """Replace what is between the RESULTS markers in the README with the table."""
    text = Path(path).read_text(encoding="utf-8")
    assert README_START in text and README_END in text, f"{path} has no results block"
    head, rest = text.split(README_START, 1)
    tail = rest.split(README_END, 1)[1]
    Path(path).write_text(f"{head}{README_START}\n{table_md}\n{README_END}{tail}", encoding="utf-8")


def per_class(oof, labels):
    """Per-species AUC, average precision and best-threshold F1, worst species first (error analysis)."""
    y = labels.loc[oof.index]
    rows = []
    for s in oof.columns:
        prec, rec, thr = precision_recall_curve(y[s], oof[s])
        f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
        rows.append({"species": s, "clips": int(y[s].sum()), "auc": roc_auc_score(y[s], oof[s]),
                     "ap": average_precision_score(y[s], oof[s]), "best_f1": f1.max(),
                     "best_threshold": float(thr[max(f1[:-1].argmax(), 0)]) if len(thr) else 0.5})
    return pd.DataFrame(rows).sort_values("auc").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ensemble", nargs="+", action="append", metavar="RUN",
                   help="average these runs' predictions (repeat the flag for several ensembles)")
    p.add_argument("--per-class", metavar="RUN", help="per-species table for one run (or 'ensemble')")
    p.add_argument("--write", metavar="FILE", help="also save the table as markdown")
    p.add_argument("--readme", metavar="FILE", help="put the table into this README's results block")
    args = p.parse_args()

    cfg = load_config()
    labels = labels_from_config(cfg)
    names = complete_runs(cfg.paths.output_dir, cfg.cv.n_folds)
    oofs = {n: load_oof(Path(cfg.paths.output_dir) / n) for n in names}
    ens = None                                   # the first ensemble, used by --per-class ensemble
    for group in args.ensemble or []:
        missing = [n for n in group if n not in oofs]
        assert not missing, f"runs not found (or not all 5 folds done): {missing}; have {names}"
        avg = sum(oofs[n] for n in group) / len(group)
        oofs["ensemble: " + " + ".join(group)] = avg
        ens = avg if ens is None else ens

    text = results_table(oofs, labels).to_markdown(index=False, floatfmt=".4f")
    print(text)
    if args.write:
        Path(args.write).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write).write_text("# Results (5-fold CV, out-of-fold)\n\n" + text + "\n", encoding="utf-8")
    if args.readme:
        update_readme(args.readme, text)
    if args.per_class:
        oof = ens if args.per_class == "ensemble" else oofs[args.per_class]
        report = per_class(oof, labels)
        print(f"\nWeakest 10 species ({args.per_class}):")
        print(report.head(10).to_markdown(index=False, floatfmt=".3f"))
        print(f"\nmean best-threshold F1: {report.best_f1.mean():.3f} "
              "(thresholds tuned on the same predictions, so slightly optimistic)")


if __name__ == "__main__":
    main()
