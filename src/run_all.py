"""Run everything that is left in one go (meant for a Colab GPU), skipping what is already done.

    python -m src.run_all --drive /content/drive/MyDrive/ADL     # real run
    python -m src.run_all --dry-run                              # only print what it would do

Steps
  1. data: spectrograms (and the heavily cleaned copy for the ablation) if missing; MFCC baseline if missing
  2. trains every experiment without results (ResNet18, custom CNN, the 4 ablations, ...); finished ones are
     skipped; PANNs only with --with-panns
  3. results table into README.md and docs/results.md, two fixed ensembles, weakest species
  4. Grad-CAM pictures (bird, insect, frog) into docs/figures/
  5. exports the best single model to ./model (ONNX), then zips model + README + docs into finish_bundle.zip

With --drive, finished runs are restored from <drive>/outputs at the start, and every run and the bundle are
copied back to Drive, so a Colab reset loses little. A failing step is listed at the end; the rest still run.
"""

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

OUT = Path("outputs")

EXPERIMENTS = {  # run name -> train overrides. Ablations change ONE thing in effb0_cv.
    "effb0_cv": "model.name=efficientnet_b0",
    "sed_cv": "model.name=sed_effnet_b0",
    "resnet18_cv": "model.name=resnet18",
    "custom_cnn_cv": "model.name=custom_cnn model.pretrained=false train.batch_size=16 train.lr=2e-3 "
                     "train.epochs=80 train.patience=15",
    "ab_focal_cv": "model.name=efficientnet_b0 train.loss=focal",
    "ab_mixup_cv": "model.name=efficientnet_b0 train.mixup_alpha=0.4",
    "ab_noaug_cv": "model.name=efficientnet_b0 augment.time_shift=false augment.freq_masks=0 "
                   "augment.time_masks=0",
    "ab_heavyclean_cv": "model.name=efficientnet_b0 paths.processed_dir=data/processed_clean",
}
PANNS = {"panns_cv": "model.name=panns_cnn14 train.lr=3e-4 train.batch_size=16 train.epochs=20"}
ENSEMBLES = [["effb0_cv", "sed_cv", "baseline_rf"], ["effb0_cv", "baseline_rf"]]  # fixed in advance
EXPORT_CANDIDATES = ["effb0_cv", "sed_cv", "resnet18_cv"]
CAM_CLIPS = {"bird": ("trainfile001", None), "insect": ("trainfile006", None),
             "frog": ("trainfile054", "Pelgra_call")}
WAV_DIR = Path("data/NIPS4B_BIRD_CHALLENGE_TRAIN_TEST_WAV/train")


def finished_runs():
    return {d.name for d in OUT.iterdir() if (d / "cv_results.json").exists()} if OUT.exists() else set()


def plan(finished, with_panns=False):
    """[(run name, train overrides)] for the experiments that have no results yet."""
    experiments = {**EXPERIMENTS, **(PANNS if with_panns else {})}
    return [(name, args) for name, args in experiments.items() if name not in finished]


def train_command(name, args):
    return f"python -m src.train.train {args} train.fold=-1 train.num_workers=2 run_name={name}"


def best_model(finished):
    """The export candidate with the highest out-of-fold micro AUC (None if none has finished)."""
    scores = {n: json.loads((OUT / n / "cv_results.json").read_text())["oof"]["micro_auc"]
              for n in EXPORT_CANDIDATES if n in finished}
    return max(scores, key=scores.get) if scores else None


class Runner:
    def __init__(self, dry_run, drive):
        self.dry_run, self.drive, self.failed = dry_run, Path(drive) if drive else None, []

    def sh(self, label, command):
        print(f"\n=== {label}\n$ {command}", flush=True)
        if self.dry_run:
            return True
        if subprocess.run(command, shell=True).returncode != 0:
            self.failed.append(label)
            print(f"!!! FAILED: {label}", flush=True)
            return False
        return True

    def restore_from_drive(self):
        src = self.drive / "outputs" if self.drive else None
        if src and src.exists():
            for run in src.iterdir():
                if run.is_dir() and not (OUT / run.name).exists():
                    print(f"restoring {run.name} from Drive")
                    if not self.dry_run:
                        shutil.copytree(run, OUT / run.name)

    def backup(self, run_name):
        if self.drive and not self.dry_run and (OUT / run_name).exists():
            shutil.copytree(OUT / run_name, self.drive / "outputs" / run_name, dirs_exist_ok=True)


def make_bundle(path="finish_bundle.zip"):
    files = [Path("README.md"), Path("docs/results.md"), Path("model/model.onnx"), Path("model/meta.json")]
    files += sorted(Path("docs/figures").glob("*.png"))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.exists():
                z.write(f, f.as_posix())
    return Path(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--drive", default=None, help="Drive folder to restore from / back up to")
    p.add_argument("--with-panns", action="store_true", help="also (re)train PANNs (slow, optional)")
    p.add_argument("--dry-run", action="store_true", help="print the steps without running them")
    args = p.parse_args(argv)
    run = Runner(args.dry_run, args.drive)

    run.restore_from_drive()
    finished = finished_runs()
    todo = plan(finished, args.with_panns)
    print(f"finished: {sorted(finished)}\nto run:   {[n for n, _ in todo]}")

    # 1. data and baseline
    if not Path("data/processed/train").exists():
        run.sh("spectrograms", "python -m src.data.spectrogram")
    if "baseline_rf" not in finished:
        run.sh("baseline", "python -m src.baseline_mfcc")
        run.backup("baseline_rf")
        run.backup("baseline_lr")
    if any(n == "ab_heavyclean_cv" for n, _ in todo) and not Path("data/processed_clean/train").exists():
        run.sh("heavy cleaning", "python -m src.data.clean_spectrograms")

    # 2. experiments
    for name, overrides in todo:
        if run.sh(name, train_command(name, overrides)):
            run.backup(name)

    # 3. results table (README + docs), ensembles whose members all finished, weakest species
    done = finished_runs() if not args.dry_run else finished | {n for n, _ in todo}
    ensembles = [g for g in ENSEMBLES if all(n in done for n in g)]
    ens_flags = " ".join("--ensemble " + " ".join(g) for g in ensembles)
    per_class = "--per-class ensemble" if ensembles else ""
    run.sh("results table", f"python -m src.eval.compare {ens_flags} {per_class} "
                            "--write docs/results.md --readme README.md")

    # 4./5. Grad-CAM and export for the best single model
    best = best_model(done) if not args.dry_run else EXPORT_CANDIDATES[0]
    if best:
        Path("docs/figures").mkdir(parents=True, exist_ok=True)
        for label, (clip, species) in CAM_CLIPS.items():
            wav = (WAV_DIR / f"nips4b_birds_{clip}.wav").as_posix()
            extra = f" --species {species}" if species else ""
            run.sh(f"grad-cam {label}", f"python -m src.eval.gradcam --run outputs/{best} --audio {wav}"
                                        f"{extra} --out docs/figures/gradcam_{label}_{clip}.png")
        run.sh(f"export {best}", f"python -m src.export_onnx --run outputs/{best} --out model")

    if not args.dry_run:
        bundle = make_bundle()
        print(f"\nbundle: {bundle} ({bundle.stat().st_size / 1e6:.1f} MB)")
        if run.drive:
            shutil.copy(bundle, run.drive / bundle.name)
            print(f"copied to {run.drive / bundle.name}")
    print("\nFAILED STEPS: " + (", ".join(run.failed) if run.failed else "none"))


if __name__ == "__main__":
    main()
