import json
import zipfile
from pathlib import Path

from src import run_all
from src.eval.compare import README_END, README_START, update_readme


def test_plan_skips_finished_and_panns_is_opt_in():
    names = [n for n, _ in run_all.plan({"effb0_cv", "sed_cv"})]
    assert "effb0_cv" not in names and "sed_cv" not in names
    assert {"resnet18_cv", "custom_cnn_cv", "ab_focal_cv", "ab_heavyclean_cv"} <= set(names)
    assert "panns_cv" not in names
    assert "panns_cv" in [n for n, _ in run_all.plan(set(), with_panns=True)]


def test_ablations_change_exactly_one_thing():
    base = set(run_all.EXPERIMENTS["effb0_cv"].split())
    for name in ("ab_focal_cv", "ab_mixup_cv", "ab_heavyclean_cv"):
        assert len(set(run_all.EXPERIMENTS[name].split()) - base) == 1


def test_train_command():
    cmd = run_all.train_command("resnet18_cv", "model.name=resnet18")
    assert cmd == ("python -m src.train.train model.name=resnet18 train.fold=-1 "
                   "train.num_workers=2 run_name=resnet18_cv")


def test_best_model_picks_highest_micro_auc(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "OUT", tmp_path)
    for name, auc in (("effb0_cv", 0.93), ("sed_cv", 0.95), ("resnet18_cv", 0.9)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "cv_results.json").write_text(json.dumps({"oof": {"micro_auc": auc}}))
    assert run_all.best_model(run_all.finished_runs()) == "sed_cv"
    assert run_all.best_model(set()) is None


def test_update_readme_replaces_only_the_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{README_START}\nold table\n{README_END}\nafter\n", encoding="utf-8")
    update_readme(readme, "| new |")
    assert readme.read_text(encoding="utf-8") == f"before\n{README_START}\n| new |\n{README_END}\nafter\n"


def test_dry_run_prints_plan_without_running(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in ("effb0_cv", "sed_cv", "baseline_rf"):
        (tmp_path / "outputs" / name).mkdir(parents=True)
        (tmp_path / "outputs" / name / "cv_results.json").write_text(json.dumps({"oof": {"micro_auc": 0.9}}))
    run_all.main(["--dry-run"])
    out = capsys.readouterr().out
    assert "run_name=resnet18_cv" in out and "run_name=ab_heavyclean_cv" in out
    assert "clean_spectrograms" in out and "src.data.spectrogram" in out
    assert "run_name=effb0_cv" not in out and "panns" not in out
    assert "--ensemble effb0_cv sed_cv baseline_rf" in out and "--readme README.md" in out
    assert "src.export_onnx" in out and "gradcam_frog_trainfile054" in out
    assert not Path("finish_bundle.zip").exists()


def test_bundle_contains_only_existing_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("README.md").write_text("x")
    Path("docs/figures").mkdir(parents=True)
    Path("docs/figures/a.png").write_bytes(b"png")
    with zipfile.ZipFile(run_all.make_bundle()) as z:
        assert sorted(z.namelist()) == ["README.md", "docs/figures/a.png"]


def test_runner_reports_failures_and_keeps_going(capsys):
    runner = run_all.Runner(dry_run=False, drive=None)
    assert runner.sh("fine", 'python -c "pass"') is True
    assert runner.sh("broken", 'python -c "raise SystemExit(3)"') is False
    assert runner.failed == ["broken"]


def test_drive_restore_and_backup(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "OUT", tmp_path / "outputs")
    drive = tmp_path / "drive"
    (drive / "outputs" / "old_run").mkdir(parents=True)
    (drive / "outputs" / "old_run" / "cv_results.json").write_text("{}")
    runner = run_all.Runner(dry_run=False, drive=drive)
    runner.restore_from_drive()
    assert (tmp_path / "outputs" / "old_run" / "cv_results.json").exists()

    (tmp_path / "outputs" / "new_run").mkdir()
    (tmp_path / "outputs" / "new_run" / "fold0.pt").write_bytes(b"w")
    runner.backup("new_run")
    assert (drive / "outputs" / "new_run" / "fold0.pt").exists()
