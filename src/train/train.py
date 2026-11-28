"""Train a model on one fold (or all 5) and save the best checkpoint.

    python -m src.train.train                                   # fold 0, default config
    python -m src.train.train model.name=resnet18 train.epochs=5
    python -m src.train.train train.fold=-1 run_name=effb0_cv   # all 5 folds + CV score

Outputs in outputs/<run_name>/:
    config.yaml, fold{k}.pt (best checkpoint), history_fold{k}.csv,
    oof_fold{k}.csv (validation probabilities), cv_results.json (only with train.fold=-1)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.config import DEFAULT_CONFIG, load_config
from src.data.dataset import BirdDataset
from src.data.labels import labels_from_config
from src.eval.metrics import compute_metrics
from src.models.factory import build_model
from src.train.losses import get_loss
from src.utils import get_device, seed_everything


def run_dir(cfg):
    return Path(cfg.paths.output_dir) / (cfg.run_name or cfg.model.name)


@torch.no_grad()
def predict_logits(model, loader, device, amp=False):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device_type=device.type, enabled=amp):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def make_scheduler(cfg, optimizer, steps_per_epoch):
    total = cfg.train.epochs * steps_per_epoch
    if cfg.train.scheduler == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg.train.lr, total_steps=total)
    assert cfg.train.scheduler == "cosine", f"Unknown scheduler '{cfg.train.scheduler}'"
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)


def train_fold(cfg, fold):
    seed_everything(cfg.seed)
    device = get_device()
    amp = bool(cfg.train.amp) and device.type == "cuda"
    out_dir = run_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = labels_from_config(cfg)
    folds = pd.read_csv(cfg.paths.folds_csv).set_index("file_id").loc[labels.index, "fold"]
    is_val = (folds == fold).to_numpy()
    species = labels.columns.tolist()
    spec_dir = Path(cfg.paths.processed_dir) / "train"
    common = dict(spec_dir=spec_dir, num_classes=cfg.num_classes, seed=cfg.seed)
    train_ds = BirdDataset(labels.index[~is_val], labels.to_numpy()[~is_val], train=True,
                           aug_cfg=cfg.augment, **common)
    val_ds = BirdDataset(labels.index[is_val], labels.to_numpy()[is_val], **common)
    loader_args = dict(batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers,
                       pin_memory=device.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_args)
    val_dl = DataLoader(val_ds, shuffle=False, **loader_args)

    model = build_model(cfg.model.name, cfg.num_classes, cfg.model.pretrained,
                        cfg.model.drop_rate).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay)
    scheduler = make_scheduler(cfg, optimizer, len(train_dl))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = get_loss(cfg.train.loss)

    wandb_run = None
    if cfg.logging.wandb:
        import wandb
        wandb_run = wandb.init(project=cfg.logging.project, name=f"{out_dir.name}_fold{fold}",
                               config=OmegaConf.to_container(cfg), reinit=True)

    print(f"fold {fold}: {len(train_ds)} train / {len(val_ds)} val clips, "
          f"model {cfg.model.name}, device {device}")
    rng = np.random.default_rng(cfg.seed)
    best, best_epoch, history = -np.inf, 0, []
    for epoch in range(1, cfg.train.epochs + 1):
        start = time.time()
        model.train()
        losses = []
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            if cfg.train.mixup_alpha > 0:          # blend pairs of clips and their labels
                lam = float(rng.beta(cfg.train.mixup_alpha, cfg.train.mixup_alpha))
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[perm]
                y = lam * y + (1 - lam) * y[perm]
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = criterion(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())

        logits = predict_logits(model, val_dl, device, amp)
        probs = 1 / (1 + np.exp(-logits))
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               **compute_metrics(val_ds.labels, probs), "time_s": round(time.time() - start, 1)}
        history.append(row)
        if wandb_run:
            wandb_run.log(row)

        score = row[cfg.train.monitor]
        improved = score > best
        print(f"  epoch {epoch:3d}  train {row['train_loss']:.4f}  micro_auc {row['micro_auc']:.4f}"
              f"  macro_auc {row['macro_auc']:.4f}  map {row['map']:.4f}  "
              f"{row['time_s']}s{'  *' if improved else ''}")
        if improved:
            best, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "config": OmegaConf.to_container(cfg),
                        "species": species, "fold": fold, "epoch": epoch}, out_dir / f"fold{fold}.pt")
            oof = pd.DataFrame(probs, index=pd.Index(val_ds.file_ids, name="file_id"),
                               columns=species)
            oof.to_csv(out_dir / f"oof_fold{fold}.csv")
        elif epoch - best_epoch >= cfg.train.patience:
            print(f"  early stop: no {cfg.train.monitor} gain for {cfg.train.patience} epochs")
            break

    pd.DataFrame(history).to_csv(out_dir / f"history_fold{fold}.csv", index=False)
    if wandb_run:
        wandb_run.finish()
    print(f"fold {fold} best epoch {best_epoch}: {cfg.train.monitor} = {best:.4f}")
    return history[best_epoch - 1]


def cross_validate(cfg):
    """Train every fold, then score all out-of-fold predictions together."""
    per_fold = [train_fold(cfg, k) for k in range(cfg.cv.n_folds)]
    out_dir = run_dir(cfg)
    oof = pd.concat([pd.read_csv(out_dir / f"oof_fold{k}.csv", index_col="file_id")
                     for k in range(cfg.cv.n_folds)])
    labels = labels_from_config(cfg).loc[oof.index]
    results = {"oof": compute_metrics(labels.to_numpy(), oof.to_numpy()), "folds": per_fold}
    (out_dir / "cv_results.json").write_text(json.dumps(results, indent=2))
    print("CV (out-of-fold):", {k: round(v, 4) for k, v in results["oof"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("overrides", nargs="*", help="key=value config overrides, e.g. train.epochs=5")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)

    run_dir(cfg).mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir(cfg) / "config.yaml")
    if cfg.train.fold == -1:
        cross_validate(cfg)
    else:
        train_fold(cfg, cfg.train.fold)


if __name__ == "__main__":
    main()
