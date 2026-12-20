"""Standardized AMP training loop for ViT-B/16 vs. ResNet-50 benchmarks.

Features:
  - Identical Loss (CrossEntropy), Optimizer (AdamW), Cosine Annealing w/ optional
    linear warmup, batch size 32, and FP16 AMP across both architectures.
  - Strict trial-wise leakage guard before training starts.
  - Multi-seed execution + experiment matrix runner (E1..E8, E9_vit, E9_resnet).
  - Saves compact outputs per run:
      runs/<exp_id>_seed<seed>/
        best.pt
        history.csv
        test_predictions.parquet
        metrics.json
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.data.dataset import build_dataloaders, make_trial_splits
from src.models.factory import build_model
from src.utils import ensure_dir, load_config, save_json, set_seed


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict:
    """Compute Accuracy, Macro-F1, ROC-AUC, and Confusion Matrix."""
    y_pred = np.argmax(probs, axis=1)
    p1 = probs[:, 1]
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, p1)) if len(np.unique(y_true)) == 2 else float("nan")
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "n_samples": int(len(y_true)),
    }


def _build_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, int(warmup_epochs))
    total = max(1, int(epochs))

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(1, total - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate a loader returning (avg_loss, y_true, softmax_probs)."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs = []
    all_labels = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast(enabled=use_amp, dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        probs = torch.softmax(logits.float(), dim=1)
        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    avg_loss = total_loss / max(1, total_n)
    return avg_loss, np.concatenate(all_labels), np.concatenate(all_probs)


def train_single_run(
    exp_id: str,
    train_trials: List[int],
    test_trial: int,
    arch: str,
    input_mode: str,
    seed: int,
    cfg: Dict,
    data_root: str | Path,
    out_root: str | Path,
    splits_df: pd.DataFrame,
    epochs_override: Optional[int] = None,
    tiny_debug: bool = False,
) -> Dict:
    """Train one (experiment, seed) configuration and evaluate on the unseen test trial."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["training"]
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"

    run_name = f"{exp_id}_{arch}_{input_mode}_seed{seed}"
    run_dir = ensure_dir(Path(out_root) / "runs" / run_name)

    train_df, val_df, test_df = make_trial_splits(
        splits_df,
        train_trials=train_trials,
        test_trial=test_trial,
        val_frac=float(cfg["dataset"].get("val_frac", 0.15)),
        val_split_by=str(cfg["dataset"].get("val_split_by", "v_block")),
        only_post_drydown_train=bool(cfg["dataset"].get("train_only_post_drydown", False)),
        seed=seed,
    )

    if tiny_debug:
        # Sanity-check overfitting on a tiny balanced subset (Plannning.pdf Wk 8!)
        train_df = train_df.groupby("label", group_keys=False).head(32).reset_index(drop=True)
        val_df = val_df.groupby("label", group_keys=False).head(16).reset_index(drop=True)
        test_df = test_df.groupby("label", group_keys=False).head(16).reset_index(drop=True)

    print(
        f"\n[Train] {run_name} | device={device} amp={use_amp} | "
        f"train={len(train_df)} (trials {train_trials}) val={len(val_df)} test={len(test_df)} (trial {test_trial})"
    )

    dl_train, dl_val, dl_test = build_dataloaders(
        train_df, val_df, test_df, data_root, input_mode=input_mode, cfg=cfg, seed=seed
    )

    model = build_model(arch, cfg).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(tcfg.get("label_smoothing", 0.0)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.get("lr", 5e-5)),
        weight_decay=float(tcfg.get("weight_decay", 1e-2)),
    )
    epochs = int(epochs_override or tcfg.get("epochs", 40))
    patience = int(tcfg.get("patience", 8))
    grad_clip = float(tcfg.get("grad_clip_norm", 1.0))
    scheduler = _build_scheduler(optimizer, epochs=epochs, warmup_epochs=int(tcfg.get("warmup_epochs", 2)))
    scaler = GradScaler(enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: List[Dict] = []
    ckpt_path = run_dir / "best.pt"
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_n = 0
        lr_now = optimizer.param_groups[0]["lr"]

        pbar = tqdm(dl_train, desc=f"Ep {epoch:02d}/{epochs:02d}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp, dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = y.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_n += bs
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, tr_n)
        tr_acc = tr_correct / max(1, tr_n)

        val_loss, y_val, p_val = predict_loader(model, dl_val, criterion, device, use_amp)
        val_m = compute_classification_metrics(y_val, p_val)

        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_m["accuracy"],
            "val_f1": val_m["macro_f1"],
            "val_auc": val_m["roc_auc"],
        }
        history.append(row)
        print(
            f"  Ep {epoch:02d}: tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_m['accuracy']:.4f} val_f1={val_m['macro_f1']:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": arch,
                    "input_mode": input_mode,
                    "exp_id": exp_id,
                    "seed": seed,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "train_trials": train_trials,
                    "test_trial": test_trial,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch}, val_loss={best_val_loss:.4f})")
                break

    elapsed_sec = time.time() - t0
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    # Evaluate best checkpoint on 100% unseen test trial
    best_state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])
    test_loss, y_test, p_test = predict_loader(model, dl_test, criterion, device, use_amp)
    test_m = compute_classification_metrics(y_test, p_test)

    # Per-day accuracy curve (comparable to Banerjee et al. Fig. 7!)
    preds_df = test_df[["sample_id", "trial_id", "day_num", "plant_id", "label"]].copy()
    preds_df["prob_0"] = p_test[:, 0]
    preds_df["prob_1"] = p_test[:, 1]
    preds_df["pred"] = np.argmax(p_test, axis=1)
    preds_df["correct"] = (preds_df["pred"] == preds_df["label"]).astype(int)
    preds_df["p_true"] = np.where(preds_df["label"] == 1, preds_df["prob_1"], preds_df["prob_0"])
    preds_df["p_pred"] = np.max(p_test, axis=1)
    preds_df.to_parquet(run_dir / "test_predictions.parquet", index=False)

    day_acc = (
        preds_df.groupby("day_num")["correct"].mean().round(4).to_dict()
        if "day_num" in preds_df.columns
        else {}
    )
    day_acc = {str(int(k)): float(v) for k, v in day_acc.items()}

    metrics = {
        "exp_id": exp_id,
        "run_name": run_name,
        "arch": arch,
        "input_mode": input_mode,
        "seed": seed,
        "train_trials": train_trials,
        "test_trial": test_trial,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "test_loss": float(test_loss),
        "test": test_m,
        "day_accuracy": day_acc,
        "elapsed_sec": round(elapsed_sec, 1),
        "ckpt_path": str(ckpt_path),
    }
    save_json(metrics, run_dir / "metrics.json")
    print(
        f"[Done] {run_name} -> Test Acc={test_m['accuracy']:.4f} | "
        f"F1={test_m['macro_f1']:.4f} | AUC={test_m['roc_auc']:.4f} ({elapsed_sec:.1f}s)"
    )
    return metrics


def aggregate_benchmark_summary(runs_root: str | Path, out_path: str | Path) -> pd.DataFrame:
    """Aggregate all runs/*/metrics.json into Mean ± SD table per exp_id."""
    all_m = []
    for mp in sorted(Path(runs_root).glob("*/metrics.json")):
        import json

        with open(mp, "r", encoding="utf-8") as f:
            m = json.load(f)
        all_m.append(
            {
                "exp_id": m["exp_id"],
                "arch": m["arch"],
                "input_mode": m["input_mode"],
                "train_trials": str(m["train_trials"]),
                "test_trial": m["test_trial"],
                "seed": m["seed"],
                "accuracy": m["test"]["accuracy"],
                "macro_f1": m["test"]["macro_f1"],
                "roc_auc": m["test"]["roc_auc"],
                "best_epoch": m["best_epoch"],
                "elapsed_sec": m["elapsed_sec"],
            }
        )
    if not all_m:
        return pd.DataFrame()
    raw_df = pd.DataFrame(all_m)
    raw_df.to_csv(Path(out_path).with_name("benchmark_per_seed.csv"), index=False)

    agg = (
        raw_df.groupby(["exp_id", "arch", "input_mode", "train_trials", "test_trial"], sort=True)
        .agg(
            n_seeds=("seed", "count"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            f1_mean=("macro_f1", "mean"),
            f1_std=("macro_f1", "std"),
            auc_mean=("roc_auc", "mean"),
            auc_std=("roc_auc", "std"),
        )
        .reset_index()
    )
    agg.to_csv(out_path, index=False)
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT-B/16 vs ResNet-50 on cached maize dataset.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--exps", nargs="+", default=["E1", "E2", "E3", "E4"], help="Experiment IDs from default.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Override seed list")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--tiny-debug", action="store_true", help="Fast overfit sanity check on tiny subset")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = args.data_root or cfg["paths"]["preprocessed_root"]
    out_root = ensure_dir(args.out_root or cfg["paths"]["outputs_root"])

    splits_path = Path(data_root) / "splits.csv"
    if not splits_path.exists():
        raise FileNotFoundError(f"splits.csv not found at {splits_path}. Run prepare_dataset.py first!")
    splits_df = pd.read_csv(splits_path)

    for exp_id in args.exps:
        if exp_id not in cfg["experiments"]:
            raise ValueError(f"Unknown exp_id '{exp_id}'. Available: {list(cfg['experiments'])}")
        spec = cfg["experiments"][exp_id]
        seeds = args.seeds if args.seeds is not None else spec["seeds"]
        for seed in seeds:
            train_single_run(
                exp_id=exp_id,
                train_trials=spec["train_trials"],
                test_trial=spec["test_trial"],
                arch=spec["model"],
                input_mode=spec["input_mode"],
                seed=int(seed),
                cfg=cfg,
                data_root=data_root,
                out_root=out_root,
                splits_df=splits_df,
                epochs_override=args.epochs,
                tiny_debug=args.tiny_debug,
            )

    summary_df = aggregate_benchmark_summary(out_root / "runs", out_root / "benchmark_summary.csv")
    if not summary_df.empty:
        print("\n=== Benchmark Summary (Mean ± SD) ===")
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
