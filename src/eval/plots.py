"""IEEE-paper-style 300-DPI Matplotlib/Seaborn figures (Plannning.pdf Module D).

Generates:
  1. benchmark_bar.png         — Accuracy, Macro-F1, ROC-AUC (Mean ± SD)
  2. day_accuracy_curve.png    — Day-by-day Accuracy curve (comparable to Banerjee Fig. 7)
  3. confusion_matrices.png    — Side-by-side ViT vs. ResNet CMs
  4. roc_curves.png            — ROC curves (full-plant vs. cropped)
  5. xai_visual_panel_*.png    — Original | Plant Mask | ViT CAM | ResNet CAM | Test A | Test B
  6. perturbation_deltas.png   — ΔAccuracy / ΔConfidence grouped bars (Test A vs. Test B)
  7. progressive_curves.png    — Test C confidence-drop curve vs. area-matched random control
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve

sns.set_theme(style="whitegrid", font_scale=1.05)
DPI = 300
NAVY = "#0B2545"
TEAL = "#138A72"
CORAL = "#E05A47"
GOLD = "#D4A017"
SLATE = "#5C6B73"


def plot_benchmark_bars(summary_csv: str | Path, out_path: str | Path) -> None:
    df = pd.read_csv(summary_csv)
    if df.empty:
        return
    df = df.sort_values("exp_id")
    labels = [f"{r.exp_id}\n({r.arch}, {r.input_mode})" for r in df.itertuples()]
    x = np.arange(len(df))
    w = 0.26

    fig, ax = plt.subplots(figsize=(max(8, 1.35 * len(df)), 5.0), dpi=DPI)
    for offset, col, std_col, name, color in [
        (-w, "acc_mean", "acc_std", "Accuracy", NAVY),
        (0.0, "f1_mean", "f1_std", "Macro-F1", TEAL),
        (w, "auc_mean", "auc_std", "ROC-AUC", GOLD),
    ]:
        vals = df[col].values
        errs = df[std_col].fillna(0.0).values
        ax.bar(x + offset, vals, width=w, yerr=errs, capsize=3, label=name, color=color, edgecolor="white", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score (Mean ± SD across seeds)")
    ax.set_title("Benchmark: ViT-B/16 vs. ResNet-50 (Strict Trial-Wise Hold-Out)", fontweight="bold", color=NAVY)
    ax.legend(frameon=True, ncol=3, loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_day_accuracy_curves(runs_root: str | Path, out_path: str | Path, test_trial: Optional[int] = None) -> None:
    """Plot mean ± SD day-by-day Accuracy curves grouped by (exp_id, arch, input_mode)."""
    rows = []
    for pp in sorted(Path(runs_root).glob("*/test_predictions.parquet")):
        run_name = pp.parent.name
        parts = run_name.split("_seed")
        group = parts[0]
        df = pd.read_parquet(pp)
        if test_trial is not None and not df.empty and int(df["trial_id"].iloc[0]) != int(test_trial):
            continue
        day_acc = df.groupby("day_num")["correct"].mean()
        for d, a in day_acc.items():
            rows.append({"group": group, "run_name": run_name, "day_num": int(d), "accuracy": float(a)})

    if not rows:
        return
    all_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=DPI)
    palette = sns.color_palette("tab10", n_colors=all_df["group"].nunique())
    for (grp, sub), color in zip(all_df.groupby("group"), palette):
        agg = sub.groupby("day_num")["accuracy"].agg(["mean", "std"]).reset_index()
        ax.plot(agg["day_num"], agg["mean"], marker="o", linewidth=2.0, label=grp, color=color)
        if agg["std"].notna().any():
            std = agg["std"].fillna(0.0)
            ax.fill_between(agg["day_num"], agg["mean"] - std, agg["mean"] + std, alpha=0.15, color=color)

    ax.axhline(0.5, linestyle="--", color=SLATE, linewidth=1.0, label="Chance (50%)")
    ax.set_xlabel("Trial Day")
    ax.set_ylabel("Classification Accuracy")
    title = "Day-by-Day Accuracy Progression"
    if test_trial is not None:
        title += f" (Unseen Test Trial {test_trial})"
    ax.set_title(title, fontweight="bold", color=NAVY)
    ax.set_ylim(0.35, 1.02)
    ax.legend(fontsize=8, ncol=2, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_matrices_pair(
    pred_paths: Dict[str, str | Path],
    out_path: str | Path,
) -> None:
    """Plot side-by-side normalized confusion matrices for selected runs."""
    items = [(k, Path(v)) for k, v in pred_paths.items() if Path(v).exists()]
    if not items:
        return
    fig, axes = plt.subplots(1, len(items), figsize=(4.2 * len(items), 3.8), dpi=DPI)
    if len(items) == 1:
        axes = [axes]
    class_names = ["Well-Watered", "Drought"]

    for ax, (title, pp) in zip(axes, items):
        df = pd.read_parquet(pp)
        cm = confusion_matrix(df["label"], df["pred"], labels=[0, 1])
        cm_norm = cm.astype(np.float32) / np.maximum(1, cm.sum(axis=1, keepdims=True))
        annot = np.array([[f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)" for j in range(2)] for i in range(2)])
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontweight="bold", color=NAVY, fontsize=10)

    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_roc_curves(pred_paths: Dict[str, str | Path], out_path: str | Path) -> None:
    items = [(k, Path(v)) for k, v in pred_paths.items() if Path(v).exists()]
    if not items:
        return
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=DPI)
    for title, pp in items:
        df = pd.read_parquet(pp)
        if df["label"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(df["label"], df["prob_1"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2.0, label=f"{title} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "--", color=SLATE, linewidth=1.0, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (Unseen Test Trial)", fontweight="bold", color=NAVY)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_perturbation_deltas(perturb_summary_csv: str | Path, out_path: str | Path) -> None:
    """Grouped bar chart comparing ΔAccuracy and ΔConfidence for Test A vs. Test B."""
    df = pd.read_csv(perturb_summary_csv)
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(max(10, 1.5 * len(df)), 4.6), dpi=DPI)
    x = np.arange(len(df))
    w = 0.34
    labels = [f"{r.run_label}\n({r.fill_mode})" for r in df.itertuples()]

    axes[0].bar(x - w / 2, df["delta_acc_A"], width=w, color=SLATE, label="Test A: Background Masked")
    axes[0].bar(x + w / 2, df["delta_acc_B"], width=w, color=CORAL, label="Test B: YEL+Stem Masked")
    axes[0].set_title("ΔAccuracy (Original − Masked)", fontweight="bold", color=NAVY)
    axes[0].set_ylabel("ΔAccuracy (higher = more reliance)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, df["delta_conf_pred_A"], width=w, color=SLATE, label="Test A: Background Masked")
    axes[1].bar(x + w / 2, df["delta_conf_pred_B"], width=w, color=TEAL, label="Test B: YEL+Stem Masked")
    axes[1].set_title("ΔConfidence (Original − Masked)", fontweight="bold", color=NAVY)
    axes[1].set_ylabel("ΔConfidence on Predicted Class")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_progressive_curves(curves: Dict[str, List[Dict]], out_path: str | Path, metric: str = "conf_pred") -> None:
    """Plot Test C progressive masking curves: YEL+Stem vs. area-matched random control."""
    if not curves:
        return
    n = len(curves)
    cols = min(2, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.8 * cols, 4.2 * rows), dpi=DPI, squeeze=False)

    for ax, (label, data) in zip(axes.ravel(), curves.items()):
        df = pd.DataFrame(data)
        pct = df["ratio"] * 100.0
        ax.plot(pct, df[f"yel_{metric}"], marker="o", linewidth=2.2, color=CORAL, label="YEL+Stem Masked")
        ax.plot(pct, df[f"rnd_{metric}"], marker="s", linewidth=2.0, linestyle="--", color=SLATE, label="Area-Matched Random")
        ax.set_xlabel("Masked Area (% of YEL+Stem)")
        ax.set_ylabel("Mean Confidence" if "conf" in metric else "Accuracy")
        ax.set_title(label, fontweight="bold", color=NAVY, fontsize=10)
        ax.set_ylim(0.0, 1.02)
        ax.legend(fontsize=8.5, frameon=True)

    for ax in axes.ravel()[n:]:
        ax.axis("off")

    plt.suptitle("Test C: Progressive Masking vs. Area-Matched Random Control", fontweight="bold", color=NAVY, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_xai_visual_panel(
    panels: Dict[str, np.ndarray],
    out_path: str | Path,
    suptitle: str = "",
) -> None:
    """Save a 1-row visual strip: Original | Plant Mask | ViT CAM | ResNet CAM | Test A | Test B."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.3), dpi=DPI, facecolor="white")
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, img) in zip(axes, panels.items()):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=9, fontweight="bold", color=NAVY, pad=6)
        ax.axis("off")
    if suptitle:
        plt.suptitle(suptitle, fontsize=10.5, fontweight="bold", color=NAVY, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
