"""Module C + D Runner: Load checkpoints, compute Grad-CAM energy, run Tests A/B/C, and plot.

Usage (Kaggle GPU):
  python -m src.evaluate --data-root /kaggle/input/maize-preprocessed-224 \
      --runs-root /kaggle/working/outputs/runs \
      --out-root /kaggle/working/outputs/xai
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import MaizeDataset, build_transforms, make_trial_splits
from src.eval.plots import (
    plot_benchmark_bars,
    plot_confusion_matrices_pair,
    plot_day_accuracy_curves,
    plot_perturbation_deltas,
    plot_progressive_curves,
    plot_roc_curves,
    save_xai_visual_panel,
)
from src.models.factory import load_checkpoint
from src.utils import ensure_dir, load_config, save_json
from src.xai.gradcam import build_cam, compute_attribution_energy, compute_cam_map, denormalize_tensor, overlay_cam_on_rgb
from src.xai.perturb import _get_fill_tensor, apply_mask_batch, run_perturbation_suite


def evaluate_checkpoint(
    ckpt_path: Path,
    cfg: Dict,
    splits_df: pd.DataFrame,
    data_root: str | Path,
    out_dir: Path,
    max_cam_samples: Optional[int] = 500,
    run_gradcam_energy: bool = True,
) -> Dict:
    """Evaluate one saved best.pt with Grad-CAM attribution energy + Tests A/B/C."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = torch.load(ckpt_path, map_location="cpu")
    arch = meta["arch"]
    input_mode = meta["input_mode"]
    exp_id = meta.get("exp_id", ckpt_path.parent.name)
    seed = int(meta.get("seed", 42))
    train_trials = meta["train_trials"]
    test_trial = int(meta["test_trial"])
    run_label = f"{exp_id}_{arch}_{input_mode}_s{seed}"

    print(f"\n[Evaluate] {run_label} (test trial={test_trial})")
    model = load_checkpoint(arch, str(ckpt_path), cfg, device=device)

    _, _, test_df = make_trial_splits(
        splits_df,
        train_trials=train_trials,
        test_trial=test_trial,
        val_frac=float(cfg["dataset"].get("val_frac", 0.15)),
        val_split_by=str(cfg["dataset"].get("val_split_by", "v_block")),
        seed=seed,
    )

    tcfg = cfg["training"]
    xcfg = cfg["xai"]
    mean = tuple(tcfg["mean"])
    std = tuple(tcfg["std"])
    tf_eval = build_transforms(train=False, image_size=int(cfg["dataset"].get("image_size", 224)), mean=mean, std=std)

    ds_eval = MaizeDataset(test_df, data_root, input_mode=input_mode, transform=tf_eval, return_masks=True, return_meta=True)
    loader = DataLoader(ds_eval, batch_size=int(tcfg.get("batch_size", 32)), shuffle=False, num_workers=int(tcfg.get("num_workers", 2)))

    # 1. Perturbation suite across configured fill modes (black & imagenet_mean)
    perturb_results = {}
    for fm in xcfg.get("fill_modes", ["black", "imagenet_mean"]):
        # Tests A/B/C are exact in full-plant coordinates where plant_mask & yel_mask align pixel-for-pixel.
        if input_mode == "full_plant":
            res = run_perturbation_suite(
                model=model,
                loader=loader,
                device=device,
                mean=mean,
                std=std,
                fill_mode=fm,
                progressive_ratios=xcfg.get("progressive_ratios", [0.0, 0.25, 0.50, 0.75, 1.0]),
                n_random_controls=int(xcfg.get("n_random_controls", 3)),
                use_amp=bool(tcfg.get("amp", True)),
                seed=seed,
            )
            perturb_results[fm] = res
            print(
                f"  [{fm}] Acc={res['original']['accuracy']:.4f} | "
                f"ΔAcc_A={res['test_A_bg_masked']['delta_acc']:+.4f} "
                f"ΔAcc_B={res['test_B_yel_masked']['delta_acc']:+.4f} | "
                f"ΔConf_A={res['test_A_bg_masked']['delta_conf_pred']:+.4f} "
                f"ΔConf_B={res['test_B_yel_masked']['delta_conf_pred']:+.4f} -> {res['verdict']}"
            )
        else:
            # For cropped YEL+stem models, only Test A (background removal) is meaningful
            res = run_perturbation_suite(
                model=model,
                loader=loader,
                device=device,
                mean=mean,
                std=std,
                fill_mode=fm,
                progressive_ratios=[0.0, 1.0],
                n_random_controls=1,
                use_amp=bool(tcfg.get("amp", True)),
                seed=seed,
            )
            res["note"] = "yel_stem crop already isolates target region; interpret Test A/B primarily on full_plant models."
            perturb_results[fm] = res

    # 2. Quantitative Grad-CAM attribution energy metric
    energy_stats = {}
    if run_gradcam_energy and input_mode == "full_plant":
        cam_extractor = build_cam(model, arch, method=str(xcfg.get("cam_method", "gradcam")))
        n_cam = len(ds_eval) if max_cam_samples is None else min(len(ds_eval), int(max_cam_samples))
        step = max(1, len(ds_eval) // max(1, n_cam))
        indices = list(range(0, len(ds_eval), step))[:n_cam]

        e_plant, e_yel = [], []
        for idx in tqdm(indices, desc=f"Grad-CAM Energy ({run_label})", leave=False):
            item = ds_eval[idx]
            x = item["image"].unsqueeze(0).to(device)
            cam_map = compute_cam_map(cam_extractor, x, target_class=None)
            e_plant.append(compute_attribution_energy(cam_map, item["plant_mask"].numpy()))
            e_yel.append(compute_attribution_energy(cam_map, item["yel_mask"].numpy()))
        energy_stats = {
            "n_samples": len(indices),
            "plant_energy_mean": float(np.mean(e_plant)),
            "plant_energy_std": float(np.std(e_plant)),
            "yel_energy_mean": float(np.mean(e_yel)),
            "yel_energy_std": float(np.std(e_yel)),
        }
        print(
            f"  [Grad-CAM Energy] Plant={energy_stats['plant_energy_mean']:.3f} ± {energy_stats['plant_energy_std']:.3f} | "
            f"YEL+Stem={energy_stats['yel_energy_mean']:.3f} ± {energy_stats['yel_energy_std']:.3f}"
        )

    report = {
        "run_label": run_label,
        "exp_id": exp_id,
        "arch": arch,
        "input_mode": input_mode,
        "seed": seed,
        "test_trial": test_trial,
        "ckpt_path": str(ckpt_path),
        "perturbation": perturb_results,
        "gradcam_energy": energy_stats,
    }
    save_json(report, out_dir / f"{run_label}_xai.json")
    return report


def export_side_by_side_panels(
    vit_ckpt: Path,
    resnet_ckpt: Path,
    cfg: Dict,
    splits_df: pd.DataFrame,
    data_root: str | Path,
    out_dir: Path,
    num_panels: int = 12,
) -> None:
    """Export IEEE-style panels: Original | Plant Mask | ViT CAM | ResNet CAM | Test A | Test B."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vit_meta = torch.load(vit_ckpt, map_location="cpu")
    vit_model = load_checkpoint("vit", str(vit_ckpt), cfg, device=device)
    res_model = load_checkpoint("resnet", str(resnet_ckpt), cfg, device=device)
    vit_cam = build_cam(vit_model, "vit", method=str(cfg["xai"].get("cam_method", "gradcam")))
    res_cam = build_cam(res_model, "resnet", method=str(cfg["xai"].get("cam_method", "gradcam")))

    _, _, test_df = make_trial_splits(
        splits_df,
        train_trials=vit_meta["train_trials"],
        test_trial=int(vit_meta["test_trial"]),
        val_frac=float(cfg["dataset"].get("val_frac", 0.15)),
        val_split_by=str(cfg["dataset"].get("val_split_by", "v_block")),
        seed=int(vit_meta.get("seed", 42)),
    )
    tcfg = cfg["training"]
    mean, std = tuple(tcfg["mean"]), tuple(tcfg["std"])
    tf_eval = build_transforms(train=False, image_size=int(cfg["dataset"].get("image_size", 224)), mean=mean, std=std)
    ds = MaizeDataset(test_df, data_root, input_mode="full_plant", transform=tf_eval, return_masks=True, return_meta=True)
    fill_black = _get_fill_tensor("black", mean, std, device)

    # Pick balanced well-watered & drought samples spread across days
    chosen = []
    for lbl in (0, 1):
        sub_idx = np.where(test_df["label"].values == lbl)[0]
        if len(sub_idx) == 0:
            continue
        k = max(1, num_panels // 2)
        picks = np.linspace(0, len(sub_idx) - 1, min(k, len(sub_idx))).round().astype(int)
        chosen.extend(sub_idx[picks].tolist())

    panel_dir = ensure_dir(out_dir / "visual_panels")
    for idx in chosen:
        item = ds[idx]
        x = item["image"].unsqueeze(0).to(device)
        pm = item["plant_mask"].unsqueeze(0).to(device)
        ym = item["yel_mask"].unsqueeze(0).to(device)

        rgb = denormalize_tensor(item["image"], mean, std)
        cam_v = compute_cam_map(vit_cam, x)
        cam_r = compute_cam_map(res_cam, x)
        x_a = apply_mask_batch(x, 1.0 - (pm > 0.5).float(), fill_black)[0]
        x_b = apply_mask_batch(x, ym, fill_black)[0]

        with torch.no_grad():
            pv = torch.softmax(vit_model(x), dim=1)[0].cpu().numpy()
            pr = torch.softmax(res_model(x), dim=1)[0].cpu().numpy()

        lbl_str = "Drought" if item["label"] == 1 else "Well-Watered"
        panels = {
            f"Original\n({lbl_str}, D{item['day_num']})": rgb,
            "Plant Mask\n(Vent Removed)": (item["plant_mask"].numpy() * 255).astype(np.uint8),
            f"ViT-B/16 CAM\n(P={pv[int(np.argmax(pv))]:.2f}, c={int(np.argmax(pv))})": overlay_cam_on_rgb(rgb, cam_v),
            f"ResNet-50 CAM\n(P={pr[int(np.argmax(pr))]:.2f}, c={int(np.argmax(pr))})": overlay_cam_on_rgb(rgb, cam_r),
            "Test A\n(BG Masked)": denormalize_tensor(x_a, mean, std),
            "Test B\n(YEL+Stem Masked)": denormalize_tensor(x_b, mean, std),
        }
        save_xai_visual_panel(
            panels,
            panel_dir / f"panel_{item['sample_id']}_L{item['label']}.png",
            suptitle=f"{item['sample_id']} | Trial {item['trial_id']} | Ground Truth: {lbl_str}",
        )
    print(f"[Evaluate] Saved {len(chosen)} side-by-side panels -> {panel_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module C (Grad-CAM + Tests A/B/C) & Module D (300-DPI plots).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--exps", nargs="+", default=None, help="Optional filter of exp_id prefixes")
    parser.add_argument("--max-cam-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = args.data_root or cfg["paths"]["preprocessed_root"]
    runs_root = Path(args.runs_root or (Path(cfg["paths"]["outputs_root"]) / "runs"))
    out_root = ensure_dir(args.out_root or (Path(cfg["paths"]["outputs_root"]) / "xai"))
    figs_dir = ensure_dir(out_root / "figures")

    splits_df = pd.read_csv(Path(data_root) / "splits.csv")
    ckpts = sorted(runs_root.glob("*/best.pt"))
    if args.exps:
        ckpts = [c for c in ckpts if any(c.parent.name.startswith(e + "_") for e in args.exps)]
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found under {runs_root}")

    max_cam = args.max_cam_samples if args.max_cam_samples is not None else cfg["xai"].get("gradcam_max_samples", 500)

    summary_rows: List[Dict] = []
    prog_curves: Dict[str, List[Dict]] = {}
    full_vit_ckpt, full_res_ckpt = None, None

    for ckpt in ckpts:
        rep = evaluate_checkpoint(ckpt, cfg, splits_df, data_root, out_root, max_cam_samples=max_cam)
        if rep["input_mode"] == "full_plant":
            if rep["arch"] == "vit" and full_vit_ckpt is None:
                full_vit_ckpt = ckpt
            if rep["arch"] == "resnet" and full_res_ckpt is None:
                full_res_ckpt = ckpt

        for fm, pres in rep["perturbation"].items():
            summary_rows.append(
                {
                    "run_label": rep["run_label"],
                    "exp_id": rep["exp_id"],
                    "arch": rep["arch"],
                    "input_mode": rep["input_mode"],
                    "test_trial": rep["test_trial"],
                    "fill_mode": fm,
                    "acc_orig": pres["original"]["accuracy"],
                    "delta_acc_A": pres["test_A_bg_masked"]["delta_acc"],
                    "delta_acc_B": pres["test_B_yel_masked"]["delta_acc"],
                    "delta_conf_pred_A": pres["test_A_bg_masked"]["delta_conf_pred"],
                    "delta_conf_pred_B": pres["test_B_yel_masked"]["delta_conf_pred"],
                    "delta_conf_true_A": pres["test_A_bg_masked"]["delta_conf_true"],
                    "delta_conf_true_B": pres["test_B_yel_masked"]["delta_conf_true"],
                    "verdict": pres["verdict"],
                    "plant_energy_mean": rep["gradcam_energy"].get("plant_energy_mean", np.nan),
                    "yel_energy_mean": rep["gradcam_energy"].get("yel_energy_mean", np.nan),
                }
            )
            if rep["input_mode"] == "full_plant" and fm == "black":
                prog_curves[f"{rep['exp_id']} ({rep['arch']}, s{rep['seed']})"] = pres["progressive_test_C"]

    summary_csv = out_root / "perturbation_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    # Generate all 300-DPI IEEE-paper figures
    bench_csv = runs_root.parent / "benchmark_summary.csv"
    if bench_csv.exists():
        plot_benchmark_bars(bench_csv, figs_dir / "benchmark_bar.png")
    plot_day_accuracy_curves(runs_root, figs_dir / "day_accuracy_curve.png")
    plot_perturbation_deltas(summary_csv, figs_dir / "perturbation_deltas.png")
    plot_progressive_curves(prog_curves, figs_dir / "progressive_curves_conf.png", metric="conf_pred")
    plot_progressive_curves(prog_curves, figs_dir / "progressive_curves_acc.png", metric="acc")

    # Side-by-side Confusion Matrices & ROC curves for the first full-plant ViT vs ResNet pair
    pred_map = {}
    for c in ckpts:
        pp = c.parent / "test_predictions.parquet"
        if pp.exists():
            pred_map[c.parent.name] = pp
    if pred_map:
        first_pair = dict(list(pred_map.items())[:2])
        plot_confusion_matrices_pair(first_pair, figs_dir / "confusion_matrices.png")
        plot_roc_curves(dict(list(pred_map.items())[:4]), figs_dir / "roc_curves.png")

    if full_vit_ckpt is not None and full_res_ckpt is not None:
        export_side_by_side_panels(
            full_vit_ckpt,
            full_res_ckpt,
            cfg,
            splits_df,
            data_root,
            out_root,
            num_panels=int(cfg["xai"].get("num_visual_panels", 12)),
        )

    print(f"\n[Evaluate] All XAI summaries & 300-DPI figures saved -> {out_root}")


if __name__ == "__main__":
    main()
