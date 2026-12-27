"""Build the cached 224x224 dataset + canonical splits.csv for Kaggle training.

Produces (~300-600 MB total, saveable as a private Kaggle Dataset):
  <out_root>/
    full_plant/         # Unmasked single-plant 224x224 RGB images
    full_plant_masked/  # Background zeroed out (Test A)
    yel_stem/           # Dynamic stem-anchored YEL+stem crop, background zeroed
    masks/plant/        # Binary plant mask (224x224, PNG 0/255)
    masks/yel_stem/     # Binary YEL+stem mask in full-plant 224x224 coords (Test B)
    qa_samples/         # Random visual QA strips per trial/day
    splits.csv          # Canonical schema with leakage-check metadata
    dataset_stats.json  # Counts, plant% stats, outlier flags
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional
import zipfile

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.index_zenodo import build_index, read_image_from_row
from src.data.plant_registry import apply_row_filters, crop_patch, labeling_cfg, stem_visible_score
from src.data.segment import extract_dual_views, make_qa_panel
from src.utils import ensure_dir, load_config, save_json


def _write_img(path: Path, img: np.ndarray, rgb_format: str, jpg_quality: int) -> None:
    if rgb_format.lower() in {"jpg", "jpeg"}:
        cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
    else:
        cv2.imwrite(str(path), img)


def prepare_dataset(
    raw_root: str | Path,
    out_root: str | Path,
    cfg: Dict,
    index_csv: Optional[str | Path] = None,
    max_samples: Optional[int] = None,
    trials: Optional[List[int]] = None,
    save_qa_per_trial_day: int = 2,
) -> pd.DataFrame:
    """Run segmentation + resizing + caching across indexed Session 1 Plants 2 & 3."""
    out = ensure_dir(out_root)
    d_full = ensure_dir(out / "full_plant")
    d_masked = ensure_dir(out / "full_plant_masked")
    d_yel = ensure_dir(out / "yel_stem")
    d_mplant = ensure_dir(out / "masks" / "plant")
    d_myel = ensure_dir(out / "masks" / "yel_stem")
    d_qa = ensure_dir(out / "qa_samples")

    lab = labeling_cfg(cfg)
    if index_csv is not None and Path(index_csv).exists():
        print(f"[Prepare] Loading pre-built index: {index_csv}")
        df_idx = pd.read_csv(index_csv)
        if "patch_x1" in df_idx.columns:
            n0 = len(df_idx)
            df_idx = apply_row_filters(df_idx, lab)
            print(f"[Prepare] Per-plant patch index: kept {len(df_idx)}/{n0} patches "
                  f"(Plants 2 & 3, max_v_idx={lab.get('max_v_idx') or 'not set'})")
        elif lab.get("mode", "stem_registry") == "stem_registry":
            raise RuntimeError(
                "labeling.mode is 'stem_registry' but this index has no per-plant patches. "
                "Run `python -m src.data.plant_registry all --index-csv <index_all.csv> --out-dir <dir>` "
                "and pass <dir>/index_patches.csv here (or set labeling.mode: h_frac for the old behaviour)."
            )
    else:
        if lab.get("mode", "stem_registry") == "stem_registry":
            raise RuntimeError("labeling.mode is 'stem_registry': pass --index-csv <dir>/index_patches.csv "
                               "from src.data.plant_registry (frame-level labels are unreliable).")
        print(f"[Prepare] Building Stage 0 index from: {raw_root}")
        df_idx = build_index(raw_root, cfg, filter_session_1=True, filter_plants_23=True)

    if trials is not None:
        df_idx = df_idx[df_idx["trial_id"].isin([int(t) for t in trials])].copy()
    if max_samples is not None and len(df_idx) > max_samples:
        df_idx = df_idx.sample(n=max_samples, random_state=42).sort_values(["trial_id", "day_num", "v_idx", "h_idx"]).copy()

    df_idx = df_idx.reset_index(drop=True)
    print(f"[Prepare] Processing {len(df_idx)} images -> {out}")

    seg_cfg = cfg["segmentation"]
    ds_cfg = cfg["dataset"]
    img_size = int(ds_cfg.get("image_size", 224))
    rgb_fmt = str(ds_cfg.get("rgb_format", "jpg")).lower().lstrip(".")
    jpg_q = int(ds_cfg.get("jpg_quality", 95))
    min_pct = float(seg_cfg.get("min_plant_pct", 1.0))
    max_pct = float(seg_cfg.get("max_plant_pct", 65.0))

    qa_counts: Dict[tuple, int] = {}
    records: List[Dict] = []
    skipped = 0
    zip_cache: Dict[str, zipfile.ZipFile] = {}

    try:
        for _, row in tqdm(df_idx.iterrows(), total=len(df_idx), desc="Preprocessing"):
            img_bgr = read_image_from_row(row, zip_cache)
            if img_bgr is None:
                skipped += 1
                continue
            is_patch = "patch_x1" in row.index and pd.notna(row["patch_x1"])
            if is_patch:
                # One vertical strip per plant, centred on that plant's stem
                img_bgr = crop_patch(img_bgr, row)

            views = extract_dual_views(img_bgr, seg_cfg, out_size=img_size)
            stem_vis = stem_visible_score(img_bgr, seg_cfg, lab) if is_patch else float("nan")
            sid = row["sample_id"]
            tid = int(row["trial_id"])
            day = int(row["day_num"])

            rel_full = f"full_plant/trial{tid}/{sid}.{rgb_fmt}"
            rel_masked = f"full_plant_masked/trial{tid}/{sid}.{rgb_fmt}"
            rel_yel = f"yel_stem/trial{tid}/{sid}.{rgb_fmt}"
            rel_mp = f"masks/plant/trial{tid}/{sid}.png"
            rel_my = f"masks/yel_stem/trial{tid}/{sid}.png"

            for rel in (rel_full, rel_masked, rel_yel, rel_mp, rel_my):
                (out / rel).parent.mkdir(parents=True, exist_ok=True)

            _write_img(out / rel_full, views["full_plant"], rgb_fmt, jpg_q)
            _write_img(out / rel_masked, views["full_plant_masked"], rgb_fmt, jpg_q)
            _write_img(out / rel_yel, views["yel_stem"], rgb_fmt, jpg_q)
            cv2.imwrite(str(out / rel_mp), views["plant_mask"])
            cv2.imwrite(str(out / rel_my), views["yel_stem_mask"])

            pct = views["stats"]["plant_pct"]
            flag_outlier = bool(pct < min_pct or pct > max_pct)
            x1, y1, x2, y2 = views["yel_box"]
            orig_h, orig_w = views["orig_hw"]

            # Save a small set of visual QA strips per (trial, day)
            key = (tid, day)
            if qa_counts.get(key, 0) < save_qa_per_trial_day:
                strip = make_qa_panel(img_bgr, seg_cfg, title=f"T{tid} D{day:02d} P{int(row['plant_id'])} L{int(row['label'])}")
                cv2.imwrite(str(d_qa / f"qa_T{tid}_D{day:02d}_{qa_counts.get(key, 0)}.jpg"), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                qa_counts[key] = qa_counts.get(key, 0) + 1

            records.append(
                {
                    # Required canonical fields (Report LLD)
                    "image_path": rel_full,
                    "label": int(row["label"]),
                    "trial_id": tid,
                    "mask_path": rel_mp,
                    # Extended metadata (leakage guards, day curves, Test A/B)
                    "masked_path": rel_masked,
                    "crop_path": rel_yel,
                    "yel_mask_path": rel_my,
                    "sample_id": sid,
                    "plant_id": int(row["plant_id"]),
                    "day_num": day,
                    "date": str(row["date"]),
                    "session": int(row["session"]),
                    "timestamp": str(row["timestamp"]),
                    "v_idx": int(row["v_idx"]),
                    "h_idx": int(row["h_idx"]),
                    "drydown_active": bool(row["drydown_active"]),
                    "plant_pct": round(float(pct), 3),
                    "raw_pct": round(float(views["stats"]["raw_pct"]), 3),
                    "vent_pixels_removed": int(views["stats"]["vent_pixels_removed"]),
                    "flag_outlier": flag_outlier,
                    "yel_x1": int(x1),
                    "yel_y1": int(y1),
                    "yel_x2": int(x2),
                    "yel_y2": int(y2),
                    "image_w": int(orig_w),
                    "image_h": int(orig_h),
                    # Per-plant labelling provenance (stem registry)
                    "stem_x": round(float(row["stem_x"]), 4) if is_patch else float("nan"),
                    "patch_x1": round(float(row["patch_x1"]), 4) if is_patch else float("nan"),
                    "patch_x2": round(float(row["patch_x2"]), 4) if is_patch else float("nan"),
                    "stem_visible": round(stem_vis, 3),
                }
            )
    finally:
        for zf in zip_cache.values():
            zf.close()

    splits_df = pd.DataFrame(records)
    splits_path = out / "splits.csv"
    splits_df.to_csv(splits_path, index=False)

    stats_summary = {
        "total_saved": int(len(splits_df)),
        "total_skipped": int(skipped),
        "outlier_count": int(splits_df["flag_outlier"].sum()) if len(splits_df) else 0,
        "plant_pct_mean": float(splits_df["plant_pct"].mean()) if len(splits_df) else 0.0,
        "plant_pct_std": float(splits_df["plant_pct"].std()) if len(splits_df) else 0.0,
        "per_trial": {},
    }
    if len(splits_df):
        for tid, grp in splits_df.groupby("trial_id"):
            stats_summary["per_trial"][f"trial_{int(tid)}"] = {
                "count": int(len(grp)),
                "label_counts": {str(k): int(v) for k, v in grp["label"].value_counts().sort_index().items()},
                "days": sorted(int(d) for d in grp["day_num"].unique()),
                "outliers": int(grp["flag_outlier"].sum()),
                "plant_pct_mean": float(grp["plant_pct"].mean()),
            }
    save_json(stats_summary, out / "dataset_stats.json")
    print(f"[Prepare] Saved {len(splits_df)} samples ({skipped} skipped, {stats_summary['outlier_count']} outliers) -> {splits_path}")
    return splits_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw Zenodo NGB images into cached 224x224 dataset.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--raw-root", default=None)
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--index-csv", default=None)
    parser.add_argument("--trials", nargs="+", type=int, default=None, help="Subset of trial IDs, e.g. --trials 2 3")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for quick smoke tests")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_root = args.raw_root or cfg["paths"]["raw_root"]
    out_root = args.out_root or cfg["paths"]["preprocessed_root"]
    prepare_dataset(
        raw_root=raw_root,
        out_root=out_root,
        cfg=cfg,
        index_csv=args.index_csv,
        max_samples=args.max_samples,
        trials=args.trials,
    )


if __name__ == "__main__":
    main()
