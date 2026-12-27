"""Stage 0b: per-plant labels for Zenodo 10991581 frames ("stem registry").

Why this exists
---------------
The Zenodo record has NO per-image labels. It only says the four potted plants
stand side by side and that, from the left, Plants 1 and 3 are well-watered and
Plants 2 and 4 are drought-stressed. A single gantry frame usually shows TWO
neighbouring plants, so a frame cannot be given one label. Banerjee et al. cut
every frame into one vertical patch per plant and labelled the patches by plant.

This module does the same thing automatically:

1. ``fit``: on low camera rows (stems visible) detect the x position of every
   stem in every frame. As the camera steps right by one column, every stem moves
   left by the same amount ``d`` (fraction of frame width). So
   ``g = x + h_idx * d`` is constant for each plant. We search for the ``d`` that
   makes the g-values collapse into tight clusters, then read the plant centres
   ``G_1 < G_2 < G_3 < G_4`` left to right.
2. ``assign``: for every frame and plant, the predicted stem position is
   ``x_p = G_p - h_idx * d``. If it lies inside the frame margins, we emit one
   patch row (crop box centred on that stem) labelled by plant id.
3. ``qa``: contact sheets with the cut lines drawn, plus an x-vs-column plot, so a
   human can confirm the labels before any training.

Usage (Kaggle, after Stage 0 has written index_all.csv)::

    python -m src.data.plant_registry fit    --index-csv .../index_all.csv --out-dir .../stage0b
    python -m src.data.plant_registry assign --index-csv .../index_all.csv --out-dir .../stage0b
    # then: python -m src.data.prepare_dataset --index-csv .../stage0b/index_patches.csv ...
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from src.data.index_zenodo import read_image_from_row
from src.data.segment import segment_ngb_maize
from src.utils import ensure_dir, load_config, save_json


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
DEFAULTS = {
    "mode": "stem_registry",     # "stem_registry" (per-plant patches) or "h_frac" (old, per-frame)
    "fit_max_v": 3,              # camera rows used to find stems (pots/stem bases visible)
    "fit_max_frames_per_trial": 600,
    "stem_band": [0.62, 0.90],   # vertical band (fraction of height) searched for stems
    "peak_min_density": 0.05,
    "peak_min_dist_frac": 0.25,
    "smooth_sigma_frac": 0.0075,
    "step_search": [0.005, 0.08, 0.0005],   # |d| search range (fraction of width per column)
    "cluster_bandwidth": 0.02,
    "n_plants": 4,
    "patch_width_frac": 0.48,    # patch width as fraction of frame width (~ plant spacing)
    "min_visible_frac": 0.80,    # keep a patch only if >= this much of it lies inside the frame
    "stem_visible_band": 0.35,   # bottom fraction of the patch checked for the stem (QA column only)
    "max_v_idx": {},             # {trial_id: highest camera row to keep}; set from v_strip sheets
    "manual_centres": {},        # optional override: {trial_id: {"d": .., "centres": [..]}}
}


def labeling_cfg(cfg: Dict) -> Dict:
    out = dict(DEFAULTS)
    out.update(cfg.get("labeling", {}) or {})
    return out


def plant_label_map(cfg: Dict) -> Dict[int, Dict]:
    return {int(k): v for k, v in cfg["dataset"]["plants"].items()}


# --------------------------------------------------------------------------- #
# 1. Stem detection
# --------------------------------------------------------------------------- #
def detect_stems(img_bgr: np.ndarray, seg_cfg: Dict, lab: Dict) -> List[float]:
    """Return stem x positions (fraction of width) found in the lower band of a frame."""
    from scipy.signal import find_peaks

    H, W = img_bgr.shape[:2]
    _, raw_mask, _ = segment_ngb_maize(img_bgr, seg_cfg)
    y1, y2 = (int(f * H) for f in lab["stem_band"])
    prof = (raw_mask[y1:y2] > 0).mean(axis=0).astype(np.float32)
    sigma = max(1.0, float(lab["smooth_sigma_frac"]) * W)
    prof = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), sigma).ravel()
    peaks, _ = find_peaks(
        prof,
        height=float(lab["peak_min_density"]),
        distance=max(1, int(float(lab["peak_min_dist_frac"]) * W)),
    )
    return [float(p) / W for p in peaks]


def collect_stem_observations(df_index: pd.DataFrame, cfg: Dict, lab: Dict) -> pd.DataFrame:
    """Detect stems on low camera rows for every trial. Returns one row per detected stem."""
    seg_cfg = cfg["segmentation"]
    rows: List[Dict] = []
    zip_cache: Dict[str, zipfile.ZipFile] = {}
    try:
        for tid, grp in df_index.groupby("trial_id"):
            sub = grp[(grp["v_idx"] >= 0) & (grp["v_idx"] <= int(lab["fit_max_v"]))]
            cap = int(lab["fit_max_frames_per_trial"])
            if len(sub) > cap:
                sub = sub.sample(n=cap, random_state=0)
            for _, r in sub.iterrows():
                img = read_image_from_row(r, zip_cache)
                if img is None:
                    continue
                for x in detect_stems(img, seg_cfg, lab):
                    rows.append({"trial_id": int(tid), "day_num": int(r["day_num"]),
                                 "h_idx": int(r["h_idx"]), "v_idx": int(r["v_idx"]), "x": x})
            print(f"[Registry] Trial {tid}: {len(sub)} frames scanned, "
                  f"{sum(1 for q in rows if q['trial_id'] == int(tid))} stem detections")
    finally:
        for zf in zip_cache.values():
            zf.close()
    return pd.DataFrame(rows, columns=["trial_id", "day_num", "h_idx", "v_idx", "x"])


# --------------------------------------------------------------------------- #
# 2. Fit step size d and plant centres G
# --------------------------------------------------------------------------- #
def _kde(values: np.ndarray, grid: np.ndarray, bw: float) -> np.ndarray:
    z = (grid[:, None] - values[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1)


def fit_trial(obs: pd.DataFrame, lab: Dict) -> Dict:
    """Find d (stem shift per column) and the plant centres for one trial."""
    x = obs["x"].to_numpy(float)
    h = obs["h_idx"].to_numpy(float)
    bw = float(lab["cluster_bandwidth"])
    lo, hi, step = (float(v) for v in lab["step_search"])
    cands = np.concatenate([np.arange(lo, hi, step), -np.arange(lo, hi, step)])

    best = (-1.0, 0.0)
    for d in cands:
        g = x + h * d
        grid = np.arange(g.min() - 0.1, g.max() + 0.1, bw / 4)
        dens = _kde(g, grid, bw)
        score = float(np.sort(dens)[-max(1, len(grid) // 40):].mean())  # peakiness
        if score > best[0]:
            best = (score, float(d))
    d = best[1]

    from scipy.signal import find_peaks
    g = x + h * d
    grid = np.arange(g.min() - 0.1, g.max() + 0.1, bw / 4)
    dens = _kde(g, grid, bw)
    pk, prop = find_peaks(dens, height=0.15 * dens.max(), distance=int(0.25 / (bw / 4)))
    centres = sorted(float(grid[p]) for p in pk)

    # Assign each observation to its nearest centre and refine centres by the median
    support, refined = [], []
    for c in centres:
        near = np.abs(g - c) < 2 * bw
        support.append(int(near.sum()))
        refined.append(float(np.median(g[near])) if near.any() else c)
    # Keep only well-supported clusters (drops one-off leaf peaks)
    min_sup = max(3, int(0.15 * max(support))) if support else 3
    keep = [i for i, s in enumerate(support) if s >= min_sup]
    centres = [refined[i] for i in keep]
    support = [support[i] for i in keep]

    n = int(lab["n_plants"])
    note = ""
    if len(centres) > n:
        top = sorted(np.argsort(support)[-n:])
        centres = [centres[i] for i in top]
        support = [support[i] for i in top]
        note = f"more than {n} clusters found; kept the {n} best supported"
    elif 1 < len(centres) < n:
        spacing = float(np.median(np.diff(centres)))
        while len(centres) < n:
            centres.append(centres[-1] + spacing)
            support.append(0)
        note = "rightmost plant(s) extrapolated from mean spacing (never seen with stem visible)"

    resid = []
    for c in centres:
        near = np.abs(g - c) < 2 * bw
        if near.any():
            resid.append(float(np.std(g[near])))
    return {
        "d": d,
        "centres": centres,
        "support": support,
        "spacing": float(np.median(np.diff(centres))) if len(centres) > 1 else None,
        "spread_mean": float(np.mean(resid)) if resid else None,
        "n_obs": int(len(obs)),
        "note": note,
    }


def fit_registry(obs: pd.DataFrame, cfg: Dict, lab: Dict) -> Dict:
    reg: Dict[str, Dict] = {}
    manual = {int(k): v for k, v in (lab.get("manual_centres") or {}).items()}
    for tid, grp in obs.groupby("trial_id"):
        tid = int(tid)
        if tid in manual:
            reg[str(tid)] = {**manual[tid], "note": "manual override from config"}
            continue
        reg[str(tid)] = fit_trial(grp, lab)
        r = reg[str(tid)]
        print(f"[Registry] Trial {tid}: d={r['d']:+.4f}/column, centres="
              f"{[round(c, 3) for c in r['centres']]}, support={r['support']} {r['note']}")
    return reg


# --------------------------------------------------------------------------- #
# 3. Assign one labelled patch per (frame, plant)
# --------------------------------------------------------------------------- #
def assign_patches(df_index: pd.DataFrame, registry: Dict, cfg: Dict, lab: Dict) -> pd.DataFrame:
    plants = plant_label_map(cfg)
    pw = float(lab["patch_width_frac"])
    min_vis = float(lab["min_visible_frac"])
    out = []
    for tid, grp in df_index.groupby("trial_id"):
        reg = registry.get(str(int(tid)))
        if not reg:
            print(f"[Registry] WARNING: no registry for trial {tid}; skipped")
            continue
        d, centres = float(reg["d"]), [float(c) for c in reg["centres"]]
        h = grp["h_idx"].to_numpy(float)
        for pid, G in enumerate(centres, start=1):
            if pid not in plants:
                continue
            xs = G - h * d
            x1 = np.clip(xs - pw / 2, 0, 1)
            x2 = np.clip(xs + pw / 2, 0, 1)
            vis = (x2 - x1) / pw
            ok = (xs > 0) & (xs < 1) & (vis >= min_vis)
            sub = grp[ok].copy()
            if sub.empty:
                continue
            sub["plant_id"] = pid
            sub["label"] = int(plants[pid]["label"])
            sub["keep_plant"] = bool(plants[pid]["keep"])
            sub["stem_x"] = xs[ok]
            sub["patch_x1"] = x1[ok]
            sub["patch_x2"] = x2[ok]
            sub["sample_id"] = sub["sample_id"].astype(str) + f"_P{pid}"
            out.append(sub)
    if not out:
        raise RuntimeError("No patches assigned - check the registry fit")
    res = pd.concat(out, ignore_index=True)
    return res.sort_values(["trial_id", "day_num", "h_idx", "v_idx", "plant_id"]).reset_index(drop=True)


def crop_patch(img_bgr: np.ndarray, row) -> np.ndarray:
    """Cut the per-plant vertical strip described by patch_x1/patch_x2 (fractions of width)."""
    W = img_bgr.shape[1]
    x1 = int(round(float(row["patch_x1"]) * W))
    x2 = int(round(float(row["patch_x2"]) * W))
    return img_bgr[:, max(0, x1): min(W, max(x1 + 1, x2))]


def apply_row_filters(df: pd.DataFrame, lab: Dict) -> pd.DataFrame:
    """Keep Plants 2 & 3 and drop camera rows above the per-trial max_v_idx."""
    out = df[df["keep_plant"].astype(bool)].copy()
    max_v = {int(k): int(v) for k, v in (lab.get("max_v_idx") or {}).items()}
    if max_v:
        lim = out["trial_id"].map(max_v)
        out = out[lim.isna() | (out["v_idx"] <= lim)]
    return out


def stem_visible_score(patch_bgr: np.ndarray, seg_cfg: Dict, lab: Dict) -> float:
    """Fraction of rows in the bottom band that contain plant pixels near the patch centre.

    Saved as a QA column only: it cleanly flags vent-only views (score 0) but cannot
    tell young small plants from leaf-top views, so row filtering uses max_v_idx.
    """
    H, W = patch_bgr.shape[:2]
    _, raw, _ = segment_ngb_maize(patch_bgr, seg_cfg)
    y1 = int((1.0 - float(lab["stem_visible_band"])) * H)
    cx, half = W // 2, max(4, int(0.08 * W))
    win = raw[y1:, max(0, cx - half): cx + half] > 0
    return float(win.any(axis=1).mean()) if win.size else 0.0


# --------------------------------------------------------------------------- #
# 4. QA outputs
# --------------------------------------------------------------------------- #
def plot_fit(obs: pd.DataFrame, registry: Dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for tid, grp in obs.groupby("trial_id"):
        reg = registry[str(int(tid))]
        fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
        ax.scatter(grp["h_idx"], grp["x"], s=8, c="k", alpha=0.5, label="detected stems")
        hh = np.linspace(0, grp["h_idx"].max(), 50)
        for i, G in enumerate(reg["centres"], start=1):
            col = "tab:green" if i % 2 == 1 else "tab:red"
            ax.plot(hh, G - hh * reg["d"], col, lw=2, label=f"Plant {i} ({'WW' if i % 2 else 'DS'})")
        ax.set_ylim(0, 1)
        ax.set_xlabel("camera column (h_idx)")
        ax.set_ylabel("stem x in frame (fraction of width)")
        ax.set_title(f"Trial {int(tid)}: stem positions vs camera column (d={reg['d']:+.4f})")
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(out_dir / f"fit_trial{int(tid)}.png")
        plt.close(fig)


def save_cut_sheet(df_patches: pd.DataFrame, df_index: pd.DataFrame, out_path: Path, trial_id: int,
                   day_num: Optional[int] = None, v_row: int = 0, thumb_w: int = 260) -> Optional[Path]:
    """One thumbnail per camera column on a single row, with plant cut lines and labels drawn."""
    frames = df_index[(df_index["trial_id"] == trial_id) & (df_index["v_idx"] == v_row)]
    if frames.empty:
        return None
    if day_num is None:
        days = sorted(frames["day_num"].unique())
        day_num = int(days[len(days) // 2])
    frames = frames[frames["day_num"] == day_num].sort_values("h_idx")
    pats = df_patches[(df_patches["trial_id"] == trial_id) & (df_patches["day_num"] == day_num)
                      & (df_patches["v_idx"] == v_row)]
    tiles = []
    zip_cache: Dict[str, zipfile.ZipFile] = {}
    try:
        for _, r in frames.iterrows():
            img = read_image_from_row(r, zip_cache)
            if img is None:
                continue
            th = int(thumb_w * img.shape[0] / img.shape[1])
            t = cv2.resize(img, (thumb_w, th), interpolation=cv2.INTER_AREA)
            for _, p in pats[pats["h_idx"] == r["h_idx"]].iterrows():
                col = (60, 200, 60) if int(p["label"]) == 0 else (60, 60, 230)
                xa, xb, xs = (int(p[k] * thumb_w) for k in ("patch_x1", "patch_x2", "stem_x"))
                cv2.rectangle(t, (xa + 2, 22), (xb - 2, th - 3), col, 2 if p["keep_plant"] else 1)
                cv2.line(t, (xs, 22), (xs, th), col, 1)
                tag = f"P{int(p['plant_id'])} {'WW' if int(p['label']) == 0 else 'DS'}{'' if p['keep_plant'] else ' (drop)'}"
                cv2.putText(t, tag, (max(2, xs - 30), th - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
            cv2.rectangle(t, (0, 0), (thumb_w, 18), (20, 20, 20), -1)
            cv2.putText(t, f"h{int(r['h_idx'])} v{v_row}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
    finally:
        for zf in zip_cache.values():
            zf.close()
    if not tiles:
        return None
    cols = 8
    blank = np.full_like(tiles[0], 255)
    while len(tiles) % cols:
        tiles.append(blank)
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return out_path


def save_v_strip(df_patches: pd.DataFrame, df_index: pd.DataFrame, out_path: Path, trial_id: int,
                 plant_id: int = 2, thumb_w: int = 200) -> Optional[Path]:
    """All camera rows (v) for the column where a plant is most centred, first and last day.

    Use it to pick max_v_idx: the highest row that still shows the plant's stem base.
    """
    pats = df_patches[(df_patches["trial_id"] == trial_id) & (df_patches["plant_id"] == plant_id)]
    if pats.empty:
        return None
    h_best = int(pats.loc[(pats["stem_x"] - 0.5).abs().idxmin(), "h_idx"])
    days = sorted(pats["day_num"].unique())
    strips = []
    zip_cache: Dict[str, zipfile.ZipFile] = {}
    try:
        for day in sorted({days[0], days[-1]}):
            frames = df_index[(df_index["trial_id"] == trial_id) & (df_index["day_num"] == day)
                              & (df_index["h_idx"] == h_best)].sort_values("v_idx")
            tiles = []
            for _, r in frames.iterrows():
                img = read_image_from_row(r, zip_cache)
                if img is None:
                    continue
                th = int(thumb_w * img.shape[0] / img.shape[1])
                t = cv2.resize(img, (thumb_w, th), interpolation=cv2.INTER_AREA)
                cv2.rectangle(t, (0, 0), (thumb_w, 18), (20, 20, 20), -1)
                cv2.putText(t, f"D{int(day)} h{h_best} v{int(r['v_idx'])}", (4, 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(t)
            if tiles:
                cols = 10
                blank = np.full_like(tiles[0], 255)
                while len(tiles) % cols:
                    tiles.append(blank)
                strips.append(np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    finally:
        for zf in zip_cache.values():
            zf.close()
    if not strips:
        return None
    w = max(s.shape[1] for s in strips)
    strips = [np.pad(s, ((0, 12), (0, w - s.shape[1]), (0, 0)), constant_values=255) for s in strips]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(strips), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _load_index(args, cfg) -> pd.DataFrame:
    df = pd.read_csv(args.index_csv)
    if cfg["dataset"]["session"].get("keep_only_session_1", True) and "session" in df.columns:
        df = df[(df["session"] == 1) & (df.get("is_morning", True) == True)].copy()  # noqa: E712
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-plant labelling of Zenodo maize frames (stem registry).")
    ap.add_argument("command", choices=["fit", "assign", "all"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--index-csv", required=True, help="index_all.csv from Stage 0 (index_zenodo)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    lab = labeling_cfg(cfg)
    out = ensure_dir(args.out_dir)
    df = _load_index(args, cfg)
    reg_path = out / "plant_registry.json"

    if args.command in ("fit", "all"):
        obs = collect_stem_observations(df, cfg, lab)
        obs.to_csv(out / "stem_observations.csv", index=False)
        registry = fit_registry(obs, cfg, lab)
        save_json(registry, reg_path)
        plot_fit(obs, registry, out)
        print(f"[Registry] Saved {reg_path} + fit_trial*.png  -> CHECK the plots before assigning!")

    if args.command in ("assign", "all"):
        import json
        registry = json.loads(reg_path.read_text())
        patches = assign_patches(df, registry, cfg, lab)
        patches.to_csv(out / "index_patches.csv", index=False)
        kept = patches[patches["keep_plant"]]
        summary = {
            "frames_in": int(len(df)),
            "patches_total": int(len(patches)),
            "patches_kept_plants_2_3": int(len(kept)),
            "per_trial": {
                f"trial_{int(t)}": {
                    "patches_by_plant": {str(int(k)): int(v) for k, v in g["plant_id"].value_counts().sort_index().items()},
                    "kept_by_label": {str(int(k)): int(v) for k, v in
                                      g[g["keep_plant"]]["label"].value_counts().sort_index().items()},
                    "columns_per_plant": {str(int(p)): [int(g2["h_idx"].min()), int(g2["h_idx"].max())]
                                          for p, g2 in g.groupby("plant_id")},
                } for t, g in patches.groupby("trial_id")
            },
        }
        save_json(summary, out / "patch_summary.json")
        for tid in sorted(patches["trial_id"].unique()):
            save_cut_sheet(patches, df, out / f"cut_sheet_trial{int(tid)}_v0.jpg", int(tid), v_row=0)
            save_v_strip(patches, df, out / f"v_strip_trial{int(tid)}_plant2.jpg", int(tid), plant_id=2)
        print(f"[Registry] {len(patches)} patches ({len(kept)} from Plants 2 & 3) -> {out / 'index_patches.csv'}")
        print("[Registry] 1) cut_sheet_trial*_v0.jpg: each box must sit on ONE plant with the right label.")
        print("[Registry] 2) v_strip_trial*_plant2.jpg: note the highest v that still shows the stem base,")
        print("[Registry]    and put it in configs/default.yaml -> labeling.max_v_idx before Stage 1.")


if __name__ == "__main__":
    main()
