"""Stage 0: Index raw Zenodo (10991581) maize NGB imagery.

Parses trial IDs, dates, UTC timestamps, session clusters, and V x H gantry
coordinates from raw filenames (supporting both extracted directories and
.zip archives), filters to Session 1 (morning), isolates Plants 2 & 3, and
exports visual contact sheets so you can verify plant boundaries and gantry
orientation BEFORE running full preprocessing.
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple
import zipfile

import cv2
import numpy as np
import pandas as pd

from src.utils import ensure_dir, load_config, save_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Matches e.g. pic_2020-10-14T10_39_39_388Z_000518.jpg
RE_PIC = re.compile(
    r"pic_(\d{4}-\d{2}-\d{2})T(\d{2})[_:](\d{2})[_:](\d{2})(?:[_.](\d{1,6}))?Z?_(\d+)",
    re.IGNORECASE,
)
# Matches Trial001, Trial_002, trial2, etc.
RE_TRIAL = re.compile(r"trial[_ -]?0*([123])(?:[_/\\-]|$|\b)", re.IGNORECASE)
# Matches y20m10d14
RE_YMD = re.compile(r"y(\d{2})m(\d{2})d(\d{2})", re.IGNORECASE)


def parse_image_meta(rel_path: str, fallback_trial: Optional[int] = None) -> Optional[Dict]:
    """Parse trial, date, UTC timestamp, and frame index from a relative path."""
    norm = rel_path.replace("\\", "/")
    fname = PurePosixPath(norm).name
    if PurePosixPath(fname).suffix.lower() not in IMAGE_EXTS:
        return None

    m_trial = RE_TRIAL.search(norm)
    trial_id = int(m_trial.group(1)) if m_trial else fallback_trial
    if trial_id is None:
        return None

    m_pic = RE_PIC.search(fname)
    if not m_pic:
        # Fallback: try to extract any date folder and trailing integer
        m_ymd = RE_YMD.search(norm)
        date_str = f"20{m_ymd.group(1)}-{m_ymd.group(2)}-{m_ymd.group(3)}" if m_ymd else "unknown"
        m_idx = re.search(r"(\d+)\.[a-z]+$", fname, re.IGNORECASE)
        frame_idx = int(m_idx.group(1)) if m_idx else -1
        return {
            "trial_id": trial_id,
            "date": date_str,
            "timestamp": "",
            "utc_hour": np.nan,
            "ts_epoch": np.nan,
            "frame_idx": frame_idx,
            "filename": fname,
        }

    date_str, hh, mm, ss, ms, idx_str = m_pic.groups()
    ms_int = int((ms or "0").ljust(6, "0")[:6])
    dt = datetime(
        int(date_str[0:4]),
        int(date_str[5:7]),
        int(date_str[8:10]),
        int(hh),
        int(mm),
        int(ss),
        ms_int,
        tzinfo=timezone.utc,
    )
    return {
        "trial_id": trial_id,
        "date": date_str,
        "timestamp": dt.isoformat().replace("+00:00", "Z"),
        "utc_hour": dt.hour + dt.minute / 60.0,
        "ts_epoch": dt.timestamp(),
        "frame_idx": int(idx_str),
        "filename": fname,
    }


def scan_raw_root(raw_root: str | Path) -> pd.DataFrame:
    """Discover all NGB images under raw_root (extracted dirs and/or .zip files)."""
    root = Path(raw_root)
    if not root.exists():
        raise FileNotFoundError(f"raw_root does not exist: {root}")

    rows: List[Dict] = []

    # 1. Extracted image files
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            rel = str(p.relative_to(root)).replace("\\", "/")
            meta = parse_image_meta(rel)
            if meta is None:
                continue
            meta["source_type"] = "file"
            meta["source_path"] = str(p)
            meta["zip_member"] = ""
            rows.append(meta)

    # 2. Zip archives (if any are still zipped — zero extra extraction disk!)
    for zp in sorted(root.rglob("*.zip")):
        m_trial = RE_TRIAL.search(zp.name)
        fallback_trial = int(m_trial.group(1)) if m_trial else None
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                for member in zf.namelist():
                    if member.endswith("/"):
                        continue
                    if PurePosixPath(member).suffix.lower() not in IMAGE_EXTS:
                        continue
                    meta = parse_image_meta(f"{zp.stem}/{member}", fallback_trial=fallback_trial)
                    if meta is None:
                        continue
                    meta["source_type"] = "zip"
                    meta["source_path"] = str(zp)
                    meta["zip_member"] = member
                    rows.append(meta)
        except zipfile.BadZipFile:
            print(f"[WARN] Skipping corrupted zip: {zp}")

    if not rows:
        raise RuntimeError(f"No maize NGB images found under {root}")

    df = pd.DataFrame(rows)
    return df


def assign_sessions(
    df: pd.DataFrame,
    cluster_gap_hours: float = 2.0,
    max_morning_utc_hour: float = 15.0,
) -> pd.DataFrame:
    """Cluster captures per (trial_id, date) into Session 1, 2, ... by UTC time gap."""
    df = df.copy()
    df["session"] = -1
    df["is_morning"] = False

    gap_sec = cluster_gap_hours * 3600.0
    for (trial_id, date), grp in df.groupby(["trial_id", "date"], sort=True):
        order = grp.sort_values(["ts_epoch", "frame_idx"], na_position="last")
        sess_ids: List[int] = []
        curr_sess = 1
        prev_ts: Optional[float] = None
        for ts in order["ts_epoch"].values:
            if np.isfinite(ts) and prev_ts is not None and (ts - prev_ts) > gap_sec:
                curr_sess += 1
            if np.isfinite(ts):
                prev_ts = ts
            sess_ids.append(curr_sess)
        df.loc[order.index, "session"] = sess_ids

        # Note: each gantry sweep shares one capture timestamp across ~1000 frames,
        # so session 1 with mean utc_hour < max_morning_utc_hour is reliably morning.
        sess1_mask = (df.loc[order.index, "session"] == 1)
        sess1_hours = df.loc[order.index][sess1_mask]["utc_hour"].dropna()
        is_morn = bool(len(sess1_hours) > 0 and sess1_hours.median() < max_morning_utc_hour)
        df.loc[order.index[sess1_mask.values], "is_morning"] = is_morn

    # Fallback: if timestamps share date folders with multiple sweeps and frame_idx resets to 0
    return df


def assign_day_numbers(df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Assign 1-indexed day_num per trial and drydown_active flag."""
    df = df.copy()
    df["day_num"] = -1
    df["drydown_active"] = False
    trials_cfg = cfg["dataset"]["trials"]

    for trial_id, grp in df.groupby("trial_id", sort=True):
        dates = sorted(d for d in grp["date"].unique() if d != "unknown")
        date_to_day = {d: i + 1 for i, d in enumerate(dates)}
        df.loc[grp.index, "day_num"] = grp["date"].map(date_to_day).fillna(-1).astype(int)
        start_day = trials_cfg.get(int(trial_id), trials_cfg.get(str(trial_id), {})).get("drydown_start_day", 1)
        df.loc[grp.index, "drydown_active"] = df.loc[grp.index, "day_num"] >= start_day

    return df


def map_gantry_grid(df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Map frame_idx -> (v_idx, h_idx) and plant_id/label per (trial_id, date, session)."""
    df = df.copy()
    trials_cfg = cfg["dataset"]["trials"]
    pattern = cfg["dataset"].get("gantry_pattern", "serpentine")
    order_mode = cfg["dataset"].get("index_order", "v_major")
    plants_cfg = {int(k): v for k, v in cfg["dataset"]["plants"].items()}

    df["v_idx"] = -1
    df["h_idx"] = -1
    df["v_total"] = -1
    df["h_total"] = -1
    df["h_frac"] = np.nan
    df["plant_id"] = -1
    df["label"] = -1
    df["keep_plant"] = False

    for (trial_id, date, sess), grp in df.groupby(["trial_id", "date", "session"], sort=True):
        tinfo = trials_cfg.get(int(trial_id), trials_cfg.get(str(trial_id), {"V": 40, "H": 28}))
        V = int(tinfo["V"])
        H = int(tinfo["H"])

        # Normalize position within this sweep (0..N-1) so partial/shifted frame_idx works cleanly
        sub = grp.sort_values("frame_idx")
        fidx = sub["frame_idx"].values
        n = len(sub)
        if np.all(fidx >= 0) and fidx.max() < V * H and len(np.unique(fidx)) == n:
            pos = fidx
        else:
            pos = np.arange(n)

        if order_mode == "v_major":
            v = pos // H
            h_raw = pos % H
        else:
            h_raw = pos // V
            v = pos % V

        if pattern == "serpentine" and order_mode == "v_major":
            h = np.where((v % 2) == 1, (H - 1) - h_raw, h_raw)
        elif pattern == "serpentine" and order_mode != "v_major":
            v = np.where((h_raw % 2) == 1, (V - 1) - v, v)
            h = h_raw
        else:
            h = h_raw

        h_frac = np.clip(h / max(1, H - 1), 0.0, 1.0)
        plant_id = np.full(n, -1, dtype=int)
        label = np.full(n, -1, dtype=int)
        keep_plant = np.zeros(n, dtype=bool)

        for pid, pspec in plants_cfg.items():
            lo, hi = float(pspec["h_frac_min"]), float(pspec["h_frac_max"])
            in_slot = (h_frac >= lo) & (h_frac <= hi if pid == max(plants_cfg) else h_frac < hi)
            plant_id[in_slot] = pid
            label[in_slot] = int(pspec["label"])
            keep_plant[in_slot] = bool(pspec["keep"])

        df.loc[sub.index, "v_idx"] = v
        df.loc[sub.index, "h_idx"] = h
        df.loc[sub.index, "v_total"] = V
        df.loc[sub.index, "h_total"] = H
        df.loc[sub.index, "h_frac"] = h_frac
        df.loc[sub.index, "plant_id"] = plant_id
        df.loc[sub.index, "label"] = label
        df.loc[sub.index, "keep_plant"] = keep_plant

    # Stable sample identifier
    df["sample_id"] = (
        "T" + df["trial_id"].astype(str)
        + "_D" + df["day_num"].astype(str).str.zfill(2)
        + "_S" + df["session"].astype(str)
        + "_V" + df["v_idx"].astype(str).str.zfill(2)
        + "_H" + df["h_idx"].astype(str).str.zfill(2)
        + "_F" + df["frame_idx"].astype(str).str.zfill(6)
    )
    return df


def read_image_from_row(row: pd.Series, zip_cache: Optional[Dict[str, zipfile.ZipFile]] = None) -> Optional[np.ndarray]:
    """Read BGR image from either an extracted file or inside a zip archive."""
    if row["source_type"] == "file":
        return cv2.imread(row["source_path"], cv2.IMREAD_COLOR)

    zp = row["source_path"]
    member = row["zip_member"]
    close_after = False
    if zip_cache is None:
        zf = zipfile.ZipFile(zp, "r")
        close_after = True
    else:
        if zp not in zip_cache:
            zip_cache[zp] = zipfile.ZipFile(zp, "r")
        zf = zip_cache[zp]

    try:
        raw = zf.read(member)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    finally:
        if close_after:
            zf.close()


def build_index(raw_root: str | Path, cfg: Dict, filter_session_1: bool = True, filter_plants_23: bool = False) -> pd.DataFrame:
    """Run full Stage 0 indexing pipeline and return metadata DataFrame."""
    df = scan_raw_root(raw_root)
    sess_cfg = cfg["dataset"]["session"]
    df = assign_sessions(
        df,
        cluster_gap_hours=float(sess_cfg.get("cluster_gap_hours", 2.0)),
        max_morning_utc_hour=float(sess_cfg.get("max_morning_utc_hour", 15.0)),
    )
    df = assign_day_numbers(df, cfg)
    df = map_gantry_grid(df, cfg)

    if filter_session_1 and sess_cfg.get("keep_only_session_1", True):
        df = df[(df["session"] == 1) & (df["is_morning"])].copy()
    if filter_plants_23:
        df = df[df["keep_plant"]].copy()

    df = df.sort_values(["trial_id", "day_num", "session", "v_idx", "h_idx"]).reset_index(drop=True)
    return df


def save_contact_sheet(
    df: pd.DataFrame,
    out_path: str | Path,
    trial_id: int,
    day_num: Optional[int] = None,
    n_rows: int = 4,
    n_cols: int = 8,
    thumb_w: int = 240,
    thumb_h: int = 180,
) -> Optional[Path]:
    """Save a visual V x H contact sheet labeled with (V, H, Plant, Label) for human QA."""
    sub = df[df["trial_id"] == trial_id].copy()
    if sub.empty:
        return None
    if day_num is None:
        days = sorted(sub["day_num"].unique())
        day_num = days[len(days) // 2]
    sub = sub[sub["day_num"] == day_num]
    if sub.empty:
        return None

    v_vals = np.linspace(sub["v_idx"].min(), sub["v_idx"].max(), n_rows).round().astype(int)
    h_vals = np.linspace(sub["h_idx"].min(), sub["h_idx"].max(), n_cols).round().astype(int)

    canvas = np.full((n_rows * thumb_h, n_cols * thumb_w, 3), 245, dtype=np.uint8)
    zip_cache: Dict[str, zipfile.ZipFile] = {}
    try:
        for r, vt in enumerate(v_vals):
            for c, ht in enumerate(h_vals):
                dist = (sub["v_idx"] - vt).abs() + (sub["h_idx"] - ht).abs()
                row = sub.loc[dist.idxmin()]
                img = read_image_from_row(row, zip_cache)
                if img is None:
                    continue
                tile = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
                color = (0, 200, 0) if row["label"] == 0 else (0, 80, 255)
                border = 4 if row["keep_plant"] else 1
                cv2.rectangle(tile, (0, 0), (thumb_w - 1, thumb_h - 1), color, border)
                txt = f"V{int(row['v_idx'])} H{int(row['h_idx'])} P{int(row['plant_id'])}{' *' if row['keep_plant'] else ''}"
                cv2.rectangle(tile, (0, 0), (thumb_w, 24), (10, 10, 10), -1)
                cv2.putText(tile, txt, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                canvas[r * thumb_h : (r + 1) * thumb_h, c * thumb_w : (c + 1) * thumb_w] = tile
    finally:
        for zf in zip_cache.values():
            zf.close()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out


def summarize_index(df_all: pd.DataFrame, df_kept: pd.DataFrame) -> Dict:
    """Compute concise Stage 0 audit summary for JSON export."""
    per_trial = {}
    for tid, grp in df_all.groupby("trial_id"):
        kept_g = df_kept[df_kept["trial_id"] == tid]
        per_trial[f"trial_{int(tid)}"] = {
            "raw_images": int(len(grp)),
            "raw_days": int(grp["date"].nunique()),
            "session_counts": {str(k): int(v) for k, v in grp["session"].value_counts().sort_index().items()},
            "morning_session1_images": int(((grp["session"] == 1) & (grp["is_morning"])).sum()),
            "kept_images": int(len(kept_g)),
            "kept_days": sorted(int(d) for d in kept_g["day_num"].unique()) if len(kept_g) else [],
            "kept_label_counts": {str(k): int(v) for k, v in kept_g["label"].value_counts().sort_index().items()},
            "kept_plant_counts": {str(k): int(v) for k, v in kept_g["plant_id"].value_counts().sort_index().items()},
        }
    return {
        "total_raw_images": int(len(df_all)),
        "total_kept_images": int(len(df_kept)),
        "per_trial": per_trial,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: Index raw Zenodo maize NGB imagery.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--raw-root", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--make-contact-sheets", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_root = args.raw_root or cfg["paths"]["raw_root"]
    out_dir = ensure_dir(args.out_dir or (Path(cfg["paths"]["outputs_root"]) / "stage0_eda"))

    print(f"[Stage 0] Scanning: {raw_root}")
    df_all = build_index(raw_root, cfg, filter_session_1=False, filter_plants_23=False)
    df_all.to_csv(out_dir / "index_all.csv", index=False)

    df_s1 = df_all[(df_all["session"] == 1) & (df_all["is_morning"])].copy()
    df_kept = df_s1[df_s1["keep_plant"]].copy()
    df_kept.to_csv(out_dir / "index_session1_plants23.csv", index=False)

    summary = summarize_index(df_all, df_kept)
    save_json(summary, out_dir / "stage0_summary.json")
    print(f"[Stage 0] Raw={len(df_all)} | Session1-Morning={len(df_s1)} | Plants2&3={len(df_kept)}")

    if args.make_contact_sheets:
        for tid in sorted(df_s1["trial_id"].unique()):
            days = sorted(df_s1[df_s1["trial_id"] == tid]["day_num"].unique())
            sample_days = sorted({days[0], days[len(days) // 2], days[-1]}) if days else []
            for d in sample_days:
                p = save_contact_sheet(
                    df_s1,
                    out_dir / f"contact_sheet_trial{int(tid)}_day{int(d):02d}.jpg",
                    trial_id=int(tid),
                    day_num=int(d),
                )
                if p:
                    print(f"[Stage 0] Saved contact sheet: {p}")


if __name__ == "__main__":
    main()
