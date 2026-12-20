"""Hybrid NGB Maize Segmentation, Vent Suppression & Dynamic YEL+Stem ROI.

Upgrades maize_poc/poc_crop.py by fixing the chamber-vent leak caught in
Plannning.pdf Section 3 & Section 7:
  - Uses connected-component stem anchoring instead of blindly slicing the top
    strip, so tall Day-9/10 leaf tips passing BETWEEN vents are preserved while
    rectangular chamber vents and disconnected neighboring leaves are removed.
  - Computes a dynamic, stem-anchored YEL+stem ROI box per image to handle
    plant growth and watering shifts across Days 1-11.
  - Exports both full-plant binary mask and full-frame YEL+stem binary mask so
    Test A (background masking) and Test B (YEL+stem masking) are pixel-exact.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def segment_ngb_maize(
    img_bgr: np.ndarray,
    seg_cfg: Dict,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Run hybrid HSV + BNDVI/GNDVI segmentation with vent & neighbor suppression.

    Args:
        img_bgr: OpenCV BGR image where channels are [Blue, Green, NIR].
        seg_cfg: `segmentation` dict from configs/default.yaml.

    Returns:
        plant_mask: uint8 binary mask (0 or 255) containing the cleaned main plant.
        raw_mask:   uint8 binary mask (0 or 255) before vent/neighbor filtering.
        stats:      dict with `plant_pct`, `raw_pct`, `vent_pixels_removed`, `num_components_kept`.
    """
    H, W = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(img_bgr.astype(np.float32))  # r == NIR channel

    # 1. Hue gate: orange (0-28) OR coral-red (165-179) foliage under Roscolux R2007 filter
    h1 = cv2.inRange(hsv, np.array(seg_cfg["hue_low_1"], dtype=np.uint8), np.array(seg_cfg["hue_high_1"], dtype=np.uint8))
    h2 = cv2.inRange(hsv, np.array(seg_cfg["hue_low_2"], dtype=np.uint8), np.array(seg_cfg["hue_high_2"], dtype=np.uint8))
    hue_mask = cv2.bitwise_or(h1, h2)

    # 2. Lighting-invariant NGB reflectance score: 0.5 * BNDVI + 0.5 * GNDVI
    eps = float(seg_cfg.get("eps", 1e-5))
    bndvi = (r - b) / (r + b + eps)
    gndvi = (r - g) / (r + g + eps)
    veg_score = 0.5 * bndvi + 0.5 * gndvi
    veg_mask = (veg_score > float(seg_cfg.get("veg_threshold", 0.25))).astype(np.uint8) * 255

    raw_mask = cv2.bitwise_and(hue_mask, veg_mask)

    # 3. Morphology: remove thin sensor wires without chewing leaf tips
    k_open_sz = int(seg_cfg.get("morph_open_kernel", 3))
    k_close_sz = int(seg_cfg.get("morph_close_kernel", 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_sz, k_open_sz))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close_sz, k_close_sz))
    raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, k_open)
    raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_close)

    # 4. Vent & neighbor suppression
    vent_mode = seg_cfg.get("vent_mode", "component_anchor")
    top_band_y = int(float(seg_cfg.get("top_vent_band_frac", 0.21)) * H)

    if vent_mode == "top_band":
        work_mask = raw_mask.copy()
        work_mask[:top_band_y, :] = 0
        plant_mask, n_kept = _keep_stem_anchored_components(work_mask, seg_cfg, top_band_y)
    else:
        # "component_anchor":
        # 1) Inside top_band_y, remove wide horizontal vent rectangles via wide horizontal
        #    MORPH_OPEN — preserves narrow tall leaf tips even when they TOUCH a vent!
        work_mask = raw_mask.copy()
        if top_band_y > 0:
            top_slice = work_mask[:top_band_y, :]
            wide_w = max(25, int(float(seg_cfg.get("vent_wide_open_frac", 0.07)) * W))
            k_wide = cv2.getStructuringElement(cv2.MORPH_RECT, (wide_w, 1))
            vent_bars = cv2.morphologyEx(top_slice, cv2.MORPH_OPEN, k_wide)
            dil_px = int(seg_cfg.get("vent_wide_dilate_px", 10))
            if dil_px > 0:
                k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (dil_px, dil_px))
                vent_bars = cv2.dilate(vent_bars, k_dil)
            top_slice[vent_bars > 0] = 0
            work_mask[:top_band_y, :] = top_slice

        # 2) Keep only components anchored to the central/lower stem zone (drops
        #    residual vent specks, disconnected neighbors, and ceiling-only bars).
        plant_mask, n_kept = _keep_stem_anchored_components(work_mask, seg_cfg, top_band_y)

    raw_nonzero = int(np.count_nonzero(raw_mask))
    clean_nonzero = int(np.count_nonzero(plant_mask))
    vent_removed = int(np.count_nonzero(raw_mask[:top_band_y, :]) - np.count_nonzero(plant_mask[:top_band_y, :]))

    total_px = float(H * W)
    stats = {
        "raw_pct": 100.0 * raw_nonzero / total_px,
        "plant_pct": 100.0 * clean_nonzero / total_px,
        "vent_pixels_removed": float(max(0, vent_removed)),
        "num_components_kept": float(n_kept),
    }
    return plant_mask, raw_mask, stats


def _keep_stem_anchored_components(
    mask: np.ndarray,
    seg_cfg: Dict,
    top_band_y: int,
) -> Tuple[np.ndarray, int]:
    """Keep the main central plant component(s) anchored in the stem zone.

    Drops:
      - Top chamber vents (high overlap with top band, no contact with stem anchor).
      - Tiny speckle noise (< min_component_area_frac).
      - Disconnected adjacent neighbor plants outside the central anchor box.
    """
    H, W = mask.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask), 0

    ax1_frac, ax2_frac = seg_cfg.get("stem_anchor_x", [0.22, 0.78])
    ay1_frac, ay2_frac = seg_cfg.get("stem_anchor_y", [0.55, 0.99])
    ax1, ax2 = int(ax1_frac * W), int(ax2_frac * W)
    ay1, ay2 = int(ay1_frac * H), int(ay2_frac * H)
    min_area = int(float(seg_cfg.get("min_component_area_frac", 0.002)) * H * W)
    reject_frac = float(seg_cfg.get("vent_band_reject_frac", 0.55))
    ceil_w = float(seg_cfg.get("ceiling_bar_min_w_frac", 0.65)) * W
    ceil_h = float(seg_cfg.get("ceiling_bar_max_h_frac", 0.25)) * H

    anchor_region = labels[ay1:ay2, ax1:ax2]
    # Count how many pixels each component contributes inside the lower-center stem anchor
    anchor_counts = np.bincount(anchor_region.ravel(), minlength=num_labels)

    candidates = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        # Reject flat wide ceiling-bar artifacts (e.g. non-plant upper gantry frames)
        if bw >= ceil_w and bh <= ceil_h:
            continue
        # Check vent-band dominance
        comp_top_px = int(np.count_nonzero(labels[:top_band_y, :] == lbl))
        top_frac = comp_top_px / max(1, area)
        hits_anchor = int(anchor_counts[lbl]) > 0
        if top_frac >= reject_frac and not hits_anchor:
            continue
        if hits_anchor:
            candidates.append((int(anchor_counts[lbl]), area, lbl))

    clean = np.zeros_like(mask)
    if candidates:
        # Select the primary stem-anchored plant (largest area among anchored components,
        # breaking ties by anchor overlap)
        candidates.sort(key=lambda t: (t[1], t[0]), reverse=True)
        best_lbl = candidates[0][2]
        clean[labels == best_lbl] = 255
        return clean, 1

    # No component touches the lower/center stem anchor -> likely a ceiling/non-plant frame.
    return clean, 0


def compute_yel_stem_roi(
    plant_mask: np.ndarray,
    seg_cfg: Dict,
) -> Tuple[int, int, int, int]:
    """Compute a dynamic, stem-anchored YEL+stem bounding box (x1, y1, x2, y2).

    Tracks plant height and lateral drift across Days 1-11 automatically.
    """
    H, W = plant_mask.shape[:2]
    roi_cfg = seg_cfg.get("yel_roi", {})
    ys, xs = np.nonzero(plant_mask)

    if len(ys) == 0:
        fx1, fy1, fx2, fy2 = roi_cfg.get("fallback_box", [0.20, 0.18, 0.80, 0.95])
        return int(fx1 * W), int(fy1 * H), int(fx2 * W), int(fy2 * H)

    py1, py2 = int(ys.min()), int(ys.max())
    ph = max(1, py2 - py1)

    # Estimate central stem x-coordinate from the lower 30% of the segmented plant
    lower_thresh = py1 + int(0.70 * ph)
    stem_xs = xs[ys >= lower_thresh]
    stem_cx = float(np.median(stem_xs)) if len(stem_xs) > 0 else float(np.median(xs))

    y_top_rel = float(roi_cfg.get("y_top_rel", 0.00))
    y_bot_rel = float(roi_cfg.get("y_bottom_rel", 0.85))
    half_w = float(roi_cfg.get("half_width_rel", 0.28)) * W
    pad_frac = float(roi_cfg.get("pad_frac", 0.04))

    y1 = py1 + int(y_top_rel * ph)
    y2 = py1 + int(y_bot_rel * ph)
    x1 = int(stem_cx - half_w)
    x2 = int(stem_cx + half_w)

    # Ensure box covers at least a reasonable vertical span
    min_side = int(0.25 * min(H, W))
    if (y2 - y1) < min_side:
        cy = 0.5 * (y1 + y2)
        y1 = int(cy - 0.5 * min_side)
        y2 = int(cy + 0.5 * min_side)

    pad_x = int(pad_frac * (x2 - x1))
    pad_y = int(pad_frac * (y2 - y1))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(W, x2 + pad_x)
    y2 = min(H, y2 + pad_y)

    # Final safety guard
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        fx1, fy1, fx2, fy2 = roi_cfg.get("fallback_box", [0.20, 0.18, 0.80, 0.95])
        return int(fx1 * W), int(fy1 * H), int(fx2 * W), int(fy2 * H)

    return x1, y1, x2, y2


def extract_dual_views(
    img_bgr: np.ndarray,
    seg_cfg: Dict,
    out_size: int = 224,
) -> Dict:
    """Produce all cached views and binary masks for a single image.

    Returns dict containing:
        full_plant:        (out_size, out_size, 3) uint8 BGR unmasked
        full_plant_masked: (out_size, out_size, 3) uint8 BGR background zeroed
        yel_stem:          (out_size, out_size, 3) uint8 BGR tight crop, background zeroed
        plant_mask:        (out_size, out_size) uint8 binary (0/255)
        yel_stem_mask:     (out_size, out_size) uint8 binary (0/255) in FULL-PLANT coords (for Test B!)
        yel_box:           (x1, y1, x2, y2) in original image coords
        stats:             segmentation QA stats dict
    """
    H, W = img_bgr.shape[:2]
    plant_mask_full, _raw_mask, stats = segment_ngb_maize(img_bgr, seg_cfg)
    x1, y1, x2, y2 = compute_yel_stem_roi(plant_mask_full, seg_cfg)

    # Masked full plant (background zeroed)
    full_masked_hi = cv2.bitwise_and(img_bgr, img_bgr, mask=plant_mask_full)

    # Tight YEL+stem crop (background zeroed via cleaned plant mask)
    crop_hi = full_masked_hi[y1:y2, x1:x2]

    # YEL+stem mask in full-image coords (intersection of plant mask and ROI box)
    # so Test B blacks out the exact YEL+stem pixels on full-plant images!
    yel_mask_hi = np.zeros((H, W), dtype=np.uint8)
    yel_mask_hi[y1:y2, x1:x2] = plant_mask_full[y1:y2, x1:x2]

    sz = (out_size, out_size)
    full_plant = cv2.resize(img_bgr, sz, interpolation=cv2.INTER_AREA)
    full_plant_masked = cv2.resize(full_masked_hi, sz, interpolation=cv2.INTER_AREA)
    yel_stem = cv2.resize(crop_hi, sz, interpolation=cv2.INTER_AREA)
    plant_mask = (cv2.resize(plant_mask_full, sz, interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
    yel_stem_mask = (cv2.resize(yel_mask_hi, sz, interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255

    return {
        "full_plant": full_plant,
        "full_plant_masked": full_plant_masked,
        "yel_stem": yel_stem,
        "plant_mask": plant_mask,
        "yel_stem_mask": yel_stem_mask,
        "yel_box": (x1, y1, x2, y2),
        "orig_hw": (H, W),
        "stats": stats,
    }


def make_qa_panel(
    img_bgr: np.ndarray,
    seg_cfg: Dict,
    title: str = "",
) -> np.ndarray:
    """Create a compact 3-panel QA strip: [Annotated | Clean Mask | YEL+Stem Crop]."""
    H, W = img_bgr.shape[:2]
    plant_mask, _raw, stats = segment_ngb_maize(img_bgr, seg_cfg)
    x1, y1, x2, y2 = compute_yel_stem_roi(plant_mask, seg_cfg)

    p1 = img_bgr.copy()
    cv2.rectangle(p1, (x1, y1), (x2, y2), (255, 210, 0), max(2, W // 300))

    p2 = cv2.bitwise_and(img_bgr, img_bgr, mask=plant_mask)
    p3 = p2[y1:y2, x1:x2]

    th, tw = 260, 346
    panels = [
        cv2.resize(p1, (tw, th), interpolation=cv2.INTER_AREA),
        cv2.resize(p2, (tw, th), interpolation=cv2.INTER_AREA),
        cv2.resize(p3, (tw, th), interpolation=cv2.INTER_AREA),
    ]
    labels = [
        f"{title} (raw {stats['raw_pct']:.1f}%)",
        f"Clean mask ({stats['plant_pct']:.1f}%, vent-{int(stats['vent_pixels_removed'])})",
        f"YEL+Stem ROI ({x2-x1}x{y2-y1})",
    ]
    for tile, txt in zip(panels, labels):
        cv2.rectangle(tile, (0, 0), (tw, 24), (15, 20, 30), -1)
        cv2.putText(tile, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack(panels)
