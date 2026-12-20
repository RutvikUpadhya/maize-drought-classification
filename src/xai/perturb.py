"""Controlled Causal Masking Perturbation Engine (Tests A, B, and C).

Implements Plannning.pdf Section 4 Module C:
  - Test A (Background Masking):    plant_mask == 0 -> fill (black or ImageNet mean).
  - Test B (YEL + Stem Masking):    yel_stem_mask == 1 -> fill (rest of image intact).
  - Test C (Progressive / Area-Matched Control): mask YEL+stem box vs. random
    region of EQUAL pixel area across ratios [0%, 25%, 50%, 75%, 100%].
  - Dual fill modes ("black" and "imagenet_mean") so reviewers cannot dismiss
    perturbation drops as pure black-pixel distribution shift.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast


def _get_fill_tensor(
    fill_mode: str,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
) -> torch.Tensor:
    """Return (1, 3, 1, 1) fill value in NORMALIZED input tensor space."""
    if fill_mode == "imagenet_mean":
        # ImageNet mean in normalized space is exactly 0.0
        return torch.zeros((1, 3, 1, 1), dtype=torch.float32, device=device)
    if fill_mode == "black":
        # RGB 0.0 mapped into normalized space: (0 - mean) / std
        vals = [(-m / s) for m, s in zip(mean, std)]
        return torch.tensor(vals, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    raise ValueError(f"Unknown fill_mode '{fill_mode}'. Use 'black' or 'imagenet_mean'.")


def apply_mask_batch(
    images: torch.Tensor,
    mask_to_hide: torch.Tensor,
    fill_tensor: torch.Tensor,
) -> torch.Tensor:
    """Replace pixels where `mask_to_hide > 0.5` with `fill_tensor`.

    Args:
        images:       (B, 3, H, W) float tensor (normalized).
        mask_to_hide: (B, H, W) or (B, 1, H, W) float/bool tensor.
        fill_tensor:  (1, 3, 1, 1) float tensor in same normalized space.
    """
    if mask_to_hide.ndim == 3:
        m = mask_to_hide.unsqueeze(1)
    else:
        m = mask_to_hide
    m = (m > 0.5).to(images.dtype)
    return images * (1.0 - m) + fill_tensor.to(images.dtype) * m


def make_progressive_mask(
    base_mask: torch.Tensor,
    ratio: float,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Select `ratio` fraction of active pixels in `base_mask` randomly (per sample)."""
    if ratio <= 0.0:
        return torch.zeros_like(base_mask)
    if ratio >= 1.0:
        return (base_mask > 0.5).float()

    out = torch.zeros_like(base_mask, dtype=torch.float32)
    b_np = base_mask.cpu().numpy()
    for i in range(b_np.shape[0]):
        ys, xs = np.nonzero(b_np[i] > 0.5)
        n = len(ys)
        if n == 0:
            continue
        k = int(round(ratio * n))
        if k <= 0:
            continue
        chosen = rng.choice(n, size=min(k, n), replace=False)
        out[i, ys[chosen], xs[chosen]] = 1.0
    return out.to(base_mask.device)


def make_area_matched_random_mask(
    ref_mask: torch.Tensor,
    ratio: float,
    rng: np.random.Generator,
    exclude_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample a random mask with the EXACT same pixel count as `ratio * area(ref_mask)`."""
    if ratio <= 0.0:
        return torch.zeros_like(ref_mask)

    B, H, W = ref_mask.shape
    out = torch.zeros((B, H, W), dtype=torch.float32)
    ref_np = ref_mask.cpu().numpy()
    excl_np = exclude_mask.cpu().numpy() if exclude_mask is not None else None

    for i in range(B):
        k = int(round(ratio * float(np.count_nonzero(ref_np[i] > 0.5))))
        if k <= 0:
            continue
        if excl_np is not None:
            pool_ys, pool_xs = np.nonzero(excl_np[i] <= 0.5)
        else:
            pool_ys, pool_xs = np.nonzero(np.ones((H, W), dtype=bool))
        if len(pool_ys) == 0:
            continue
        k = min(k, len(pool_ys))
        chosen = rng.choice(len(pool_ys), size=k, replace=False)
        out[i, pool_ys[chosen], pool_xs[chosen]] = 1.0
    return out.to(ref_mask.device)


def classify_grounding(delta_acc_a: float, delta_acc_b: float, delta_conf_a: float, delta_conf_b: float) -> str:
    """Report p.20 grounding decision rule: small ΔA + large ΔB => Biologically Grounded."""
    # Grounded when removing the YEL+stem causes strictly larger harm than removing the background
    if delta_conf_b > (delta_conf_a + 0.03) and delta_acc_b >= delta_acc_a and delta_acc_a < 0.15:
        return "Biologically Grounded"
    if delta_acc_a >= 0.15 and delta_acc_a > delta_acc_b:
        return "Shortcut / Background Reliance"
    if abs(delta_conf_b - delta_conf_a) <= 0.03:
        return "Mixed / Distributed Reliance"
    return "Partially Grounded (Monitor Background Sensitivity)"


@torch.no_grad()
def run_perturbation_suite(
    model: nn.Module,
    loader,
    device: torch.device,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    fill_mode: str = "black",
    progressive_ratios: List[float] | None = None,
    n_random_controls: int = 3,
    use_amp: bool = True,
    seed: int = 42,
) -> Dict:
    """Run Tests A, B, and C across a DataLoader with `return_masks=True`."""
    model.eval()
    amp_on = bool(use_amp and device.type == "cuda")
    fill_tensor = _get_fill_tensor(fill_mode, mean, std, device)
    ratios = progressive_ratios if progressive_ratios is not None else [0.0, 0.25, 0.50, 0.75, 1.0]
    rng = np.random.default_rng(seed)

    def _probs(x: torch.Tensor) -> np.ndarray:
        with autocast(enabled=amp_on, dtype=torch.float16):
            logits = model(x)
        return torch.softmax(logits.float(), dim=1).cpu().numpy()

    orig_probs_all, a_probs_all, b_probs_all, y_all = [], [], [], []
    prog_yel_conf_true = {r: [] for r in ratios}
    prog_yel_conf_pred = {r: [] for r in ratios}
    prog_yel_acc = {r: [] for r in ratios}
    prog_rnd_conf_true = {r: [] for r in ratios}
    prog_rnd_conf_pred = {r: [] for r in ratios}
    prog_rnd_acc = {r: [] for r in ratios}

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].numpy()
        plant_mask = batch["plant_mask"].to(device, non_blocking=True)
        yel_mask = batch["yel_mask"].to(device, non_blocking=True)

        p0 = _probs(x)
        pred0 = np.argmax(p0, axis=1)
        idx = np.arange(len(y))
        p_true_0 = p0[idx, y]
        p_pred_0 = p0[idx, pred0]

        # Test A: background masked (hide plant_mask == 0)
        bg_hide = 1.0 - (plant_mask > 0.5).float()
        pa = _probs(apply_mask_batch(x, bg_hide, fill_tensor))

        # Test B: YEL + stem masked (hide yel_mask == 1)
        pb = _probs(apply_mask_batch(x, yel_mask, fill_tensor))

        orig_probs_all.append(p0)
        a_probs_all.append(pa)
        b_probs_all.append(pb)
        y_all.append(y)

        # Test C: Progressive YEL+stem vs. area-matched random control
        for r in ratios:
            if r == 0.0:
                py = p0
                prog_yel_conf_true[r].append(p_true_0)
                prog_yel_conf_pred[r].append(p_pred_0)
                prog_yel_acc[r].append((np.argmax(py, axis=1) == y).astype(np.float32))
                prog_rnd_conf_true[r].append(p_true_0)
                prog_rnd_conf_pred[r].append(p_pred_0)
                prog_rnd_acc[r].append((np.argmax(py, axis=1) == y).astype(np.float32))
                continue

            my = make_progressive_mask(yel_mask, r, rng)
            py = _probs(apply_mask_batch(x, my, fill_tensor))
            prog_yel_conf_true[r].append(py[idx, y])
            prog_yel_conf_pred[r].append(py[idx, pred0])
            prog_yel_acc[r].append((np.argmax(py, axis=1) == y).astype(np.float32))

            rnd_pt, rnd_pp, rnd_ac = [], [], []
            for _ in range(max(1, n_random_controls)):
                mr = make_area_matched_random_mask(yel_mask, r, rng, exclude_mask=yel_mask)
                pr = _probs(apply_mask_batch(x, mr, fill_tensor))
                rnd_pt.append(pr[idx, y])
                rnd_pp.append(pr[idx, pred0])
                rnd_ac.append((np.argmax(pr, axis=1) == y).astype(np.float32))
            prog_rnd_conf_true[r].append(np.mean(rnd_pt, axis=0))
            prog_rnd_conf_pred[r].append(np.mean(rnd_pp, axis=0))
            prog_rnd_acc[r].append(np.mean(rnd_ac, axis=0))

    p0 = np.concatenate(orig_probs_all)
    pa = np.concatenate(a_probs_all)
    pb = np.concatenate(b_probs_all)
    y = np.concatenate(y_all)
    idx = np.arange(len(y))
    pred0 = np.argmax(p0, axis=1)

    acc0 = float((pred0 == y).mean())
    acc_a = float((np.argmax(pa, axis=1) == y).mean())
    acc_b = float((np.argmax(pb, axis=1) == y).mean())

    d_conf_true_a = float((p0[idx, y] - pa[idx, y]).mean())
    d_conf_pred_a = float((p0[idx, pred0] - pa[idx, pred0]).mean())
    d_conf_true_b = float((p0[idx, y] - pb[idx, y]).mean())
    d_conf_pred_b = float((p0[idx, pred0] - pb[idx, pred0]).mean())

    verdict = classify_grounding(acc0 - acc_a, acc0 - acc_b, d_conf_pred_a, d_conf_pred_b)

    progressive_rows = []
    for r in ratios:
        progressive_rows.append(
            {
                "ratio": float(r),
                "yel_acc": float(np.concatenate(prog_yel_acc[r]).mean()),
                "yel_conf_true": float(np.concatenate(prog_yel_conf_true[r]).mean()),
                "yel_conf_pred": float(np.concatenate(prog_yel_conf_pred[r]).mean()),
                "rnd_acc": float(np.concatenate(prog_rnd_acc[r]).mean()),
                "rnd_conf_true": float(np.concatenate(prog_rnd_conf_true[r]).mean()),
                "rnd_conf_pred": float(np.concatenate(prog_rnd_conf_pred[r]).mean()),
            }
        )

    return {
        "fill_mode": fill_mode,
        "n_samples": int(len(y)),
        "original": {"accuracy": acc0, "mean_conf_true": float(p0[idx, y].mean()), "mean_conf_pred": float(p0[idx, pred0].mean())},
        "test_A_bg_masked": {
            "accuracy": acc_a,
            "delta_acc": acc0 - acc_a,
            "delta_conf_true": d_conf_true_a,
            "delta_conf_pred": d_conf_pred_a,
        },
        "test_B_yel_masked": {
            "accuracy": acc_b,
            "delta_acc": acc0 - acc_b,
            "delta_conf_true": d_conf_true_b,
            "delta_conf_pred": d_conf_pred_b,
        },
        "verdict": verdict,
        "progressive_test_C": progressive_rows,
    }
