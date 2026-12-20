"""PyTorch Dataset, ImageNet transforms, and strict trial-wise split guards."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def assert_no_trial_leakage(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Hard assertion guaranteeing zero trial overlap between train and test."""
    train_trials = set(train_df["trial_id"].astype(int).unique())
    test_trials = set(test_df["trial_id"].astype(int).unique())
    overlap = train_trials.intersection(test_trials)
    assert len(overlap) == 0, (
        f"DATA LEAKAGE DETECTED! Overlapping trial_id(s) between train and test: {overlap}"
    )


def assert_no_sample_leakage(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Hard assertion guaranteeing zero sample_id overlap across train/val/test."""
    s_tr = set(train_df["sample_id"].astype(str))
    s_va = set(val_df["sample_id"].astype(str))
    s_te = set(test_df["sample_id"].astype(str))
    assert s_tr.isdisjoint(s_va), "Leakage: sample_id overlap between train and val!"
    assert s_tr.isdisjoint(s_te), "Leakage: sample_id overlap between train and test!"
    assert s_va.isdisjoint(s_te), "Leakage: sample_id overlap between val and test!"


def make_trial_splits(
    splits_df: pd.DataFrame,
    train_trials: List[int],
    test_trial: int,
    val_frac: float = 0.15,
    val_split_by: str = "v_block",
    only_post_drydown_train: bool = False,
    drop_outliers: bool = False,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build strictly leak-free (train_df, val_df, test_df) dataframes.

    - Test trial is 100% unseen.
    - Internal val split (for early stopping only) splits by camera slot (`v_block`)
      or `day_block` inside the train trial(s) so adjacent gantry frames do not leak
      into val and make early-stopping loss overly optimistic.
    """
    df = splits_df.copy()
    if drop_outliers and "flag_outlier" in df.columns:
        df = df[~df["flag_outlier"].astype(bool)].copy()

    train_pool = df[df["trial_id"].isin([int(t) for t in train_trials])].copy()
    test_df = df[df["trial_id"] == int(test_trial)].copy()

    if only_post_drydown_train and "drydown_active" in train_pool.columns:
        train_pool = train_pool[train_pool["drydown_active"].astype(bool)].copy()

    if train_pool.empty:
        raise ValueError(f"Empty train_pool for train_trials={train_trials}")
    if test_df.empty:
        raise ValueError(f"Empty test_df for test_trial={test_trial}")

    # Hard trial-level leakage guard BEFORE splitting internal val
    assert_no_trial_leakage(train_pool, test_df)

    rng = np.random.default_rng(seed)
    val_indices: List[int] = []

    if val_split_by == "day_block" and "day_num" in train_pool.columns:
        for _, grp in train_pool.groupby(["trial_id", "label"]):
            days = sorted(grp["day_num"].unique())
            n_val_days = max(1, int(round(len(days) * val_frac)))
            val_days = set(rng.choice(days, size=min(n_val_days, len(days) - 1), replace=False)) if len(days) > 1 else set()
            val_indices.extend(grp[grp["day_num"].isin(val_days)].index.tolist())
    else:
        # Default: split by vertical gantry row blocks (`v_idx`) within each (trial, day, label)
        for _, grp in train_pool.groupby(["trial_id", "label"]):
            v_vals = np.sort(grp["v_idx"].unique())
            if len(v_vals) <= 1:
                continue
            n_val_v = max(1, int(round(len(v_vals) * val_frac)))
            # Pick a contiguous block of V rows so adjacent frames stay together
            start = int(rng.integers(0, max(1, len(v_vals) - n_val_v + 1)))
            val_v = set(v_vals[start : start + n_val_v])
            val_indices.extend(grp[grp["v_idx"].isin(val_v)].index.tolist())

    val_df = train_pool.loc[val_indices].copy().reset_index(drop=True)
    train_df = train_pool.drop(index=val_indices).copy().reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    assert_no_trial_leakage(train_df, test_df)
    assert_no_trial_leakage(val_df, test_df)
    assert_no_sample_leakage(train_df, val_df, test_df)
    return train_df, val_df, test_df


def build_transforms(
    train: bool,
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    aug_hflip: bool = True,
    aug_rotation_deg: float = 10.0,
) -> transforms.Compose:
    """Identical transforms for ViT-B/16 and ResNet-50 (fair comparison)."""
    ops = [transforms.Resize((image_size, image_size))]
    if train:
        if aug_hflip:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        if aug_rotation_deg > 0:
            ops.append(transforms.RandomRotation(degrees=float(aug_rotation_deg)))
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


class MaizeDataset(Dataset):
    """Dataset serving cached 224x224 maize images + optional plant/YEL masks."""

    INPUT_COL_MAP = {
        "full_plant": "image_path",
        "full_plant_masked": "masked_path",
        "yel_stem": "crop_path",
    }

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: str | Path,
        input_mode: str = "full_plant",
        transform: Optional[transforms.Compose] = None,
        return_masks: bool = False,
        return_meta: bool = False,
    ) -> None:
        if input_mode not in self.INPUT_COL_MAP:
            raise ValueError(f"Unknown input_mode '{input_mode}'. Choose from {list(self.INPUT_COL_MAP)}")
        self.df = df.reset_index(drop=True)
        self.root = Path(root_dir)
        self.img_col = self.INPUT_COL_MAP[input_mode]
        self.transform = transform
        self.return_masks = return_masks
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.root / row[self.img_col]
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Missing preprocessed image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        tensor = self.transform(pil_img) if self.transform is not None else transforms.ToTensor()(pil_img)
        label = int(row["label"])

        if not self.return_masks and not self.return_meta:
            return tensor, label

        out = {"image": tensor, "label": label}
        if self.return_masks:
            mp = self.root / row["mask_path"]
            my = self.root / row["yel_mask_path"]
            plant_mask = (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
            yel_mask = (cv2.imread(str(my), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
            out["plant_mask"] = torch.from_numpy(plant_mask)
            out["yel_mask"] = torch.from_numpy(yel_mask)
        if self.return_meta:
            out["sample_id"] = str(row["sample_id"])
            out["trial_id"] = int(row["trial_id"])
            out["day_num"] = int(row["day_num"])
            out["plant_id"] = int(row["plant_id"])
            out["image_path"] = str(row[self.img_col])
        return out


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    root_dir: str | Path,
    input_mode: str,
    cfg: Dict,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create deterministic train/val/test DataLoaders from config."""
    tcfg = cfg["training"]
    img_size = int(cfg["dataset"].get("image_size", 224))
    mean = tuple(tcfg["mean"])
    std = tuple(tcfg["std"])

    tf_train = build_transforms(
        train=True,
        image_size=img_size,
        mean=mean,
        std=std,
        aug_hflip=bool(tcfg.get("aug_hflip", True)),
        aug_rotation_deg=float(tcfg.get("aug_rotation_deg", 10.0)),
    )
    tf_eval = build_transforms(train=False, image_size=img_size, mean=mean, std=std)

    ds_train = MaizeDataset(train_df, root_dir, input_mode=input_mode, transform=tf_train)
    ds_val = MaizeDataset(val_df, root_dir, input_mode=input_mode, transform=tf_eval)
    ds_test = MaizeDataset(test_df, root_dir, input_mode=input_mode, transform=tf_eval)

    gen = torch.Generator().manual_seed(seed)
    bs = int(tcfg.get("batch_size", 32))
    nw = int(tcfg.get("num_workers", 2))
    pin = torch.cuda.is_available()

    dl_train = DataLoader(ds_train, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin, generator=gen, drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    dl_test = DataLoader(ds_test, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    return dl_train, dl_val, dl_test
