"""Biologically grounded baseline: how much did each plant grow since day 1?

Why this exists
---------------
Each trial has only ONE drought plant and ONE watered plant, so an image model can
score 100% inside a trial just by recognising the individual plant (size, shape),
and then fail - even invert - on a new trial where the drought plant happens to be
the bigger one. Drought, biologically, means the plant grows LESS than its watered
neighbour. This baseline measures exactly that, with no deep learning:

1. For every image, find the same plant at the same camera position (h_idx, v_idx)
   on day 1 (before / at the start of the drydown) and compute
   growth = log(plant_pixels_today / plant_pixels_day1).
2. Session normalisation: z-score growth across all plants imaged in the same
   session (trial, day). This uses NO labels - only the fact that both treatment
   groups are photographed together each session - and removes trial-wide growth
   speed differences (Trial 2 grows ~3x slower than Trials 1 and 3).
3. Logistic regression, leave-one-trial-out: fit on the training trial(s), test on
   the unseen trial. Only drought-period days are evaluated.

Usage:
    python -m src.growth_baseline --splits /path/to/maize-preprocessed-224/splits.csv --out-dir outputs/growth_baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

KEY = ["trial_id", "plant_id", "h_idx", "v_idx"]
SPLITS = [([2], 3), ([3], 2), ([1, 2], 3), ([1, 3], 2), ([2, 3], 1)]


def load(splits_csv: str) -> pd.DataFrame:
    d = pd.read_csv(splits_csv)
    # same cleaning as training: drop person frames and the shifted Trial 3 day 3 sweep
    d = d[(d["plant_pct"] <= 30) & ~((d["trial_id"] == 3) & (d["day_num"] == 3))].copy()
    ref = (d[d["day_num"] == 1][KEY + ["plant_pct"]]
           .drop_duplicates(KEY).rename(columns={"plant_pct": "plant_pct_day1"}))
    m = d.merge(ref, on=KEY, how="inner")
    m = m[m["drydown_active"].astype(bool) & (m["day_num"] > 1)].copy()
    m["growth"] = np.log(m["plant_pct"].clip(lower=0.1) / m["plant_pct_day1"].clip(lower=0.1))
    g = m.groupby(["trial_id", "day_num"])["growth"]
    m["growth_z"] = (m["growth"] - g.transform("mean")) / g.transform("std").replace(0, 1)
    return m


def evaluate(m: pd.DataFrame, feature: str) -> pd.DataFrame:
    rows = []
    for train_trials, test_trial in SPLITS:
        tr = m[m["trial_id"].isin(train_trials)]
        te = m[m["trial_id"] == test_trial]
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(tr[[feature]], tr["label"])
        p = clf.predict_proba(te[[feature]])[:, 1]
        last = te["day_num"] == te["day_num"].max()
        rows.append({
            "feature": feature,
            "train_trials": "+".join(map(str, train_trials)),
            "test_trial": test_trial,
            "n_test": len(te),
            "balanced_acc": round(balanced_accuracy_score(te["label"], p > 0.5), 3),
            "auc": round(roc_auc_score(te["label"], p), 3),
            "balanced_acc_last_day": round(balanced_accuracy_score(te["label"][last], p[last] > 0.5), 3),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Growth-since-day-1 baseline (leave-one-trial-out).")
    ap.add_argument("--splits", required=True, help="splits.csv from the per-plant preprocessing")
    ap.add_argument("--out-dir", default="outputs/growth_baseline")
    args = ap.parse_args()

    m = load(args.splits)
    res = pd.concat([evaluate(m, "plant_pct"),      # raw size: plant identity shortcut
                     evaluate(m, "growth"),         # growth since day 1
                     evaluate(m, "growth_z")],      # growth, session-normalised
                    ignore_index=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "growth_baseline_results.csv", index=False)
    per_plant = m.groupby(["trial_id", "plant_id", "label"])["growth"].median().round(3)
    per_plant.to_csv(out / "median_growth_per_plant.csv")
    print(res.to_string(index=False))
    print("\nMedian growth (log ratio vs day 1) per plant:\n", per_plant.to_string())


if __name__ == "__main__":
    main()
