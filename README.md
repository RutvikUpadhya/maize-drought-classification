# Beyond Attention Maps: ViT-B/16 vs. ResNet-50 for Maize Drought-Stress Classification

End-to-end, leak-free implementation of `Plannning.pdf` built specifically for a **zero-storage / zero-GPU laptop ↔ Kaggle** workflow.

- **Code lives here** (tiny, a few hundred KB).
- **Heavy data (16.8 GB Zenodo 10991581) & GPU training (T4 ×2 FP16 AMP)** run exclusively in Kaggle Notebooks.
- **Compact outputs** (`*.json`, `*.csv`, `*.png`, contact sheets, 300-DPI plots) are zipped and downloaded back to share here for analysis and report figures.

## Repository Structure

```text
maize-water-stress/
├── configs/default.yaml              # Paths, hyperparams, seeds, ROI & HSV thresholds
├── src/
│   ├── utils.py                      # Config, seeding, JSON I/O
│   ├── data/
│   │   ├── index_zenodo.py           # Stage 0: parse filenames, Session 1, V×H grid, contact sheets
│   │   ├── segment.py                # HSV + BNDVI/GNDVI + vent-aware stem anchoring + dynamic YEL ROI
│   │   ├── prepare_dataset.py        # Build cached 224×224 dataset + splits.csv
│   │   └── dataset.py                # PyTorch Dataset + augmentations + leakage assertions
│   ├── models/factory.py             # timm ViT-B/16 & ResNet-50 loaders
│   ├── xai/
│   │   ├── gradcam.py                # ViT reshape Grad-CAM + ResNet Grad-CAM + Attribution Energy
│   │   └── perturb.py                # Test A, Test B, Test C progressive masking & ΔAcc / ΔConf
│   ├── eval/plots.py                 # 300-DPI IEEE-paper figures
│   ├── train.py                      # Multi-seed AMP training loop (E1–E8 + E9)
│   └── evaluate.py                   # Checkpoint evaluator + XAI suite + figure exporter
├── notebooks/
│   ├── 01_eda_and_index.ipynb        # CPU: Stage 0 indexing & Plant 2/3 contact sheets
│   ├── 02_preprocess.ipynb           # CPU: Build cached maize-preprocessed-224 (~300–600 MB)
│   ├── 03_train_benchmark.ipynb      # GPU T4: Run tiny debug + E1–E8 benchmark
│   └── 04_xai_perturb.ipynb          # GPU T4: Grad-CAM + Tests A/B/C + 300-DPI plots
├── app/gradio_app.py                 # Hugging Face Spaces interactive demo
└── maize_poc/                        # Original PoC kept intact for reference
```

## Verified Dataset Summary (Zenodo 10991581)

Confirmed directly via remote ZIP inspection of all 11 published Zenodo archives — every extracted Kaggle directory matches 1:1 (**34,233 total raw images**):

| Trial | Stage | Gantry Grid (`V × H`, `h_major` + `raster`) | Raw Images | Raw Days | Morning Session 1 Days |
|-------|-------|---------------------------------------------|------------|----------|------------------------|
| Trial 1 | V4 | `40 × 28` (`1,120`/sweep) | `13,986` | `11` | `9` (Days 1–4, 6–10) |
| Trial 2 | V4 | `40 × 28` (`1,120`/sweep) | `11,257` | `6` | `6` (Nov 6, 10–14) |
| Trial 3 | V3 | `29 × 31` (`899`/sweep) | `8,990` | `6` | `4` (Dec 17–19, 21) |
| **Total** | — | — | **`34,233`** | — | — |

## Kaggle Step-by-Step Workflow

1. **Upload the code (once):** Either push `maize-water-stress/` to GitHub and set `REPO_URL` in cell 1, **or** upload the `maize-water-stress/` folder (minus `maize_poc/samples` if you like) as a private Kaggle Dataset named `maize-water-stress-code`.
2. **Stage 0 (`01_eda_and_index.ipynb`, CPU):** Attach Zenodo 10991581 as a Kaggle input (supports extracted folders *or* `.zip` archives directly!). Run the notebook, download `stage0_outputs.zip`, and share the contact sheets + `stage0_summary.json` so we can confirm Session 1, gantry scan order (`serpentine` vs `raster`), and Plant 2/3 boundaries before preprocessing.
3. **Stage 1 (`02_preprocess.ipynb`, CPU):** Runs `prepare_dataset.py` to generate `/kaggle/working/maize-preprocessed-224` (~300–600 MB) + `splits.csv`. Save that output folder as a private Kaggle Dataset (`maize-preprocessed-224`) so Stages 2–4 never touch the raw 16.8 GB images again. Download `preprocess_qa_summary.zip` to verify segmentation & vent removal.
4. **Stage 2 (`03_train_benchmark.ipynb`, GPU T4):** Run the 30-second `--tiny-debug` check first, then run `E1 E2 E3 E4` (and next `E5 E6 E7 E8`). Save `/kaggle/working/outputs/runs` as a private Kaggle Dataset (`maize-checkpoints`), and download `benchmark_logs.zip`.
5. **Stage 3 & 4 (`04_xai_perturb.ipynb`, GPU T4):** Attach `maize-preprocessed-224` + `maize-checkpoints`, run `evaluate.py`, and download `xai_outputs.zip` containing all 300-DPI plots, visual panels, and perturbation JSON/CSV metrics.
6. **Gradio Demo (`app/gradio_app.py`):** Upload `best.pt` weights for your best ViT-B/16 and ResNet-50 runs to a free CPU Hugging Face Space.

## Key Fixes Over the Original PoC

- **Chamber-vent leak fixed:** `segment.py` uses connected-component stem anchoring (`vent_mode: component_anchor`) so top chamber vents are removed completely while tall Day 9–11 leaf tips rising *between* the vents are preserved.
- **Dynamic YEL+stem ROI:** Tracks plant height and lateral drift across Days 1–11 instead of using hard-coded crop boxes.
- **UTC Session Clustering:** Clusters captures per `(trial_id, date)` into Session 1 vs. Session 2 handling EDT/EST UTC offsets automatically (`10:xx UTC` ≈ `6:10 a.m. EDT`).
- **Dual fill modes for Test A/B:** Reports both `black` (`0`) and `imagenet_mean` fill to rule out black-pixel distribution shift.
- **Hard Leakage Guard:** Asserts zero `trial_id` overlap between train and test, and zero `sample_id` overlap across train/val/test (with contiguous `v_block` or `day_block` internal validation splits).
