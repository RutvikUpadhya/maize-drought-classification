# Beyond Attention Maps: Biologically Grounded Explainability and Robustness of Vision Transformers for Maize Drought-Stress Classification

**Mini Project Work (24AM5PWMPW) · Team 9 · Dept. of AI & ML, B.M.S. College of Engineering, Bengaluru**
Rohith Kumar (1BM24AI129) · Rutvik S Upadhya (1BM24AI131) · Sai Adithya D (1BM24AI136) · Guide: Prof. Spoorti Admani

We compare a Vision Transformer (ViT-B/16) and a CNN (ResNet-50) for classifying maize plants as **drought-stressed**
or **well-watered** from NGB camera images (Zenodo 10991581). Then we test whether each model's decision is
**biologically grounded**: does it look at the plant, or at something else in the photo?

> **Main finding:** the ViT reaches **98%** on trials it never saw, but removing the background (Test A) drops it to
> **52%** (chance), and Grad-CAM puts only **2.7%** of its heat on the plant. A high accuracy and a plausible
> attention map are not proof that a model learned the biology. A simple, biologically motivated method,
> **growth since day 1**, reaches **86%** using only the plant.

Full write-up with charts: [`docs/MPW_Results_Summary.pdf`](docs/MPW_Results_Summary.pdf)

## Results

Leave-one-trial-out (train on two trials, test on the third, never seen). Balanced accuracy after session
normalisation (scores standardised within each imaging day; no labels used).

| Method | Test T3 | Test T2 | Test T1 | Mean | Test A (background removed) |
|---|---|---|---|---|---|
| **Growth since day 1** (`src/growth_baseline.py`) | 0.92 | 0.81 | 0.85 | **0.86** | uses only the plant |
| Single-image ViT-B/16, full image | 0.95 | 0.98 | 1.00 | 0.98 | drops to 0.52 (background shortcut) |
| Single-image ResNet-50, full image | 0.96 | 0.33 | 0.74 | 0.68 | drops to 0.48 |
| Temporal ViT (day 1 vs today), background removed | 0.52 | 0.45 | 0.72 | 0.56 | no drop, passes LLD decision rule |
| Frozen ResNet probe, background removed | 0.91 | 0.46 | 0.59 | 0.65 | no drop, passes LLD decision rule |

<p align="center">
  <img src="docs/figures/fig_accuracy.png" width="48%"> <img src="docs/figures/fig_testA.png" width="48%">
</p>
<p align="center">
  <img src="docs/figures/fig_gradcam.png" width="48%"> <img src="docs/figures/fig_growth.png" width="48%">
</p>

**Why the ViT scores 98%:** in every trial the drought plant stands in the same chamber position, so the background
alone predicts the label. Test A removes the background and the accuracy collapses.

**Why no deep model is both accurate and grounded:** each training run contains only 2 drought and 2 well-watered
plants. The networks reach about 95% training accuracy after one epoch, memorising those plants instead of learning
drought. Freezing the backbone stops the memorising but gives no useful drought signal. Adding plants 1 and 4
(partly outside the camera's range) did not help either (temporal ViT 0.56 → 0.59).

**Comparison with the dataset paper:** Banerjee et al. report 85% (Trial 2) and 78.4% (Trial 3) for a ViT on
held-out trials (last day) and about 56% for Trial 1. Our growth method reaches 81–92% on all three; the setups are
not identical (bounding boxes vs per-plant patches, last day vs all drought days).

## How it works (HLD)

| Module | What it does |
|---|---|
| **Data** | Index the raw frames, cut each frame into one patch per plant (stem registry), segment the plant (HSV + BNDVI/GNDVI), build background-masked and YEL + stem masks, 224×224 images |
| **Modelling** | ViT-B/16 vs ResNet-50 (timm, ImageNet weights, AdamW lr 5e-5, batch 32, 3 seeds); single-image, temporal (day 1 vs today) and frozen-probe variants; growth-since-day-1 baseline |
| **XAI & Perturbation** | Grad-CAM; Test A (background removed), Test B (YEL + stem removed), same-area random control; share of Grad-CAM heat on the plant |
| **Evaluation** | Leave-one-trial-out; accuracy, balanced accuracy, F1, AUC, confusion matrix; LLD decision rule (small Test A drop and Test B drop larger than the random control = grounded) |

## Repository structure

```text
configs/default.yaml                 paths, hyper-parameters, HSV thresholds, labelling settings
src/
  data/index_zenodo.py               parse the raw Zenodo frames
  data/plant_registry.py             one patch per plant (stem registry labelling)
  data/segment.py                    plant segmentation, vent suppression, YEL + stem ROI
  data/prepare_dataset.py            cached 224x224 dataset + splits.csv
  growth_baseline.py                 growth since day 1 (best method)
  models/, xai/, eval/, train.py     original training / Grad-CAM / perturbation code
notebooks/
  01_eda_and_index.ipynb, 02_preprocess.ipynb, 03/04 ...   original stage notebooks
  kaggle/                            notebooks that produced the reported results (below)
app/
  demo_app.py, README_demo.md        Gradio demo (growth method + ViT Grad-CAM with background toggle)
  gradio_app.py                      original demo
docs/
  MPW_Results_Summary.pdf, figures/  results write-up and charts
maize_poc/                           original proof of concept
```

## Reproduce on Kaggle

| Order | Notebook (`notebooks/kaggle/`) | Kaggle notebook | Inputs | Time |
|---|---|---|---|---|
| 1 | `00_label_dataset.ipynb` | `rutviksupadhya/label-maize-dataset-kaggle` | raw dataset `rutviksupadhya/maize-dataset` | CPU, ~1 h |
| 2 | `03_final_pipeline_vit_resnet_xai.ipynb` | `rohithkumar078/maize-final-pipeline` | output of step 1 | GPU T4, ~1.6 h |
| 3 | `04_frozen_vit_probe.ipynb` | `rohithkumar078/maize-frozen-vit-probe` | output of step 1 | GPU T4, ~15 min |
| 4 | `05_plants_1_4_experiment.ipynb` | `rohithkumar078/maize-plants-1-4-experiment` | step 1 output + raw dataset | GPU T4, ~2 h |
| 5 | `06_demo_model.ipynb` | `rohithkumar078/maize-demo-model` | output of step 1 | GPU T4, ~10 min |

Each notebook prints `[Done] ... SessionNorm BalAcc=...` lines and summary tables in its log, and saves CSVs and
Grad-CAM images in its Output tab. Turn on Internet (for timm weights) and attach the inputs listed above.

## Demo app

```bash
pip install gradio timm torch opencv-python-headless pyyaml
python app/demo_app.py --weights vit_single_full.pt --samples samples
```
Download `vit_single_full.pt` (172 MB) and `samples/` from the `maize-demo-model` notebook's Output tab. The weights
are not stored in git (GitHub's limit is 100 MB). Tab 1 runs the growth method on two plants; tab 2 shows the ViT's
prediction and Grad-CAM before and after the background is removed. See [`app/README_demo.md`](app/README_demo.md).

## Verified Dataset Summary (Zenodo 10991581)

Confirmed directly via remote ZIP inspection of all 11 published Zenodo archives — every extracted Kaggle directory matches 1:1 (**34,233 total raw images**):

| Trial | Stage | Gantry Grid (`V × H`, `h_major` + `raster`) | Raw Images | Raw Days | Morning Session 1 Days |
|-------|-------|---------------------------------------------|------------|----------|------------------------|
| Trial 1 | V4 | `40 × 28` (`1,120`/sweep) | `13,986` | `11` | `9` (Days 1–4, 6–10) |
| Trial 2 | V4 | `40 × 28` (`1,120`/sweep) | `11,257` | `6` | `6` (Nov 6, 10–14) |
| Trial 3 | V3 | `29 × 31` (`899`/sweep) | `8,990` | `6` | `4` (Dec 17–19, 21) |
| **Total** | — | — | **`34,233`** | — | — |

Labels: from the left, plants 1 and 3 are well-watered and plants 2 and 4 are drought-stressed. Plants 2 and 3 are
used for the main results (6,218 images after cleaning; drought-period days: Trial 1 days 2–10, Trial 2 days 4–6,
Trial 3 day 5).

## Labelling: one patch per plant (stem registry)

The Zenodo record has **no per-image labels**. It only states that the four plants stand side by side and that, from the left, **Plants 1 & 3 are well-watered and Plants 2 & 4 are drought-stressed**. Most gantry frames show **two neighbouring plants**, so a frame cannot carry a single label. Banerjee et al. solved this by cutting each frame into one vertical patch per plant and labelling the patch by plant folder; those folders were not published.

`src/data/plant_registry.py` rebuilds those per-plant labels automatically:

1. **fit** – on the lowest camera rows (stem bases visible) it detects every stem's x-position. When the camera steps one column right, every stem moves left by the same amount `d`, so `x + h_idx·d` is constant per plant. It searches for that `d` and reads the plant centres left → right (Plant 1…4).
2. **assign** – for every frame it predicts each plant's stem position and emits one patch (≈ one plant-spacing wide, centred on the stem) labelled by plant id. `sample_id` gets a `_P{plant}` suffix, so two plants from one frame stay distinct (both are always in the same trial, so the trial-wise split is unaffected).
3. **QA** – `fit_trial*.png`, `cut_sheet_trial*_v0.jpg` and `v_strip_trial*_plant2.jpg`. Check them, then set `labeling.max_v_idx` (highest camera row that still shows the stem base) before Stage 1.

Checked on the Trial 1 sample frames in `maize_poc/samples`: `d = 0.0295` of the frame width per column, plant centres `0.20, 0.69, 1.21, 1.71`. Plant 2 is usable in columns 0–18 and Plant 3 in columns 12–27, so columns 12–18 give **one patch of each class**. The old per-frame column-quarter rule kept only columns 7–20, gave mixed frames in columns 14–16 a single label, and discarded columns 0–6 and 21–27. Trials 2 and 3 have different grids and are fitted separately, so check their plots too.

```bash
python -m src.data.index_zenodo   --config configs/default.yaml --raw-root RAW --out-dir OUT/stage0_eda
python -m src.data.plant_registry all --config configs/default.yaml --index-csv OUT/stage0_eda/index_all.csv --out-dir OUT/stage0b_labels
# inspect the QA images, set labeling.max_v_idx, then:
python -m src.data.prepare_dataset --config configs/default.yaml --index-csv OUT/stage0b_labels/index_patches.csv --out-root OUT/maize-preprocessed-224
```

If a fit looks wrong, set `labeling.manual_centres` for that trial. `labeling.mode: h_frac` restores the old behaviour (not recommended).

## Limitations

- Only 3 trials with 1 drought and 1 well-watered plant kept per trial, so results rest on very few individual plants.
- Session normalisation needs both treatment groups to be imaged in every session.
- Trial 3 contributes a single drought-period day.
- Plant 4 is outside the camera's range in Trials 1–2, and plant 1 is cut off at the frame edge.

## Future work

- Repeat the pipeline on a dataset with many plants per class (for example the Zhuang et al. maize leaf dataset,
  split by original photo) to test whether a ViT stays grounded when it cannot memorise individual plants.
- Improve stem detection at the frame edges to use plants 1 and 4 fully.

## Key Fixes Over the Original PoC

- **Chamber-vent leak fixed:** `segment.py` uses connected-component stem anchoring (`vent_mode: component_anchor`) so top chamber vents are removed completely while tall Day 9–11 leaf tips rising *between* the vents are preserved.
- **Dynamic YEL+stem ROI:** Tracks plant height and lateral drift across Days 1–11 instead of using hard-coded crop boxes.
- **UTC Session Clustering:** Clusters captures per `(trial_id, date)` into Session 1 vs. Session 2 handling EDT/EST UTC offsets automatically (`10:xx UTC` ≈ `6:10 a.m. EDT`).
- **Dual fill modes for Test A/B:** Reports both `black` (`0`) and `imagenet_mean` fill to rule out black-pixel distribution shift.
- **Hard Leakage Guard:** Asserts zero `trial_id` overlap between train and test, and zero `sample_id` overlap across train/val/test (with contiguous `v_block` or `day_block` internal validation splits).

## Data source

S. Banerjee et al., *Maize-Drought-Stress-Dataset-Raw*, Zenodo, record
[10991581](https://zenodo.org/records/10991581): 3 trials of drought-stressed and well-watered maize imaged side by
side with an NGB camera.
