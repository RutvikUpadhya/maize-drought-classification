# Maize drought demo (Gradio)

## 1. Get the files
From Kaggle notebook **maize-demo-model** → Output tab, download:
- `demo/vit_single_full.pt` (trained ViT-B/16 weights, about 170 MB)
- the `demo/samples/` folder (example photo pairs)

Put them next to `demo_app.py`:
```
demo_app.py
vit_single_full.pt
samples/T1_D10_P2_drought_day1.jpg ...
```

## 2. Run
```
pip install gradio timm torch opencv-python-headless pyyaml
python demo_app.py --weights vit_single_full.pt --samples samples
```
Open the link it prints (http://127.0.0.1:7860). Add `--share` for a public link.
If `demo_app.py` is placed in the root of the team repo, it automatically uses the project's exact
segmentation (`src/data/segment.py`); otherwise it uses the same colour + NIR rules built in.

## 3. What the two tabs show
1. **Growth method (main result):** two plants from the same day; each gets a day-1 and a today photo.
   The plant that grew less since day 1 is drought-stressed (86% on unseen trials).
2. **ViT + Grad-CAM (the shortcut):** the single-image ViT predicts from one photo, then again with the
   background removed (Test A), with Grad-CAM for both. It scores 98% on unseen trials but 52% after Test A.

The demo ViT is trained on all 3 trials, so use it only for showing; the reported numbers come from
`maize-final-pipeline`.
