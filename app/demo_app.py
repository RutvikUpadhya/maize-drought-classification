"""Beyond Attention Maps - live demo (Gradio).

Tab 1  Growth method (main result): compare two plants imaged on the same day. For each plant, give its day-1
       photo and today's photo (same camera position). The plant that grew less since day 1 is called drought-stressed.
Tab 2  ViT + Grad-CAM (the shortcut): the single-image ViT-B/16 predicts from one photo. The app also runs it with the
       background removed (Test A), so you can watch the prediction change.

Run:
    pip install gradio timm torch opencv-python-headless
    python app.py --weights vit_single_full.pt --samples samples
"""
import argparse
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------- plant segmentation (HSV, as in the LLD)
HSV_RANGES = [((0, 60, 45), (28, 255, 255)), ((165, 60, 45), (179, 255, 255))]   # configs/default.yaml -> segmentation
try:   # inside the team repo: use the exact project segmentation (vent + neighbour suppression)
    import yaml
    from src.data.segment import segment_ngb_maize
    _SEG = yaml.safe_load(open("configs/default.yaml"))["segmentation"]
except Exception:
    segment_ngb_maize, _SEG = None, None


def plant_mask(rgb):
    """Binary plant mask (True = plant). NGB camera: red channel = near-infrared."""
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    if segment_ngb_maize is not None:
        return segment_ngb_maize(bgr, _SEG)[0] > 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = np.zeros(rgb.shape[:2], np.uint8)
    for lo, hi in HSV_RANGES:
        hue |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    nir, g, b = [c.astype(np.float32) for c in (rgb[..., 0], rgb[..., 1], rgb[..., 2])]
    veg = 0.5 * (nir - b) / (nir + b + 1e-5) + 0.5 * (nir - g) / (nir + g + 1e-5)   # BNDVI + GNDVI
    m = ((hue > 0) & (veg > 0.25)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return m > 0


def to224(img):
    img = np.asarray(img)[..., :3]
    return cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA) if img.shape[:2] != (224, 224) else img


def show_mask(rgb, m):
    out = rgb.copy(); out[~m] = (out[~m] * 0.25).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- Tab 1: growth since day 1
def growth_compare(a1, a2, b1, b2):
    if any(x is None for x in (a1, a2, b1, b2)):
        return "Upload all four photos (or click an example).", None, None
    res = []
    for d1, d2 in ((a1, a2), (b1, b2)):
        d1, d2 = to224(d1), to224(d2)
        m1, m2 = plant_mask(d1), plant_mask(d2)
        g = float(np.log(max(m2.mean(), 1e-3) / max(m1.mean(), 1e-3)))
        res.append((g, m1.mean(), m2.mean(), np.hstack([show_mask(d1, m1), show_mask(d2, m2)])))
    (ga, a_d1, a_now, va), (gb, b_d1, b_now, vb) = res
    drought = "Plant A" if ga < gb else "Plant B"
    txt = (f"Plant A: plant area {a_d1*100:.1f}% on day 1 → {a_now*100:.1f}% today  (growth {ga:+.3f})\n"
           f"Plant B: plant area {b_d1*100:.1f}% on day 1 → {b_now*100:.1f}% today  (growth {gb:+.3f})\n\n"
           f"Prediction: {drought} is DROUGHT-STRESSED (it grew less since day 1); "
           f"{'Plant B' if drought == 'Plant A' else 'Plant A'} is well-watered.\n"
           f"Drought slows growth, so this uses only the plant itself, not the background. "
           f"(86% balanced accuracy on unseen trials.)")
    return txt, va, vb


# ----------------------------------------------------------------------------- Tab 2: ViT + Grad-CAM
class Single(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.enc = timm.create_model(arch, pretrained=False, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.enc.num_features, 2))

    def forward(self, x):
        return self.head(self.enc(x))


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MODEL, CLASSES = None, ["well-watered", "drought-stressed"]


def load_model(path):
    global MODEL, CLASSES
    ck = torch.load(path, map_location="cpu")
    MODEL = Single(ck["arch"]); MODEL.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    MODEL.eval(); CLASSES = ck.get("classes", CLASSES)


def vit_predict_cam(rgb):
    x = (torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255 - MEAN) / STD
    store = {}
    def hook(m, a, o):
        store["a"] = o; o.register_hook(lambda g: store.__setitem__("g", g))
    h = MODEL.enc.blocks[-1].norm1.register_forward_hook(hook)
    out = MODEL(x); h.remove()
    p = out.softmax(1)[0]; k = int(p.argmax())
    MODEL.zero_grad(); out[0, k].backward()
    a, g = store["a"][:, MODEL.enc.num_prefix_tokens:], store["g"][:, MODEL.enc.num_prefix_tokens:]
    n = int(round(a.shape[1] ** 0.5))
    cam = F.relu((g.mean(1, keepdim=True) * a).sum(-1)).view(1, 1, n, n)
    cam = F.interpolate(cam, size=rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return CLASSES[k], float(p[k].detach()), cam, (0.55 * rgb + 0.45 * heat).astype(np.uint8)


def vit_tab(img):
    if img is None:
        return "Upload a photo (or click an example).", None, None
    rgb = to224(img); m = plant_mask(rgb)
    c1, p1, cam1, ov1 = vit_predict_cam(rgb)
    c2, p2, _, ov2 = vit_predict_cam((rgb * m[..., None]).astype(np.uint8))
    on_plant = float((cam1 * m).sum() / (cam1.sum() + 1e-8))
    txt = (f"Original photo:          {c1}  ({p1*100:.0f}% confident)\n"
           f"Test A, background removed: {c2}  ({p2*100:.0f}% confident)\n"
           f"Grad-CAM heat on the plant: {on_plant*100:.1f}%  (the plant covers {m.mean()*100:.1f}% of the photo)\n\n"
           + ("The prediction CHANGED when only the background was removed, so the ViT was using the background."
              if c1 != c2 else
              "The prediction stayed the same for this photo. Across the unseen trials, though, Test A drops this "
              "ViT from 98% to 52%."))
    return txt, ov1, ov2


# ----------------------------------------------------------------------------- UI
def build(samples):
    S = Path(samples) if samples else None
    def ex(pattern):
        return sorted(str(p) for p in S.glob(pattern)) if S and S.exists() else []
    with gr.Blocks(title="Beyond Attention Maps - maize drought demo") as demo:
        gr.Markdown("## Beyond Attention Maps: maize drought-stress demo\n"
                    "Team 9 · BMSCE AIML · guide Prof. Spoorti Admani")
        with gr.Tab("1. Growth method (main result)"):
            gr.Markdown("Give two plants photographed on the **same day**. For each: its **day-1** photo and **today's** "
                        "photo from the same camera position.")
            with gr.Row():
                a1 = gr.Image(label="Plant A - day 1", type="numpy"); a2 = gr.Image(label="Plant A - today", type="numpy")
                b1 = gr.Image(label="Plant B - day 1", type="numpy"); b2 = gr.Image(label="Plant B - today", type="numpy")
            go = gr.Button("Compare growth", variant="primary")
            out = gr.Textbox(label="Result", lines=6)
            with gr.Row():
                va = gr.Image(label="Plant A: segmented plant (day 1 | today)"); vb = gr.Image(label="Plant B: segmented plant (day 1 | today)")
            go.click(growth_compare, [a1, a2, b1, b2], [out, va, vb])
            rows = []
            for t, d in [(1, 10), (2, 6), (3, 5)]:
                dr, ww = ex(f"T{t}_D{d}_P2_*_day1.jpg"), ex(f"T{t}_D{d}_P3_*_day1.jpg")
                if dr and ww:
                    rows.append([dr[0], dr[0].replace("_day1", "_today"), ww[0], ww[0].replace("_day1", "_today")])
            if rows:
                gr.Examples(rows, [a1, a2, b1, b2], label="Examples (Plant A = drought, Plant B = watered)")
        with gr.Tab("2. ViT + Grad-CAM (the shortcut)"):
            gr.Markdown("The single-image ViT-B/16 scores **98%** on unseen trials, but only **52%** once the background "
                        "is removed (Test A). Upload one photo to see where it looks.")
            img = gr.Image(label="Plant photo", type="numpy")
            go2 = gr.Button("Predict + Grad-CAM", variant="primary")
            out2 = gr.Textbox(label="Result", lines=6)
            with gr.Row():
                o1 = gr.Image(label="Grad-CAM: original photo"); o2 = gr.Image(label="Grad-CAM: background removed (Test A)")
            go2.click(vit_tab, [img], [out2, o1, o2])
            photos = ex("*_today.jpg")
            if photos:
                gr.Examples([[p] for p in photos], [img], label="Examples")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="vit_single_full.pt")
    ap.add_argument("--samples", default="samples")
    ap.add_argument("--share", action="store_true", help="public gradio link")
    args = ap.parse_args()
    load_model(args.weights)
    build(args.samples).launch(share=args.share)
