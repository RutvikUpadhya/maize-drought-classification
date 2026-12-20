"""Hugging Face Spaces Interactive Demo (CPU-friendly) — Plannning.pdf Module D.

Features:
  - Upload any NGB maize plant image (or click preloaded sample buttons).
  - Model selector: ViT-B/16 | ResNet-50 | Side-by-Side.
  - Masking toggle: Original | Test A: Background Masked | Test B: YEL+Stem Masked.
  - Displays predicted class, confidence, Grad-CAM overlay, and live ΔConfidence
    vs. the unmasked image.

Launch locally (after downloading best.pt weights from Kaggle):
  python app/gradio_app.py --vit-ckpt weights/vit_best.pt --resnet-ckpt weights/resnet_best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

from src.data.dataset import build_transforms
from src.data.segment import extract_dual_views
from src.models.factory import load_checkpoint
from src.utils import load_config
from src.xai.gradcam import build_cam, compute_attribution_energy, compute_cam_map, overlay_cam_on_rgb

CLASS_NAMES = ["Well-Watered", "Drought-Stressed"]


def _load_models(
    cfg: Dict,
    vit_ckpt: Optional[str],
    resnet_ckpt: Optional[str],
    device: torch.device,
) -> Dict:
    loaded = {}
    if vit_ckpt and Path(vit_ckpt).exists():
        m = load_checkpoint("vit", vit_ckpt, cfg, device=device)
        loaded["ViT-B/16"] = (m, build_cam(m, "vit", method="gradcam"))
    if resnet_ckpt and Path(resnet_ckpt).exists():
        m = load_checkpoint("resnet", resnet_ckpt, cfg, device=device)
        loaded["ResNet-50"] = (m, build_cam(m, "resnet", method="gradcam"))
    return loaded


def _apply_mask_rgb(
    rgb_224: np.ndarray,
    plant_mask: np.ndarray,
    yel_mask: np.ndarray,
    mode: str,
) -> np.ndarray:
    out = rgb_224.copy()
    if mode.startswith("Test A"):
        out[plant_mask < 128] = 0
    elif mode.startswith("Test B"):
        out[yel_mask >= 128] = 0
    return out


def _infer_one(
    model,
    cam_extractor,
    rgb_224: np.ndarray,
    plant_mask: np.ndarray,
    yel_mask: np.ndarray,
    tf,
    device: torch.device,
) -> Tuple[np.ndarray, int, float, np.ndarray, float, float]:
    x = tf(Image.fromarray(rgb_224)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    pred = int(np.argmax(probs))
    conf = float(probs[pred])
    cam_map = compute_cam_map(cam_extractor, x, target_class=pred)
    overlay = overlay_cam_on_rgb(rgb_224, cam_map, alpha=0.5)
    e_plant = compute_attribution_energy(cam_map, plant_mask / 255.0)
    e_yel = compute_attribution_energy(cam_map, yel_mask / 255.0)
    return probs, pred, conf, overlay, e_plant, e_yel


def build_demo(
    cfg_path: str = "configs/default.yaml",
    vit_ckpt: Optional[str] = "weights/vit_best.pt",
    resnet_ckpt: Optional[str] = "weights/resnet_best.pt",
    samples_dir: str = "maize_poc/samples",
) -> gr.Blocks:
    cfg = load_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = _load_models(cfg, vit_ckpt, resnet_ckpt, device)
    tcfg = cfg["training"]
    tf = build_transforms(
        train=False,
        image_size=int(cfg["dataset"].get("image_size", 224)),
        mean=tuple(tcfg["mean"]),
        std=tuple(tcfg["std"]),
    )

    sample_files = sorted(str(p) for p in Path(samples_dir).glob("*.jpg"))[:6] if Path(samples_dir).exists() else []

    def analyze(image_pil: Image.Image, model_choice: str, mask_mode: str):
        if image_pil is None:
            return None, None, "Please upload or select an NGB maize image."
        if not models:
            return None, None, "No trained checkpoints loaded yet. Pass --vit-ckpt / --resnet-ckpt after Kaggle training."

        rgb_orig = np.array(image_pil.convert("RGB"))
        bgr_orig = cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2BGR)
        views = extract_dual_views(bgr_orig, cfg["segmentation"], out_size=224)

        full_rgb = cv2.cvtColor(views["full_plant"], cv2.COLOR_BGR2RGB)
        plant_mask = views["plant_mask"]
        yel_mask = views["yel_stem_mask"]
        masked_rgb = _apply_mask_rgb(full_rgb, plant_mask, yel_mask, mask_mode)

        selected = list(models.keys()) if model_choice == "Side-by-Side" else [k for k in models if k == model_choice]
        if not selected:
            return masked_rgb, None, f"Checkpoint for '{model_choice}' is not loaded."

        overlays = []
        lines = [f"**Masking Mode:** `{mask_mode}`  |  **Plant Pixels:** `{views['stats']['plant_pct']:.1f}%`"]
        for name in selected:
            m, cam = models[name]
            probs_0, pred_0, conf_0, _, _, _ = _infer_one(m, cam, full_rgb, plant_mask, yel_mask, tf, device)
            probs_m, pred_m, conf_m, ov_m, e_p, e_y = _infer_one(m, cam, masked_rgb, plant_mask, yel_mask, tf, device)
            d_conf = float(probs_0[pred_0] - probs_m[pred_0])
            overlays.append(ov_m)
            lines.append(
                f"- **{name}** → `{CLASS_NAMES[pred_m]}` ({conf_m*100:.1f}%) | "
                f"ΔConfidence vs. Original: **`{d_conf:+.3f}`** | "
                f"CAM Energy (Plant / YEL+Stem): `{e_p:.2f} / {e_y:.2f}`"
            )

        cam_panel = np.hstack(overlays) if len(overlays) > 1 else overlays[0]
        return masked_rgb, cam_panel, "\n".join(lines)

    with gr.Blocks(title="Maize Drought-Stress XAI Benchmark") as demo:
        gr.Markdown(
            "# Biologically Grounded Maize Drought-Stress Classifier (ViT-B/16 vs. ResNet-50)\n"
            "Upload an NGB maize image, toggle **Test A (Background Masked)** or **Test B (YEL+Stem Masked)**, "
            "and inspect live **Grad-CAM** overlays and **ΔConfidence**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp_img = gr.Image(type="pil", label="NGB Maize Input Image")
                model_sel = gr.Radio(
                    choices=["ViT-B/16", "ResNet-50", "Side-by-Side"],
                    value="Side-by-Side" if len(models) == 2 else (list(models.keys())[0] if models else "ViT-B/16"),
                    label="Model Selector",
                )
                mask_sel = gr.Radio(
                    choices=["Original", "Test A: Background Masked", "Test B: YEL+Stem Masked"],
                    value="Original",
                    label="Controlled Masking Toggle",
                )
                btn = gr.Button("Analyze & Explain", variant="primary")
            with gr.Column(scale=1):
                out_masked = gr.Image(label="Model Input (after masking toggle)")
                out_cam = gr.Image(label="Grad-CAM Overlay")
                out_md = gr.Markdown(label="Prediction & Grounding Readout")

        btn.click(analyze, inputs=[inp_img, model_sel, mask_sel], outputs=[out_masked, out_cam, out_md])
        if sample_files:
            gr.Examples(examples=[[p] for p in sample_files], inputs=[inp_img], label="Preloaded NGB Samples")

    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--vit-ckpt", default="weights/vit_best.pt")
    parser.add_argument("--resnet-ckpt", default="weights/resnet_best.pt")
    parser.add_argument("--samples-dir", default="maize_poc/samples")
    args = parser.parse_args()

    demo = build_demo(args.config, args.vit_ckpt, args.resnet_ckpt, args.samples_dir)
    demo.launch()


if __name__ == "__main__":
    main()
