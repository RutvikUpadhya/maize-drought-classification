"""Grad-CAM for ViT-B/16 and ResNet-50 + quantitative Attribution Energy metric."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.models.factory import get_gradcam_target_layer


def vit_reshape_transform(tensor: torch.Tensor, height: int = 14, width: int = 14) -> torch.Tensor:
    """Strip [CLS] token and reshape ViT-B/16 tokens (B, 197, C) -> (B, C, 14, 14)."""
    # tensor[:, 1:, :] drops [CLS] token
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    # Channel-first layout (B, C, H, W) expected by pytorch-grad-cam
    return result.transpose(2, 3).transpose(1, 2).contiguous()


def build_cam(
    model: nn.Module,
    arch: str,
    method: str = "gradcam",
) -> GradCAM:
    """Construct a pytorch-grad-cam extractor for ViT-B/16 or ResNet-50."""
    target_layer = get_gradcam_target_layer(model, arch)
    reshape_fn = vit_reshape_transform if arch.lower() == "vit" else None
    cam_cls = GradCAMPlusPlus if method.lower() == "gradcamplusplus" else GradCAM
    return cam_cls(
        model=model,
        target_layers=[target_layer],
        reshape_transform=reshape_fn,
    )


def compute_cam_map(
    cam_extractor: GradCAM,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM heatmap for a single (1, 3, H, W) tensor."""
    if input_tensor.ndim == 3:
        input_tensor = input_tensor.unsqueeze(0)
    targets = [ClassifierOutputTarget(int(target_class))] if target_class is not None else None
    grayscale_cam = cam_extractor(input_tensor=input_tensor, targets=targets)[0]
    grayscale_cam = np.clip(grayscale_cam, 0.0, 1.0).astype(np.float32)
    return grayscale_cam


def compute_attribution_energy(
    heatmap: np.ndarray,
    binary_mask: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Fraction of total Grad-CAM attribution energy falling inside `binary_mask`.

    Formula (Plannning.pdf p.5):
        E(mask) = sum(heatmap * mask) / (sum(heatmap) + eps)
    """
    h = np.clip(heatmap.astype(np.float32), 0.0, None)
    m = (binary_mask > 0.5).astype(np.float32)
    if m.shape != h.shape:
        m = cv2.resize(m, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_NEAREST)
    denom = float(h.sum()) + eps
    return float((h * m).sum() / denom)


def overlay_cam_on_rgb(
    rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend Grad-CAM heatmap onto an RGB uint8 [0, 255] image."""
    rgb_float = np.clip(rgb_uint8.astype(np.float32) / 255.0, 0.0, 1.0)
    if heatmap.shape != rgb_float.shape[:2]:
        heatmap = cv2.resize(heatmap, (rgb_float.shape[1], rgb_float.shape[0]), interpolation=cv2.INTER_LINEAR)
    overlay = show_cam_on_image(rgb_float, heatmap, use_rgb=True, image_weight=1.0 - alpha)
    return overlay


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to RGB uint8 (H, W, 3)."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.array(std, dtype=np.float32) + np.array(mean, dtype=np.float32)
    return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
