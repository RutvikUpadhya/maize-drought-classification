"""Load ImageNet-pretrained ViT-B/16 or ResNet-50 with a 2-class linear head."""

from __future__ import annotations

from typing import Dict

import timm
import torch
import torch.nn as nn


def build_model(
    arch: str,
    cfg: Dict,
    pretrained: bool | None = None,
) -> nn.Module:
    """Create a classification model matching configs/default.yaml.

    Args:
        arch: "vit" or "resnet".
        cfg: Full config dict.
        pretrained: Optional override for ImageNet pretrained weights.
    """
    arch_key = arch.lower()
    if arch_key not in cfg["models"]:
        raise ValueError(f"Unknown model arch '{arch}'. Available: {list(cfg['models'])}")

    mcfg = cfg["models"][arch_key]
    num_classes = int(cfg["project"].get("num_classes", 2))
    use_pretrained = bool(mcfg.get("pretrained", True)) if pretrained is None else bool(pretrained)
    drop_rate = float(mcfg.get("drop_rate", 0.0))

    model = timm.create_model(
        mcfg["timm_name"],
        pretrained=use_pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    return model


def load_checkpoint(
    arch: str,
    ckpt_path: str,
    cfg: Dict,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Rebuild architecture and load saved best.pt state dict."""
    model = build_model(arch, cfg, pretrained=False)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the canonical Grad-CAM target layer from Plannning.pdf Section 4."""
    arch_key = arch.lower()
    if arch_key == "vit":
        return model.blocks[-1].norm1
    if arch_key == "resnet":
        return model.layer4[-1]
    raise ValueError(f"Unsupported arch for Grad-CAM: {arch}")
