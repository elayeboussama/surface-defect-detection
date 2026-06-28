"""Model loading, inference, and Grad-CAM — shared by the app and scripts."""
from __future__ import annotations

from pathlib import Path

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.pt"


def load_model(path: Path = MODEL_PATH, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device)
    classes = ckpt["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    tf = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return model, classes, tf


def predict(model, classes, tf, image: Image.Image, device: str = "cpu"):
    x = tf(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0].cpu().numpy()
    order = probs.argsort()[::-1]
    return {classes[i]: float(probs[i]) for i in order}


class GradCAM:
    """Grad-CAM for a ResNet (target layer = last block of layer4)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        self.activations = None
        self.gradients = None
        layer = target_layer if target_layer is not None else model.layer4[-1]
        layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inp, out):
        self.activations = out
        if out.requires_grad:  # skip during no_grad inference passes
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.zero_grad()
        x = x.clone().requires_grad_(True)  # force backward to reach the conv features
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1).item())
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1))[0]
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), class_idx


def overlay_cam(image: Image.Image, cam: np.ndarray, alpha: float = 0.5) -> Image.Image:
    base = image.convert("RGB")
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    cam_arr = np.asarray(cam_img) / 255.0
    heat = (cm.jet(cam_arr)[..., :3] * 255).astype(np.uint8)
    blend = (alpha * heat + (1 - alpha) * np.asarray(base)).astype(np.uint8)
    return Image.fromarray(blend)
