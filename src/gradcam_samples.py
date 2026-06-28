"""Generate a grid of Grad-CAM sample predictions for the README.

Run: python src/gradcam_samples.py  ->  reports/gradcam_samples.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from model_utils import GradCAM, load_model, overlay_cam, predict

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "data" / "organized" / "val"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def main() -> None:
    model, classes, tf = load_model()
    cam = GradCAM(model)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, cls in zip(axes.ravel(), classes):
        img_path = next(iter(sorted((VAL / cls).glob("*.jpg"))))
        image = Image.open(img_path).convert("RGB")
        probs = predict(model, classes, tf, image)
        pred, conf = next(iter(probs.items()))
        x = tf(image).unsqueeze(0)
        heat, idx = cam(x, class_idx=classes.index(pred))
        ax.imshow(overlay_cam(image, heat))
        ok = "✓" if pred == cls else "✗"
        ax.set_title(f"true: {cls}\npred: {pred} ({conf:.0%}) {ok}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Grad-CAM — where the model sees the defect", fontsize=14)
    fig.tight_layout()
    fig.savefig(REPORTS / "gradcam_samples.png", dpi=120, bbox_inches="tight")
    print("Saved", REPORTS / "gradcam_samples.png")


if __name__ == "__main__":
    main()
