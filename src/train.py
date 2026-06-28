"""Train a transfer-learning classifier for NEU steel surface defects.

ResNet18 pretrained on ImageNet, backbone frozen, new 6-class head. Trains
quickly on CPU. Saves the model, training curves, confusion matrix and metrics.

Run: python src/train.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "organized"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

IMG_SIZE = 224
BATCH = 32
EPOCHS = 6
LR = 1e-3
SEED = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

torch.manual_seed(SEED)
np.random.seed(SEED)


def make_loaders():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_ds = datasets.ImageFolder(DATA / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA / "val", transform=eval_tf)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)
    return train_ds, train_dl, val_dl


def build_model(n_classes: int) -> nn.Module:
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, n_classes)  # trainable head
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        out = model(x.to(device))
        preds.extend(out.argmax(1).cpu().tolist())
        targets.extend(y.tolist())
    return np.array(targets), np.array(preds)


def main() -> None:
    device = torch.device("cpu")
    train_ds, train_dl, val_dl = make_loaders()
    classes = train_ds.classes
    print("classes:", classes)

    model = build_model(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LR)

    history = {"train_loss": [], "val_acc": []}
    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_dl.dataset)

        y_true, y_pred = evaluate(model, val_dl, device)
        val_acc = float((y_true == y_pred).mean())
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        print(f"epoch {epoch}/{EPOCHS}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "arch": "resnet18", "img_size": IMG_SIZE,
                        "mean": MEAN, "std": STD}, MODELS / "model.pt")

    print(f"\nBest val accuracy: {best_acc:.4f}")

    # final evaluation with the best model
    ckpt = torch.load(MODELS / "model.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    y_true, y_pred = evaluate(model, val_dl, device)
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    (REPORTS / "metrics.json").write_text(json.dumps(
        {"val_accuracy": float((y_true == y_pred).mean()), "report": report,
         "confusion_matrix": cm.tolist(), "classes": classes}, indent=2))

    # training curve
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(range(1, EPOCHS + 1), history["train_loss"], "o-", color="#1f77b4", label="train loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(range(1, EPOCHS + 1), history["val_acc"], "s-", color="#2ca02c", label="val acc")
    ax2.set_ylabel("val accuracy", color="#2ca02c"); ax2.set_ylim(0, 1.02)
    ax1.set_title("Training"); fig.tight_layout()
    fig.savefig(REPORTS / "training_curve.png", dpi=120); plt.close(fig)

    # confusion matrix
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title(f"Confusion matrix (val acc {best_acc:.1%})")
    plt.tight_layout(); plt.savefig(REPORTS / "confusion_matrix.png", dpi=120); plt.close()

    print(f"Saved model -> {MODELS/'model.pt'}")
    print(f"Saved figures + metrics -> {REPORTS}")


if __name__ == "__main__":
    main()
