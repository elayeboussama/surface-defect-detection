"""Organize the NEU-CLS images into ImageFolder-style class subfolders.

Pools all images (from both raw folders), derives the class from each filename
prefix, and makes a fresh stratified 80/20 train/val split into
data/organized/{train,val}/<class>/. Also saves one sample image per class to
samples/ for the app.

Run: python src/prepare_data.py
"""
from __future__ import annotations

import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data"
OUT = RAW / "organized"
SAMPLES = ROOT / "samples"
SEED = 42
VAL_FRACTION = 0.20

SOURCE_DIRS = [
    RAW / "train" / "train" / "images",
    RAW / "valid" / "valid" / "images",
]

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def class_of(stem: str) -> str:
    """`pitted_surface_42` -> `pitted_surface` (strip trailing _<index>)."""
    return stem.rsplit("_", 1)[0]


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)

    by_class: dict[str, list[Path]] = defaultdict(list)
    for src in SOURCE_DIRS:
        for img in src.glob("*.jpg"):
            by_class[class_of(img.stem)].append(img)

    rng = random.Random(SEED)
    counts: Counter = Counter()
    for cls, imgs in by_class.items():
        imgs = sorted(imgs)
        rng.shuffle(imgs)
        n_val = round(len(imgs) * VAL_FRACTION)
        for split, group in (("val", imgs[:n_val]), ("train", imgs[n_val:])):
            dest = OUT / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for img in group:
                shutil.copy(img, dest / img.name)
                counts[(split, cls)] += 1

    SAMPLES.mkdir(exist_ok=True)
    for cls in CLASSES:
        first = next(iter(sorted((OUT / "val" / cls).glob("*.jpg"))), None)
        if first:
            shutil.copy(first, SAMPLES / f"{cls}.jpg")

    print("Images per split/class:")
    for split in ("train", "val"):
        row = {cls: counts[(split, cls)] for cls in CLASSES}
        print(f"  {split:5} total={sum(row.values()):4}  {row}")
    print(f"Saved {len(list(SAMPLES.glob('*.jpg')))} sample images -> {SAMPLES}")


if __name__ == "__main__":
    main()
