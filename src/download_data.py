"""Download and extract the NEU-CLS steel surface-defect dataset from Figshare.

6 classes (crazing, inclusion, patches, pitted_surface, rolled-in_scale,
scratches), 1,800 grayscale 200x200 images.

Run: python src/download_data.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import requests

URL = "https://ndownloader.figshare.com/files/54094775"  # NEU-CLS.zip (Figshare)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ZIP_PATH = DATA_DIR / "NEU-CLS.zip"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if not ZIP_PATH.exists():
        print("Downloading NEU-CLS from Figshare ...")
        resp = requests.get(URL, timeout=180)
        resp.raise_for_status()
        ZIP_PATH.write_bytes(resp.content)
        print(f"Downloaded {len(resp.content) / 1e6:.1f} MB")
    if not (DATA_DIR / "train").exists():
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(DATA_DIR)
        print("Extracted.")
    print("Done ->", DATA_DIR)


if __name__ == "__main__":
    main()
