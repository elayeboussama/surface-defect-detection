# 🔍 Steel Surface Defect Detection (Computer Vision)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/val_accuracy-98%25-success)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Automatically classify **steel-strip surface defects** from images, and show **where** the defect is with a Grad-CAM heatmap. A complete computer-vision project: data → transfer learning → explainability → a deployed app.

> **Result:** ResNet18 transfer learning reaches **98% validation accuracy** across 6 defect types.

---

## 🎯 Problem

In steel manufacturing, surface defects (cracks, scratches, scale…) must be caught during quality inspection. This project trains an image classifier to recognise **six defect types** and explains its decisions with **Grad-CAM**, so an inspector can see exactly which region triggered each call.

## 📊 Dataset

[NEU surface-defect dataset (NEU-CLS)](https://figshare.com/articles/dataset/NEU-CLS/28903550) — **1,800** grayscale 200×200 images, **6 balanced classes** (300 each):

`crazing` · `inclusion` · `patches` · `pitted_surface` · `rolled-in_scale` · `scratches`

Re-split into a stratified **80/20** train/val (1,440 / 360).

## 🔬 Approach

1. **Transfer learning** — ResNet18 pretrained on ImageNet, backbone frozen, a new 6-class head trained on the defect images (fast, even on CPU).
2. **Augmentation** — random flips/rotations for robustness.
3. **Evaluation** — accuracy, per-class precision/recall/F1, confusion matrix on the held-out set.
4. **Explainability** — **Grad-CAM** heatmaps over the last conv layer.

## 🏆 Results

**98% validation accuracy.** Per-class F1: crazing 0.98 · inclusion 0.97 · patches 0.98 · pitted surface 0.99 · rolled-in scale 0.98 · scratches 0.98.

| Training | Confusion matrix |
| --- | --- |
| ![training](reports/training_curve.png) | ![cm](reports/confusion_matrix.png) |

### Grad-CAM — where the model looks

![gradcam](reports/gradcam_samples.png)

## 🚀 The app

Upload (or pick) a steel-surface image → predicted defect type, class confidences, and a Grad-CAM overlay.

```bash
streamlit run app.py
```

## 🗂️ Project structure

```
surface-defect-detection/
├── app.py                  # Streamlit app (predict + Grad-CAM)
├── src/
│   ├── download_data.py    # fetch NEU-CLS from Figshare
│   ├── prepare_data.py     # stratified 80/20 split into class folders
│   ├── train.py            # ResNet18 transfer learning + evaluation
│   ├── model_utils.py      # load model, inference, Grad-CAM
│   └── gradcam_samples.py  # Grad-CAM grid for the README
├── models/model.pt         # trained model
├── samples/                # one example image per class (for the app)
├── reports/                # figures + metrics
├── requirements.txt
└── README.md
```

## ⚙️ Run it yourself

```bash
git clone https://github.com/elayeboussama/surface-defect-detection.git
cd surface-defect-detection
pip install -r requirements.txt

# the trained model + samples are included — just run the app:
streamlit run app.py

# to reproduce training from scratch:
python src/download_data.py
python src/prepare_data.py
python src/train.py
```

## 🧰 Tech stack

Python · PyTorch · torchvision · Grad-CAM · scikit-learn · Streamlit · Plotly · Pillow

## 👤 Author

**Oussama Elayeb** — [@elayeboussama](https://github.com/elayeboussama)

## 📄 License

MIT — see [LICENSE](LICENSE). Dataset: NEU surface-defect database (Northeastern University).
