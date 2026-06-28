"""Surface-Defect Detection — Streamlit app.

Upload (or pick) a steel-surface image and get the predicted defect type,
class confidences, and a Grad-CAM heatmap showing where the model is looking.

Run: streamlit run app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import plotly.express as px
import streamlit as st
from PIL import Image

from model_utils import GradCAM, load_model, overlay_cam, predict  # noqa: E402

st.set_page_config(page_title="Surface Defect Detection", page_icon="🔍", layout="wide")

SAMPLES = ROOT / "samples"
PRETTY = {
    "crazing": "Crazing", "inclusion": "Inclusion", "patches": "Patches",
    "pitted_surface": "Pitted surface", "rolled-in_scale": "Rolled-in scale",
    "scratches": "Scratches",
}


@st.cache_resource
def get_model():
    model, classes, tf = load_model()
    return model, classes, tf, GradCAM(model)


model, classes, tf, cam = get_model()

# ----------------------------------------------------------------- sidebar
st.sidebar.header("🖼️ Input image")
mode = st.sidebar.radio("Source", ["Use a sample", "Upload my own"])
image = None
if mode == "Use a sample":
    choice = st.sidebar.selectbox("Defect sample", classes, format_func=lambda c: PRETTY.get(c, c))
    p = SAMPLES / f"{choice}.jpg"
    if p.exists():
        image = Image.open(p).convert("RGB")
else:
    up = st.sidebar.file_uploader("Upload a steel-surface image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        image = Image.open(up).convert("RGB")

# ----------------------------------------------------------------- header
st.title("🔍 Steel Surface Defect Detection")
st.caption(
    "Classifies a steel-surface image into one of six defect types and shows a "
    "**Grad-CAM** heatmap of where the defect is. ResNet18 transfer learning on the "
    "NEU surface-defect dataset (98% validation accuracy)."
)

if image is None:
    st.info("⬅️ Pick a sample or upload an image to start.")
    st.stop()

probs = predict(model, classes, tf, image)
top, conf = next(iter(probs.items()))

# Grad-CAM for the predicted class
x = tf(image).unsqueeze(0)
heat, _ = cam(x, class_idx=classes.index(top))
overlay = overlay_cam(image, heat)

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Input")
    st.image(image, width="stretch")
with col2:
    st.subheader("Grad-CAM")
    st.image(overlay, width="stretch", caption="Red = most influential region")
with col3:
    st.subheader("Prediction")
    st.metric("Defect type", PRETTY.get(top, top), f"{conf:.1%} confidence")
    fig = px.bar(
        x=[probs[c] for c in classes], y=[PRETTY.get(c, c) for c in classes],
        orientation="h", labels={"x": "probability", "y": ""},
    )
    fig.update_layout(height=300, margin=dict(t=10, l=10, r=10, b=10),
                      yaxis={"categoryorder": "total ascending"})
    fig.update_traces(marker_color="#1f77b4")
    st.plotly_chart(fig, width="stretch")

with st.expander("ℹ️ About this project"):
    st.markdown(
        """
- **Task:** classify steel-strip surface defects — *crazing, inclusion, patches,
  pitted surface, rolled-in scale, scratches*.
- **Data:** [NEU surface-defect dataset](https://figshare.com/articles/dataset/NEU-CLS/28903550) (1,800 images, 6 classes).
- **Model:** ResNet18 pretrained on ImageNet, fine-tuned head (transfer learning) — **98% validation accuracy**.
- **Explainability:** Grad-CAM highlights the pixels driving the prediction.

Built by **Oussama Elayeb**.
        """
    )
