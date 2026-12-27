import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="LungScan AI", page_icon="🫁", layout="centered")

CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
IMG_SIZE = (128, 128)


@st.cache_resource
def load_models():
    cnn_model = tf.keras.models.load_model("cnn_paru.keras")
    mobilenet_model = tf.keras.models.load_model("mobilenet_paru.keras")
    return cnn_model, mobilenet_model


cnn_model, mobilenet_model = load_models()

st.title("🫁 LungScan AI")
st.write(
    "Klasifikasi penyakit paru dari citra X-ray dada menggunakan perbandingan **CNN** dan **MobileNetV2**."
)
st.caption("⚠️ Proyek ini dibuat untuk pembelajaran, bukan alat diagnosis medis.")

model_choice = st.radio(
    "Pilih model untuk prediksi:",
    ("MobileNetV2", "CNN"),
    horizontal=True,
)

uploaded_file = st.file_uploader(
    "Unggah gambar X-Ray dada (PNG / JPG / JPEG)", type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar X-Ray yang diunggah", use_container_width=True)

    img_resized = image.resize(IMG_SIZE)
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    model = mobilenet_model if model_choice == "MobileNetV2" else cnn_model

    if st.button("Prediksi Sekarang", type="primary"):
        with st.spinner("Menganalisis gambar..."):
            preds = model.predict(img_batch)[0]
            pred_idx = int(np.argmax(preds))
            pred_label = CLASSES[pred_idx]
            confidence = float(preds[pred_idx]) * 100

        st.success(f"**Hasil Prediksi ({model_choice}):** {pred_label} ({confidence:.2f}%)")

        st.subheader("Probabilitas Tiap Kelas")
        for label, prob in zip(CLASSES, preds):
            st.write(f"**{label}**: {prob * 100:.2f}%")
            st.progress(float(prob))