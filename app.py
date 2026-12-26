import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

from motif_info import get_info

MODEL_DIR = Path(__file__).parent / "models"
MODELS = {
    "MobileNetV2": ("mobilenetv2.keras", keras.applications.mobilenet_v2.preprocess_input),
    "ResNet50": ("resnet50.keras", keras.applications.resnet50.preprocess_input),
}
st.set_page_config(page_title="BatikLens AI", page_icon="🪡", layout="wide")


@st.cache_resource
def load_model(filename):
    model = keras.models.load_model(MODEL_DIR / filename, compile=False)
    model.predict(np.zeros((1, 224, 224, 3), dtype="float32"), verbose=0)  # pemanasan
    return model


def prepare(img, preprocess):
    arr = np.array(img.resize((224, 224)), dtype="float32")[None]
    return preprocess(arr)


def grad_cam(model, x, class_idx):
    """Peta panas area gambar yang paling memengaruhi prediksi."""
    pos = next(i for i, layer in enumerate(model.layers) if isinstance(layer, keras.Model))
    with tf.GradientTape() as tape:
        conv = model.layers[pos](x, training=False)
        tape.watch(conv)
        out = conv
        for layer in model.layers[pos + 1:]:
            out = layer(out, training=False)
        score = out[:, class_idx]
    weights = tf.reduce_mean(tape.gradient(score, conv), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    return (cam / (tf.reduce_max(cam) + 1e-8)).numpy()


def overlay(img, cam):
    heat = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    color = matplotlib.colormaps["jet"](np.array(heat) / 255.0)[..., :3]
    return Image.blend(img, Image.fromarray(np.uint8(color * 255)), 0.4)


st.markdown("""
<div style="background:linear-gradient(120deg,#3E2313,#8B4513 60%,#C8862B);padding:30px 34px;
            border-radius:18px;color:#FBF6EE;margin-bottom:18px">
  <div style="font-size:2.4rem;font-weight:800">BatikLens AI</div>
  <div>Kenali motif batik Indonesia dan cerita di baliknya, dengan MobileNetV2 dan ResNet50</div>
</div>""", unsafe_allow_html=True)

files = [f for f, _ in MODELS.values()] + ["class_names.json"]
if not all((MODEL_DIR / f).exists() for f in files):
    st.error("File model belum lengkap di folder models/.")
    st.stop()
class_names = json.loads((MODEL_DIR / "class_names.json").read_text())
ens_file = MODEL_DIR / "ensemble.json"
w_resnet = json.loads(ens_file.read_text())["bobot_resnet50"] if ens_file.exists() else 0.5

with st.sidebar:
    st.header("Pengaturan")
    batas = st.slider("Batas keyakinan minimum", 0.0, 1.0, 0.5, 0.05)
    show_cam = st.checkbox("Tampilkan Grad-CAM", value=True)

tab_kenali, tab_galeri, tab_performa = st.tabs(["Kenali Motif", "Galeri Motif", "Performa Model"])

with tab_galeri:
    kolom = st.columns(4)
    for i, label in enumerate(class_names):
        judul, daerah, teks = get_info(label)
        with kolom[i % 4].container(border=True):
            contoh = MODEL_DIR / "contoh" / f"{label}.jpg"
            if contoh.exists():
                st.image(str(contoh))
            st.markdown(f"**{judul}**")
            st.caption(f"{daerah}. {teks}")

with tab_performa:
    st.write("Hasil pada data test (gambar asli yang tidak dipakai untuk training).")
    for csv in ["perbandingan_tuning.csv", "perbandingan_model.csv"]:
        if (MODEL_DIR / csv).exists():
            st.dataframe(pd.read_csv(MODEL_DIR / csv), hide_index=True)
    for png in ["perbandingan_tuning.png", "kurva_mobilenetv2.png", "kurva_resnet50.png",
                "confusion_mobilenetv2.png", "confusion_resnet50.png"]:
        if (MODEL_DIR / png).exists():
            st.image(str(MODEL_DIR / png))

with tab_kenali:
    sumber = st.radio("Sumber gambar", ["Upload", "Kamera"], horizontal=True)
    if sumber == "Upload":
        berkas = st.file_uploader("Upload foto batik", type=["jpg", "jpeg", "png"])
    else:
        berkas = st.camera_input("Ambil foto batik")

    if berkas is None:
        st.info("Upload atau foto kain batik untuk mulai.")
    else:
        img = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
        img.thumbnail((600, 600))

        hasil = {}
        with st.spinner("Menganalisis motif..."):
            for nama, (filename, preprocess) in MODELS.items():
                model = load_model(filename)
                x = prepare(img, preprocess)
                mulai = time.perf_counter()
                prob = model.predict(x, verbose=0)[0]
                hasil[nama] = (model, x, prob, (time.perf_counter() - mulai) * 1000)

        gabung = w_resnet * hasil["ResNet50"][2] + (1 - w_resnet) * hasil["MobileNetV2"][2]
        top = gabung.argsort()[::-1][:3]
        judul, daerah, teks = get_info(class_names[top[0]])

        kiri, kanan = st.columns([1, 2])
        kiri.image(img, width="stretch")
        with kanan.container(border=True):
            st.caption("Hasil gabungan (ensemble)")
            st.markdown(f"## {judul}")
            st.markdown(f"**Daerah:** {daerah}  \n{teks}")
            if gabung[top[0]] < batas:
                st.warning("Model kurang yakin. Pertimbangkan juga tebakan lain di bawah.")
            for i in top:
                st.progress(float(gabung[i]), text=f"{get_info(class_names[i])[0]}: {gabung[i]:.1%}")

        st.subheader("Perbandingan model")
        for col, (nama, (model, x, prob, ms)) in zip(st.columns(2), hasil.items()):
            with col.container(border=True):
                k = int(prob.argmax())
                st.metric(nama, get_info(class_names[k])[0], f"{prob[k]:.1%} yakin", delta_color="off")
                st.caption(f"Waktu prediksi: {ms:.0f} ms")
                if show_cam:
                    st.image(overlay(img, grad_cam(model, x, k)), width="stretch",
                             caption="Grad-CAM: warna merah paling berpengaruh")

st.caption("Prediksi bisa keliru. Gunakan sebagai referensi, bukan penentuan keaslian atau asal batik.")
