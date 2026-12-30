import base64
import json
import random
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
FUNFACT = [
    "Batik Indonesia diakui UNESCO pada 2 Oktober 2009.",
    "Setiap 2 Oktober diperingati sebagai Hari Batik Nasional.",
    "Canting adalah alat untuk melukis lilin panas pada batik tulis.",
    "Lilin batik, disebut malam, menutup kain agar tidak terkena warna.",
]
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


def fitur(model, x):
    """Vektor ciri gambar: keluaran base model + global average pooling."""
    pos = next(i for i, layer in enumerate(model.layers) if isinstance(layer, keras.Model))
    v = model.layers[pos + 1](model.layers[pos](x, training=False)).numpy()[0]
    return v / (np.linalg.norm(v) + 1e-8)


def daftar_foto(label):
    folder = MODEL_DIR / "contoh"
    return sorted(folder.glob(f"{label}_*.jpg")) or sorted(folder.glob(f"{label}.jpg"))


@st.cache_resource(show_spinner="Menyiapkan foto pembanding...")
def indeks_galeri(labels):
    model = load_model(MODELS["MobileNetV2"][0])
    preprocess = MODELS["MobileNetV2"][1]
    data = [(label, f) for label in labels for f in daftar_foto(label)]
    vektor = [fitur(model, prepare(Image.open(f).convert("RGB"), preprocess)) for _, f in data]
    return data, np.array(vektor)


def kawung(warna, opacity):
    """Pola kawung (empat kelopak) sebagai latar SVG."""
    kelopak = "".join(
        f"<ellipse cx='30' cy='15' rx='9' ry='14' transform='rotate({d} 30 30)'/>"
        for d in (45, 135, 225, 315))
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='60' height='60'>"
           f"<g fill='none' stroke='{warna}' stroke-width='1.6' opacity='{opacity}'>{kelopak}"
           f"<circle cx='30' cy='30' r='3'/><circle cx='0' cy='0' r='4'/><circle cx='60' cy='0' r='4'/>"
           f"<circle cx='0' cy='60' r='4'/><circle cx='60' cy='60' r='4'/></g></svg>")
    return f'url("data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}")'


st.markdown(f"""<style>
.stApp {{ background-image: {kawung('#8B4513', 0.07)}; }}
[data-testid="stSidebar"] {{ background-color: #3E2313; background-image: {kawung('#E0A84E', 0.16)};
    border-right: 5px solid #C8862B; }}
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {{ color: #F3C976; }}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {{ color: #FBF6EE; }}
[data-testid="stSidebar"] li {{ color: #FBF6EE; }}
[data-testid="stSidebar"] a {{ color: #F3C976; }}
[data-testid="stSidebar"] hr {{ border-color: #C8862B; }}
[data-testid="stMainBlockContainer"] {{ background: rgba(251,246,238,0.88); }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background: #FFFDF9; border-radius: 14px; }}
.hero {{ background: {kawung('#F3C976', 0.35)}, linear-gradient(120deg,#2E180C,#6E3614 55%,#A9661F);
    padding: 36px 34px; border-radius: 18px; border: 4px double #F3C976; color: #FBF6EE;
    text-align: center; box-shadow: 0 8px 22px rgba(62,35,19,.25); }}
.hero h1 {{ color: #FBF6EE; font-family: Georgia, serif; font-size: 2.8rem; margin: 0; padding: 0; }}
.pita {{ height: 26px; margin: 10px 0 18px; background: {kawung('#8B4513', 0.9)};
    background-size: 26px 26px; }}
</style>
<div class="hero"><h1>BatikLens AI</h1>
<div>Kenali motif batik Indonesia dan cerita di baliknya, dengan MobileNetV2 dan ResNet50</div></div>
<div class="pita"></div>""", unsafe_allow_html=True)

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
    st.divider()
    st.session_state.setdefault("funfact", random.choice(FUNFACT))
    st.markdown(f"**Tahukah kamu?**\n\n{st.session_state.funfact}")
    st.divider()
    st.markdown("""**Cara pakai**

1. Upload atau foto kain batik
2. Lihat hasil gabungan dua model
3. Bandingkan dengan batik serupa

**Tentang model**

- 20 motif batik
- MobileNetV2 + ResNet50
- Akurasi test gabungan 45,5%

[Kode di GitHub](https://github.com/dwityas-hue/batiklens-ai) · [Dataset](https://www.kaggle.com/datasets/dionisiusdh/indonesian-batik-motifs)""")

tab_kenali, tab_kuis, tab_galeri, tab_performa = st.tabs(
    ["Kenali Motif", "Kuis Tebak Batik", "Galeri Motif", "Performa Model"])

def soal_baru():
    label = random.choice([c for c in class_names if daftar_foto(c)])
    pilihan = random.sample([c for c in class_names if c != label], min(3, len(class_names) - 1)) + [label]
    random.shuffle(pilihan)
    st.session_state.soal = {"label": label, "foto": str(random.choice(daftar_foto(label))),
                             "pilihan": pilihan, "jawab": None}


def ulangi_kuis():
    st.session_state.benar = 0
    st.session_state.total = 0
    soal_baru()


def jawab(pilihan):
    soal = st.session_state.soal
    soal["jawab"] = pilihan
    st.session_state.total += 1
    st.session_state.benar += pilihan == soal["label"]


with tab_kuis:
    if not any(daftar_foto(c) for c in class_names):
        st.info("Foto kuis belum ada. Jalankan make_gallery.py dulu.")
    else:
        st.session_state.setdefault("benar", 0)
        st.session_state.setdefault("total", 0)
        if "soal" not in st.session_state:
            soal_baru()
        soal = st.session_state.soal
        st.metric("Skor kamu", f"{st.session_state.benar} / {st.session_state.total}")
        st.button("Ulangi Kuis", on_click=ulangi_kuis)
        kiri, kanan = st.columns([1, 2])
        kiri.image(soal["foto"], width="stretch")
        with kanan:
            st.markdown("**Motif apa ini?**")
            for pilihan in soal["pilihan"]:
                st.button(get_info(pilihan)[0], key=f"pilih_{pilihan}", on_click=jawab,
                          args=(pilihan,), disabled=soal["jawab"] is not None, width="stretch")
            if soal["jawab"] is not None:
                judul, daerah, teks = get_info(soal["label"])
                if soal["jawab"] == soal["label"]:
                    st.success(f"Benar! Ini {judul}.")
                else:
                    st.error(f"Belum tepat. Ini {judul}.")
                st.markdown(f"**Daerah:** {daerah}. {teks}")
                st.button("Soal berikutnya", type="primary", on_click=soal_baru)

with tab_galeri:
    kolom = st.columns(4)
    for i, label in enumerate(class_names):
        judul, daerah, teks = get_info(label)
        with kolom[i % 4].container(border=True):
            foto = sorted((MODEL_DIR / "contoh").glob(f"{label}_*.jpg"))
            if foto:
                st.image(str(foto[0]), width="stretch")
            st.markdown(f"**{judul}**")
            st.caption(f"{daerah}. {teks}")
            if len(foto) > 1:
                with st.expander(f"Lihat {len(foto) - 1} foto lain"):
                    for j, sel in enumerate(st.columns(2)):
                        for f in foto[1:][j::2]:
                            sel.image(str(f), width="stretch")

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
                prob = model(x, training=False).numpy()[0]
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

        data, vektor = indeks_galeri(tuple(class_names))
        if data:
            st.subheader("Batik serupa")
            st.caption("Foto di galeri yang cirinya paling mirip menurut MobileNetV2.")
            model, x = hasil["MobileNetV2"][:2]
            mirip = vektor @ fitur(model, x)
            for col, i in zip(st.columns(4), mirip.argsort()[::-1][:4]):
                label, f = data[i]
                col.image(str(f), width="stretch")
                col.caption(f"{get_info(label)[0]} (kemiripan {mirip[i]:.0%})")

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
