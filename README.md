# BatikLens AI: Indonesian Batik Motif Recognition Across Regions Using MobileNetV2 and ResNet50

## Deskripsi Proyek
Batik Indonesia diakui UNESCO sebagai warisan budaya, tetapi tidak semua orang mengenali motif dan asalnya.
BatikLens AI mengenali motif batik dari foto, lalu menampilkan informasi daerah asal dan ceritanya.
Tujuan lainnya adalah membandingkan model ringan (MobileNetV2) dengan model yang lebih besar (ResNet50).

## Dataset
[Indonesian Batik Motifs](https://www.kaggle.com/datasets/dionisiusdh/indonesian-batik-motifs) (Kaggle, CC0),
983 gambar dalam 20 kelas. Data dibagi 70/15/15 (stratified), lalu **hanya data train** yang diaugmentasi
8 kali (rotasi, zoom, geser, kecerahan, kontras).

## Instalasi dan Menjalankan Aplikasi
```bash
git clone https://github.com/dwityas-hue/batiklens-ai.git
cd batiklens-ai
pip install -r requirements.txt
streamlit run app.py
```

## Deskripsi Model
Keduanya memakai transfer learning dari bobot ImageNet: base model, Global Average Pooling, Dropout 0,3,
lalu Dense softmax. Training dua tahap: melatih lapisan klasifikasi (lr 1e-3), lalu fine-tuning
30 lapisan terakhir (lr 1e-5).

| | MobileNetV2 | ResNet50 |
|---|---|---|
| Ciri | Ringan, depthwise separable convolution | Lebih dalam, residual connection |

## Hasil dan Analisis
_Belum diisi: menunggu hasil training._

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| MobileNetV2 | - | - | - | - |
| ResNet50 | - | - | - | - |

## Demo Langsung
_Belum di-deploy._
