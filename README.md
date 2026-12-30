# BatikLens AI: Indonesian Batik Motif Recognition Across Regions Using MobileNetV2 and ResNet50

## Deskripsi Proyek
Batik Indonesia diakui UNESCO sebagai warisan budaya, tetapi tidak semua orang mengenali motif dan asalnya.
BatikLens AI mengenali motif batik dari foto, lalu menampilkan informasi daerah asal dan ceritanya.
Tujuan lainnya adalah membandingkan model ringan (MobileNetV2) dengan model yang lebih besar (ResNet50).

## Demo Langsung
**https://batiklens-ai-upml.streamlit.app**

## Fitur Aplikasi
- **Kenali Motif:** upload atau foto dari kamera, hasil ensemble dengan 3 tebakan teratas, hasil tiap model,
  info daerah asal, dan batas keyakinan yang bisa diatur.
- **Grad-CAM:** menampilkan bagian gambar yang paling memengaruhi prediksi.
- **Batik Serupa:** mencari 4 foto galeri yang paling mirip (cosine similarity fitur MobileNetV2).
- **Kuis Tebak Batik:** menebak motif dari foto, dengan skor.
- **Galeri Motif** dan **Performa Model.**

## Dataset
[Indonesian Batik Motifs](https://www.kaggle.com/datasets/dionisiusdh/indonesian-batik-motifs) (Kaggle, CC0),
983 gambar dalam 20 kelas. Data dibagi 70/15/15 (stratified), lalu **hanya data train** yang diaugmentasi
8 kali (rotasi, zoom, geser, kecerahan, kontras). Hasilnya 5.328 gambar train, total sekitar 5.614 gambar
dengan validation dan test. Augmentasi dipakai karena jumlah gambar asli di bawah 5.000.

## Instalasi dan Menjalankan Aplikasi
Memakai Python 3.12.
```bash
git clone https://github.com/dwityas-hue/batiklens-ai.git
cd batiklens-ai
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Untuk menjalankan notebook training: `pip install -r requirements-training.txt`.

## Deskripsi Model
Keduanya memakai transfer learning dari bobot ImageNet: base model, Global Average Pooling, Dropout 0,3,
lalu Dense softmax. Training dua tahap: melatih lapisan klasifikasi (lr 1e-3), lalu fine-tuning
30 lapisan terakhir (lr 1e-5).

| | MobileNetV2 | ResNet50 |
|---|---|---|
| Ciri | Ringan, depthwise separable convolution | Lebih dalam, residual connection |

## Hasil dan Analisis
### Hasil training awal
Evaluasi pada 143 gambar test asli (tanpa augmentasi). Precision, recall, dan F1 adalah rata-rata macro.

| Model | Accuracy | Precision | Recall | F1-score | Parameter | Ukuran | Inferensi (CPU) | Training (CPU) |
|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | 37,8% | 43,1% | 37,6% | 38,3% | 2,3 juta | 9,7 MB | 30 ms | 32 menit |
| ResNet50 | **43,4%** | **44,6%** | **43,0%** | **43,0%** | 23,6 juta | 95,2 MB | 79 ms | 75 menit |

![Perbandingan metrik](models/perbandingan_metrik.png)

### Perbandingan model
- ResNet50 unggul 5,6 poin akurasi (62 vs 54 gambar benar). Karena data test kecil, selisih ini belum tentu konsisten.
- MobileNetV2 sekitar 10 kali lebih kecil dan 2,6 kali lebih cepat, sehingga lebih cocok untuk perangkat ringan.
- Keduanya jauh di atas tebakan acak (5% untuk 20 kelas), tetapi belum cukup andal untuk pemakaian nyata.

### Overfitting
Akurasi train mendekati 99-100%, sedangkan validation hanya sekitar 42-50%, dan validation loss terus naik.
Model menghafal data train. Kemungkinan penyebabnya:
- Gambar asli per kelas sedikit (sekitar 50). Augmentasi menambah variasi, tetapi bukan informasi baru.
- Sebagian foto berupa pakaian, sehingga latar dan bentuk baju bisa ikut dipelajari.
- Beberapa kelas mirip secara visual atau lebih didasarkan pada daerah/teknik daripada satu pola yang khas.

Fine-tuning tidak memperbaiki hasil: validation loss justru naik, terutama pada ResNet50 (sekitar 2,0 menjadi 2,7 ke atas).

### Analisis confusion matrix
- Kelas yang relatif mudah: celup (ResNet50 benar 6 dari 8) dan cendrawasih (5 dari 8).
- Sering tertukar: sidoluhur dengan sidomukti; pada MobileNetV2, sidomukti sering diprediksi sogan.

| MobileNetV2 | ResNet50 |
|---|---|
| ![](models/confusion_mobilenetv2.png) | ![](models/confusion_resnet50.png) |
| ![](models/kurva_mobilenetv2.png) | ![](models/kurva_resnet50.png) |

### Saran pengembangan
Menambah foto asli, memotong gambar agar fokus pada kain, regularisasi lebih kuat, dan ensemble kedua model.

## Peningkatan Akurasi: Tuning Hyperparameter dan Ensemble
Notebook `notebooks/BatikLens_Tuning.ipynb` mencoba 12 kombinasi dropout, L2, dan label smoothing per model
pada fitur base model yang dibekukan. Pemilihan **hanya berdasarkan akurasi validation**.

| Model | Val accuracy | Test accuracy | F1-score | Hyperparameter | Dipakai di aplikasi |
|---|---|---|---|---|---|
| MobileNetV2 (awal) | 43,7% | 37,8% | 38,3% | - | Tidak |
| MobileNetV2 (tuning) | 46,5% | 42,0% | 41,3% | dropout 0,6; L2 0,0001 | **Ya** |
| ResNet50 (awal) | 48,6% | 43,4% | 43,0% | - | **Ya** |
| ResNet50 (tuning) | 46,5% | 46,9% | 46,2% | dropout 0,3; L2 0,01 | Tidak |
| Ensemble (ResNet50 0,4 + MobileNetV2 0,6) | 49,3% | 45,5% | 45,3% | - | **Ya** |

![Perbandingan tuning](models/perbandingan_tuning.png)

- Tuning menaikkan akurasi test MobileNetV2 dari 37,8% ke 42,0% (54 menjadi 60 dari 143 gambar).
- ResNet50 hasil tuning lebih tinggi di test (46,9%) tetapi lebih rendah di validation, sehingga **tidak dipakai**.
  Memilih model berdasarkan data test akan membuat hasil evaluasi tidak jujur.
- Ensemble (45,5%) lebih tinggi daripada kedua model yang membentuknya (42,0% dan 43,4%).
- Data validation dan test kecil (sekitar 143 gambar), jadi selisih beberapa persen belum tentu konsisten.

Kurva training dan confusion matrix di atas berasal dari model hasil training awal.

