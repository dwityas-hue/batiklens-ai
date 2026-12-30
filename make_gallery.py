"""Membuat foto galeri (maks. 8 per motif) dari dataset. Jalankan sekali."""
from pathlib import Path

import kagglehub
from PIL import Image, ImageOps

PER_MOTIF = 8
sumber = Path(kagglehub.dataset_download("dionisiusdh/indonesian-batik-motifs"))
tujuan = Path(__file__).parent / "models" / "contoh"
tujuan.mkdir(parents=True, exist_ok=True)

folder = {}
for p in sorted(sumber.rglob("*")):
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        folder.setdefault(p.parent.name, []).append(p)

for label, daftar in folder.items():
    nomor = 1
    for p in daftar:
        if nomor > PER_MOTIF:
            break
        try:
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception:
            continue
        ImageOps.fit(img, (300, 300)).save(tujuan / f"{label}_{nomor}.jpg", quality=85)
        nomor += 1
    print(label, nomor - 1, "foto")
