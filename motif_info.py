"""Informasi singkat tiap motif. CEK ULANG dengan sumber tepercaya sebelum dikumpulkan."""

UMUM = "Tidak spesifik daerah"

# kata kunci pada nama folder -> (daerah, deskripsi)
INFO = {
    "bali": ("Bali", "Batik bergaya Bali, sering memuat unsur flora, fauna, dan budaya Bali."),
    "betawi": ("Jakarta (Betawi)", "Mengangkat ikon budaya Betawi seperti ondel-ondel."),
    "celup": (UMUM, "Teknik ikat celup: kain diikat lalu dicelup sehingga membentuk pola warna."),
    "cendrawasih": ("Papua", "Terinspirasi burung cendrawasih."),
    "ceplok": ("Jawa (Yogyakarta/Surakarta)", "Pola geometris berulang, misalnya bentuk bunga atau bintang."),
    "ciamis": ("Ciamis, Jawa Barat", "Batik Ciamisan, umumnya bermotif alam dengan warna sederhana."),
    "garut": ("Garut, Jawa Barat", "Batik Garutan, dikenal dengan warna cerah dan lembut."),
    "gentongan": ("Madura", "Diwarnai dengan cara direndam dalam gentong."),
    "kawung": ("Yogyakarta/Surakarta", "Susunan bentuk oval menyerupai buah kawung (aren)."),
    "keraton": ("Keraton Yogyakarta/Surakarta", "Batik yang berkembang di lingkungan keraton."),
    "lasem": ("Lasem, Jawa Tengah", "Perpaduan budaya Jawa dan Tionghoa, terkenal dengan warna merahnya."),
    "megamendung": ("Cirebon, Jawa Barat", "Motif awan berlapis."),
    "parang": ("Yogyakarta/Surakarta", "Pola diagonal berulang yang melambangkan kesinambungan."),
    "pekalongan": ("Pekalongan, Jawa Tengah", "Batik pesisir yang kaya warna."),
    "priangan": ("Priangan, Jawa Barat", "Batik dari wilayah Priangan, banyak memakai motif tumbuhan."),
    "sekar": ("Yogyakarta/Surakarta", "Sekar Jagad: beragam motif dalam bidang-bidang menyerupai peta."),
    "sidoluhur": ("Surakarta/Yogyakarta", "Melambangkan harapan akan keluhuran budi."),
    "sidomukti": ("Surakarta/Yogyakarta", "Melambangkan harapan akan kemakmuran."),
    "sogan": ("Yogyakarta/Surakarta", "Bernuansa cokelat dari pewarna soga."),
    "tambal": ("Yogyakarta", "Gabungan beberapa motif menyerupai tambalan."),
}


def get_info(label):
    nama = label.lower().replace("batik-", "")
    judul = nama.replace("-", " ").replace("_", " ").title()
    for kunci, (daerah, teks) in INFO.items():
        if kunci in nama:
            return judul, daerah, teks
    return judul, UMUM, "Belum ada keterangan untuk motif ini."
