"""
============================================================================
 EKSPERIMEN: Deteksi Phishing Berbasis Perceptual Hash
 Perbandingan Algoritma aHash, dHash, pHash, dan wHash
============================================================================

 TUJUAN PENELITIAN:
   Mengukur dan membandingkan performa 4 algoritma perceptual hash dalam
   mendeteksi halaman web phishing berdasarkan kemiripan visual dengan
   situs aslinya, serta mencari nilai threshold Hamming distance optimal.

 ALUR PROGRAM:
   1. Load dataset screenshot (phishing + legitimate)
   2. Bangun template library dari situs brand asli
   3. Hitung 4 jenis perceptual hash untuk setiap gambar
   4. Bandingkan via Hamming distance terhadap template
   5. Evaluasi: accuracy, precision, recall, F1-score, waktu komputasi
   6. Uji beberapa nilai threshold -> cari yang optimal
   7. Simpan hasil ke CSV + grafik (siap dimasukkan ke paper)

 CARA PAKAI:
   pip install imagehash pillow scikit-learn pandas matplotlib
   python phishing_hash_experiment.py

 CATATAN: Sesuaikan path folder dataset di bagian KONFIGURASI di bawah.
============================================================================
"""

import os
import time
from pathlib import Path

import imagehash
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)


# ===========================================================================
# KONFIGURASI  -- ubah bagian ini sesuai struktur folder kamu
# ===========================================================================

# Folder berisi screenshot situs phishing (label = 1)
PHISH_DIR = "datasets/phishing"

# Folder berisi screenshot situs sah / legitimate (label = 0)
LEGIT_DIR = "datasets/legitimate"

# Folder berisi screenshot brand asli (template pembanding)
# Struktur: templates/paypal/shot.png, templates/bca/shot.png, dst.
TEMPLATE_DIR = "templates"

# Ukuran standar semua gambar sebelum di-hash (wajib seragam)
IMG_SIZE = (256, 256)

# Daftar threshold Hamming distance yang akan diuji
# (makin kecil = makin ketat menilai "mirip")
THRESHOLDS = [5, 8, 10, 12, 15, 20]

# Keempat algoritma yang dibandingkan
HASH_TYPES = ["ahash", "dhash", "phash", "whash"]


# ===========================================================================
# LANGKAH 1: PREPROCESSING
# ---------------------------------------------------------------------------
# Semua gambar diseragamkan ukurannya dulu. Tanpa ini, hash dari gambar
# beda ukuran tidak bisa dibandingkan secara adil.
# ===========================================================================

def preprocess_image(img_path):
    """Buka gambar, ubah ke RGB, resize ke ukuran standar."""
    try:
        img = Image.open(img_path).convert("RGB")
        img = img.resize(IMG_SIZE, Image.LANCZOS)
        return img
    except Exception as e:
        print(f"  [SKIP] Gagal baca {img_path}: {e}")
        return None


# ===========================================================================
# LANGKAH 2: HITUNG PERCEPTUAL HASH
# ---------------------------------------------------------------------------
# Inti eksperimen. Satu gambar -> 4 jenis hash sekaligus.
# Kita juga catat waktu komputasi tiap algoritma untuk analisis tradeoff.
#
# Penjelasan singkat tiap algoritma:
#   aHash (Average Hash) : paling cepat, paling kasar
#   dHash (Difference)   : lihat gradien antar piksel, baik untuk layout
#   pHash (DCT-based)    : paling akurat untuk kemiripan visual, lebih lambat
#   wHash (Wavelet)      : tahan terhadap noise
# ===========================================================================

def compute_all_hashes(img_path):
    """Hitung 4 jenis hash + waktu komputasi masing-masing (ms)."""
    img = preprocess_image(img_path)
    if img is None:
        return None

    hashes = {}
    timings = {}

    # Tiap algoritma dihitung terpisah supaya waktunya bisa diukur sendiri-sendiri
    funcs = {
        "ahash": imagehash.average_hash,
        "dhash": imagehash.dhash,
        "phash": imagehash.phash,
        "whash": imagehash.whash,
    }
    for name, fn in funcs.items():
        start = time.perf_counter()
        hashes[name] = fn(img)
        timings[name] = (time.perf_counter() - start) * 1000  # ke milidetik

    hashes["_timings"] = timings
    return hashes


# ===========================================================================
# LANGKAH 3a: LOAD DATASET
# ---------------------------------------------------------------------------
# Kumpulkan path semua gambar + labelnya (1 = phishing, 0 = legitimate)
# ===========================================================================

def load_dataset(phish_dir, legit_dir):
    """Kembalikan list of (path, label)."""
    data = []

    # Cari semua file gambar di folder phishing (rekursif)
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in Path(phish_dir).rglob(ext):
            data.append((str(p), 1))
        for p in Path(legit_dir).rglob(ext):
            data.append((str(p), 0))

    print(f"Dataset dimuat: {len(data)} gambar "
          f"({sum(l for _, l in data)} phishing, "
          f"{sum(1 for _, l in data if l == 0)} legitimate)")
    return data


# ===========================================================================
# LANGKAH 3b: BANGUN TEMPLATE LIBRARY
# ---------------------------------------------------------------------------
# Template = hash dari situs brand ASLI. Nanti tiap gambar uji dibandingkan
# ke semua template ini. Jarak terkecil = brand yang paling mirip.
# ===========================================================================

def build_template_library(template_dir):
    """Kembalikan dict: {nama_brand: {hash-hash-nya}}."""
    templates = {}
    for brand_folder in Path(template_dir).iterdir():
        if not brand_folder.is_dir():
            continue
        # Ambil gambar pertama di folder brand sebagai template
        shots = list(brand_folder.glob("*.png")) + list(brand_folder.glob("*.jpg"))
        if shots:
            h = compute_all_hashes(str(shots[0]))
            if h:
                templates[brand_folder.name] = h

    print(f"Template library: {len(templates)} brand "
          f"({', '.join(templates.keys())})")
    return templates


# ===========================================================================
# LANGKAH 4: DETEKSI via HAMMING DISTANCE
# ---------------------------------------------------------------------------
# Bandingkan hash gambar uji ke SEMUA template. Ambil jarak terkecil.
# Jika jarak terkecil <= threshold -> diputuskan sebagai PHISHING.
#
# Operator "-" pada objek imagehash otomatis menghitung Hamming distance.
# ===========================================================================

def min_distance_to_templates(test_hashes, templates, hash_type):
    """Cari jarak Hamming terkecil dari gambar uji ke template manapun."""
    min_dist = float("inf")
    for tmpl in templates.values():
        dist = test_hashes[hash_type] - tmpl[hash_type]
        if dist < min_dist:
            min_dist = dist
    return min_dist


# ===========================================================================
# LANGKAH 5: EVALUASI LENGKAP
# ---------------------------------------------------------------------------
# Untuk tiap algoritma DAN tiap threshold, hitung metrik evaluasi.
# Hasilnya tabel besar yang jadi bahan utama bab Hasil & Pembahasan.
# ===========================================================================

def run_evaluation(dataset, templates):
    # Pra-hitung hash semua gambar uji SEKALI saja (biar tidak diulang
    # tiap threshold). Ini optimasi penting kalau datasetnya besar.
    print("\nMenghitung hash semua gambar uji...")
    precomputed = []  # list of (label, hashes_dict)
    for i, (path, label) in enumerate(dataset, 1):
        h = compute_all_hashes(path)
        if h:
            precomputed.append((label, h))
        if i % 100 == 0:
            print(f"  {i}/{len(dataset)} selesai")

    # Kumpulkan waktu rata-rata tiap algoritma
    avg_time = {}
    for ht in HASH_TYPES:
        times = [h["_timings"][ht] for _, h in precomputed]
        avg_time[ht] = sum(times) / len(times) if times else 0

    # Loop tiap kombinasi (algoritma x threshold)
    rows = []
    print("\nMengevaluasi tiap algoritma & threshold...")
    for ht in HASH_TYPES:
        for thr in THRESHOLDS:
            y_true, y_pred = [], []
            for label, h in precomputed:
                dist = min_distance_to_templates(h, templates, ht)
                pred = 1 if dist <= thr else 0
                y_true.append(label)
                y_pred.append(pred)

            rows.append({
                "algorithm": ht,
                "threshold": thr,
                "accuracy":  round(accuracy_score(y_true, y_pred), 4),
                "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
                "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
                "f1_score":  round(f1_score(y_true, y_pred, zero_division=0), 4),
                "avg_time_ms": round(avg_time[ht], 3),
            })

    return pd.DataFrame(rows)


# ===========================================================================
# LANGKAH 6: SIMPAN HASIL + BUAT GRAFIK
# ===========================================================================

def save_results(df):
    # Simpan tabel lengkap ke CSV (bisa dibuka di Excel untuk paper)
    df.to_csv("hasil_eksperimen.csv", index=False)
    print("\n[OK] Tabel lengkap disimpan: hasil_eksperimen.csv")

    # Tabel ringkas: performa terbaik tiap algoritma (F1 tertinggi)
    best = df.loc[df.groupby("algorithm")["f1_score"].idxmax()]
    best = best.sort_values("f1_score", ascending=False)
    print("\n=== PERFORMA TERBAIK TIAP ALGORITMA ===")
    print(best.to_string(index=False))
    best.to_csv("hasil_terbaik.csv", index=False)

    # Grafik 1: F1-score vs threshold untuk tiap algoritma
    plt.figure(figsize=(8, 5))
    for ht in HASH_TYPES:
        sub = df[df["algorithm"] == ht]
        plt.plot(sub["threshold"], sub["f1_score"], marker="o", label=ht)
    plt.xlabel("Threshold (Hamming distance)")
    plt.ylabel("F1-Score")
    plt.title("Pengaruh Threshold terhadap F1-Score per Algoritma")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("grafik_f1_vs_threshold.png", dpi=200)
    print("[OK] Grafik disimpan: grafik_f1_vs_threshold.png")

    # Grafik 2: tradeoff akurasi vs kecepatan
    plt.figure(figsize=(8, 5))
    for ht in HASH_TYPES:
        sub = df[df["algorithm"] == ht]
        row = sub.loc[sub["f1_score"].idxmax()]
        plt.scatter(row["avg_time_ms"], row["f1_score"], s=120)
        plt.annotate(ht, (row["avg_time_ms"], row["f1_score"]),
                     xytext=(5, 5), textcoords="offset points")
    plt.xlabel("Rata-rata Waktu Komputasi (ms)")
    plt.ylabel("F1-Score Terbaik")
    plt.title("Tradeoff Akurasi vs Kecepatan")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("grafik_tradeoff.png", dpi=200)
    print("[OK] Grafik disimpan: grafik_tradeoff.png")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("=" * 60)
    print(" EKSPERIMEN DETEKSI PHISHING BERBASIS PERCEPTUAL HASH")
    print("=" * 60)

    # Validasi folder ada
    for d in (PHISH_DIR, LEGIT_DIR, TEMPLATE_DIR):
        if not os.path.isdir(d):
            print(f"\n[ERROR] Folder tidak ditemukan: {d}")
            print("Sesuaikan path di bagian KONFIGURASI di atas.")
            return

    dataset = load_dataset(PHISH_DIR, LEGIT_DIR)
    templates = build_template_library(TEMPLATE_DIR)

    if not dataset or not templates:
        print("[ERROR] Dataset atau template kosong. Cek isi foldernya.")
        return

    df = run_evaluation(dataset, templates)
    save_results(df)

    print("\nSelesai! File yang dihasilkan:")
    print("  - hasil_eksperimen.csv   (tabel lengkap)")
    print("  - hasil_terbaik.csv      (ringkasan per algoritma)")
    print("  - grafik_f1_vs_threshold.png")
    print("  - grafik_tradeoff.png")


if __name__ == "__main__":
    main()