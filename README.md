# Dashboard Skripsi – ViT-S/16 vs ResNet50 dalam ABMIL (EGFR, TCGA-LUAD)

Dashboard interaktif hasil penelitian skripsi serta fitur **Prediksi Status Mutasi EGFR Pasien (Mutant vs Wild-Type)** menggunakan *pipeline* asli penelitian (deteksi jaringan Otsu, ekstraksi patch `224×224`, normalisasi warna Macenko, *backbone* beku `ResNet50` & `ViT-S/16`, proyeksi 512-D, dan model terlatih **ABMIL**).

## Jalankan secara lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Fitur utama
- **Prediksi pasien interaktif:** Input identitas pasien + unggah citra histopatologi H&E (patch `224×224`, potongan jaringan WSI ukuran besar, atau `.zip`), unggah fitur `.h5`/`.npz`/`.npy`, atau uji coba langsung dengan sampel patch TCGA-LUAD.
- **Perbandingan dua model terlatih:** Menjalankan `ResNet50 + ABMIL` dan `ViT-S/16 + ABMIL` sekaligus dengan pilihan ambang keputusan (`0,50`, Youden OOF, Sensitivitas OOF ≥ 0,80, atau kustom) beserta visualisasi *top attention patches* dan normalisasi Macenko.
- **Laporan hasil eksperimen lengkap:** Ringkasan, distribusi 200 pasien TCGA-LUAD, 5-fold CV & *held-out test set*, efisiensi komputasi, analisis tambahan, dan keterbatasan.

*Seluruh angka bersumber dari naskah skripsi (Bab IV dan Lampiran). Prototipe akademik hasil penelitian; bukan alat diagnosis klinis.*
