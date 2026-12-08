"""Dashboard hasil skripsi: ViT-S/16 vs ResNet50 dalam ABMIL untuk prediksi mutasi EGFR pada WSI LUAD.
Seluruh angka bersumber dari naskah (Bab IV dan Lampiran). Dilengkapi modul prediksi pasien interaktif
menggunakan bobot model terlatih hasil eksperimen. Aplikasi penelitian; bukan alat diagnosis klinis."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import inference as inf

st.set_page_config(page_title="ViT-S/16 vs ResNet50 – ABMIL EGFR LUAD", page_icon="🔬", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #0f2c4d 0%, #1b6ca8 55%, #2a9d8f 100%); color: #fff;
       padding: 2.2rem 2.4rem; border-radius: 18px; margin-bottom: 1.1rem;
       box-shadow: 0 8px 24px rgba(15,44,77,.25);}
.hero h1 {font-size: 2.1rem; line-height: 1.2; margin: 0 0 .6rem 0; color: #fff; font-weight: 800;}
.hero p {margin: .15rem 0; color: #dbe9f6; font-size: 1.02rem;}
.hero .chip {display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
             border-radius: 999px; padding: .2rem .75rem; margin: .5rem .4rem 0 0; font-size: .85rem; color: #fff;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #d9e4f0; border-left: 6px solid #1b6ca8;
             border-radius: 14px; padding: .9rem 1.1rem; box-shadow: 0 2px 8px rgba(20,35,58,.06);}
div[data-testid="stMetricValue"] {font-weight: 800; color: #0f2c4d;}
button[data-baseweb="tab"] {font-weight: 600; font-size: 1.02rem; padding: .6rem 1rem;}
h2, h3 {color: #0f2c4d; font-weight: 700;}
div[data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden; border: 1px solid #d9e4f0;}
.note {background: #fff; border: 1px solid #d9e4f0; border-radius: 14px; padding: 1rem 1.3rem; margin: .6rem 0;}
.tag-res {color: #d95f02; font-weight: 700;} .tag-vit {color: #1b6ca8; font-weight: 700;}
.pred-banner-mut {background: #fdf2f2; border: 1px solid #f5b7b1; border-left: 6px solid #c0392b;
                  border-radius: 12px; padding: .85rem 1.1rem; margin-bottom: .75rem;}
.pred-banner-wt  {background: #eefaf6; border: 1px solid #a3e4d7; border-left: 6px solid #1e8449;
                  border-radius: 12px; padding: .85rem 1.1rem; margin-bottom: .75rem;}
.pred-title-mut {color: #922b21; font-size: 1.2rem; font-weight: 800; margin: 0;}
.pred-title-wt  {color: #196f3d; font-size: 1.2rem; font-weight: 800; margin: 0;}
</style>
""", unsafe_allow_html=True)

TITLE = ("Perbandingan ViT-S/16 dan ResNet50 dalam Attention-Based Multiple Instance Learning "
         "untuk Prediksi Mutasi EGFR pada Whole Slide Image Lung Adenocarcinoma")
C_RES, C_VIT = "#d95f02", "#1b6ca8"
ROOT = Path(__file__).parent
DATA = ROOT / "data" / "kasus.csv"
SAMPLES_DIR = ROOT / "data" / "sample_patches"

SAMPLE_CASES: dict[str, dict[str, str]] = {
    "TCGA-55-A57B — Sampel EGFR Mutant (probabilitas tinggi di kedua model)": {
        "folder": "mutant_TCGA-55-A57B",
        "patient_id": "TCGA-55-A57B",
        "tss": "55",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien LUAD EGFR Mutant (site TSS 55).",
    },
    "TCGA-50-5066 — Sampel EGFR Mutant test set (sensitif ambang 0,5 vs Youden)": {
        "folder": "mutant_TCGA-50-5066",
        "patient_id": "TCGA-50-5066",
        "tss": "50",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien Mutant pada held-out test set (terdeteksi Mutant pada ambang Youden).",
    },
    "TCGA-67-6217 — Sampel EGFR Mutant (perbandingan sensitivitas antarmodel)": {
        "folder": "mutant_TCGA-67-6217",
        "patient_id": "TCGA-67-6217",
        "tss": "67",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien EGFR Mutant (site TSS 67).",
    },
    "TCGA-62-A46V — Sampel EGFR Wild-Type test set": {
        "folder": "wildtype_TCGA-62-A46V",
        "patient_id": "TCGA-62-A46V",
        "tss": "62",
        "true_label": "Wild-Type",
        "note": "Sampel 8 patch H&E asli pasien Wild-Type pada held-out test set.",
    },
}

TSS_OPTIONS = [
    "Tidak diketahui / RS lokal",
    "55 (83,3% Mutant di TCGA)",
    "97 (41,2% Mutant di TCGA)",
    "67 (75,0% Mutant di TCGA)",
    "38 (75,0% Mutant di TCGA)",
    "50",
    "62",
    "78 (12,0% Mutant di TCGA)",
    "49 (14,3% Mutant di TCGA)",
    "NJ (0% Mutant di TCGA)",
    "73 (0% Mutant di TCGA)",
]


@st.cache_data
def load_cases() -> pd.DataFrame:
    return pd.read_csv(DATA)


@st.cache_data
def load_test_distributions() -> pd.DataFrame:
    frames = []
    for mk, fn in [("resnet50", "test_predictions_resnet50.csv"), ("vits16", "test_predictions_vits16.csv")]:
        p = ROOT / "data" / fn
        if p.exists():
            d = pd.read_csv(p)
            d["model_key"] = mk
            d["Model"] = inf.MODEL_LABELS[mk]
            d["Status asli"] = d["label"].map({1: "Mutant", 0: "Wild-Type"})
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_resource
def get_cached_backbone(model_key: str):
    return inf.load_backbone(model_key)


@st.cache_resource
def get_cached_abmil(model_key: str):
    return inf.load_abmil_checkpoint(model_key)


@st.cache_data
def get_cached_macenko_ref() -> dict[str, Any]:
    return inf.load_macenko_reference()


if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None


def resolve_thresholds(mode_label: str, custom_val: float) -> dict[str, float]:
    if mode_label.startswith("Ambang utama"):
        return dict(inf.THRESHOLDS["utama"])
    if mode_label.startswith("Ambang Youden"):
        return dict(inf.THRESHOLDS["youden"])
    if mode_label.startswith("Ambang sensitivitas"):
        return dict(inf.THRESHOLDS["sens80"])
    return {"resnet50": custom_val, "vits16": custom_val}


st.markdown("""
<div class="hero">
  <h1>Perbandingan ViT-S/16 dan ResNet50 dalam ABMIL</h1>
  <p>Prediksi status mutasi EGFR pada Whole Slide Image H&amp;E Lung Adenocarcinoma (TCGA-LUAD)</p>
  <p>Agus Wedi · NIM 230441100034 · Sistem Informasi, Universitas Trunodjoyo Madura</p>
  <span class="chip">200 pasien</span><span class="chip">11,6 juta patch</span>
  <span class="chip">Backbone beku + ABMIL</span><span class="chip">Prediksi pasien interaktif</span>
  <span class="chip">Hasil penelitian, bukan alat diagnosis</span>
</div>
""", unsafe_allow_html=True)

tab = st.tabs([
    "Ringkasan",
    ":material/biotech: Prediksi pasien",
    "Dataset",
    "Hasil utama",
    "Efisiensi",
    "Analisis tambahan",
    "Keterbatasan",
])

# ------------------------------------------------------------------ 0: Ringkasan
with tab[0]:
    st.subheader("Judul")
    st.write(TITLE)
    c = st.columns(4)
    for col, (lab, val, note) in zip(c, [
            ("Pasien TCGA-LUAD", "200", "50 Mutant · 150 Wild-Type"),
            ("Patch (224×224)", "11.579.207", "≈ 0,25 µm/piksel (40×)"),
            ("AUC uji ResNet50", "0,673", "CI 95% 0,483–0,850"),
            ("AUC uji ViT-S/16", "0,610", "CI 95% 0,400–0,803")]):
        col.metric(lab, val)
        col.caption(note)
    st.markdown("""
**Pipeline.** WSI → deteksi jaringan (Otsu) → patch 224×224 → normalisasi Macenko → *backbone beku*
(ResNet50, 2048-D, atau ViT-S/16, 384-D) → proyeksi 512-D → **ABMIL** (satu *bag* per pasien) → probabilitas Mutant.

**Temuan utama**
- Tidak ada perbedaan signifikan antara kedua model pada *held-out test set* (DeLong p = 0,645; McNemar p = 1,000).
- Pada ambang 0,5 sensitivity sangat rendah (ResNet50 0,20; ViT-S/16 0,00); akurasi 0,750 sama dengan proporsi Wild-Type.
- ViT-S/16 lebih hemat komputasi (parameter terlatih −68%, VRAM inferensi −60%).
- Baseline non-morfologis (jumlah patch, site asal jaringan) setara dengan model, sehingga AUC tidak dapat
  ditafsirkan sebagai bukti morfologi memprediksi EGFR.
""")
    st.info(
        "Buka tab **Prediksi pasien** di atas untuk menginputkan data pasien baru beserta citra histopatologi H&E "
        "dan memprediksi status **EGFR Mutant** atau **Wild-Type** menggunakan model terlatih ResNet50 + ABMIL maupun ViT-S/16 + ABMIL.",
        title="Fitur simulasi & prediksi pasien",
        icon=":material/biotech:",
    )

# ------------------------------------------------------------------ 1: Prediksi Pasien
with tab[1]:
    st.subheader("Input data pasien & prediksi status mutasi EGFR")
    st.caption(
        "Masukkan identitas pasien dan unggah citra histopatologi H&E (patch 224×224, potongan area jaringan WSI, atau arsip .zip) "
        "untuk menjalankan pipeline deteksi jaringan Otsu → normalisasi Macenko → ekstraksi fitur backbone → prediksi ABMIL."
    )

    col_form, col_input = st.columns([1, 1.25], gap="medium")

    with col_form:
        with st.container(border=True):
            st.markdown("**:material/badge: 1. Data identitas & klinis pasien**")
            p_c1, p_c2 = st.columns(2)
            patient_id_in = p_c1.text_input(
                "ID / No. rekam medis pasien",
                value="PAS-001",
                placeholder="Mis. PAS-001 atau TCGA-XX-XXXX",
                key="pred_patient_id",
            )
            patient_name_in = p_c2.text_input(
                "Nama / inisial pasien",
                value="",
                placeholder="Mis. Tn. A (opsional)",
                key="pred_patient_name",
            )
            p_c3, p_c4 = st.columns(2)
            patient_age_in = p_c3.number_input(
                "Usia (tahun)",
                min_value=1,
                max_value=120,
                value=62,
                step=1,
                key="pred_patient_age",
            )
            patient_sex_in = p_c4.selectbox(
                "Jenis kelamin",
                ["Laki-laki", "Perempuan", "Tidak dicantumkan"],
                key="pred_patient_sex",
            )
            patient_tss_in = st.selectbox(
                "Asal institusi / kode site jaringan (TSS)",
                TSS_OPTIONS,
                help="Pada dataset TCGA-LUAD, kode TSS berkorelasi dengan proporsi Mutant (faktor perancu site).",
                key="pred_patient_tss",
            )
            patient_note_in = st.text_input(
                "Catatan klinis / sediaan histopatologi",
                value="Adenokarsinoma paru (LUAD) · Pewarnaan H&E 40×",
                key="pred_patient_note",
            )

        with st.container(border=True):
            st.markdown("**:material/tune: 2. Pengaturan model & ambang keputusan**")
            model_choice = st.segmented_control(
                "Model prediksi",
                options=["Kedua model", "ViT-S/16 + ABMIL", "ResNet50 + ABMIL"],
                default="Kedua model",
                key="pred_model_choice",
            )
            if not model_choice:
                model_choice = "Kedua model"

            threshold_mode = st.selectbox(
                "Skema ambang keputusan probabilitas Mutant (τ)",
                [
                    "Ambang utama skripsi (0,50)",
                    "Ambang Youden OOF (ResNet50: 0,271 · ViT-S/16: 0,191)",
                    "Ambang sensitivitas tinggi OOF ≥ 0,80 (ResNet50: 0,254 · ViT-S/16: 0,106)",
                    "Ambang kustom",
                ],
                help=(
                    "Pada penelitian ini, ambang 0,50 memiliki spesifisitas tinggi tetapi sensitivitas rendah "
                    "akibat ketimpangan kelas (1:3). Ambang Youden OOF menyeimbangkan sensitivitas dan spesifisitas."
                ),
                key="pred_threshold_mode",
            )
            custom_thresh = 0.50
            if threshold_mode == "Ambang kustom":
                custom_thresh = st.slider(
                    "Nilai ambang keputusan kustom (τ)",
                    min_value=0.05,
                    max_value=0.95,
                    value=0.30,
                    step=0.01,
                    key="pred_custom_thresh",
                )

    with col_input:
        with st.container(border=True):
            st.markdown("**:material/microscope: 3. Input citra histopatologi / fitur pasien**")
            input_source = st.segmented_control(
                "Sumber data input",
                options=[
                    "Unggah citra H&E",
                    "Contoh pasien TCGA-LUAD",
                    "Unggah fitur (.h5/.npz/.npy)",
                ],
                default="Unggah citra H&E",
                key="pred_input_source",
            )
            if not input_source:
                input_source = "Unggah citra H&E"

            uploaded_imgs = None
            selected_sample_key = None
            uploaded_feat_file = None
            use_macenko = True
            min_tissue_cfg = 0.70
            blur_cfg = 100.0

            if input_source == "Unggah citra H&E":
                uploaded_imgs = st.file_uploader(
                    "Unggah 1 atau beberapa patch H&E (224×224), potongan gambar jaringan WSI ukuran besar, atau file .zip",
                    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "zip"],
                    accept_multiple_files=True,
                    key="pred_img_uploader",
                )
                with st.expander("Pengaturan prapemrosesan citra (Otsu, pemotongan 224×224 & Macenko)"):
                    use_macenko = st.toggle(
                        "Normalisasi warna Macenko (referensi TCGA-LUAD)",
                        value=True,
                        key="pred_use_macenko_upload",
                    )
                    min_tissue_cfg = st.slider(
                        "Fraksi jaringan minimum untuk pemotongan gambar besar (ROI)",
                        min_value=0.10,
                        max_value=0.90,
                        value=0.70,
                        step=0.05,
                        key="pred_min_tissue_upload",
                    )
                    blur_cfg = st.slider(
                        "Ambang ketajaman Laplacian minimum untuk pemotongan gambar besar",
                        min_value=10.0,
                        max_value=300.0,
                        value=100.0,
                        step=10.0,
                        key="pred_blur_upload",
                    )
                if uploaded_imgs:
                    st.caption(f"{len(uploaded_imgs)} berkas dipilih dan siap diproses.")
                else:
                    st.caption(
                        "Tips: Anda juga dapat beralih ke **Contoh pasien TCGA-LUAD** di atas untuk mencoba simulasi 1-klik "
                        "menggunakan patch H&E asli dari dataset penelitian."
                    )

            elif input_source == "Contoh pasien TCGA-LUAD":
                selected_sample_key = st.selectbox(
                    "Pilih sampel pasien dari dataset skripsi",
                    list(SAMPLE_CASES.keys()),
                    key="pred_sample_select",
                )
                sample_meta = SAMPLE_CASES[selected_sample_key]
                sample_folder = SAMPLES_DIR / sample_meta["folder"]
                sample_files = sorted(sample_folder.glob("*.png"))
                st.caption(
                    f"**ID sampel:** `{sample_meta['patient_id']}` · **Label referensi:** `{sample_meta['true_label']}` · "
                    f"**Jumlah patch:** {len(sample_files)} patch (`224×224`) — {sample_meta['note']}"
                )
                use_macenko = st.toggle(
                    "Normalisasi warna Macenko (referensi TCGA-LUAD)",
                    value=True,
                    key="pred_use_macenko_sample",
                )
                if sample_files:
                    preview_paths = [str(p) for p in sample_files[:4]]
                    st.image(
                        preview_paths,
                        caption=[p.name for p in sample_files[:4]],
                        width=125,
                        alt=[f"Sampel patch H&E {p.name}" for p in sample_files[:4]],
                    )

            else:
                uploaded_feat_file = st.file_uploader(
                    "Unggah file bag fitur ekstraksi slide pasien (.h5, .npz, atau .npy)",
                    type=["h5", "hdf5", "npz", "npy"],
                    accept_multiple_files=False,
                    help="Mendukung fitur ViT-S/16 berdimensi (N, 384) maupun ResNet50 berdimensi (N, 2048).",
                    key="pred_feat_uploader",
                )
                st.caption(
                    "Mode ini menjalankan proyeksi 512-D + ABMIL langsung pada matriks fitur seluruh patch satu WSI."
                )

            run_clicked = st.button(
                "Jalankan prediksi status EGFR",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
                key="run_pred_btn",
            )

    # -------------------------------------------------------------- Eksekusi Inferensi
    if run_clicked:
        active_thresholds = resolve_thresholds(threshold_mode, custom_thresh)
        requested_models = (
            ["resnet50", "vits16"]
            if model_choice == "Kedua model"
            else (["vits16"] if "ViT" in model_choice else ["resnet50"])
        )

        effective_pid = patient_id_in.strip() or "PAS-TANPA-ID"
        effective_true_label = None

        if input_source == "Unggah fitur (.h5/.npz/.npy)":
            if uploaded_feat_file is None:
                st.warning("Silakan unggah berkas fitur (.h5, .npz, atau .npy) terlebih dahulu.", title="Berkas belum dipilih")
            else:
                try:
                    with st.spinner("Memuat bag fitur dan menjalankan inferensi ABMIL..."):
                        bag = inf.load_feature_file(uploaded_feat_file.name, uploaded_feat_file.getvalue())
                        mk = bag["detected_model"]
                        abmil_model = get_cached_abmil(mk)
                        pred_res = inf.predict_from_features(
                            bag["features"], abmil_model, threshold=active_thresholds[mk]
                        )
                        model_outputs = {mk: pred_res}

                    record_feat = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "patient_id": effective_pid,
                        "patient_name": patient_name_in.strip() or "–",
                        "age": int(patient_age_in),
                        "sex": patient_sex_in,
                        "tss": patient_tss_in,
                        "note": patient_note_in.strip() or "–",
                        "source_mode": f"Fitur ekstraksi ({uploaded_feat_file.name})",
                        "true_label": None,
                        "threshold_mode": threshold_mode,
                        "prep": None,
                        "patch_names": bag["patch_names"],
                        "results": model_outputs,
                    }
                    st.session_state["last_prediction"] = record_feat
                    hist_row_feat: dict[str, Any] = {
                        "Waktu": record_feat["timestamp"],
                        "ID pasien": record_feat["patient_id"],
                        "Nama/Inisial": record_feat["patient_name"],
                        "Usia": record_feat["age"],
                        "Jenis kelamin": record_feat["sex"],
                        "Site (TSS)": record_feat["tss"],
                        "Sumber input": record_feat["source_mode"],
                        "Jumlah patch": len(bag["patch_names"]),
                    }
                    for mk_h in ("resnet50", "vits16"):
                        label_col = inf.MODEL_LABELS[mk_h]
                        if mk_h in model_outputs:
                            r_m = model_outputs[mk_h]
                            hist_row_feat[f"P(Mutant) {label_col}"] = round(r_m["prob_mutant"], 4)
                            hist_row_feat[f"Ambang {label_col}"] = round(r_m["threshold"], 3)
                            hist_row_feat[f"Prediksi {label_col}"] = r_m["pred_label"]
                        else:
                            hist_row_feat[f"P(Mutant) {label_col}"] = np.nan
                            hist_row_feat[f"Ambang {label_col}"] = np.nan
                            hist_row_feat[f"Prediksi {label_col}"] = "–"
                    st.session_state["prediction_history"].insert(0, hist_row_feat)
                except Exception as exc:
                    st.error(f"Gagal memproses berkas fitur: {exc}", title="Kesalahan pemrosesan fitur")

        else:
            raw_file_tuples: list[tuple[str, bytes]] = []
            source_desc = ""
            if input_source == "Unggah citra H&E":
                if not uploaded_imgs:
                    st.warning(
                        "Silakan unggah minimal satu citra histopatologi H&E (atau pilih **Contoh pasien TCGA-LUAD**).",
                        title="Citra belum diunggah",
                    )
                else:
                    raw_file_tuples = [(f.name, f.getvalue()) for f in uploaded_imgs]
                    source_desc = f"Unggahan citra ({len(uploaded_imgs)} berkas)"
            elif input_source == "Contoh pasien TCGA-LUAD" and selected_sample_key:
                s_meta = SAMPLE_CASES[selected_sample_key]
                s_dir = SAMPLES_DIR / s_meta["folder"]
                raw_file_tuples = [(p.name, p.read_bytes()) for p in sorted(s_dir.glob("*.png"))]
                source_desc = f"Sampel TCGA ({s_meta['patient_id']})"
                effective_true_label = s_meta["true_label"]
                if effective_pid == "PAS-001":
                    effective_pid = s_meta["patient_id"]

            if raw_file_tuples:
                try:
                    with st.spinner("Menjalankan prapemrosesan citra, ekstraksi fitur backbone, dan prediksi ABMIL..."):
                        decoded_imgs = inf.decode_uploaded_images(raw_file_tuples)
                        if not decoded_imgs:
                            raise ValueError("Tidak ditemukan berkas citra valid di dalam unggahan.")

                        prep_res = inf.preprocess_images(
                            decoded_imgs,
                            use_macenko=use_macenko,
                            min_tissue=min_tissue_cfg,
                            blur_threshold=blur_cfg,
                        )
                        norm_patches = [p.norm_rgb for p in prep_res.patches]
                        model_outputs = {}
                        for mk in requested_models:
                            backbone, tfm = get_cached_backbone(mk)
                            abmil_model = get_cached_abmil(mk)
                            feats = inf.extract_patch_features(norm_patches, backbone, tfm)
                            pred_res = inf.predict_from_features(
                                feats, abmil_model, threshold=active_thresholds[mk]
                            )
                            model_outputs[mk] = pred_res

                    record = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "patient_id": effective_pid,
                        "patient_name": patient_name_in.strip() or "–",
                        "age": int(patient_age_in),
                        "sex": patient_sex_in,
                        "tss": patient_tss_in,
                        "note": patient_note_in.strip() or "–",
                        "source_mode": source_desc,
                        "true_label": effective_true_label,
                        "threshold_mode": threshold_mode,
                        "prep": prep_res,
                        "patch_names": [p.name for p in prep_res.patches],
                        "results": model_outputs,
                    }
                    st.session_state["last_prediction"] = record

                    # Simpan ke riwayat sesi
                    hist_row: dict[str, Any] = {
                        "Waktu": record["timestamp"],
                        "ID pasien": record["patient_id"],
                        "Nama/Inisial": record["patient_name"],
                        "Usia": record["age"],
                        "Jenis kelamin": record["sex"],
                        "Site (TSS)": record["tss"],
                        "Sumber input": record["source_mode"],
                        "Jumlah patch": len(prep_res.patches),
                    }
                    for mk in ("resnet50", "vits16"):
                        label_col = inf.MODEL_LABELS[mk]
                        if mk in model_outputs:
                            r_m = model_outputs[mk]
                            hist_row[f"P(Mutant) {label_col}"] = round(r_m["prob_mutant"], 4)
                            hist_row[f"Ambang {label_col}"] = round(r_m["threshold"], 3)
                            hist_row[f"Prediksi {label_col}"] = r_m["pred_label"]
                        else:
                            hist_row[f"P(Mutant) {label_col}"] = np.nan
                            hist_row[f"Ambang {label_col}"] = np.nan
                            hist_row[f"Prediksi {label_col}"] = "–"
                    st.session_state["prediction_history"].insert(0, hist_row)
                except Exception as exc:
                    st.error(f"Gagal memproses citra pasien: {exc}", title="Kesalahan inferensi")

    # -------------------------------------------------------------- Tampilan Hasil Prediksi
    last_pred = st.session_state.get("last_prediction")
    if last_pred is not None:
        st.divider()
        st.subheader(f"Hasil prediksi pasien: {last_pred['patient_id']}")

        meta_line = (
            f"**Pasien:** `{last_pred['patient_id']}` ({last_pred['patient_name']}) · "
            f"**Usia/JK:** {last_pred['age']} thn / {last_pred['sex']} · "
            f"**Site (TSS):** {last_pred['tss']} · "
            f"**Sumber:** {last_pred['source_mode']} · "
            f"**Patch dianalisis:** {len(last_pred['patch_names'])} patch"
        )
        if last_pred.get("true_label"):
            meta_line += f" · **Label referensi dataset:** `{last_pred['true_label']}`"
        st.markdown(meta_line)

        if last_pred["prep"] is not None and last_pred["prep"].used_fallback_keep:
            st.warning(
                "Seluruh potongan gambar berada di bawah ambang filter jaringan/blur ketat, sehingga sistem secara otomatis "
                "mengambil patch dengan cakupan jaringan tertinggi agar prediksi tetap dapat dijalankan.",
                title="Filter adaptif diaktifkan",
            )

        res_dict: dict[str, dict[str, Any]] = last_pred["results"]
        model_keys_shown = list(res_dict.keys())
        pred_cols = st.columns(len(model_keys_shown), gap="medium")

        for col, mk in zip(pred_cols, model_keys_shown):
            r = res_dict[mk]
            m_title = inf.MODEL_LABELS[mk]
            is_mut = r["pred_label"] == "Mutant"
            banner_cls = "pred-banner-mut" if is_mut else "pred-banner-wt"
            title_cls = "pred-title-mut" if is_mut else "pred-title-wt"
            verdict_text = "EGFR Mutant (Terdeteksi Mutasi)" if is_mut else "EGFR Wild-Type (Tanpa Mutasi EGFR)"

            with col:
                with st.container(border=True):
                    st.markdown(f"**{m_title}**")
                    st.markdown(
                        f'<div class="{banner_cls}"><p class="{title_cls}">{verdict_text}</p>'
                        f'<span style="font-size:0.88rem;color:#34495e;">'
                        f'Keputusan pada ambang τ = {r["threshold"]:.3f} '
                        f'({"P ≥ τ" if is_mut else "P < τ"})</span></div>',
                        unsafe_allow_html=True,
                    )
                    m1, m2 = st.columns(2)
                    m1.metric("Probabilitas Mutant", f"{r['prob_mutant'] * 100:.2f}%".replace(".", ","))
                    m2.metric("Probabilitas Wild-Type", f"{r['prob_wildtype'] * 100:.2f}%".replace(".", ","))
                    st.progress(min(max(r["prob_mutant"], 0.0), 1.0), text=f"Skor P(Mutant) = {r['prob_mutant']:.4f}")

                    # Perbandingan keputusan di 3 ambang penelitian
                    t_utama = inf.THRESHOLDS["utama"][mk]
                    t_youden = inf.THRESHOLDS["youden"][mk]
                    t_s80 = inf.THRESHOLDS["sens80"][mk]
                    st.caption(
                        f"**Status lintas ambang skripsi:** "
                        f"Utama (`{t_utama:.2f}`): **{'Mutant' if r['prob_mutant'] >= t_utama else 'Wild-Type'}** · "
                        f"Youden (`{t_youden:.3f}`): **{'Mutant' if r['prob_mutant'] >= t_youden else 'Wild-Type'}** · "
                        f"Sens≥0,80 (`{t_s80:.3f}`): **{'Mutant' if r['prob_mutant'] >= t_s80 else 'Wild-Type'}**"
                    )

        # Ringkasan konsensus bila kedua model dijalankan
        if len(model_keys_shown) == 2:
            r_res, r_vit = res_dict["resnet50"], res_dict["vits16"]
            diff_p = abs(r_res["prob_mutant"] - r_vit["prob_mutant"])
            if r_res["pred_label"] == r_vit["pred_label"]:
                st.success(
                    f"Kedua model (**ResNet50 + ABMIL** dan **ViT-S/16 + ABMIL**) memberikan keputusan yang **konsisten: "
                    f"EGFR {r_res['pred_label']}** pada skema ambang aktif (selisih probabilitas |ΔP| = {diff_p:.4f}).",
                    title="Konsensus antarmodel: Sepakat",
                    icon=":material/verified:",
                )
            else:
                st.warning(
                    f"Kedua model memberikan keputusan berbeda pada skema ambang aktif: **ResNet50 + ABMIL → {r_res['pred_label']}** "
                    f"(`P = {r_res['prob_mutant']:.4f}`, τ = `{r_res['threshold']:.3f}`) sedangkan **ViT-S/16 + ABMIL → {r_vit['pred_label']}** "
                    f"(`P = {r_vit['prob_mutant']:.4f}`, τ = `{r_vit['threshold']:.3f}`). Periksa analisis atensi patch dan posisi ambang di bawah.",
                    title="Konsensus antarmodel: Berbeda keputusan",
                    icon=":material/compare_arrows:",
                )

        # Sub-tab diagnostik & interpretabilitas
        detail_tabs = st.tabs([
            ":material/visibility: Interpretasi atensi ABMIL",
            ":material/bar_chart: Posisi pada distribusi test set",
            ":material/palette: Prapemrosesan (Otsu & Macenko)",
        ])

        # ---- Detail 0: Atensi ABMIL
        with detail_tabs[0]:
            prep_obj: inf.PreprocessResult | None = last_pred["prep"]
            for mk in model_keys_shown:
                r = res_dict[mk]
                attn = r["attention"]
                st.markdown(f"#### Bobot atensi patch — {inf.MODEL_LABELS[mk]}")
                a_c1, a_c2, a_c3 = st.columns(3)
                a_c1.metric("Jumlah patch dalam bag", f"{r['n_patches']:,}".replace(",", "."))
                a_c2.metric("Entropi atensi ternormalisasi", f"{r['entropy_norm']:.3f}".replace(".", ","))
                a_c3.metric("Massa atensi 5% patch teratas", f"{r['top5_pct_mass'] * 100:.1f}%".replace(".", ","))

                order = np.argsort(attn)[::-1]
                top_k = min(6, len(attn))
                if prep_obj is not None and len(prep_obj.patches) == len(attn):
                    st.caption(
                        f"**{top_k} patch dengan kontribusi bobot atensi tertinggi** (patch yang paling diperhatikan ABMIL "
                        f"saat membentuk representasi pasien):"
                    )
                    top_imgs = [prep_obj.patches[idx].norm_rgb for idx in order[:top_k]]
                    top_caps = [
                        f"#{rank} · a={attn[idx] * 100:.2f}% · {prep_obj.patches[idx].name[:18]}"
                        for rank, idx in enumerate(order[:top_k], start=1)
                    ]
                    st.image(
                        top_imgs,
                        caption=top_caps,
                        width=145,
                        alt=[f"Patch atensi tertinggi peringkat {rk}" for rk in range(1, top_k + 1)],
                    )

                    # Heatmap spasial bila berasal dari gambar ROI besar
                    for roi in prep_obj.roi_previews:
                        hm = inf.build_roi_attention_heatmap(
                            roi["rgb"], prep_obj.patches, attn, roi["name"]
                        )
                        if hm is not None:
                            st.markdown(f"**Peta panas (heatmap) spasial bobot atensi pada potongan jaringan `{roi['name']}`**")
                            hm_c1, hm_c2 = st.columns(2)
                            hm_c1.image(roi["rgb"], caption="Citra jaringan asli", width="stretch", alt="Citra ROI asli")
                            hm_c2.image(
                                hm,
                                caption=f"Overlay attention heatmap ({inf.MODEL_LABELS[mk]})",
                                width="stretch",
                                alt="Peta panas atensi ABMIL pada ROI",
                            )

                if len(attn) > 1:
                    top_n_chart = min(30, len(attn))
                    attn_df = pd.DataFrame({
                        "Patch": [last_pred["patch_names"][i] for i in order[:top_n_chart]],
                        "Peringkat": list(range(1, top_n_chart + 1)),
                        "Bobot atensi": [float(attn[i]) for i in order[:top_n_chart]],
                    })
                    color_bar = C_RES if mk == "resnet50" else C_VIT
                    st.altair_chart(
                        alt.Chart(attn_df)
                        .mark_bar(color=color_bar)
                        .encode(
                            x=alt.X("Peringkat:O", title="Peringkat patch berdasarkan atensi", axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("Bobot atensi:Q", title="Bobot atensi (softmax)"),
                            tooltip=["Peringkat", "Patch", alt.Tooltip("Bobot atensi:Q", format=".5f")],
                        )
                        .properties(height=210),
                        width="stretch",
                    )

        # ---- Detail 1: Posisi pada distribusi test set
        with detail_tabs[1]:
            dist_df = load_test_distributions()
            if dist_df.empty:
                st.info("Data distribusi test set tidak tersedia.")
            else:
                st.caption(
                    "Grafik di bawah membandingkan skor probabilitas Mutant pasien ini (garis tegak merah/biru tua) "
                    "terhadap sebaran probabilitas 40 pasien *held-out test set* TCGA-LUAD (10 Mutant, 30 Wild-Type)."
                )
                for mk in model_keys_shown:
                    sub_dist = dist_df[dist_df["model_key"] == mk]
                    if sub_dist.empty:
                        continue
                    r = res_dict[mk]
                    p_val = r["prob_mutant"]
                    th_val = r["threshold"]
                    pct_rank = float((sub_dist["prob_mutant"] <= p_val).mean() * 100.0)
                    st.markdown(
                        f"**{inf.MODEL_LABELS[mk]}** — Skor pasien `{p_val:.4f}` berada pada persentil ke-**{pct_rank:.1f}%** "
                        f"dari 40 pasien test set TCGA-LUAD."
                    )
                    base_hist = (
                        alt.Chart(sub_dist)
                        .mark_bar(opacity=0.75)
                        .encode(
                            x=alt.X("prob_mutant:Q", bin=alt.Bin(step=0.05), scale=alt.Scale(domain=[0, 1]), title="Probabilitas Mutant"),
                            y=alt.Y("count()", title="Jumlah pasien test set"),
                            color=alt.Color(
                                "Status asli:N",
                                scale=alt.Scale(domain=["Wild-Type", "Mutant"], range=["#7a7a7a", "#c0392b"]),
                                legend=alt.Legend(title="Label asli test set"),
                            ),
                            tooltip=["Status asli", "count()"],
                        )
                    )
                    patient_rule = (
                        alt.Chart(pd.DataFrame({"x": [p_val], "Keterangan": [f"Pasien ini ({p_val:.3f})"]}))
                        .mark_rule(color="#0f2c4d", strokeWidth=3)
                        .encode(x="x:Q", tooltip=["Keterangan"])
                    )
                    thresh_rule = (
                        alt.Chart(pd.DataFrame({"x": [th_val], "Keterangan": [f"Ambang τ ({th_val:.3f})"]}))
                        .mark_rule(color="#d95f02", strokeDash=[6, 4], strokeWidth=2)
                        .encode(x="x:Q", tooltip=["Keterangan"])
                    )
                    st.altair_chart((base_hist + thresh_rule + patient_rule).properties(height=230), width="stretch")

        # ---- Detail 2: Prapemrosesan Otsu & Macenko
        with detail_tabs[2]:
            prep_obj = last_pred["prep"]
            if prep_obj is None:
                st.info("Input berasal dari berkas fitur ekstraksi (.h5/.npz/.npy), sehingga tahap prapemrosesan citra dilewati.")
            else:
                p_m1, p_m2, p_m3, p_m4 = st.columns(4)
                p_m1.metric("Kandidat patch awal", str(prep_obj.total_candidates))
                p_m2.metric("Patch lolos seleksi", str(len(prep_obj.patches)))
                p_m3.metric("Dibuang (jaringan rendah)", str(prep_obj.rejected_tissue))
                p_m4.metric("Dibuang (blur Laplacian)", str(prep_obj.rejected_blur))

                if prep_obj.roi_previews:
                    st.markdown("#### Deteksi area jaringan (HSV Saturation + Otsu)")
                    for roi in prep_obj.roi_previews:
                        rc1, rc2 = st.columns(2)
                        rc1.image(
                            roi["rgb"],
                            caption=f"{roi['name']} ({roi['width']}×{roi['height']} px)",
                            width="stretch",
                            alt="Gambar potongan jaringan sebelum deteksi Otsu",
                        )
                        rc2.image(
                            roi["overlay"],
                            caption=(
                                f"Deteksi jaringan Otsu (ambang S={roi['otsu_threshold']:.1f}, "
                                f"cakupan jaringan={roi['tissue_fraction'] * 100:.1f}%)"
                            ),
                            width="stretch",
                            alt="Overlay kontur hijau hasil deteksi jaringan Otsu",
                        )

                st.markdown("#### Perbandingan sebelum vs sesudah normalisasi warna Macenko")
                ref_info = get_cached_macenko_ref()
                n_preview = min(4, len(prep_obj.patches))
                if ref_info.get("ref_rgb") is not None:
                    st.image(
                        ref_info["ref_rgb"],
                        caption="Patch referensi target warna Macenko (TCGA-LUAD)",
                        width=145,
                        alt="Patch referensi warna Macenko TCGA-LUAD",
                    )
                for idx_p in range(n_preview):
                    p_item = prep_obj.patches[idx_p]
                    mc1, mc2 = st.columns(2)
                    mc1.image(
                        p_item.raw_rgb,
                        caption=f"Sebelum Macenko · {p_item.name} (jaringan {p_item.tissue_fraction * 100:.0f}%, blur {p_item.blur_score:.0f})",
                        width=180,
                        alt=f"Patch asli {p_item.name} sebelum normalisasi",
                    )
                    mc2.image(
                        p_item.norm_rgb,
                        caption=f"Sesudah Macenko · mode: {p_item.macenko_mode}",
                        width=180,
                        alt=f"Patch {p_item.name} sesudah normalisasi Macenko",
                    )

    # -------------------------------------------------------------- Riwayat Prediksi Sesi
    if st.session_state["prediction_history"]:
        st.divider()
        st.subheader("Riwayat prediksi pasien (sesi ini)")
        hist_df = pd.DataFrame(st.session_state["prediction_history"])
        st.dataframe(hist_df, hide_index=True, width="stretch")
        with st.container(horizontal=True):
            st.download_button(
                "Unduh laporan prediksi pasien (CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_pasien_egfr.csv",
                mime="text/csv",
                icon=":material/download:",
                key="dl_pred_history",
            )
            if st.button("Bersihkan riwayat sesi", icon=":material/delete_sweep:", key="clear_pred_history"):
                st.session_state["prediction_history"] = []
                st.session_state["last_prediction"] = None
                st.rerun()

    st.caption(
        "Catatan penting: Modul prediksi ini merupakan prototipe akademik untuk mendemonstrasikan model hasil penelitian skripsi "
        "(AUC uji ResNet50 = 0,673; ViT-S/16 = 0,610) dan **bukan alat diagnosis klinis** pengganti pemeriksaan molekuler EGFR (PCR/NGS)."
    )

# ------------------------------------------------------------------ 2: Dataset
with tab[2]:
    df = load_cases()
    st.subheader("Distribusi dataset dan pembagian data")
    pv = df.pivot_table(index="subset", columns="label", values="case_id", aggfunc="count", margins=True, margins_name="Total")
    st.dataframe(pv, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Jumlah patch per pasien**")
        st.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("n_patch:Q", bin=alt.Bin(maxbins=25), title="Jumlah patch"),
            y=alt.Y("count()", title="Jumlah pasien"),
            color=alt.Color("label:N", scale=alt.Scale(range=["#7a7a7a", "#c0392b"]), legend=alt.Legend(title=None))
        ).properties(height=280), width="stretch")
    with c2:
        st.markdown("**Statistik jumlah patch**")
        s = df["n_patch"].describe()
        st.table(pd.DataFrame({"Nilai": {"Total": f"{int(df.n_patch.sum()):,}".replace(",", "."),
                                          "Rerata": f"{s['mean']:,.0f}".replace(",", "."),
                                          "Median": f"{df.n_patch.median():,.0f}".replace(",", "."),
                                          "Simpangan baku": f"{s['std']:,.0f}".replace(",", "."),
                                          "Minimum": f"{s['min']:,.0f}".replace(",", "."),
                                          "Maksimum": f"{s['max']:,.0f}".replace(",", ".")}}))
    st.subheader("Daftar 200 case")
    f1, f2, f3 = st.columns([1, 1, 2])
    lab = f1.multiselect("Label", sorted(df.label.unique()), default=sorted(df.label.unique()))
    sub = f2.multiselect("Subset", sorted(df.subset.unique()), default=sorted(df.subset.unique()))
    q = f3.text_input("Cari case ID (mis. TCGA-55)")
    v = df[df.label.isin(lab) & df.subset.isin(sub)]
    if q:
        v = v[v.case_id.str.contains(q, case=False)]
    st.caption(f"{len(v)} case ditampilkan")
    st.dataframe(v.reset_index(drop=True), width="stretch", height=380)
    st.download_button("Unduh daftar case (CSV)", v.to_csv(index=False).encode(), "daftar_case_tcga_luad.csv", "text/csv")

# ------------------------------------------------------------------ 3: Hasil utama
with tab[3]:
    st.subheader("5-fold cross-validation (development set, 160 pasien)")
    cv = pd.DataFrame({"Model": ["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"],
                       "AUC per fold (rerata ± SD)": ["0,724 ± 0,171", "0,785 ± 0,099"],
                       "AUC pooled OOF (CI 95%)": ["0,729 (0,637–0,813)", "0,743 (0,659–0,825)"],
                       "AUPRC OOF (CI 95%)": ["0,524 (0,404–0,673)", "0,446 (0,361–0,603)"],
                       "Recall / Spesifisitas OOF": ["0,25 / 0,96", "0,28 / 0,91"]})
    st.dataframe(cv, hide_index=True, width="stretch")
    st.subheader("Held-out test set (40 pasien: 10 Mutant, 30 Wild-Type; ambang 0,5)")
    te = pd.DataFrame({"Model": ["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"],
                       "Akurasi": [0.750, 0.750], "Recall": [0.200, 0.000], "Spesifisitas": [0.933, 1.000],
                       "Precision": ["0,500", "n/a"], "F1": [0.286, 0.000],
                       "AUC (CI 95%)": ["0,673 (0,483–0,850)", "0,610 (0,400–0,803)"], "AUPRC": [0.382, 0.391],
                       "TP/FN/TN/FP": ["2/8/28/2", "0/10/30/0"]})
    st.dataframe(te.style.format({"Akurasi": "{:.3f}", "Recall": "{:.3f}", "Spesifisitas": "{:.3f}", "F1": "{:.3f}", "AUPRC": "{:.3f}"}, decimal=","), hide_index=True, width="stretch")
    long = te.melt(id_vars="Model", value_vars=["Akurasi", "Recall", "Spesifisitas", "F1"], var_name="Metrik", value_name="Nilai")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("Metrik:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)), xOffset="Model:N", y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", scale=alt.Scale(range=[C_RES, C_VIT]), legend=alt.Legend(title=None)),
        tooltip=["Model", "Metrik", "Nilai"]).properties(height=300), width="stretch")
    st.subheader("Uji statistik antarmodel (Δ = ViT-S/16 − ResNet50)")
    st.dataframe(pd.DataFrame({
        "Perbandingan": ["Δ AUC", "Δ accuracy", "Δ sensitivity", "Δ spesifisitas", "Δ F1"],
        "Selisih (CI 95% bootstrap berpasangan)": ["−0,063 (−0,333; +0,200)", "+0,000 (−0,10; +0,10)",
                                                   "−0,200 (−0,50; +0,00)", "+0,067 (+0,00; +0,17)", "−0,286 (−0,57; +0,00)"],
        "Uji": ["DeLong p = 0,645 (z = −0,461)", "McNemar p = 1,000", "–", "–", "–"]}),
        hide_index=True, width="stretch")
    st.info("Dengan hanya 10 pasien Mutant pada test set, daya uji rendah: p besar tidak berarti kedua model setara.")

# ------------------------------------------------------------------ 4: Efisiensi
with tab[4]:
    st.subheader("Efisiensi komputasi (NVIDIA L4, FP16, batch 128, masukan sintetis)")
    ef = pd.DataFrame({"Metrik": ["Parameter terlatih (juta)", "FLOPs backbone per patch (G)", "Peak VRAM inferensi (GB)",
                                  "Peak VRAM pelatihan (GB)", "Throughput ekstraksi (patch/detik)", "Latensi per WSI (detik)"],
                       "ViT-S/16 + ABMIL": [0.39, 9.20, 0.74, 0.76, 1914, 30.98],
                       "ResNet50 + ABMIL": [1.25, 8.17, 1.84, 1.16, 1440, 39.85],
                       "Selisih": ["−68%", "+12,6%", "−60%", "−34%", "+33%", "−22%"]})
    st.dataframe(ef, hide_index=True, width="stretch")
    pick = st.selectbox("Tampilkan grafik untuk metrik", ef.Metrik)
    r = ef[ef.Metrik == pick].iloc[0]
    g = pd.DataFrame({"Model": ["ResNet50", "ViT-S/16"], "Nilai": [r["ResNet50 + ABMIL"], r["ViT-S/16 + ABMIL"]]})
    st.altair_chart(alt.Chart(g).mark_bar().encode(
        x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)), y="Nilai:Q",
        color=alt.Color("Model:N", scale=alt.Scale(domain=["ResNet50", "ViT-S/16"], range=[C_RES, C_VIT]), legend=None),
        tooltip=["Model", "Nilai"]).properties(height=280), width="stretch")
    st.caption("Pengukuran belum mencakup proses end-to-end pada WSI nyata. Selisih parameter berasal dari lapisan proyeksi.")

# ------------------------------------------------------------------ 5: Analisis tambahan
with tab[5]:
    st.subheader("Pengaruh ambang keputusan (test set)")
    th = pd.DataFrame({"Model": ["ResNet50"] * 3 + ["ViT-S/16"] * 3,
                       "Ambang": ["0,5 (utama)", "0,271 (Youden)", "0,254 (Sens. OOF ≥ 0,80)",
                                  "0,5 (utama)", "0,191 (Youden)", "0,106 (Sens. OOF ≥ 0,80)"],
                       "TP/FN/TN/FP": ["2/8/28/2", "4/6/24/6", "4/6/22/8", "0/10/30/0", "3/7/21/9", "8/2/12/18"],
                       "Sensitivity": [0.20, 0.40, 0.40, 0.00, 0.30, 0.80],
                       "Spesifisitas": [0.93, 0.80, 0.73, 1.00, 0.70, 0.40]})
    st.dataframe(th.style.format({"Sensitivity": "{:.2f}", "Spesifisitas": "{:.2f}"}, decimal=","), hide_index=True, width="stretch")
    st.subheader("Lima seed pada ViT-S/16: CE biasa vs CE berbobot")
    seeds = pd.DataFrame({
        "Skenario": ["CE biasa"] * 5 + ["CE berbobot"] * 5, "Seed": [42, 43, 44, 45, 46] * 2,
        "AUC CV": [0.780, 0.769, 0.733, 0.713, 0.790, 0.768, 0.758, 0.719, 0.777, 0.774],
        "AUC test": [0.643, 0.660, 0.657, 0.753, 0.690, 0.643, 0.660, 0.770, 0.807, 0.623],
        "Sensitivity": [0.10, 0.10, 0.00, 0.00, 0.20, 0.50, 0.70, 0.40, 0.60, 0.40],
        "Spesifisitas": [0.967, 0.933, 0.967, 1.000, 0.933, 0.767, 0.333, 0.967, 0.867, 0.800]})
    metrik = st.segmented_control(
        "Metrik",
        ["AUC test", "AUC CV", "Sensitivity", "Spesifisitas"],
        default="AUC test",
        key="seeds_metric_ctrl",
    ) or "AUC test"
    st.altair_chart(alt.Chart(seeds).mark_line(point=True).encode(
        x=alt.X("Seed:O", axis=alt.Axis(labelAngle=0)), y=alt.Y(f"{metrik}:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Skenario:N", scale=alt.Scale(range=["#555555", "#2a9d8f"]), legend=alt.Legend(title=None)),
        tooltip=["Skenario", "Seed", metrik]).properties(height=300), width="stretch")
    with st.expander("Tabel per-run dan ringkasan (rerata ± SD)"):
        st.dataframe(seeds, hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame({
            "Metrik": ["AUC CV per fold (dev)", "AUC pooled OOF (dev)", "AUC test", "AUPRC test", "Accuracy test",
                       "Sensitivity test", "Spesifisitas test"],
            "CE biasa": ["0,757 ± 0,033", "0,699 ± 0,046", "0,681 ± 0,044", "0,452 ± 0,042", "0,740 ± 0,014", "0,080 ± 0,084", "0,960 ± 0,028"],
            "CE berbobot": ["0,759 ± 0,024", "0,690 ± 0,039", "0,701 ± 0,082", "0,570 ± 0,144", "0,690 ± 0,159", "0,520 ± 0,130", "0,747 ± 0,243"],
            "Selisih (p berpasangan)": ["–", "–", "+0,020 (p = 0,543)", "–", "−0,050 (p = 0,508)", "+0,440 (p = 0,004)", "−0,213 (p = 0,105)"]}),
            hide_index=True, width="stretch")
    st.subheader("Baseline non-morfologis (regresi logistik satu prediktor)")
    st.dataframe(pd.DataFrame({"Baseline": ["Jumlah patch", "Site asal jaringan (TSS)"],
                               "AUC CV (rerata ± SD)": ["0,706 ± 0,121", "0,599 ± 0,118"],
                               "AUC test": ["0,677", "0,700"], "Prediktor": ["log(1 + n patch)", "TSS one-hot"]}),
                 hide_index=True, width="stretch")
    tss = pd.DataFrame({"TSS": ["55", "97", "67", "38", "78", "49", "NJ", "73"],
                        "Wild-Type": [2, 10, 1, 1, 22, 18, 9, 7], "Mutant": [10, 7, 3, 3, 3, 3, 0, 0]})
    tss["Total"] = tss["Wild-Type"] + tss["Mutant"]
    tss["% Mutant"] = (tss["Mutant"] / tss["Total"] * 100).round(1)
    st.markdown("**Distribusi label per site (TSS)**")
    st.altair_chart(alt.Chart(tss).mark_bar().encode(
        x=alt.X("TSS:N", sort=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("% Mutant:Q", scale=alt.Scale(domain=[0, 100])),
        tooltip=["TSS", "Wild-Type", "Mutant", "Total", "% Mutant"]).properties(height=260), width="stretch")
    st.dataframe(tss, hide_index=True, width="stretch")
    st.subheader("Karakteristik bobot atensi (median, test set)")
    st.dataframe(pd.DataFrame({
        "Metrik": ["Entropi ternormalisasi", "Entropi ternormalisasi", "Massa atensi 5% teratas", "Massa atensi 5% teratas",
                   "Massa atensi 1% teratas", "Massa atensi 1% teratas"],
        "Model": ["ViT-S/16", "ResNet50"] * 3, "Mutant": [0.559, 0.262, 0.933, 1.000, 0.800, 0.998],
        "Wild-Type": [0.548, 0.296, 0.950, 1.000, 0.837, 0.998], "p (Mann–Whitney)": [0.606, 0.864, 0.408, 0.673, 0.295, 0.839]}),
        hide_index=True, width="stretch")

# ------------------------------------------------------------------ 6: Keterbatasan
with tab[6]:
    st.subheader("Keterbatasan penelitian")
    st.markdown("""
- **Ukuran sampel kecil:** hanya 10 pasien Mutant pada test set; CI 95% AUC sekitar ±0,20 dan daya uji rendah.
- **Faktor perancu site:** site 55 memuat 83,3% Mutant, sedangkan NJ dan 73 tidak memuat Mutant; baseline non-morfologis
  (jumlah patch, TSS) setara dengan model.
- **ResNet50 hanya satu seed:** fitur ResNet50 (47,4 GB, fp16) melampaui kapasitas memori sehingga pengulangan 5 seed
  dan bobot kelas hanya dijalankan untuk ViT-S/16. Hal ini disepakati dengan dosen pembimbing sebagai keterbatasan.
- **Tanpa filter area tumor:** seluruh patch jaringan dipakai, tidak hanya area tumor.
- **Data tunggal (TCGA-LUAD):** belum ada validasi eksternal.
- **Ambang 0,5 dan CrossEntropyLoss tanpa bobot** cenderung memihak kelas mayoritas.
""")
    st.caption(f"Hanya hasil penelitian; bukan alat diagnosis. · {TITLE}")
