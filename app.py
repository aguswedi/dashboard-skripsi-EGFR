"""Dashboard Skripsi Dark Mode: ViT-S/16 vs ResNet50 dalam ABMIL untuk Prediksi Mutasi EGFR pada WSI LUAD.
Dilengkapi navigasi sidebar kiri, panel kontrol uji skenario cepat di sidebar, modul prediksi pasien baru
end-to-end, serta laboratorium simulasi ambang keputusan interaktif pada data nyata TCGA-LUAD.
Seluruh angka bersumber dari naskah skripsi (Bab IV dan Lampiran). Bukan alat diagnosis klinis."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import inference as inf

st.set_page_config(
    page_title="EGFR ABMIL Studio · ViT-S/16 vs ResNet50",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-mode glassmorphic banner & verdict cards (tanpa override warna putih)
st.html("""
<style>
.hero-dark {
    background: radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.20), transparent 42%),
                radial-gradient(circle at 12% 85%, rgba(59, 130, 246, 0.16), transparent 45%),
                linear-gradient(135deg, #0f172a 0%, #111d35 55%, #0c2136 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 16px;
    padding: 1.65rem 1.95rem;
    margin-bottom: 1rem;
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.55);
}
.hero-eyebrow {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 999px;
    padding: 0.2rem 0.75rem;
    margin-bottom: 0.6rem;
}
.hero-dark h1 {
    font-size: 1.8rem;
    line-height: 1.25;
    margin: 0 0 0.4rem 0;
    color: #f8fafc;
    font-weight: 800;
}
.hero-dark p {
    margin: 0.14rem 0;
    color: #94a3b8;
    font-size: 0.94rem;
}
.hero-chips { margin-top: 0.8rem; display: flex; flex-wrap: wrap; gap: 0.45rem; }
.hero-chip {
    display: inline-block;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 999px;
    padding: 0.2rem 0.72rem;
    font-size: 0.79rem;
    color: #e2e8f0;
}
.verdict-mut {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.18), rgba(153, 27, 27, 0.10));
    border: 1px solid rgba(248, 113, 113, 0.45);
    border-left: 5px solid #f87171;
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.75rem;
}
.verdict-wt {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 95, 70, 0.10));
    border: 1px solid rgba(52, 211, 153, 0.45);
    border-left: 5px solid #34d399;
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    margin-bottom: 0.75rem;
}
.verdict-title-mut { color: #fca5a5; font-size: 1.12rem; font-weight: 800; margin: 0 0 0.15rem 0; }
.verdict-title-wt  { color: #6ee7b7; font-size: 1.12rem; font-weight: 800; margin: 0 0 0.15rem 0; }
.verdict-sub       { color: #cbd5e1; font-size: 0.82rem; margin: 0; }
.sb-brand {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.16), rgba(59, 130, 246, 0.06));
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.5rem;
}
.sb-brand-title { color: #f8fafc; font-weight: 800; font-size: 1rem; margin: 0; letter-spacing: -0.01em; }
.sb-brand-sub   { color: #94a3b8; font-size: 0.76rem; margin: 0.15rem 0 0 0; }
</style>
""")

TITLE = (
    "Perbandingan ViT-S/16 dan ResNet50 dalam Attention-Based Multiple Instance Learning "
    "untuk Prediksi Mutasi EGFR pada Whole Slide Image Lung Adenocarcinoma"
)
# Palet warna kontras tinggi untuk Dark Mode
C_RES = "#F59E0B"   # Amber terang untuk ResNet50 + ABMIL
C_VIT = "#38BDF8"   # Sky cyan terang untuk ViT-S/16 + ABMIL
C_MUT = "#F87171"   # Coral merah untuk EGFR Mutant
C_WT = "#64748B"    # Slate untuk Wild-Type
C_OK = "#34D399"    # Emerald hijau

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "kasus.csv"
SAMPLES_DIR = ROOT / "data" / "sample_patches"

SAMPLE_CASES: dict[str, dict[str, str]] = {
    "TCGA-55-A57B — EGFR Mutant (probabilitas tinggi di kedua model)": {
        "folder": "mutant_TCGA-55-A57B",
        "patient_id": "TCGA-55-A57B",
        "tss": "55 (83,3% Mutant di TCGA)",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien LUAD EGFR Mutant (site TSS 55).",
    },
    "TCGA-50-5066 — EGFR Mutant test set (sensitif ambang 0,5 vs Youden)": {
        "folder": "mutant_TCGA-50-5066",
        "patient_id": "TCGA-50-5066",
        "tss": "50",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien Mutant held-out test set (negatif di 0,50; positif di Youden).",
    },
    "TCGA-67-6217 — EGFR Mutant (perbedaan keputusan antarmodel di 0,50)": {
        "folder": "mutant_TCGA-67-6217",
        "patient_id": "TCGA-67-6217",
        "tss": "67 (75,0% Mutant di TCGA)",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien EGFR Mutant (site TSS 67).",
    },
    "TCGA-62-A46V — EGFR Wild-Type test set (konsisten Wild-Type)": {
        "folder": "wildtype_TCGA-62-A46V",
        "patient_id": "TCGA-62-A46V",
        "tss": "62",
        "true_label": "Wild-Type",
        "note": "Sampel 8 patch H&E asli pasien Wild-Type held-out test set.",
    },
}

SAMPLE_KEYS_LIST = list(SAMPLE_CASES.keys())

SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "Skenario 1 · Standar Skripsi (τ = 0,50)": {
        "thresh_mode": "Ambang utama skripsi (0,50)",
        "tau_res": 0.500,
        "tau_vit": 0.500,
        "sample_idx": 0,
        "desc": "Konfigurasi utama Bab IV (τ = 0,50): spesifisitas sangat tinggi (93–100%), sensitivitas konservatif.",
    },
    "Skenario 2 · Optimal Youden OOF (τ = 0,271 / 0,191)": {
        "thresh_mode": "Ambang Youden OOF (ResNet50: 0,271 · ViT-S/16: 0,191)",
        "tau_res": 0.271,
        "tau_vit": 0.191,
        "sample_idx": 1,
        "desc": "Kalibrasi ambang indeks Youden OOF CV untuk memulihkan sensitivitas Mutant (contoh: TCGA-50-5066).",
    },
    "Skenario 3 · Skrining Sensitivitas ≥ 0,80 (τ = 0,254 / 0,106)": {
        "thresh_mode": "Ambang sensitivitas tinggi OOF ≥ 0,80 (ResNet50: 0,254 · ViT-S/16: 0,106)",
        "tau_res": 0.254,
        "tau_vit": 0.106,
        "sample_idx": 1,
        "desc": "Mode skrining sensitivitas tinggi agar pasien Mutant tidak terlewat (Recall ViT-S/16 mencapai 0,80).",
    },
    "Skenario 4 · Uji Pasien Mutant Kuat (TCGA-55-A57B)": {
        "thresh_mode": "Ambang utama skripsi (0,50)",
        "tau_res": 0.500,
        "tau_vit": 0.500,
        "sample_idx": 0,
        "desc": "Uji sampel EGFR Mutant dengan sinyal kuat — kedua model sepakat Mutant bahkan pada τ = 0,50.",
    },
    "Skenario 5 · Uji Pasien Mutant Borderline (TCGA-50-5066)": {
        "thresh_mode": "Ambang Youden OOF (ResNet50: 0,271 · ViT-S/16: 0,191)",
        "tau_res": 0.271,
        "tau_vit": 0.191,
        "sample_idx": 1,
        "desc": "Kasus Mutant test set (P ~0,40–0,45): negatif semu di τ = 0,50, berhasil terdeteksi Mutant di ambang Youden.",
    },
    "Skenario 6 · Uji Pasien Wild-Type (TCGA-62-A46V)": {
        "thresh_mode": "Ambang Youden OOF (ResNet50: 0,271 · ViT-S/16: 0,191)",
        "tau_res": 0.271,
        "tau_vit": 0.191,
        "sample_idx": 3,
        "desc": "Uji spesifisitas pasien Wild-Type test set — kedua model tetap konsisten Wild-Type pada ambang Youden.",
    },
    "Skenario Kustom · Eksplorasi Ambang Manual": {
        "thresh_mode": "Ambang kustom",
        "tau_res": 0.300,
        "tau_vit": 0.250,
        "sample_idx": 2,
        "desc": "Atur nilai ambang τ ResNet50 dan ViT-S/16 secara bebas dari sidebar kiri.",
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


# ---------------------------------------------------------------------------
# Pemuat Data & Resource Model Ter-cache
# ---------------------------------------------------------------------------
@st.cache_data
def load_cases() -> pd.DataFrame:
    return pd.read_csv(DATA)


@st.cache_data
def load_cohort_predictions(split_kind: str = "test") -> pd.DataFrame:
    mapping = (
        [("resnet50", "test_predictions_resnet50.csv"), ("vits16", "test_predictions_vits16.csv")]
        if split_kind == "test"
        else [("resnet50", "cv_predictions_resnet50.csv"), ("vits16", "cv_predictions_vits16.csv")]
    )
    frames = []
    for mk, fn in mapping:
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


# ---------------------------------------------------------------------------
# State Sesi Global
# ---------------------------------------------------------------------------
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None
if "active_tau_res" not in st.session_state:
    st.session_state["active_tau_res"] = 0.500
if "active_tau_vit" not in st.session_state:
    st.session_state["active_tau_vit"] = 0.500
if "active_scenario_name" not in st.session_state:
    st.session_state["active_scenario_name"] = list(SCENARIO_PRESETS.keys())[0]
if "sb_sample_choice" not in st.session_state:
    st.session_state["sb_sample_choice"] = SAMPLE_KEYS_LIST[0]


def resolve_thresholds(mode_label: str, custom_val: float) -> dict[str, float]:
    if mode_label.startswith("Ambang utama"):
        return dict(inf.THRESHOLDS["utama"])
    if mode_label.startswith("Ambang Youden"):
        return dict(inf.THRESHOLDS["youden"])
    if mode_label.startswith("Ambang sensitivitas"):
        return dict(inf.THRESHOLDS["sens80"])
    return {"resnet50": custom_val, "vits16": custom_val}


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, tau: float) -> dict[str, Any]:
    preds = (probs >= tau).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    total = max(len(y_true), 1)
    acc = (tp + tn) / total
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
        "Akurasi": acc,
        "Sensitivity": sens,
        "Spesifisitas": spec,
        "Precision": prec,
        "F1": f1,
    }


def append_history_record(record: dict[str, Any], n_patches: int) -> None:
    hist_row: dict[str, Any] = {
        "Waktu": record["timestamp"],
        "Skenario": record.get("scenario_tag", "Manual"),
        "ID pasien": record["patient_id"],
        "Nama/Inisial": record["patient_name"],
        "Usia": record["age"],
        "Jenis kelamin": record["sex"],
        "Site (TSS)": record["tss"],
        "Sumber input": record["source_mode"],
        "Jumlah patch": n_patches,
    }
    model_outputs = record["results"]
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


def run_sample_case_prediction(
    sample_key: str,
    tau_map: dict[str, float],
    requested_models: list[str],
    use_macenko: bool,
    scenario_tag: str,
    patient_id_override: str | None = None,
    patient_name: str = "Sampel TCGA",
    age: int = 62,
    sex: str = "Tidak dicantumkan",
    note_override: str | None = None,
) -> None:
    s_meta = SAMPLE_CASES[sample_key]
    s_dir = SAMPLES_DIR / s_meta["folder"]
    raw_tuples = [(p.name, p.read_bytes()) for p in sorted(s_dir.glob("*.png"))]
    decoded = inf.decode_uploaded_images(raw_tuples)
    prep_res = inf.preprocess_images(decoded, use_macenko=use_macenko)
    norm_patches = [p.norm_rgb for p in prep_res.patches]

    model_outputs = {}
    for mk in requested_models:
        backbone, tfm = get_cached_backbone(mk)
        abmil_model = get_cached_abmil(mk)
        feats = inf.extract_patch_features(norm_patches, backbone, tfm)
        model_outputs[mk] = inf.predict_from_features(feats, abmil_model, threshold=tau_map[mk])

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scenario_tag": scenario_tag,
        "patient_id": patient_id_override or s_meta["patient_id"],
        "patient_name": patient_name,
        "age": age,
        "sex": sex,
        "tss": s_meta["tss"],
        "note": note_override or s_meta["note"],
        "source_mode": f"Sampel TCGA ({s_meta['patient_id']})",
        "true_label": s_meta["true_label"],
        "threshold_mode": scenario_tag,
        "prep": prep_res,
        "patch_names": [p.name for p in prep_res.patches],
        "results": model_outputs,
    }
    st.session_state["last_prediction"] = record
    append_history_record(record, len(prep_res.patches))


def render_hero(badge_text: str = "Dark Edition · Skripsi Sistem Informasi UTM") -> None:
    st.html(f"""
    <div class="hero-dark">
      <span class="hero-eyebrow">{badge_text}</span>
      <h1>Perbandingan ViT-S/16 dan ResNet50 dalam ABMIL</h1>
      <p>Prediksi Status Mutasi EGFR pada Whole Slide Image H&amp;E Lung Adenocarcinoma (TCGA-LUAD)</p>
      <p>Agus Wedi · NIM 230441100034 · Program Studi Sistem Informasi, Universitas Trunodjoyo Madura</p>
      <div class="hero-chips">
        <span class="hero-chip">200 Pasien TCGA-LUAD</span>
        <span class="hero-chip">11,58 Juta Patch (224×224)</span>
        <span class="hero-chip">Otsu + Macenko + Frozen Backbone</span>
        <span class="hero-chip">Prediksi Pasien &amp; Uji Skenario Live</span>
        <span class="hero-chip">Prototipe Penelitian · Bukan Alat Diagnosis</span>
      </div>
    </div>
    """)


# ===========================================================================
# DEFINISI HALAMAN-HALAMAN APLIKASI
# ===========================================================================
def page_dashboard() -> None:
    render_hero("Overview & Ringkasan Eksekutif")

    with st.grid(4, gap="medium"):
        st.metric("Pasien TCGA-LUAD", "200", "50 Mutant · 150 Wild-Type", delta_color="off", border=True)
        st.metric("Total patch jaringan", "11,58 Juta", "224×224 px · 40× (0,25 µm/px)", delta_color="off", border=True)
        st.metric("AUC uji ResNet50", "0,673", "CI 95%: 0,483–0,850", delta_color="off", border=True)
        st.metric("AUC uji ViT-S/16", "0,610", "Parameter −68% · VRAM −60%", delta_color="off", border=True)

    c_left, c_right = st.columns([1.25, 1], gap="medium")
    with c_left:
        with st.container(border=True):
            st.subheader("Arsitektur pipeline penelitian", icon=":material/account_tree:")
            st.markdown(
                ":blue-badge[:material/image: 1. WSI 40×] → "
                ":green-badge[:material/filter_center_focus: 2. Deteksi Otsu] → "
                ":violet-badge[:material/grid_view: 3. Patch 224×224] → "
                ":orange-badge[:material/palette: 4. Normalisasi Macenko] → "
                ":blue-badge[:material/memory: 5. Backbone Beku] → "
                ":red-badge[:material/hub: 6. Proyeksi 512-D + ABMIL]"
            )
            st.markdown("""
- **Tidak ada perbedaan signifikan** antara kedua model pada *held-out test set* (uji DeLong `p = 0,645`; McNemar `p = 1,000`).
- **Efek ketimpangan kelas (1:3):** pada ambang standar `0,50`, sensitivitas sangat rendah (ResNet50 `0,20`; ViT-S/16 `0,00`), sedangkan kalibrasi ambang **Youden / Sensitivitas OOF ≥ 0,80** meningkatkan deteksi Mutant secara bermakna.
- **Keunggulan efisiensi ViT-S/16:** memangkas parameter terlatih sebesar **68%** (`0,39M` vs `1,25M`), pemakaian VRAM inferensi **−60%**, dan latensi per WSI **−22%**.
- **Kewaspadaan ilmiah:** *baseline* non-morfologis (jumlah patch & kode institusi TSS) mencapai AUC setara model (`0,677–0,700`), mengindikasikan adanya faktor perancu *site*.
""")

    with c_right:
        with st.container(border=True):
            st.subheader("Perbandingan performa utama", icon=":material/leaderboard:")
            ov_df = pd.DataFrame({
                "Model": ["ResNet50 + ABMIL"] * 4 + ["ViT-S/16 + ABMIL"] * 4,
                "Metrik": ["AUC CV (Dev)", "AUC Test", "Spesifisitas Test", "Recall Test (@0,5)"] * 2,
                "Skor": [0.724, 0.673, 0.933, 0.200, 0.785, 0.610, 1.000, 0.000],
            })
            st.altair_chart(
                alt.Chart(ov_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metrik:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Model:N",
                    y=alt.Y("Skor:Q", scale=alt.Scale(domain=[0, 1]), title="Nilai metrik"),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(domain=["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"], range=[C_RES, C_VIT]),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=["Model", "Metrik", alt.Tooltip("Skor:Q", format=".3f")],
                )
                .properties(height=255),
                width="stretch",
            )

    q1, q2 = st.columns(2, gap="medium")
    with q1:
        with st.container(border=True):
            st.markdown("**:material/biotech: Simulasi & prediksi data pasien baru**")
            st.caption(
                "Input identitas pasien dan unggah citra H&E (patch 224×224, potongan jaringan WSI, atau .h5) "
                "untuk memprediksi EGFR Mutant vs Wild-Type lengkap dengan visualisasi atensi patch."
            )
            if st.button("Buka halaman prediksi pasien", type="primary", icon=":material/arrow_forward:", key="dash_go_pred"):
                st.switch_page(pg_prediksi)
    with q2:
        with st.container(border=True):
            st.markdown("**:material/tune: Laboratorium uji skenario & ambang keputusan**")
            st.caption(
                "Eksplorasi dampak perubahan ambang probabilitas τ secara langsung pada 40 pasien test set & 160 pasien CV, "
                "atau jalankan 6 skenario uji langsung dari sidebar kiri."
            )
            if st.button("Buka laboratorium uji skenario", icon=":material/science:", key="dash_go_lab"):
                st.switch_page(pg_skenario)


def page_prediksi() -> None:
    st.subheader("Prediksi status mutasi EGFR pasien baru", icon=":material/biotech:")
    st.caption(
        "Masukkan data klinis pasien dan unggah citra histopatologi H&E (atau jalankan preset dari **Uji Skenario** di sidebar kiri). "
        "Pipeline menjalankan deteksi jaringan Otsu → normalisasi Macenko → ekstraksi fitur backbone → prediksi ABMIL."
    )

    col_form, col_input = st.columns([1, 1.25], gap="medium")

    with col_form:
        with st.container(border=True):
            st.markdown("**:material/badge: 1. Identitas & data klinis pasien**")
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
            st.markdown("**:material/tune: 2. Konfigurasi model & ambang keputusan**")
            model_choice = st.segmented_control(
                "Model prediksi",
                options=["Kedua model", "ViT-S/16 + ABMIL", "ResNet50 + ABMIL"],
                default="Kedua model",
                key="pred_model_choice",
            ) or "Kedua model"

            threshold_mode = st.selectbox(
                "Skema ambang keputusan probabilitas Mutant (τ)",
                [
                    "Ambang utama skripsi (0,50)",
                    "Ambang Youden OOF (ResNet50: 0,271 · ViT-S/16: 0,191)",
                    "Ambang sensitivitas tinggi OOF ≥ 0,80 (ResNet50: 0,254 · ViT-S/16: 0,106)",
                    "Ambang kustom",
                ],
                key="pred_threshold_mode",
            )
            custom_thresh = 0.30
            if threshold_mode == "Ambang kustom":
                custom_thresh = st.slider(
                    "Nilai ambang keputusan kustom (τ)",
                    min_value=0.05,
                    max_value=0.95,
                    value=float(st.session_state.get("active_tau_res", 0.30)),
                    step=0.01,
                    key="pred_custom_thresh",
                )

    with col_input:
        with st.container(border=True):
            st.markdown("**:material/microscope: 3. Sumber citra histopatologi / fitur pasien**")
            input_source = st.segmented_control(
                "Sumber data input",
                options=[
                    "Unggah citra H&E",
                    "Contoh pasien TCGA-LUAD",
                    "Unggah fitur (.h5/.npz/.npy)",
                ],
                default="Unggah citra H&E",
                key="pred_input_source",
            ) or "Unggah citra H&E"

            uploaded_imgs = None
            selected_sample_key = None
            uploaded_feat_file = None
            use_macenko = True
            min_tissue_cfg = 0.70
            blur_cfg = 100.0

            if input_source == "Unggah citra H&E":
                uploaded_imgs = st.file_uploader(
                    "Unggah 1 atau beberapa patch H&E (224×224), potongan gambar jaringan WSI ukuran besar, atau arsip .zip",
                    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "zip"],
                    accept_multiple_files=True,
                    key="pred_img_uploader",
                )
                with st.expander("Pengaturan prapemrosesan citra (Otsu, pemotongan 224×224 & Macenko)", icon=":material/settings:"):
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
                    st.caption(f":green-badge[:material/check: {len(uploaded_imgs)} berkas dipilih] Siap diproses melalui pipeline.")
                else:
                    st.caption(
                        "Tips: Gunakan **Contoh pasien TCGA-LUAD** di atas atau panel **Uji Skenario** di sidebar kiri "
                        "untuk demonstrasi instan menggunakan sampel patch H&E asli penelitian."
                    )

            elif input_source == "Contoh pasien TCGA-LUAD":
                selected_sample_key = st.selectbox(
                    "Pilih sampel pasien dari dataset skripsi",
                    SAMPLE_KEYS_LIST,
                    key="pred_sample_select",
                )
                sample_meta = SAMPLE_CASES[selected_sample_key]
                sample_folder = SAMPLES_DIR / sample_meta["folder"]
                sample_files = sorted(sample_folder.glob("*.png"))
                badge_ref = (
                    f":red-badge[Referensi: {sample_meta['true_label']}]"
                    if sample_meta["true_label"] == "Mutant"
                    else f":green-badge[Referensi: {sample_meta['true_label']}]"
                )
                st.markdown(f"**ID:** `{sample_meta['patient_id']}` · {badge_ref} · **{len(sample_files)} patch** (`224×224`)")
                st.caption(sample_meta["note"])
                use_macenko = st.toggle(
                    "Normalisasi warna Macenko (referensi TCGA-LUAD)",
                    value=True,
                    key="pred_use_macenko_sample",
                )
                if sample_files:
                    st.image(
                        [str(p) for p in sample_files[:4]],
                        caption=[p.name for p in sample_files[:4]],
                        width=120,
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
                st.caption("Menjalankan proyeksi linier 512-D + ABMIL langsung pada matriks fitur seluruh patch satu WSI.")

            run_clicked = st.button(
                "Jalankan prediksi status EGFR",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
                key="run_pred_btn",
            )

    if run_clicked:
        active_thresholds = resolve_thresholds(threshold_mode, custom_thresh)
        requested_models = (
            ["resnet50", "vits16"]
            if model_choice == "Kedua model"
            else (["vits16"] if "ViT" in model_choice else ["resnet50"])
        )
        effective_pid = patient_id_in.strip() or "PAS-TANPA-ID"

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
                    record_feat = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "scenario_tag": threshold_mode,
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
                        "results": {mk: pred_res},
                    }
                    st.session_state["last_prediction"] = record_feat
                    append_history_record(record_feat, len(bag["patch_names"]))
                except Exception as exc:
                    st.error(f"Gagal memproses berkas fitur: {exc}", title="Kesalahan pemrosesan fitur")

        elif input_source == "Contoh pasien TCGA-LUAD" and selected_sample_key:
            try:
                with st.spinner("Menjalankan prapemrosesan Macenko, ekstraksi fitur backbone, dan prediksi ABMIL..."):
                    s_meta = SAMPLE_CASES[selected_sample_key]
                    pid_used = s_meta["patient_id"] if effective_pid == "PAS-001" else effective_pid
                    run_sample_case_prediction(
                        sample_key=selected_sample_key,
                        tau_map=active_thresholds,
                        requested_models=requested_models,
                        use_macenko=use_macenko,
                        scenario_tag=threshold_mode,
                        patient_id_override=pid_used,
                        patient_name=patient_name_in.strip() or "Sampel TCGA",
                        age=int(patient_age_in),
                        sex=patient_sex_in,
                        note_override=patient_note_in.strip() or s_meta["note"],
                    )
            except Exception as exc:
                st.error(f"Gagal memproses sampel pasien: {exc}", title="Kesalahan inferensi")

        else:
            if not uploaded_imgs:
                st.warning(
                    "Silakan unggah minimal satu citra histopatologi H&E (atau pilih **Contoh pasien TCGA-LUAD** / **Uji Skenario** di sidebar kiri).",
                    title="Citra belum diunggah",
                )
            else:
                try:
                    with st.spinner("Menjalankan prapemrosesan Otsu & Macenko, ekstraksi fitur backbone, dan prediksi ABMIL..."):
                        raw_tuples = [(f.name, f.getvalue()) for f in uploaded_imgs]
                        decoded_imgs = inf.decode_uploaded_images(raw_tuples)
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
                            model_outputs[mk] = inf.predict_from_features(
                                feats, abmil_model, threshold=active_thresholds[mk]
                            )
                    record_up = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "scenario_tag": threshold_mode,
                        "patient_id": effective_pid,
                        "patient_name": patient_name_in.strip() or "–",
                        "age": int(patient_age_in),
                        "sex": patient_sex_in,
                        "tss": patient_tss_in,
                        "note": patient_note_in.strip() or "–",
                        "source_mode": f"Unggahan citra ({len(uploaded_imgs)} berkas)",
                        "true_label": None,
                        "threshold_mode": threshold_mode,
                        "prep": prep_res,
                        "patch_names": [p.name for p in prep_res.patches],
                        "results": model_outputs,
                    }
                    st.session_state["last_prediction"] = record_up
                    append_history_record(record_up, len(prep_res.patches))
                except Exception as exc:
                    st.error(f"Gagal memproses citra pasien: {exc}", title="Kesalahan inferensi")

    # -------------------------------------------------------------- Panel Hasil Prediksi
    last_pred = st.session_state.get("last_prediction")
    if last_pred is not None:
        st.space("small")
        with st.container(border=True):
            st.subheader(f"Hasil prediksi pasien: {last_pred['patient_id']}", icon=":material/clinical_notes:")
            badges_md = (
                f":blue-badge[:material/tune: {last_pred.get('scenario_tag', last_pred['threshold_mode'])}] "
                f":violet-badge[:material/grid_view: {len(last_pred['patch_names'])} patch dianalisis]"
            )
            if last_pred.get("true_label"):
                ref_color = "red" if last_pred["true_label"] == "Mutant" else "green"
                badges_md += f" :{ref_color}-badge[:material/verified: Label referensi: {last_pred['true_label']}]"
            st.markdown(badges_md)
            st.caption(
                f"Nama/Inisial: **{last_pred['patient_name']}** · Usia/JK: **{last_pred['age']} thn / {last_pred['sex']}** · "
                f"Site (TSS): **{last_pred['tss']}** · Sumber: **{last_pred['source_mode']}** · Waktu: `{last_pred['timestamp']}`"
            )

            if last_pred["prep"] is not None and last_pred["prep"].used_fallback_keep:
                st.warning(
                    "Potongan gambar berada di bawah ambang filter jaringan/blur ketat; sistem otomatis mengambil patch "
                    "dengan cakupan jaringan tertinggi agar prediksi tetap berjalan.",
                    title="Filter adaptif diaktifkan",
                )

            res_dict: dict[str, dict[str, Any]] = last_pred["results"]
            model_keys_shown = list(res_dict.keys())
            pred_cols = st.columns(len(model_keys_shown), gap="medium")

            for col, mk in zip(pred_cols, model_keys_shown):
                r = res_dict[mk]
                m_title = inf.MODEL_LABELS[mk]
                is_mut = r["pred_label"] == "Mutant"
                v_cls = "verdict-mut" if is_mut else "verdict-wt"
                t_cls = "verdict-title-mut" if is_mut else "verdict-title-wt"
                verdict_str = "EGFR Mutant (Terdeteksi Mutasi)" if is_mut else "EGFR Wild-Type (Tanpa Mutasi)"

                with col:
                    with st.container(border=True):
                        st.markdown(f"**{m_title}**")
                        st.html(
                            f'<div class="{v_cls}">'
                            f'<p class="{t_cls}">{verdict_str}</p>'
                            f'<p class="verdict-sub">Keputusan pada ambang τ = {r["threshold"]:.3f} '
                            f'({"P(Mutant) ≥ τ" if is_mut else "P(Mutant) < τ"})</p></div>'
                        )
                        mc1, mc2 = st.columns(2)
                        mc1.metric("P(EGFR Mutant)", f"{r['prob_mutant'] * 100:.2f}%".replace(".", ","), border=True)
                        mc2.metric("P(Wild-Type)", f"{r['prob_wildtype'] * 100:.2f}%".replace(".", ","), border=True)
                        st.progress(min(max(r["prob_mutant"], 0.0), 1.0), text=f"Skor probabilitas Mutant = {r['prob_mutant']:.4f}")

                        t_u = inf.THRESHOLDS["utama"][mk]
                        t_y = inf.THRESHOLDS["youden"][mk]
                        t_s = inf.THRESHOLDS["sens80"][mk]
                        b_u = ":red-badge[Mutant]" if r["prob_mutant"] >= t_u else ":green-badge[Wild-Type]"
                        b_y = ":red-badge[Mutant]" if r["prob_mutant"] >= t_y else ":green-badge[Wild-Type]"
                        b_s = ":red-badge[Mutant]" if r["prob_mutant"] >= t_s else ":green-badge[Wild-Type]"
                        st.markdown(
                            f"Utama (`{t_u:.2f}`): {b_u} · Youden (`{t_y:.3f}`): {b_y} · Sens≥0,80 (`{t_s:.3f}`): {b_s}"
                        )

            if len(model_keys_shown) == 2:
                r_res, r_vit = res_dict["resnet50"], res_dict["vits16"]
                diff_p = abs(r_res["prob_mutant"] - r_vit["prob_mutant"])
                if r_res["pred_label"] == r_vit["pred_label"]:
                    st.success(
                        f"Kedua arsitektur sepakat memprediksi **EGFR {r_res['pred_label']}** pada skema ambang aktif "
                        f"(selisih probabilitas |ΔP| = `{diff_p:.4f}`).",
                        title="Konsensus antarmodel: Sepakat",
                        icon=":material/verified:",
                    )
                else:
                    st.warning(
                        f"**ResNet50 + ABMIL → {r_res['pred_label']}** (`P = {r_res['prob_mutant']:.4f}`, τ = `{r_res['threshold']:.3f}`) "
                        f"sedangkan **ViT-S/16 + ABMIL → {r_vit['pred_label']}** (`P = {r_vit['prob_mutant']:.4f}`, τ = `{r_vit['threshold']:.3f}`). "
                        f"Periksa bobot atensi patch dan posisi terhadap ambang keputusan di bawah.",
                        title="Konsensus antarmodel: Berbeda keputusan",
                        icon=":material/compare_arrows:",
                    )

        detail_tabs = st.tabs([
            ":material/visibility: Interpretasi atensi ABMIL",
            ":material/bar_chart: Posisi pada distribusi test set",
            ":material/palette: Prapemrosesan (Otsu & Macenko)",
        ])

        with detail_tabs[0]:
            prep_obj: inf.PreprocessResult | None = last_pred["prep"]
            for mk in model_keys_shown:
                r = res_dict[mk]
                attn = r["attention"]
                with st.container(border=True):
                    st.markdown(f"#### Analisis bobot atensi — {inf.MODEL_LABELS[mk]}")
                    ac1, ac2, ac3 = st.columns(3)
                    ac1.metric("Jumlah patch dalam bag", f"{r['n_patches']:,}".replace(",", "."), border=True)
                    ac2.metric("Entropi atensi ternormalisasi", f"{r['entropy_norm']:.3f}".replace(".", ","), border=True)
                    ac3.metric("Massa atensi 5% patch teratas", f"{r['top5_pct_mass'] * 100:.1f}%".replace(".", ","), border=True)

                    order = np.argsort(attn)[::-1]
                    top_k = min(6, len(attn))
                    if prep_obj is not None and len(prep_obj.patches) == len(attn):
                        st.caption(f"{top_k} patch H&E dengan bobot atensi tertinggi pada {inf.MODEL_LABELS[mk]}:")
                        top_imgs = [prep_obj.patches[idx].norm_rgb for idx in order[:top_k]]
                        top_caps = [
                            f"#{rk} · a={attn[idx] * 100:.2f}% · {prep_obj.patches[idx].name[:18]}"
                            for rk, idx in enumerate(order[:top_k], start=1)
                        ]
                        st.image(
                            top_imgs,
                            caption=top_caps,
                            width=140,
                            alt=[f"Patch atensi peringkat {rk}" for rk in range(1, top_k + 1)],
                        )

                        for roi in prep_obj.roi_previews:
                            hm = inf.build_roi_attention_heatmap(roi["rgb"], prep_obj.patches, attn, roi["name"])
                            if hm is not None:
                                st.markdown(f"**Peta panas (heatmap) spasial atensi ABMIL pada `{roi['name']}`**")
                                hc1, hc2 = st.columns(2)
                                hc1.image(roi["rgb"], caption="Potongan jaringan asli", width="stretch", alt="Citra ROI asli")
                                hc2.image(
                                    hm,
                                    caption=f"Attention heatmap ({inf.MODEL_LABELS[mk]})",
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
                        st.altair_chart(
                            alt.Chart(attn_df)
                            .mark_bar(color=C_RES if mk == "resnet50" else C_VIT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                            .encode(
                                x=alt.X("Peringkat:O", title="Peringkat patch", axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("Bobot atensi:Q", title="Bobot atensi (softmax)"),
                                tooltip=["Peringkat", "Patch", alt.Tooltip("Bobot atensi:Q", format=".5f")],
                            )
                            .properties(height=200),
                            width="stretch",
                        )

        with detail_tabs[1]:
            dist_df = load_cohort_predictions("test")
            if dist_df.empty:
                st.caption("Data distribusi test set tidak tersedia.")
            else:
                for mk in model_keys_shown:
                    sub_dist = dist_df[dist_df["model_key"] == mk]
                    if sub_dist.empty:
                        continue
                    r = res_dict[mk]
                    p_val, th_val = r["prob_mutant"], r["threshold"]
                    pct_rank = float((sub_dist["prob_mutant"] <= p_val).mean() * 100.0)
                    with st.container(border=True):
                        st.markdown(
                            f"**{inf.MODEL_LABELS[mk]}** — Skor pasien `{p_val:.4f}` berada pada persentil ke-**{pct_rank:.1f}%** "
                            f"dari 40 pasien *held-out test set* (garis putih = pasien ini; garis putus oranye = ambang τ `{th_val:.3f}`)."
                        )
                        base_hist = (
                            alt.Chart(sub_dist)
                            .mark_bar(opacity=0.8)
                            .encode(
                                x=alt.X("prob_mutant:Q", bin=alt.Bin(step=0.05), scale=alt.Scale(domain=[0, 1]), title="Probabilitas Mutant"),
                                y=alt.Y("count()", title="Jumlah pasien test set"),
                                color=alt.Color(
                                    "Status asli:N",
                                    scale=alt.Scale(domain=["Wild-Type", "Mutant"], range=[C_WT, C_MUT]),
                                    legend=alt.Legend(orient="top", title="Label asli test set"),
                                ),
                                tooltip=["Status asli", "count()"],
                            )
                        )
                        patient_rule = (
                            alt.Chart(pd.DataFrame({"x": [p_val], "Info": [f"Pasien ini ({p_val:.3f})"]}))
                            .mark_rule(color="#F8FAFC", strokeWidth=3)
                            .encode(x="x:Q", tooltip=["Info"])
                        )
                        thresh_rule = (
                            alt.Chart(pd.DataFrame({"x": [th_val], "Info": [f"Ambang τ ({th_val:.3f})"]}))
                            .mark_rule(color="#FBBF24", strokeDash=[6, 4], strokeWidth=2)
                            .encode(x="x:Q", tooltip=["Info"])
                        )
                        st.altair_chart((base_hist + thresh_rule + patient_rule).properties(height=220), width="stretch")

        with detail_tabs[2]:
            prep_obj = last_pred["prep"]
            if prep_obj is None:
                st.caption("Input berasal dari berkas fitur ekstraksi (.h5/.npz/.npy), sehingga tahap prapemrosesan citra dilewati.")
            else:
                with st.grid(4, gap="small"):
                    st.metric("Kandidat patch awal", str(prep_obj.total_candidates), border=True)
                    st.metric("Patch lolos seleksi", str(len(prep_obj.patches)), border=True)
                    st.metric("Dibuang (jaringan rendah)", str(prep_obj.rejected_tissue), border=True)
                    st.metric("Dibuang (blur Laplacian)", str(prep_obj.rejected_blur), border=True)

                if prep_obj.roi_previews:
                    with st.container(border=True):
                        st.markdown("#### Deteksi area jaringan (HSV Saturation + Otsu)")
                        for roi in prep_obj.roi_previews:
                            rc1, rc2 = st.columns(2)
                            rc1.image(
                                roi["rgb"],
                                caption=f"{roi['name']} ({roi['width']}×{roi['height']} px)",
                                width="stretch",
                                alt="Gambar potongan jaringan asli",
                            )
                            rc2.image(
                                roi["overlay"],
                                caption=f"Mask Otsu (ambang S={roi['otsu_threshold']:.1f}, jaringan={roi['tissue_fraction'] * 100:.1f}%)",
                                width="stretch",
                                alt="Overlay deteksi jaringan Otsu",
                            )

                with st.container(border=True):
                    st.markdown("#### Perbandingan sebelum vs sesudah normalisasi warna Macenko")
                    ref_info = get_cached_macenko_ref()
                    if ref_info.get("ref_rgb") is not None:
                        st.image(
                            ref_info["ref_rgb"],
                            caption="Patch referensi target warna Macenko (TCGA-LUAD)",
                            width=135,
                            alt="Patch referensi warna Macenko TCGA-LUAD",
                        )
                    for idx_p in range(min(4, len(prep_obj.patches))):
                        p_item = prep_obj.patches[idx_p]
                        mc1, mc2 = st.columns(2)
                        mc1.image(
                            p_item.raw_rgb,
                            caption=f"Sebelum Macenko · {p_item.name} (jaringan {p_item.tissue_fraction * 100:.0f}%, blur {p_item.blur_score:.0f})",
                            width=175,
                            alt=f"Patch {p_item.name} sebelum normalisasi",
                        )
                        mc2.image(
                            p_item.norm_rgb,
                            caption=f"Sesudah Macenko · mode: {p_item.macenko_mode}",
                            width=175,
                            alt=f"Patch {p_item.name} sesudah normalisasi Macenko",
                        )

    if st.session_state["prediction_history"]:
        st.space("small")
        with st.container(border=True):
            st.subheader("Riwayat prediksi pasien (sesi aktif)", icon=":material/history:")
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


def page_skenario() -> None:
    st.subheader("Laboratorium uji skenario & simulasi ambang keputusan", icon=":material/tune:")
    st.caption(
        "Uji bagaimana perubahan ambang keputusan probabilitas Mutant (τ) memengaruhi matriks konfusi, sensitivitas, "
        "dan spesifisitas kedua model secara real-time pada data prediksi asli penelitian."
    )

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1, 1], gap="medium")
    with ctrl1:
        cohort_choice = st.segmented_control(
            "Kohort evaluasi",
            options=["Held-out test set (40 pasien)", "5-fold OOF CV (160 pasien)"],
            default="Held-out test set (40 pasien)",
            key="lab_cohort_choice",
        ) or "Held-out test set (40 pasien)"
    with ctrl2:
        tau_res = st.slider(
            "Ambang τ ResNet50 + ABMIL",
            min_value=0.05,
            max_value=0.95,
            value=float(st.session_state["active_tau_res"]),
            step=0.005,
            format="%.3f",
            key="lab_tau_res_slider",
        )
        st.session_state["active_tau_res"] = tau_res
    with ctrl3:
        tau_vit = st.slider(
            "Ambang τ ViT-S/16 + ABMIL",
            min_value=0.05,
            max_value=0.95,
            value=float(st.session_state["active_tau_vit"]),
            step=0.005,
            format="%.3f",
            key="lab_tau_vit_slider",
        )
        st.session_state["active_tau_vit"] = tau_vit

    split_key = "test" if "40" in cohort_choice else "cv"
    df_cohort = load_cohort_predictions(split_key)
    if df_cohort.empty:
        st.warning("Berkas prediksi kohort belum tersedia.")
        return

    tau_by_model = {"resnet50": tau_res, "vits16": tau_vit}
    summary_rows = []
    cm_cols = st.columns(2, gap="medium")

    for col, mk in zip(cm_cols, ("resnet50", "vits16")):
        sub = df_cohort[df_cohort["model_key"] == mk]
        y_true = sub["label"].to_numpy(dtype=int)
        probs = sub["prob_mutant"].to_numpy(dtype=float)
        m = compute_binary_metrics(y_true, probs, tau_by_model[mk])
        prec_str = f"{m['Precision']:.3f}".replace(".", ",") if not np.isnan(m["Precision"]) else "n/a"
        summary_rows.append({
            "Model": inf.MODEL_LABELS[mk],
            "Ambang (τ)": f"{tau_by_model[mk]:.3f}".replace(".", ","),
            "Akurasi": round(m["Akurasi"], 3),
            "Sensitivity (Recall)": round(m["Sensitivity"], 3),
            "Spesifisitas": round(m["Spesifisitas"], 3),
            "Precision": prec_str,
            "F1-Score": round(m["F1"], 3),
            "TP / FN / TN / FP": f"{m['TP']} / {m['FN']} / {m['TN']} / {m['FP']}",
        })

        with col:
            with st.container(border=True):
                st.markdown(f"**{inf.MODEL_LABELS[mk]}** · `:blue-badge[τ = {tau_by_model[mk]:.3f}]`")
                k1, k2, k3 = st.columns(3)
                k1.metric("Sensitivity", f"{m['Sensitivity'] * 100:.1f}%".replace(".", ","), border=True)
                k2.metric("Spesifisitas", f"{m['Spesifisitas'] * 100:.1f}%".replace(".", ","), border=True)
                k3.metric("F1-Score", f"{m['F1']:.3f}".replace(".", ","), border=True)

                cm_df = pd.DataFrame([
                    {"Aktual": "Mutant (1)", "Prediksi": "Pred: Mutant", "Jumlah": m["TP"], "Tipe": "TP"},
                    {"Aktual": "Mutant (1)", "Prediksi": "Pred: Wild-Type", "Jumlah": m["FN"], "Tipe": "FN"},
                    {"Aktual": "Wild-Type (0)", "Prediksi": "Pred: Mutant", "Jumlah": m["FP"], "Tipe": "FP"},
                    {"Aktual": "Wild-Type (0)", "Prediksi": "Pred: Wild-Type", "Jumlah": m["TN"], "Tipe": "TN"},
                ])
                cm_df["Label sel"] = cm_df["Tipe"] + ": " + cm_df["Jumlah"].astype(str)
                base_cm = alt.Chart(cm_df).encode(
                    x=alt.X("Prediksi:N", title="Keputusan model", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Aktual:N", title="Status EGFR aktual"),
                )
                rect = base_cm.mark_rect(cornerRadius=8, stroke="#0B1120", strokeWidth=3).encode(
                    color=alt.Color(
                        "Jumlah:Q",
                        scale=alt.Scale(range=["#131C31", "#1D4ED8" if mk == "vits16" else "#B45309"]),
                        legend=None,
                    ),
                    tooltip=["Aktual", "Prediksi", "Tipe", "Jumlah"],
                )
                txt = base_cm.mark_text(fontSize=15, fontWeight="bold", color="#F8FAFC").encode(text="Label sel:N")
                st.altair_chart((rect + txt).properties(height=195), width="stretch")

    with st.container(border=True):
        st.subheader("Perbandingan metrik pada skenario aktif", icon=":material/table_chart:")
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    # Kurva trade-off Sensitivity vs Specificity lintas ambang 0.05..0.95
    curve_rows = []
    taus_grid = np.linspace(0.05, 0.95, 46)
    for mk in ("resnet50", "vits16"):
        sub = df_cohort[df_cohort["model_key"] == mk]
        y_t = sub["label"].to_numpy(dtype=int)
        p_t = sub["prob_mutant"].to_numpy(dtype=float)
        for t_g in taus_grid:
            mm = compute_binary_metrics(y_t, p_t, float(t_g))
            curve_rows.append({"Model": inf.MODEL_LABELS[mk], "Ambang": float(t_g), "Metrik": "Sensitivity", "Nilai": mm["Sensitivity"]})
            curve_rows.append({"Model": inf.MODEL_LABELS[mk], "Ambang": float(t_g), "Metrik": "Spesifisitas", "Nilai": mm["Spesifisitas"]})
            curve_rows.append({"Model": inf.MODEL_LABELS[mk], "Ambang": float(t_g), "Metrik": "F1-Score", "Nilai": mm["F1"]})

    with st.container(border=True):
        st.subheader("Kurva trade-off sensitivitas, spesifisitas & F1 lintas ambang (τ)", icon=":material/timeline:")
        curve_df = pd.DataFrame(curve_rows)
        st.altair_chart(
            alt.Chart(curve_df)
            .mark_line(strokeWidth=2.4)
            .encode(
                x=alt.X("Ambang:Q", title="Ambang keputusan τ", scale=alt.Scale(domain=[0.05, 0.95])),
                y=alt.Y("Nilai:Q", title="Nilai metrik", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(domain=["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"], range=[C_RES, C_VIT]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                strokeDash=alt.StrokeDash("Metrik:N", legend=alt.Legend(orient="top", title="Metrik")),
                tooltip=["Model", "Metrik", alt.Tooltip("Ambang:Q", format=".3f"), alt.Tooltip("Nilai:Q", format=".3f")],
            )
            .properties(height=280),
            width="stretch",
        )

    # Tabel pasien per individu pada skenario aktif
    with st.expander("Lihat keputusan tingkat pasien pada skenario ambang ini", icon=":material/person_search:"):
        r_sub = df_cohort[df_cohort["model_key"] == "resnet50"][["patient", "Status asli", "prob_mutant"]].rename(
            columns={"prob_mutant": "P(Mutant) ResNet50"}
        )
        v_sub = df_cohort[df_cohort["model_key"] == "vits16"][["patient", "prob_mutant"]].rename(
            columns={"prob_mutant": "P(Mutant) ViT-S/16"}
        )
        merged_p = r_sub.merge(v_sub, on="patient")
        merged_p["Keputusan ResNet50"] = np.where(merged_p["P(Mutant) ResNet50"] >= tau_res, "Mutant", "Wild-Type")
        merged_p["Keputusan ViT-S/16"] = np.where(merged_p["P(Mutant) ViT-S/16"] >= tau_vit, "Mutant", "Wild-Type")
        st.dataframe(merged_p, hide_index=True, width="stretch")


def page_dataset() -> None:
    df = load_cases()
    st.subheader("Distribusi dataset TCGA-LUAD dan pembagian data", icon=":material/database:")
    with st.container(border=True):
        pv = df.pivot_table(index="subset", columns="label", values="case_id", aggfunc="count", margins=True, margins_name="Total")
        st.dataframe(pv, width="stretch")

    c1, c2 = st.columns([1.3, 1], gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Sebaran jumlah patch per pasien**")
            st.altair_chart(
                alt.Chart(df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("n_patch:Q", bin=alt.Bin(maxbins=25), title="Jumlah patch per slide"),
                    y=alt.Y("count()", title="Jumlah pasien"),
                    color=alt.Color(
                        "label:N",
                        scale=alt.Scale(domain=["Wild-Type", "Mutant"], range=[C_WT, C_MUT]),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=["label", "count()"],
                )
                .properties(height=280),
                width="stretch",
            )
    with c2:
        with st.container(border=True):
            st.markdown("**Statistik deskriptif jumlah patch**")
            s = df["n_patch"].describe()
            st.table(
                pd.DataFrame({
                    "Nilai": {
                        "Total patch": f"{int(df.n_patch.sum()):,}".replace(",", "."),
                        "Rerata per pasien": f"{s['mean']:,.0f}".replace(",", "."),
                        "Median per pasien": f"{df.n_patch.median():,.0f}".replace(",", "."),
                        "Simpangan baku": f"{s['std']:,.0f}".replace(",", "."),
                        "Minimum": f"{s['min']:,.0f}".replace(",", "."),
                        "Maksimum": f"{s['max']:,.0f}".replace(",", "."),
                    }
                })
            )

    with st.container(border=True):
        st.subheader("Daftar 200 pasien TCGA-LUAD", icon=":material/manage_search:")
        f1, f2, f3 = st.columns([1, 1, 1.8])
        lab = f1.multiselect("Filter label", sorted(df.label.unique()), default=sorted(df.label.unique()), key="ds_lab")
        sub = f2.multiselect("Filter subset", sorted(df.subset.unique()), default=sorted(df.subset.unique()), key="ds_sub")
        q = f3.text_input("Cari Case ID (mis. TCGA-55)", key="ds_q")
        v = df[df.label.isin(lab) & df.subset.isin(sub)]
        if q:
            v = v[v.case_id.str.contains(q, case=False)]
        st.caption(f"Menampilkan **{len(v)}** dari 200 case")
        st.dataframe(v.reset_index(drop=True), width="stretch", height=360)
        st.download_button(
            "Unduh daftar case (CSV)",
            v.to_csv(index=False).encode("utf-8"),
            "daftar_case_tcga_luad.csv",
            "text/csv",
            icon=":material/download:",
        )


def page_evaluasi() -> None:
    st.subheader("Evaluasi performa model & uji statistik", icon=":material/analytics:")
    with st.container(border=True):
        st.markdown("#### 5-fold cross-validation (development set, 160 pasien)")
        cv = pd.DataFrame({
            "Model": ["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"],
            "AUC per fold (rerata ± SD)": ["0,724 ± 0,171", "0,785 ± 0,099"],
            "AUC pooled OOF (CI 95%)": ["0,729 (0,637–0,813)", "0,743 (0,659–0,825)"],
            "AUPRC OOF (CI 95%)": ["0,524 (0,404–0,673)", "0,446 (0,361–0,603)"],
            "Recall / Spesifisitas OOF": ["0,25 / 0,96", "0,28 / 0,91"],
        })
        st.dataframe(cv, hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("#### Held-out test set (40 pasien: 10 Mutant, 30 Wild-Type; ambang 0,50)")
        te = pd.DataFrame({
            "Model": ["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"],
            "Akurasi": [0.750, 0.750],
            "Recall": [0.200, 0.000],
            "Spesifisitas": [0.933, 1.000],
            "Precision": ["0,500", "n/a"],
            "F1": [0.286, 0.000],
            "AUC (CI 95%)": ["0,673 (0,483–0,850)", "0,610 (0,400–0,803)"],
            "AUPRC": [0.382, 0.391],
            "TP/FN/TN/FP": ["2/8/28/2", "0/10/30/0"],
        })
        st.dataframe(
            te.style.format({"Akurasi": "{:.3f}", "Recall": "{:.3f}", "Spesifisitas": "{:.3f}", "F1": "{:.3f}", "AUPRC": "{:.3f}"}, decimal=","),
            hide_index=True,
            width="stretch",
        )
        long = te.melt(id_vars="Model", value_vars=["Akurasi", "Recall", "Spesifisitas", "F1"], var_name="Metrik", value_name="Nilai")
        st.altair_chart(
            alt.Chart(long)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Metrik:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Model:N",
                y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(domain=["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"], range=[C_RES, C_VIT]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Model", "Metrik", alt.Tooltip("Nilai:Q", format=".3f")],
            )
            .properties(height=280),
            width="stretch",
        )

    with st.container(border=True):
        st.markdown("#### Uji statistik berpasangan antarmodel (Δ = ViT-S/16 − ResNet50)")
        st.dataframe(
            pd.DataFrame({
                "Perbandingan": ["Δ AUC", "Δ accuracy", "Δ sensitivity", "Δ spesifisitas", "Δ F1"],
                "Selisih (CI 95% bootstrap berpasangan)": [
                    "−0,063 (−0,333; +0,200)",
                    "+0,000 (−0,10; +0,10)",
                    "−0,200 (−0,50; +0,00)",
                    "+0,067 (+0,00; +0,17)",
                    "−0,286 (−0,57; +0,00)",
                ],
                "Uji hipotesis": ["DeLong p = 0,645 (z = −0,461)", "McNemar p = 1,000", "–", "–", "–"],
            }),
            hide_index=True,
            width="stretch",
        )
        st.info(
            "Dengan hanya 10 pasien Mutant pada test set, daya uji statistik rendah: nilai p besar berarti belum cukup bukti adanya perbedaan, bukan bukti kesetaraan.",
            title="Interpretasi daya uji statistik",
            icon=":material/info:",
        )


def page_efisiensi() -> None:
    st.subheader("Efisiensi komputasi (NVIDIA L4, FP16, batch 128)", icon=":material/speed:")
    with st.grid(4, gap="medium"):
        st.metric("Parameter terlatih ViT", "0,39 Juta", "-68% vs ResNet50", delta_color="normal", border=True)
        st.metric("Peak VRAM inferensi", "0,74 GB", "-60% vs ResNet50", delta_color="normal", border=True)
        st.metric("Throughput ekstraksi", "1.914 patch/s", "+33% vs ResNet50", delta_color="normal", border=True)
        st.metric("Latensi per WSI", "30,98 dtk", "-22% vs ResNet50", delta_color="normal", border=True)

    ef = pd.DataFrame({
        "Metrik": [
            "Parameter terlatih (juta)",
            "FLOPs backbone per patch (G)",
            "Peak VRAM inferensi (GB)",
            "Peak VRAM pelatihan (GB)",
            "Throughput ekstraksi (patch/detik)",
            "Latensi per WSI (detik)",
        ],
        "ViT-S/16 + ABMIL": [0.39, 9.20, 0.74, 0.76, 1914, 30.98],
        "ResNet50 + ABMIL": [1.25, 8.17, 1.84, 1.16, 1440, 39.85],
        "Selisih (ViT vs ResNet)": ["−68%", "+12,6%", "−60%", "−34%", "+33%", "−22%"],
    })
    with st.container(border=True):
        st.dataframe(ef, hide_index=True, width="stretch")
        pick = st.selectbox("Visualisasikan perbandingan metrik", ef.Metrik, key="ef_pick")
        r = ef[ef.Metrik == pick].iloc[0]
        g = pd.DataFrame({"Model": ["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"], "Nilai": [r["ResNet50 + ABMIL"], r["ViT-S/16 + ABMIL"]]})
        st.altair_chart(
            alt.Chart(g)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=72)
            .encode(
                x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Nilai:Q", title=pick),
                color=alt.Color("Model:N", scale=alt.Scale(domain=["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"], range=[C_RES, C_VIT]), legend=None),
                tooltip=["Model", "Nilai"],
            )
            .properties(height=270),
            width="stretch",
        )
        st.caption("Selisih parameter terlatih berasal dari lapisan proyeksi linier (384×512 pada ViT-S/16 vs 2048×512 pada ResNet50).")


def page_analisis() -> None:
    st.subheader("Analisis tambahan & keterbatasan penelitian", icon=":material/science:")

    sub_t = st.tabs([
        ":material/balance: Ambang & 5 seed CE berbobot",
        ":material/domain: Baseline non-morfologis & TSS",
        ":material/center_focus_strong: Karakteristik atensi",
        ":material/warning: Keterbatasan penelitian",
    ])

    with sub_t[0]:
        with st.container(border=True):
            st.markdown("#### Pengaruh ambang keputusan pada held-out test set")
            th = pd.DataFrame({
                "Model": ["ResNet50"] * 3 + ["ViT-S/16"] * 3,
                "Ambang": [
                    "0,5 (utama)",
                    "0,271 (Youden)",
                    "0,254 (Sens. OOF ≥ 0,80)",
                    "0,5 (utama)",
                    "0,191 (Youden)",
                    "0,106 (Sens. OOF ≥ 0,80)",
                ],
                "TP/FN/TN/FP": ["2/8/28/2", "4/6/24/6", "4/6/22/8", "0/10/30/0", "3/7/21/9", "8/2/12/18"],
                "Sensitivity": [0.20, 0.40, 0.40, 0.00, 0.30, 0.80],
                "Spesifisitas": [0.93, 0.80, 0.73, 1.00, 0.70, 0.40],
            })
            st.dataframe(th.style.format({"Sensitivity": "{:.2f}", "Spesifisitas": "{:.2f}"}, decimal=","), hide_index=True, width="stretch")

        with st.container(border=True):
            st.markdown("#### Eksperimen 5 seed pada ViT-S/16: Cross-Entropy biasa vs berbobot")
            seeds = pd.DataFrame({
                "Skenario": ["CE biasa"] * 5 + ["CE berbobot"] * 5,
                "Seed": [42, 43, 44, 45, 46] * 2,
                "AUC CV": [0.780, 0.769, 0.733, 0.713, 0.790, 0.768, 0.758, 0.719, 0.777, 0.774],
                "AUC test": [0.643, 0.660, 0.657, 0.753, 0.690, 0.643, 0.660, 0.770, 0.807, 0.623],
                "Sensitivity": [0.10, 0.10, 0.00, 0.00, 0.20, 0.50, 0.70, 0.40, 0.60, 0.40],
                "Spesifisitas": [0.967, 0.933, 0.967, 1.000, 0.933, 0.767, 0.333, 0.967, 0.867, 0.800],
            })
            metrik = st.segmented_control(
                "Pilih metrik",
                ["AUC test", "AUC CV", "Sensitivity", "Spesifisitas"],
                default="Sensitivity",
                key="seeds_metric_ctrl",
            ) or "Sensitivity"
            st.altair_chart(
                alt.Chart(seeds)
                .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.5)
                .encode(
                    x=alt.X("Seed:O", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{metrik}:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color(
                        "Skenario:N",
                        scale=alt.Scale(domain=["CE biasa", "CE berbobot"], range=["#94A3B8", C_OK]),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=["Skenario", "Seed", metrik],
                )
                .properties(height=270),
                width="stretch",
            )
            with st.expander("Tabel ringkasan 5 seed (rerata ± SD & uji p berpasangan)"):
                st.dataframe(
                    pd.DataFrame({
                        "Metrik": ["AUC CV per fold (dev)", "AUC pooled OOF (dev)", "AUC test", "AUPRC test", "Accuracy test", "Sensitivity test", "Spesifisitas test"],
                        "CE biasa": ["0,757 ± 0,033", "0,699 ± 0,046", "0,681 ± 0,044", "0,452 ± 0,042", "0,740 ± 0,014", "0,080 ± 0,084", "0,960 ± 0,028"],
                        "CE berbobot": ["0,759 ± 0,024", "0,690 ± 0,039", "0,701 ± 0,082", "0,570 ± 0,144", "0,690 ± 0,159", "0,520 ± 0,130", "0,747 ± 0,243"],
                        "Selisih (p berpasangan)": ["–", "–", "+0,020 (p = 0,543)", "–", "−0,050 (p = 0,508)", "+0,440 (p = 0,004)", "−0,213 (p = 0,105)"],
                    }),
                    hide_index=True,
                    width="stretch",
                )

    with sub_t[1]:
        with st.container(border=True):
            st.markdown("#### Baseline non-morfologis (regresi logistik satu prediktor)")
            st.dataframe(
                pd.DataFrame({
                    "Baseline": ["Jumlah patch", "Site asal jaringan (TSS)"],
                    "AUC CV (rerata ± SD)": ["0,706 ± 0,121", "0,599 ± 0,118"],
                    "AUC test": ["0,677", "0,700"],
                    "Prediktor": ["log(1 + n patch)", "TSS one-hot"],
                }),
                hide_index=True,
                width="stretch",
            )
            tss = pd.DataFrame({
                "TSS": ["55", "97", "67", "38", "78", "49", "NJ", "73"],
                "Wild-Type": [2, 10, 1, 1, 22, 18, 9, 7],
                "Mutant": [10, 7, 3, 3, 3, 3, 0, 0],
            })
            tss["Total"] = tss["Wild-Type"] + tss["Mutant"]
            tss["% Mutant"] = (tss["Mutant"] / tss["Total"] * 100).round(1)
            st.markdown("**Proporsi EGFR Mutant per kode institusi pengirim (TSS)**")
            st.altair_chart(
                alt.Chart(tss)
                .mark_bar(color=C_VIT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("TSS:N", sort=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("% Mutant:Q", scale=alt.Scale(domain=[0, 100])),
                    tooltip=["TSS", "Wild-Type", "Mutant", "Total", "% Mutant"],
                )
                .properties(height=240),
                width="stretch",
            )
            st.dataframe(tss, hide_index=True, width="stretch")

    with sub_t[2]:
        with st.container(border=True):
            st.markdown("#### Karakteristik distribusi bobot atensi ABMIL (median, test set)")
            st.dataframe(
                pd.DataFrame({
                    "Metrik": [
                        "Entropi ternormalisasi",
                        "Entropi ternormalisasi",
                        "Massa atensi 5% teratas",
                        "Massa atensi 5% teratas",
                        "Massa atensi 1% teratas",
                        "Massa atensi 1% teratas",
                    ],
                    "Model": ["ViT-S/16", "ResNet50"] * 3,
                    "Mutant": [0.559, 0.262, 0.933, 1.000, 0.800, 0.998],
                    "Wild-Type": [0.548, 0.296, 0.950, 1.000, 0.837, 0.998],
                    "p (Mann–Whitney)": [0.606, 0.864, 0.408, 0.673, 0.295, 0.839],
                }),
                hide_index=True,
                width="stretch",
            )

    with sub_t[3]:
        with st.container(border=True):
            st.markdown("#### Keterbatasan penelitian")
            st.markdown("""
- **Ukuran sampel kecil:** hanya 10 pasien Mutant pada *held-out test set*; rentang CI 95% AUC sekitar ±0,20 dan daya uji rendah.
- **Faktor perancu institusi (*site*):** site `55` memuat 83,3% Mutant, sedangkan `NJ` dan `73` tidak memuat Mutant; *baseline* non-morfologis setara dengan model.
- **ResNet50 satu seed:** ukuran fitur ResNet50 (`47,4 GB`, FP16) melampaui kapasitas memori sehingga eksperimen 5 seed dan *CrossEntropy* berbobot dijalankan pada ViT-S/16 (disepakati bersama dosen pembimbing).
- **Tanpa anotasi ROI tumor manual:** seluruh patch jaringan lolos Otsu diproses tanpa pemisahan stroma non-neoplastik.
- **Kohort tunggal (TCGA-LUAD):** belum dilakukan validasi eksternal lintas rumah sakit.
- **Ambang `0,50` & loss tanpa bobot** pada konfigurasi utama cenderung memihak kelas mayoritas (*Wild-Type*).
""")


# ===========================================================================
# REGISTRASI NAVIGASI SIDEBAR KIRI & PANEL UJI SKENARIO
# ===========================================================================
pg_dashboard = st.Page(
    page_dashboard,
    title="Dashboard utama",
    icon=":material/dashboard:",
    url_path="dashboard",
    default=True,
    help="Ringkasan eksekutif penelitian, KPI utama, arsitektur pipeline, dan pintasan fitur.",
)
pg_prediksi = st.Page(
    page_prediksi,
    title="Prediksi pasien baru",
    icon=":material/biotech:",
    url_path="prediksi_pasien",
    help="Input data pasien & citra H&E untuk memprediksi EGFR Mutant vs Wild-Type dengan kedua model ABMIL.",
)
pg_skenario = st.Page(
    page_skenario,
    title="Lab uji skenario",
    icon=":material/tune:",
    url_path="uji_skenario",
    help="Simulasi interaktif skenario ambang keputusan pada 40 pasien test set dan 160 pasien CV.",
)
pg_dataset = st.Page(
    page_dataset,
    title="Eksplorasi dataset",
    icon=":material/database:",
    url_path="dataset",
    help="Distribusi 200 pasien TCGA-LUAD, statistik 11,58 juta patch, dan pencarian daftar kasus.",
)
pg_evaluasi = st.Page(
    page_evaluasi,
    title="Evaluasi & hasil model",
    icon=":material/analytics:",
    url_path="evaluasi",
    help="Hasil 5-fold cross-validation, held-out test set, dan uji statistik DeLong serta McNemar.",
)
pg_efisiensi = st.Page(
    page_efisiensi,
    title="Efisiensi komputasi",
    icon=":material/speed:",
    url_path="efisiensi",
    help="Perbandingan parameter terlatih, VRAM, FLOPs, throughput, dan latensi pada GPU NVIDIA L4.",
)
pg_analisis = st.Page(
    page_analisis,
    title="Analisis & keterbatasan",
    icon=":material/science:",
    url_path="analisis",
    help="Eksperimen 5 seed CE berbobot, baseline non-morfologis TSS, entropi atensi, dan keterbatasan.",
)

current_page = st.navigation(
    {
        "Dashboard Penelitian": [pg_dashboard, pg_dataset, pg_evaluasi, pg_efisiensi, pg_analisis],
        "Prediksi & Uji Skenario": [pg_prediksi, pg_skenario],
    },
    position="sidebar",
    expanded=True,
)

# ---------------------------------------------------------------------------
# Panel Interaktif di Sidebar Sebelah Kiri (di bawah menu navigasi)
# ---------------------------------------------------------------------------
def _on_sidebar_preset_change() -> None:
    chosen = st.session_state.get("sb_scenario_preset")
    if chosen and chosen in SCENARIO_PRESETS:
        cfg = SCENARIO_PRESETS[chosen]
        st.session_state["sb_sample_choice"] = SAMPLE_KEYS_LIST[int(cfg["sample_idx"])]
        st.session_state["active_tau_res"] = float(cfg["tau_res"])
        st.session_state["active_tau_vit"] = float(cfg["tau_vit"])


with st.sidebar:
    st.html("""
    <div class="sb-brand">
      <p class="sb-brand-title">🔬 EGFR ABMIL Studio</p>
      <p class="sb-brand-sub">ViT-S/16 vs ResNet50 · TCGA-LUAD</p>
    </div>
    """)

    with st.container(border=True):
        st.markdown("**:material/rocket_launch: Uji skenario cepat**")
        sb_preset_key = st.selectbox(
            "Pilih skenario uji",
            list(SCENARIO_PRESETS.keys()),
            key="sb_scenario_preset",
            on_change=_on_sidebar_preset_change,
        )
        preset_cfg = SCENARIO_PRESETS[sb_preset_key]
        st.caption(preset_cfg["desc"])

        if sb_preset_key.startswith("Skenario Kustom"):
            sb_tau_res = st.slider("τ ResNet50", 0.05, 0.95, float(st.session_state["active_tau_res"]), 0.01, key="sb_custom_res")
            sb_tau_vit = st.slider("τ ViT-S/16", 0.05, 0.95, float(st.session_state["active_tau_vit"]), 0.01, key="sb_custom_vit")
        else:
            sb_tau_res = float(preset_cfg["tau_res"])
            sb_tau_vit = float(preset_cfg["tau_vit"])
            st.markdown(
                f":orange-badge[τ ResNet: {sb_tau_res:.3f}] :blue-badge[τ ViT: {sb_tau_vit:.3f}]"
            )

        sb_model_mode = st.selectbox(
            "Model dijalankan",
            ["Kedua model", "ViT-S/16 + ABMIL", "ResNet50 + ABMIL"],
            key="sb_model_mode",
        )
        sb_sample_choice = st.selectbox(
            "Sampel pasien uji",
            SAMPLE_KEYS_LIST,
            key="sb_sample_choice",
        )
        sb_macenko = st.toggle("Normalisasi Macenko", value=True, key="sb_macenko_toggle")

        run_sb_patient = st.button(
            "Jalankan pada pasien",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            key="sb_run_patient_btn",
        )
        run_sb_cohort = st.button(
            "Simulasikan 40 pasien uji",
            icon=":material/tune:",
            width="stretch",
            key="sb_open_lab_btn",
        )

    with st.container(border=True):
        st.markdown(":green-badge[:material/check_circle: ABMIL Ready] :blue-badge[:material/palette: Macenko Ref]")
        st.caption(
            f"Prediksi sesi ini: **{len(st.session_state['prediction_history'])} pasien**\n\n"
            "Agus Wedi · `230441100034`\nSistem Informasi · UTM"
        )

if run_sb_patient:
    st.session_state["active_tau_res"] = sb_tau_res
    st.session_state["active_tau_vit"] = sb_tau_vit
    st.session_state["active_scenario_name"] = sb_preset_key
    req_models = (
        ["resnet50", "vits16"]
        if sb_model_mode == "Kedua model"
        else (["vits16"] if "ViT" in sb_model_mode else ["resnet50"])
    )
    with st.spinner("Menjalankan uji skenario pada sampel pasien..."):
        run_sample_case_prediction(
            sample_key=sb_sample_choice,
            tau_map={"resnet50": sb_tau_res, "vits16": sb_tau_vit},
            requested_models=req_models,
            use_macenko=sb_macenko,
            scenario_tag=sb_preset_key,
        )
    st.switch_page(pg_prediksi)

if run_sb_cohort:
    st.session_state["active_tau_res"] = sb_tau_res
    st.session_state["active_tau_vit"] = sb_tau_vit
    st.session_state["active_scenario_name"] = sb_preset_key
    st.switch_page(pg_skenario)

current_page.run()
