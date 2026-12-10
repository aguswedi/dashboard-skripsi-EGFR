"""Dashboard Skripsi Dark Mode: ViT-S/16 vs ResNet50 dalam ABMIL untuk Prediksi Mutasi EGFR pada WSI LUAD.
Disusun selaras dengan 4 Skenario Pengujian resmi skripsi (Bab III & Bab IV), dilengkapi navigasi sidebar kiri
serta fitur input & prediksi status mutasi EGFR pasien baru (Mutant vs Wild-Type).
Seluruh angka bersumber dari hasil eksperimen dan naskah skripsi. Bukan alat diagnosis klinis."""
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
    page_title="EGFR ABMIL Studio · Pipeline A (ResNet50) vs Pipeline B (ViT-S/16)",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
C_RES = "#38BDF8"   # Biru terang — Pipeline A: ResNet50 + ABMIL (sesuai diagram alir Bab III)
C_VIT = "#F59E0B"   # Oranye/Amber — Pipeline B: ViT-S/16 + ABMIL (sesuai diagram alir Bab III)
C_MUT = "#F87171"   # Coral merah — EGFR Mutant
C_WT = "#64748B"    # Slate — Wild-Type
C_OK = "#34D399"    # Emerald hijau

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "kasus.csv"
FLOWCHART_IMG = ROOT / "data" / "alur_penelitian.jpg"
SAMPLES_DIR = ROOT / "data" / "sample_patches"

# ---------------------------------------------------------------------------
# 4 SKENARIO PENGUJIAN RESMI SKRIPSI
# ---------------------------------------------------------------------------
OFFICIAL_SCENARIOS: dict[str, dict[str, Any]] = {
    "1 · Pipeline A (ResNet50 + ABMIL)": {
        "no": 1,
        "title": "Evaluasi Baseline — Pipeline A (ResNet50 + ABMIL)",
        "prosedur": (
            "Pipeline A (ResNet50 frozen + Proyeksi 2048-D→512-D + ABMIL). Model dikembangkan pada development set "
            "160 pasien menggunakan Stratified 5-Fold Cross-Validation dan dievaluasi pada independent test set 40 pasien."
        ),
        "parameter": "AUC-ROC, akurasi, presisi, sensitivitas/recall, spesifisitas, F1-score, dan 95% bootstrap CI.",
        "models_for_patient": ["resnet50"],
        "page_key": "s1",
    },
    "2 · Pipeline B (ViT-S/16 + ABMIL)": {
        "no": 2,
        "title": "Evaluasi Penantang — Pipeline B (ViT-S/16 + ABMIL)",
        "prosedur": (
            "Pipeline B (ViT-S/16 frozen + Proyeksi 384-D→512-D + ABMIL) dengan data, fold, preprocessing WSI, "
            "dan konfigurasi pelatihan yang identik dengan Skenario 1."
        ),
        "parameter": "AUC-ROC, akurasi, presisi, sensitivitas/recall, spesifisitas, F1-score, dan 95% bootstrap CI.",
        "models_for_patient": ["vits16"],
        "page_key": "s2",
    },
    "3 · Komparatif (Pipeline A vs B)": {
        "no": 3,
        "title": "Perbandingan Komparatif Langsung & Uji Signifikansi Statistik",
        "prosedur": "Perbandingan probabilitas dan prediksi kelas Pipeline A dan Pipeline B pada independent test set yang sama.",
        "parameter": (
            "Δ metrik, DeLong untuk AUC-ROC berpasangan, McNemar untuk kesalahan klasifikasi berpasangan, "
            "dan 95% bootstrap CI."
        ),
        "models_for_patient": ["resnet50", "vits16"],
        "page_key": "s3",
    },
    "4 · Profiling Efisiensi Komputasi": {
        "no": 4,
        "title": "Computational Profiling & Perbandingan Efisiensi Komputasi",
        "prosedur": "Pengukuran Pipeline A dan Pipeline B pada lingkungan perangkat keras dan perangkat lunak yang sama dengan batch size yang sama.",
        "parameter": (
            "Total/trainable parameter, FLOPs, Peak VRAM, throughput ekstraksi (patch/detik), "
            "dan latensi inferensi per WSI."
        ),
        "models_for_patient": ["resnet50", "vits16"],
        "page_key": "s4",
    },
}

SCENARIO_KEYS_LIST = list(OFFICIAL_SCENARIOS.keys())

SAMPLE_CASES: dict[str, dict[str, str]] = {
    "TCGA-55-A57B (Mutant)": {
        "folder": "mutant_TCGA-55-A57B",
        "patient_id": "TCGA-55-A57B",
        "tss": "55 (83,3% Mutant di TCGA)",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien LUAD EGFR Mutant (site TSS 55).",
    },
    "TCGA-50-5066 (Mutant · Test Set)": {
        "folder": "mutant_TCGA-50-5066",
        "patient_id": "TCGA-50-5066",
        "tss": "50",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien Mutant pada independent test set (terdeteksi Mutant pada ambang Youden).",
    },
    "TCGA-67-6217 (Mutant · Diskordan)": {
        "folder": "mutant_TCGA-67-6217",
        "patient_id": "TCGA-67-6217",
        "tss": "67 (75,0% Mutant di TCGA)",
        "true_label": "Mutant",
        "note": "Sampel 8 patch H&E asli pasien EGFR Mutant (site TSS 67).",
    },
    "TCGA-62-A46V (Wild-Type · Test Set)": {
        "folder": "wildtype_TCGA-62-A46V",
        "patient_id": "TCGA-62-A46V",
        "tss": "62",
        "true_label": "Wild-Type",
        "note": "Sampel 8 patch H&E asli pasien Wild-Type pada independent test set.",
    },
}

SAMPLE_KEYS_LIST = list(SAMPLE_CASES.keys())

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
# Pemuat Data & Model Ter-cache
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


if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None


# ---------------------------------------------------------------------------
# Fungsi Utilitas Evaluasi Metrik & ROC
# ---------------------------------------------------------------------------
def compute_auc_mann_whitney(y_true: np.ndarray, probs: np.ndarray) -> float:
    pos = probs[y_true == 1]
    neg = probs[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0))))


def compute_roc_curve_df(y_true: np.ndarray, probs: np.ndarray, model_label: str) -> pd.DataFrame:
    thresholds = np.concatenate([[1.01], np.sort(np.unique(probs))[::-1], [-0.01]])
    n_pos = max(int((y_true == 1).sum()), 1)
    n_neg = max(int((y_true == 0).sum()), 1)
    rows = []
    for t in thresholds:
        pred = probs >= t
        tpr = float(((pred) & (y_true == 1)).sum() / n_pos)
        fpr = float(((pred) & (y_true == 0)).sum() / n_neg)
        rows.append({"Model": model_label, "FPR (1 - Spesifisitas)": fpr, "TPR (Sensitivity)": tpr, "Ambang": float(np.clip(t, 0.0, 1.0))})
    return pd.DataFrame(rows)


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


def compute_per_fold_table(cv_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f, g in cv_df.groupby("fold"):
        y = g["label"].to_numpy(dtype=int)
        p = g["prob_mutant"].to_numpy(dtype=float)
        auc_f = compute_auc_mann_whitney(y, p)
        bm = compute_binary_metrics(y, p, 0.50)
        prec_s = f"{bm['Precision']:.3f}".replace(".", ",") if not np.isnan(bm["Precision"]) else "n/a"
        rows.append({
            "Fold": f"Fold {int(f)}",
            "Pasien (Mutant/WT)": f"{len(y)} ({int((y == 1).sum())}/{int((y == 0).sum())})",
            "AUC-ROC": round(auc_f, 3),
            "Akurasi": round(bm["Akurasi"], 3),
            "Presisi": prec_s,
            "Sensitivity": round(bm["Sensitivity"], 3),
            "Spesifisitas": round(bm["Spesifisitas"], 3),
            "F1-Score": round(bm["F1"], 3),
        })
    return pd.DataFrame(rows)


def resolve_thresholds(mode_label: str, custom_val: float) -> dict[str, float]:
    if mode_label.startswith("Ambang utama"):
        return dict(inf.THRESHOLDS["utama"])
    if mode_label.startswith("Ambang Youden"):
        return dict(inf.THRESHOLDS["youden"])
    if mode_label.startswith("Ambang sensitivitas"):
        return dict(inf.THRESHOLDS["sens80"])
    return {"resnet50": custom_val, "vits16": custom_val}


def append_history_record(record: dict[str, Any], n_patches: int) -> None:
    hist_row: dict[str, Any] = {
        "Waktu": record["timestamp"],
        "Konteks": record.get("scenario_tag", "Manual"),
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


def render_hero(badge_text: str = "Skripsi Sistem Informasi · Universitas Trunodjoyo Madura") -> None:
    st.html(f"""
    <div class="hero-dark">
      <span class="hero-eyebrow">{badge_text}</span>
      <h1>Perbandingan Pipeline A (ResNet50) dan Pipeline B (ViT-S/16) dalam ABMIL</h1>
      <p>Prediksi Status Mutasi EGFR pada Whole Slide Image H&amp;E Lung Adenocarcinoma (TCGA-LUAD)</p>
      <p>Agus Wedi · NIM 230441100034 · Program Studi Sistem Informasi, Universitas Trunodjoyo Madura</p>
      <div class="hero-chips">
        <span class="hero-chip">200 Pasien TCGA-LUAD (80:20)</span>
        <span class="hero-chip">11,58 Juta Patch (224×224 · Tissue ≥ 70%)</span>
        <span class="hero-chip">Pipeline A: ResNet50 + ABMIL</span>
        <span class="hero-chip">Pipeline B: ViT-S/16 + ABMIL</span>
        <span class="hero-chip">Hasil Penelitian · Bukan Alat Diagnosis</span>
      </div>
    </div>
    """)


# ===========================================================================
# KOMPONEN SKENARIO 1 & SKENARIO 2 (EVALUASI INDIVIDUAL MODEL)
# ===========================================================================
def render_single_model_scenario(model_key: str) -> None:
    is_res = model_key == "resnet50"
    scen_no = 1 if is_res else 2
    color_m = C_RES if is_res else C_VIT
    model_name = inf.MODEL_LABELS[model_key]
    scen_meta = OFFICIAL_SCENARIOS[SCENARIO_KEYS_LIST[0 if is_res else 1]]

    # Angka resmi naskah Bab IV
    official = (
        {
            "cv_mean_sd": "0,724 ± 0,171",
            "oof_auc_ci": "0,729 (0,637–0,813)",
            "oof_auprc_ci": "0,524 (0,404–0,673)",
            "oof_rec_spec": "0,250 / 0,958",
            "test_auc": "0,673",
            "test_auc_ci": "0,483–0,850",
            "test_auprc": "0,382",
            "test_acc": "0,750 (0,600–0,875)",
            "test_prec": "0,500 (0,000–1,000)",
            "test_rec": "0,200 (0,000–0,500)",
            "test_spec": "0,933 (0,833–1,000)",
            "test_f1": "0,286 (0,000–0,600)",
            "backbone_desc": "ResNet50 ImageNet-1K V1 Frozen (2048-D → Proyeksi 512-D)",
            "epochs_trained": "20 epoch (lr = 1e-4, weight_decay = 1e-4, dropout = 0,25)",
        }
        if is_res
        else {
            "cv_mean_sd": "0,785 ± 0,099",
            "oof_auc_ci": "0,743 (0,659–0,825)",
            "oof_auprc_ci": "0,446 (0,361–0,603)",
            "oof_rec_spec": "0,275 / 0,908",
            "test_auc": "0,610",
            "test_auc_ci": "0,400–0,803",
            "test_auprc": "0,391",
            "test_acc": "0,750 (0,600–0,875)",
            "test_prec": "n/a (0 prediksi positif @0,50)",
            "test_rec": "0,000 (0,000–0,000)",
            "test_spec": "1,000 (1,000–1,000)",
            "test_f1": "0,000 (0,000–0,000)",
            "backbone_desc": "ViT-S/16 timm augreg_in1k Frozen (384-D CLS → Proyeksi 512-D)",
            "epochs_trained": "11 epoch (lr = 1e-4, weight_decay = 1e-4, dropout = 0,25)",
        }
    )

    st.subheader(f"Skenario {scen_no}: {scen_meta['title']}", icon=":material/looks_one:" if is_res else ":material/looks_two:")
    pipeline_badge = ":blue-badge[:material/account_tree: Pipeline A · Biru]" if is_res else ":orange-badge[:material/account_tree: Pipeline B · Oranye]"
    with st.container(border=True):
        st.markdown(
            f"{pipeline_badge} "
            f":violet-badge[:material/science: Skenario Pengujian {scen_no}] "
            f":gray-badge[:material/memory: {official['backbone_desc']}]"
        )
        st.markdown(f"**Prosedur utama:** {scen_meta['prosedur']}")
        st.caption(f"**Parameter / target analisis:** {scen_meta['parameter']} · **Konfigurasi final:** {official['epochs_trained']}")

    with st.grid(4, gap="medium"):
        st.metric("AUC-ROC CV (5-Fold)", official["cv_mean_sd"], "Development set (160 pasien)", delta_color="off", border=True)
        st.metric("AUC-ROC Pooled OOF", official["oof_auc_ci"].split(" ")[0], f"CI 95%: {official['oof_auc_ci'].split(' ')[1]}", delta_color="off", border=True)
        st.metric("AUC-ROC Test Set", official["test_auc"], f"CI 95%: {official['test_auc_ci']}", delta_color="off", border=True)
        st.metric("AUPRC Test Set", official["test_auprc"], "Independent test set (40 pasien)", delta_color="off", border=True)

    # ---- Bagian A: Stratified 5-Fold Cross Validation (160 Pasien)
    cv_all = load_cohort_predictions("cv")
    cv_sub = cv_all[cv_all["model_key"] == model_key]
    with st.container(border=True):
        st.markdown(f"#### A. Tahap pengembangan — Stratified 5-Fold Cross-Validation (160 pasien)")
        if not cv_sub.empty:
            fold_tbl = compute_per_fold_table(cv_sub)
            c_f1, c_f2 = st.columns([1.25, 1], gap="medium")
            with c_f1:
                st.dataframe(fold_tbl, hide_index=True, width="stretch")
                st.caption(
                    f"**Ringkasan OOF (160 pasien):** AUC-ROC rerata `{official['cv_mean_sd']}` · "
                    f"AUC OOF `{official['oof_auc_ci']}` · AUPRC OOF `{official['oof_auprc_ci']}` · "
                    f"Recall/Spesifisitas OOF `{official['oof_rec_spec']}`."
                )
            with c_f2:
                st.altair_chart(
                    alt.Chart(fold_tbl)
                    .mark_bar(color=color_m, cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=38)
                    .encode(
                        x=alt.X("Fold:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("AUC-ROC:Q", scale=alt.Scale(domain=[0, 1]), title="AUC-ROC Validasi"),
                        tooltip=["Fold", "Pasien (Mutant/WT)", alt.Tooltip("AUC-ROC:Q", format=".3f"), "Akurasi", "Sensitivity", "Spesifisitas"],
                    )
                    .properties(height=230),
                    width="stretch",
                )

    # ---- Bagian B: Independent Held-out Test Set (40 Pasien)
    test_all = load_cohort_predictions("test")
    test_sub = test_all[test_all["model_key"] == model_key]
    with st.container(border=True):
        st.markdown(f"#### B. Evaluasi akhir — Independent Test Set (40 pasien: 10 Mutant, 30 Wild-Type)")
        tau_sim = st.slider(
            f"Simulasi ambang keputusan τ pada {model_name} (default naskah = 0,500; Youden OOF = {inf.THRESHOLDS['youden'][model_key]:.3f})",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.005,
            format="%.3f",
            key=f"tau_slider_{model_key}",
        )
        y_te = test_sub["label"].to_numpy(dtype=int)
        p_te = test_sub["prob_mutant"].to_numpy(dtype=float)
        bm_te = compute_binary_metrics(y_te, p_te, tau_sim)
        prec_live = f"{bm_te['Precision']:.3f}".replace(".", ",") if not np.isnan(bm_te["Precision"]) else "n/a"

        met_df = pd.DataFrame([
            {"Parameter Evaluasi": "AUC-ROC", "Hasil Utama (τ = 0,50 & 95% Bootstrap CI)": f"{official['test_auc']} ({official['test_auc_ci']})", f"Simulasi Aktif (τ = {tau_sim:.3f})": official["test_auc"]},
            {"Parameter Evaluasi": "Akurasi", "Hasil Utama (τ = 0,50 & 95% Bootstrap CI)": official["test_acc"], f"Simulasi Aktif (τ = {tau_sim:.3f})": f"{bm_te['Akurasi']:.3f}".replace(".", ",")},
            {"Parameter Evaluasi": "Presisi (Precision)", "Hasil Utama (τ = 0,50 & 95% Bootstrap CI)": official["test_prec"], f"Simulasi Aktif (τ = {tau_sim:.3f})": prec_live},
            {"Parameter Evaluasi": "Sensitivitas / Recall", "Hasil Utama (τ = 0,50 & 95% Bootstrap CI)": official["test_rec"], f"Simulasi Aktif (τ = {tau_sim:.3f})": f"{bm_te['Sensitivity']:.3f}".replace(".", ",")},
            {"Parameter Evaluasi": "Spesifisitas", "Hasil Utama (τ = 0,50 & 95% Bootstrap CI)": official["test_spec"], f"Simulasi Aktif (τ = {tau_sim:.3f})": f"{bm_te['Spesifisitas']:.3f}".replace(".", ",")},
            {"Parameter Evaluasi": "F1-Score", "Hasil Utama (τ = 0,50 & 95% Bootstrap CI)": official["test_f1"], f"Simulasi Aktif (τ = {tau_sim:.3f})": f"{bm_te['F1']:.3f}".replace(".", ",")},
            {"Parameter Evaluasi": "TP / FN / TN / FP", "Hasil Utama (τ = 0,50 & 95% Bootstrap CI)": "2 / 8 / 28 / 2" if is_res else "0 / 10 / 30 / 0", f"Simulasi Aktif (τ = {tau_sim:.3f})": f"{bm_te['TP']} / {bm_te['FN']} / {bm_te['TN']} / {bm_te['FP']}"},
        ])
        st.dataframe(met_df, hide_index=True, width="stretch")

        v1, v2 = st.columns(2, gap="medium")
        with v1:
            st.markdown("**Kurva ROC pada independent test set**")
            roc_df = compute_roc_curve_df(y_te, p_te, model_name)
            diag_df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
            roc_line = (
                alt.Chart(roc_df)
                .mark_line(color=color_m, strokeWidth=2.8, interpolate="step-after")
                .encode(
                    x=alt.X("FPR (1 - Spesifisitas):Q", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("TPR (Sensitivity):Q", scale=alt.Scale(domain=[0, 1])),
                    tooltip=[alt.Tooltip("FPR (1 - Spesifisitas):Q", format=".3f"), alt.Tooltip("TPR (Sensitivity):Q", format=".3f"), alt.Tooltip("Ambang:Q", format=".3f")],
                )
            )
            diag_line = alt.Chart(diag_df).mark_line(color="#64748B", strokeDash=[5, 5]).encode(x="x:Q", y="y:Q")
            st.altair_chart((diag_line + roc_line).properties(height=240), width="stretch")

        with v2:
            st.markdown(f"**Confusion Matrix pada τ = `{tau_sim:.3f}`**")
            cm_df = pd.DataFrame([
                {"Aktual": "Mutant (1)", "Prediksi": "Pred: Mutant", "Jumlah": bm_te["TP"], "Tipe": "TP"},
                {"Aktual": "Mutant (1)", "Prediksi": "Pred: Wild-Type", "Jumlah": bm_te["FN"], "Tipe": "FN"},
                {"Aktual": "Wild-Type (0)", "Prediksi": "Pred: Mutant", "Jumlah": bm_te["FP"], "Tipe": "FP"},
                {"Aktual": "Wild-Type (0)", "Prediksi": "Pred: Wild-Type", "Jumlah": bm_te["TN"], "Tipe": "TN"},
            ])
            cm_df["Label sel"] = cm_df["Tipe"] + ": " + cm_df["Jumlah"].astype(str)
            base_cm = alt.Chart(cm_df).encode(
                x=alt.X("Prediksi:N", title="Prediksi model", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Aktual:N", title="Label aktual"),
            )
            rect = base_cm.mark_rect(cornerRadius=8, stroke="#0B1120", strokeWidth=3).encode(
                color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#131C31", "#1D4ED8" if is_res else "#B45309"]), legend=None),
                tooltip=["Aktual", "Prediksi", "Tipe", "Jumlah"],
            )
            txt = base_cm.mark_text(fontSize=15, fontWeight="bold", color="#F8FAFC").encode(text="Label sel:N")
            st.altair_chart((rect + txt).properties(height=240), width="stretch")


# ===========================================================================
# DEFINISI HALAMAN-HALAMAN APLIKASI
# ===========================================================================
def page_dashboard() -> None:
    render_hero("Ringkasan Eksekutif & Alur Penelitian Bab III")

    with st.grid(4, gap="medium"):
        st.metric("Pasien TCGA-LUAD", "200", "160 Dev (80%) · 40 Test (20%)", delta_color="off", border=True)
        st.metric("Total patch jaringan", "11,58 Juta", "224×224 px · Tissue ratio ≥ 70%", delta_color="off", border=True)
        st.metric("Pipeline A · ResNet50", "AUC 0,673", "Skenario 1 · CI 95%: 0,483–0,850", delta_color="off", border=True)
        st.metric("Pipeline B · ViT-S/16", "AUC 0,610", "Skenario 2 · Param −68% · VRAM −60%", delta_color="off", border=True)

    if FLOWCHART_IMG.exists():
        with st.expander("Diagram alir penelitian (Bab III — Pipeline A vs Pipeline B)", expanded=True, icon=":material/schema:"):
            st.image(
                str(FLOWCHART_IMG),
                caption=(
                    "Alur penelitian pada dataset TCGA-LUAD (200 pasien; split stratified 80:20), "
                    "Preprocessing WSI (Otsu, Patch 224×224, Tissue Ratio ≥ 70%, Macenko), "
                    "serta perbandingan Pipeline A (ResNet50 + ABMIL, biru) dan Pipeline B (ViT-S/16 + ABMIL, oranye)."
                ),
                width="stretch",
                alt="Diagram alir penelitian perbandingan Pipeline A ResNet50 + ABMIL dan Pipeline B ViT-S/16 + ABMIL",
            )

    with st.container(border=True):
        st.subheader("Desain 4 skenario pengujian penelitian", icon=":material/fact_check:")
        scen_table = pd.DataFrame([
            {
                "No.": v["no"],
                "Skenario": v["title"],
                "Prosedur Utama": v["prosedur"],
                "Parameter / Target Analisis": v["parameter"],
            }
            for v in OFFICIAL_SCENARIOS.values()
        ])
        st.dataframe(scen_table, hide_index=True, width="stretch")
        with st.container(horizontal=True):
            if st.button("Skenario 1 · Pipeline A (ResNet50)", icon=":material/looks_one:", key="go_s1"):
                st.switch_page(pg_s1)
            if st.button("Skenario 2 · Pipeline B (ViT-S/16)", icon=":material/looks_two:", key="go_s2"):
                st.switch_page(pg_s2)
            if st.button("Skenario 3 · Komparatif (A vs B)", icon=":material/looks_3:", key="go_s3"):
                st.switch_page(pg_s3)
            if st.button("Skenario 4 · Efisiensi Komputasi", icon=":material/looks_4:", key="go_s4"):
                st.switch_page(pg_s4)

    c_left, c_right = st.columns([1.25, 1], gap="medium")
    with c_left:
        with st.container(border=True):
            st.subheader("Tahapan preprocessing WSI & temuan utama", icon=":material/account_tree:")
            st.markdown(
                ":green-badge[:material/filter_center_focus: 1. Otsu Detection] → "
                ":green-badge[:material/grid_view: 2. Patch 224×224] → "
                ":green-badge[:material/percent: 3. Tissue Ratio ≥ 70%] → "
                ":green-badge[:material/palette: 4. Normalisasi Macenko] → "
                ":blue-badge[:material/hub: Pipeline A · ResNet50 (2048→512)] / "
                ":orange-badge[:material/hub: Pipeline B · ViT-S/16 (384→512)]"
            )
            st.markdown("""
- **Skenario 1 & 2 (Pipeline A vs Pipeline B):** Pada *development set* (5-fold CV, 160 pasien), **Pipeline B (ViT-S/16 + ABMIL)** mencapai rerata AUC `0,785 ± 0,099` dan **Pipeline A (ResNet50 + ABMIL)** `0,724 ± 0,171`. Pada *held-out test set* (40 pasien), Pipeline A mencapai AUC `0,673` dan Pipeline B `0,610`.
- **Skenario 3 (Komparatif & Uji Statistik):** Selisih `ΔAUC = −0,063` tidak signifikan secara statistik (DeLong `p = 0,645`; McNemar `p = 1,000`).
- **Skenario 4 (Profiling Komputasi):** **Pipeline B (ViT-S/16 + ABMIL)** jauh lebih efisien dengan parameter terlatih **−68%**, *Peak VRAM* inferensi **−60%**, throughput ekstraksi **+33%**, dan latensi per WSI **−22%**.
""")
            if st.button("Input & prediksi data pasien baru", type="primary", icon=":material/biotech:", key="dash_go_pred"):
                st.switch_page(pg_prediksi)

    with c_right:
        with st.container(border=True):
            st.subheader("Ringkasan metrik Pipeline A vs Pipeline B", icon=":material/leaderboard:")
            label_a = inf.MODEL_LABELS["resnet50"]
            label_b = inf.MODEL_LABELS["vits16"]
            ov_df = pd.DataFrame({
                "Pipeline": [label_a] * 4 + [label_b] * 4,
                "Metrik": ["AUC CV (Dev)", "AUC Test", "Spesifisitas Test", "Recall Test (@0,5)"] * 2,
                "Skor": [0.724, 0.673, 0.933, 0.200, 0.785, 0.610, 1.000, 0.000],
            })
            st.altair_chart(
                alt.Chart(ov_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metrik:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Pipeline:N",
                    y=alt.Y("Skor:Q", scale=alt.Scale(domain=[0, 1]), title="Nilai metrik"),
                    color=alt.Color(
                        "Pipeline:N",
                        scale=alt.Scale(domain=[label_a, label_b], range=[C_RES, C_VIT]),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=["Pipeline", "Metrik", alt.Tooltip("Skor:Q", format=".3f")],
                )
                .properties(height=275),
                width="stretch",
            )


def page_skenario_1() -> None:
    render_single_model_scenario("resnet50")


def page_skenario_2() -> None:
    render_single_model_scenario("vits16")


def page_skenario_3() -> None:
    scen_meta = OFFICIAL_SCENARIOS[SCENARIO_KEYS_LIST[2]]
    st.subheader(f"Skenario 3: {scen_meta['title']}", icon=":material/looks_3:")
    with st.container(border=True):
        st.markdown(":blue-badge[:material/science: Skenario Pengujian 3] :orange-badge[Independent Test Set · 40 Pasien]")
        st.markdown(f"**Prosedur utama:** {scen_meta['prosedur']}")
        st.caption(f"**Parameter / target analisis:** {scen_meta['parameter']}")

    with st.grid(4, gap="medium"):
        st.metric("Selisih Δ AUC-ROC", "−0,063", "CI 95%: −0,333 s/d +0,200", delta_color="off", border=True)
        st.metric("Uji DeLong (AUC)", "p = 0,645", "z = −0,461 (Tidak signifikan)", delta_color="off", border=True)
        st.metric("Uji McNemar (Klasifikasi)", "p = 1,000", "Diskordan seimbang (2 vs 2)", delta_color="off", border=True)
        st.metric("Selisih Δ Akurasi", "+0,000", "CI 95%: −0,10 s/d +0,10", delta_color="off", border=True)

    # Tabel resmi Δ metrik & uji signifikansi
    with st.container(border=True):
        st.markdown("#### A. Perbandingan komparatif metrik & uji signifikansi berpasangan (Δ = Pipeline B − Pipeline A)")
        comp_tbl = pd.DataFrame({
            "Metrik": ["AUC-ROC", "Akurasi", "Sensitivitas / Recall", "Spesifisitas", "F1-Score"],
            "Pipeline A · ResNet50 + ABMIL": ["0,673 (0,483–0,850)", "0,750", "0,200", "0,933", "0,286"],
            "Pipeline B · ViT-S/16 + ABMIL": ["0,610 (0,400–0,803)", "0,750", "0,000", "1,000", "0,000"],
            "Δ Metrik (95% Paired Bootstrap CI)": [
                "−0,063 (−0,333; +0,200)",
                "+0,000 (−0,10; +0,10)",
                "−0,200 (−0,50; +0,00)",
                "+0,067 (+0,00; +0,17)",
                "−0,286 (−0,57; +0,00)",
            ],
            "Uji Statistik Berpasangan": ["DeLong p = 0,645 (z = −0,461)", "McNemar p = 1,000", "Bootstrap berpasangan", "Bootstrap berpasangan", "Bootstrap berpasangan"],
        })
        st.dataframe(comp_tbl, hide_index=True, width="stretch")
        st.info(
            "Dengan hanya 10 pasien Mutant pada independent test set, daya uji statistik rendah: nilai p > 0,05 berarti tidak cukup bukti adanya perbedaan signifikan, bukan bukti kesetaraan kedua arsitektur.",
            title="Catatan interpretasi statistik",
            icon=":material/info:",
        )

    test_df = load_cohort_predictions("test")
    if not test_df.empty:
        r_df = test_df[test_df["model_key"] == "resnet50"]
        v_df = test_df[test_df["model_key"] == "vits16"]
        merged = r_df[["patient", "label", "Status asli", "prob_mutant", "pred"]].merge(
            v_df[["patient", "prob_mutant", "pred"]],
            on="patient",
            suffixes=("_res", "_vit"),
        )

        c_roc, c_mc = st.columns(2, gap="medium")
        with c_roc:
            with st.container(border=True):
                st.markdown("#### B. Kurva ROC berpasangan (40 pasien test set)")
                lbl_roc_a = "Pipeline A · ResNet50 (AUC 0,673)"
                lbl_roc_b = "Pipeline B · ViT-S/16 (AUC 0,610)"
                roc_both = pd.concat([
                    compute_roc_curve_df(r_df["label"].to_numpy(int), r_df["prob_mutant"].to_numpy(float), lbl_roc_a),
                    compute_roc_curve_df(v_df["label"].to_numpy(int), v_df["prob_mutant"].to_numpy(float), lbl_roc_b),
                ], ignore_index=True)
                diag = alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})).mark_line(color="#64748B", strokeDash=[5, 5]).encode(x="x:Q", y="y:Q")
                curves = (
                    alt.Chart(roc_both)
                    .mark_line(strokeWidth=2.6, interpolate="step-after")
                    .encode(
                        x=alt.X("FPR (1 - Spesifisitas):Q", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("TPR (Sensitivity):Q", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color(
                            "Model:N",
                            scale=alt.Scale(
                                domain=[lbl_roc_a, lbl_roc_b],
                                range=[C_RES, C_VIT],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=["Model", alt.Tooltip("FPR (1 - Spesifisitas):Q", format=".3f"), alt.Tooltip("TPR (Sensitivity):Q", format=".3f")],
                    )
                )
                st.altair_chart((diag + curves).properties(height=255), width="stretch")

        with c_mc:
            with st.container(border=True):
                st.markdown("#### C. Tabel kontingensi McNemar (kebenaran prediksi @0,50)")
                r_correct = merged["pred_res"] == merged["label"]
                v_correct = merged["pred_vit"] == merged["label"]
                n11 = int((r_correct & v_correct).sum())
                n10 = int((r_correct & ~v_correct).sum())
                n01 = int((~r_correct & v_correct).sum())
                n00 = int((~r_correct & ~v_correct).sum())
                mc_df = pd.DataFrame([
                    {"Pipeline A": "Pipeline A Benar", "Pipeline B": "Pipeline B Benar", "Jumlah": n11, "Ket": f"Keduanya Benar: {n11}"},
                    {"Pipeline A": "Pipeline A Benar", "Pipeline B": "Pipeline B Salah", "Jumlah": n10, "Ket": f"Hanya Pipeline A Benar (b): {n10}"},
                    {"Pipeline A": "Pipeline A Salah", "Pipeline B": "Pipeline B Benar", "Jumlah": n01, "Ket": f"Hanya Pipeline B Benar (c): {n01}"},
                    {"Pipeline A": "Pipeline A Salah", "Pipeline B": "Pipeline B Salah", "Jumlah": n00, "Ket": f"Keduanya Salah: {n00}"},
                ])
                base_m = alt.Chart(mc_df).encode(
                    x=alt.X("Pipeline B:N", title="Keputusan Pipeline B (ViT-S/16 + ABMIL)", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Pipeline A:N", title="Keputusan Pipeline A (ResNet50 + ABMIL)"),
                )
                rect_m = base_m.mark_rect(cornerRadius=8, stroke="#0B1120", strokeWidth=3).encode(
                    color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#131C31", "#2563EB"]), legend=None),
                    tooltip=["Pipeline A", "Pipeline B", "Jumlah"],
                )
                txt_m = base_m.mark_text(fontSize=13, fontWeight="bold", color="#F8FAFC").encode(text="Ket:N")
                st.altair_chart((rect_m + txt_m).properties(height=255), width="stretch")

        with st.container(border=True):
            st.markdown("#### D. Sebaran probabilitas berpasangan per pasien pada independent test set")
            sc_chart = (
                alt.Chart(merged)
                .mark_circle(size=95, opacity=0.88, stroke="#0B1120", strokeWidth=1)
                .encode(
                    x=alt.X("prob_mutant_res:Q", scale=alt.Scale(domain=[0, 1]), title="P(Mutant) Pipeline A · ResNet50 + ABMIL"),
                    y=alt.Y("prob_mutant_vit:Q", scale=alt.Scale(domain=[0, 1]), title="P(Mutant) Pipeline B · ViT-S/16 + ABMIL"),
                    color=alt.Color(
                        "Status asli:N",
                        scale=alt.Scale(domain=["Wild-Type", "Mutant"], range=[C_WT, C_MUT]),
                        legend=alt.Legend(orient="top", title="Status EGFR Aktual"),
                    ),
                    tooltip=[
                        "patient",
                        "Status asli",
                        alt.Tooltip("prob_mutant_res:Q", title="P(Mutant) Pipeline A (ResNet50)", format=".4f"),
                        alt.Tooltip("prob_mutant_vit:Q", title="P(Mutant) Pipeline B (ViT-S/16)", format=".4f"),
                    ],
                )
            )
            vline = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(color=C_RES, strokeDash=[5, 4]).encode(x="x:Q")
            hline = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color=C_VIT, strokeDash=[5, 4]).encode(y="y:Q")
            st.altair_chart((sc_chart + vline + hline).properties(height=290), width="stretch")

            with st.expander("Lihat daftar 4 pasien diskordan & tabel probabilitas seluruh 40 pasien test set"):
                disc = merged[merged["pred_res"] != merged["pred_vit"]].copy()
                st.caption("4 pasien dengan prediksi kelas berbeda antara Pipeline A (ResNet50) dan Pipeline B (ViT-S/16) pada ambang 0,50 (2 Mutant benar di Pipeline A; 2 Wild-Type benar di Pipeline B):")
                st.dataframe(disc, hide_index=True, width="stretch")
                st.caption("Tabel lengkap 40 pasien independent test set:")
                st.dataframe(merged, hide_index=True, width="stretch")


def page_skenario_4() -> None:
    scen_meta = OFFICIAL_SCENARIOS[SCENARIO_KEYS_LIST[3]]
    st.subheader(f"Skenario 4: {scen_meta['title']}", icon=":material/looks_4:")
    with st.container(border=True):
        st.markdown(":blue-badge[:material/speed: Skenario Pengujian 4] :green-badge[NVIDIA L4 · FP16 · Batch Size 128]")
        st.markdown(f"**Prosedur utama:** {scen_meta['prosedur']}")
        st.caption(f"**Parameter / target analisis:** {scen_meta['parameter']}")

    with st.grid(4, gap="medium"):
        st.metric("Trainable param Pipeline B", "0,39 Juta", "-68,3% vs Pipeline A (1,25M)", delta_color="normal", border=True)
        st.metric("Peak VRAM Pipeline B", "0,74 GB", "-59,8% vs Pipeline A (1,84 GB)", delta_color="normal", border=True)
        st.metric("Throughput Pipeline B", "1.914 patch/dtk", "+32,9% vs Pipeline A (1.440)", delta_color="normal", border=True)
        st.metric("Latensi WSI Pipeline B", "30,98 detik", "-22,3% vs Pipeline A (39,85 dtk)", delta_color="normal", border=True)

    label_a = inf.MODEL_LABELS["resnet50"]
    label_b = inf.MODEL_LABELS["vits16"]
    ef = pd.DataFrame({
        "Parameter Profiling": [
            "Total parameter pipeline (Backbone beku + ABMIL)",
            "Parameter backbone beku (Frozen)",
            "Parameter terlatih / Trainable (Proyeksi + ABMIL)",
            "FLOPs backbone per patch 224×224 (GFLOPs)",
            "Peak VRAM inferensi ekstraksi (GB)",
            "Peak VRAM pelatihan ABMIL (GB)",
            "Throughput ekstraksi fitur (patch/detik)",
            "Latensi inferensi rata-rata per WSI (detik)",
        ],
        label_a: ["24,75 Juta (24.754.627)", "23,51 Juta", "1,25 Juta (1.246.595)", "8,17", "1,84", "1,16", "1.440", "39,85"],
        label_b: ["22,06 Juta (22.060.291)", "21,67 Juta", "0,39 Juta (394.627)", "9,20", "0,74", "0,76", "1.914", "30,98"],
        "Selisih (Pipeline B terhadap Pipeline A)": ["−10,9%", "−7,8%", "−68,3%", "+12,6%", "−59,8%", "−34,5%", "+32,9%", "−22,3%"],
    })
    ef_num = pd.DataFrame({
        "Metrik": [
            "Total parameter (juta)",
            "Trainable parameter (juta)",
            "FLOPs per patch (G)",
            "Peak VRAM inferensi (GB)",
            "Peak VRAM pelatihan (GB)",
            "Throughput (patch/detik)",
            "Latensi per WSI (detik)",
        ],
        label_a: [24.75, 1.25, 8.17, 1.84, 1.16, 1440.0, 39.85],
        label_b: [22.06, 0.39, 9.20, 0.74, 0.76, 1914.0, 30.98],
    })

    with st.container(border=True):
        st.markdown("#### Tabel hasil computational profiling pada lingkungan identik")
        st.dataframe(ef, hide_index=True, width="stretch")

        pick = st.selectbox("Pilih parameter efisiensi untuk divisualisasikan", ef_num["Metrik"], index=1, key="ef_pick")
        r = ef_num[ef_num["Metrik"] == pick].iloc[0]
        g = pd.DataFrame({
            "Pipeline": [label_a, label_b],
            "Nilai": [float(r[label_a]), float(r[label_b])],
        })
        st.altair_chart(
            alt.Chart(g)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=76)
            .encode(
                x=alt.X("Pipeline:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Nilai:Q", title=pick),
                color=alt.Color("Pipeline:N", scale=alt.Scale(domain=[label_a, label_b], range=[C_RES, C_VIT]), legend=None),
                tooltip=["Pipeline", alt.Tooltip("Nilai:Q", format=",.2f")],
            )
            .properties(height=265),
            width="stretch",
        )
        st.caption(
            "Catatan: Penghematan parameter terlatih sebesar 68,3% berasal dari dimensi embedding Pipeline B · ViT-S/16 (384-D → 512-D) "
            "yang jauh lebih ringkas dibandingkan Pipeline A · ResNet50 (2048-D → 512-D), sehingga juga memperkecil ukuran penyimpanan fitur di disk."
        )


def page_prediksi() -> None:
    st.subheader("Input data pasien & prediksi status mutasi EGFR", icon=":material/biotech:")
    st.caption(
        "Masukkan identitas pasien dan unggah citra histopatologi H&E (patch 224×224, potongan area jaringan WSI, atau arsip .zip) "
        "untuk memprediksi status EGFR Mutant vs Wild-Type melalui Preprocessing WSI (Otsu, Patch 224×224, Tissue Ratio ≥ 70%, Macenko) "
        "serta model final Pipeline A (ResNet50 + ABMIL) & Pipeline B (ViT-S/16 + ABMIL)."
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
            patient_age_in = p_c3.number_input("Usia (tahun)", min_value=1, max_value=120, value=62, step=1, key="pred_patient_age")
            patient_sex_in = p_c4.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan", "Tidak dicantumkan"], key="pred_patient_sex")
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
            st.markdown("**:material/tune: 2. Konfigurasi pipeline & ambang keputusan**")
            model_choice = st.segmented_control(
                "Pilihan pipeline",
                options=["Kedua Pipeline (A & B)", "Pipeline A · ResNet50", "Pipeline B · ViT-S/16"],
                default="Kedua Pipeline (A & B)",
                key="pred_model_choice",
            ) or "Kedua Pipeline (A & B)"

            threshold_mode = st.selectbox(
                "Skema ambang keputusan probabilitas Mutant (τ)",
                [
                    "Ambang utama skripsi (0,50)",
                    "Ambang Youden OOF (Pipeline A: 0,271 · Pipeline B: 0,191)",
                    "Ambang sensitivitas tinggi OOF ≥ 0,80 (Pipeline A: 0,254 · Pipeline B: 0,106)",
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
                    value=0.30,
                    step=0.01,
                    key="pred_custom_thresh",
                )

    with col_input:
        with st.container(border=True):
            st.markdown("**:material/microscope: 3. Sumber citra histopatologi / fitur pasien**")
            input_source = st.segmented_control(
                "Sumber data input",
                options=["Unggah citra H&E", "Contoh pasien TCGA-LUAD", "Unggah fitur (.h5/.npz/.npy)"],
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
                with st.expander("Pengaturan Preprocessing WSI (1. Otsu, 2. Patch 224×224, 3. Tissue ≥ 70%, 4. Macenko)", icon=":material/settings:"):
                    use_macenko = st.toggle("4. Color Normalization Macenko (referensi TCGA-LUAD)", value=True, key="pred_use_macenko_upload")
                    min_tissue_cfg = st.slider("3. Ambang Tissue Ratio minimum untuk potongan WSI/ROI (default ≥ 70%)", 0.10, 0.90, 0.70, 0.05, key="pred_min_tissue_upload")
                    blur_cfg = st.slider("Ambang ketajaman Laplacian minimum untuk potongan gambar besar", 10.0, 300.0, 100.0, 10.0, key="pred_blur_upload")
                if uploaded_imgs:
                    st.caption(f":green-badge[:material/check: {len(uploaded_imgs)} berkas dipilih] Siap diproses melalui pipeline.")
                else:
                    st.caption("Tips: Anda juga dapat memilih **Contoh pasien TCGA-LUAD** di atas untuk menguji sampel patch H&E asli penelitian.")

            elif input_source == "Contoh pasien TCGA-LUAD":
                selected_sample_key = st.selectbox("Pilih sampel pasien dari dataset skripsi", SAMPLE_KEYS_LIST, key="pred_sample_select")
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
                use_macenko = st.toggle("Normalisasi warna Macenko (referensi TCGA-LUAD)", value=True, key="pred_use_macenko_sample")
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
            if "Kedua" in model_choice
            else (["vits16"] if ("ViT" in model_choice or "Pipeline B" in model_choice) else ["resnet50"])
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
                        pred_res = inf.predict_from_features(bag["features"], abmil_model, threshold=active_thresholds[mk])
                    record_feat = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "scenario_tag": model_choice,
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
                        scenario_tag=model_choice,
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
                st.warning("Silakan unggah minimal satu citra histopatologi H&E (atau pilih **Contoh pasien TCGA-LUAD**).", title="Citra belum diunggah")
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
                            model_outputs[mk] = inf.predict_from_features(feats, abmil_model, threshold=active_thresholds[mk])
                    record_up = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "scenario_tag": model_choice,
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

    last_pred = st.session_state.get("last_prediction")
    if last_pred is not None:
        st.space("small")
        with st.container(border=True):
            st.subheader(f"Hasil prediksi pasien: {last_pred['patient_id']}", icon=":material/clinical_notes:")
            badges_md = (
                f":blue-badge[:material/science: {last_pred.get('scenario_tag', last_pred['threshold_mode'])}] "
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
                        st.markdown(f"Utama (`{t_u:.2f}`): {b_u} · Youden (`{t_y:.3f}`): {b_y} · Sens≥0,80 (`{t_s:.3f}`): {b_s}")

            if len(model_keys_shown) == 2:
                r_res, r_vit = res_dict["resnet50"], res_dict["vits16"]
                diff_p = abs(r_res["prob_mutant"] - r_vit["prob_mutant"])
                if r_res["pred_label"] == r_vit["pred_label"]:
                    st.success(
                        f"Pipeline A dan Pipeline B sepakat memprediksi **EGFR {r_res['pred_label']}** pada skema ambang aktif (|ΔP| = `{diff_p:.4f}`).",
                        title="Perbandingan Skenario 3: Pipeline A & Pipeline B sepakat",
                        icon=":material/verified:",
                    )
                else:
                    st.warning(
                        f"**Pipeline A (ResNet50 + ABMIL) → {r_res['pred_label']}** (`P = {r_res['prob_mutant']:.4f}`, τ = `{r_res['threshold']:.3f}`) "
                        f"sedangkan **Pipeline B (ViT-S/16 + ABMIL) → {r_vit['pred_label']}** (`P = {r_vit['prob_mutant']:.4f}`, τ = `{r_vit['threshold']:.3f}`).",
                        title="Perbandingan Skenario 3: Keputusan berbeda antarpipeline",
                        icon=":material/compare_arrows:",
                    )

        detail_tabs = st.tabs([
            ":material/visibility: Interpretasi atensi ABMIL",
            ":material/bar_chart: Posisi pada distribusi test set",
            ":material/palette: Preprocessing WSI (Otsu, Tissue ≥ 70% & Macenko)",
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
                        st.image(top_imgs, caption=top_caps, width=140, alt=[f"Patch atensi peringkat {rk}" for rk in range(1, top_k + 1)])

                        for roi in prep_obj.roi_previews:
                            hm = inf.build_roi_attention_heatmap(roi["rgb"], prep_obj.patches, attn, roi["name"])
                            if hm is not None:
                                hc1, hc2 = st.columns(2)
                                hc1.image(roi["rgb"], caption="Potongan jaringan asli", width="stretch", alt="Citra ROI asli")
                                hc2.image(hm, caption=f"Attention heatmap ({inf.MODEL_LABELS[mk]})", width="stretch", alt="Peta panas atensi ABMIL")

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
                        f"dari 40 pasien *independent test set* (garis putih = pasien ini; garis putus kuning = ambang τ `{th_val:.3f}`)."
                    )
                    base_hist = (
                        alt.Chart(sub_dist)
                        .mark_bar(opacity=0.8)
                        .encode(
                            x=alt.X("prob_mutant:Q", bin=alt.Bin(step=0.05), scale=alt.Scale(domain=[0, 1]), title="Probabilitas Mutant"),
                            y=alt.Y("count()", title="Jumlah pasien test set"),
                            color=alt.Color("Status asli:N", scale=alt.Scale(domain=["Wild-Type", "Mutant"], range=[C_WT, C_MUT]), legend=alt.Legend(orient="top", title="Label asli test set")),
                            tooltip=["Status asli", "count()"],
                        )
                    )
                    patient_rule = alt.Chart(pd.DataFrame({"x": [p_val], "Info": [f"Pasien ini ({p_val:.3f})"]})).mark_rule(color="#F8FAFC", strokeWidth=3).encode(x="x:Q", tooltip=["Info"])
                    thresh_rule = alt.Chart(pd.DataFrame({"x": [th_val], "Info": [f"Ambang τ ({th_val:.3f})"]})).mark_rule(color="#FBBF24", strokeDash=[6, 4], strokeWidth=2).encode(x="x:Q", tooltip=["Info"])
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

                with st.container(border=True):
                    st.markdown("#### Perbandingan sebelum vs sesudah normalisasi warna Macenko")
                    ref_info = get_cached_macenko_ref()
                    if ref_info.get("ref_rgb") is not None:
                        st.image(ref_info["ref_rgb"], caption="Patch referensi target warna Macenko (TCGA-LUAD)", width=135, alt="Referensi Macenko")
                    for idx_p in range(min(4, len(prep_obj.patches))):
                        p_item = prep_obj.patches[idx_p]
                        mc1, mc2 = st.columns(2)
                        mc1.image(p_item.raw_rgb, caption=f"Sebelum Macenko · {p_item.name}", width=175, alt=f"Sebelum Macenko {p_item.name}")
                        mc2.image(p_item.norm_rgb, caption=f"Sesudah Macenko · mode: {p_item.macenko_mode}", width=175, alt=f"Sesudah Macenko {p_item.name}")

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
                    color=alt.Color("label:N", scale=alt.Scale(domain=["Wild-Type", "Mutant"], range=[C_WT, C_MUT]), legend=alt.Legend(orient="top", title=None)),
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
        st.download_button("Unduh daftar case (CSV)", v.to_csv(index=False).encode("utf-8"), "daftar_case_tcga_luad.csv", "text/csv", icon=":material/download:")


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
            st.markdown("#### Pengaruh kalibrasi ambang keputusan pada independent test set")
            th = pd.DataFrame({
                "Pipeline": ["Pipeline A · ResNet50"] * 3 + ["Pipeline B · ViT-S/16"] * 3,
                "Ambang": ["0,5 (utama)", "0,271 (Youden)", "0,254 (Sens. OOF ≥ 0,80)", "0,5 (utama)", "0,191 (Youden)", "0,106 (Sens. OOF ≥ 0,80)"],
                "TP/FN/TN/FP": ["2/8/28/2", "4/6/24/6", "4/6/22/8", "0/10/30/0", "3/7/21/9", "8/2/12/18"],
                "Sensitivity": [0.20, 0.40, 0.40, 0.00, 0.30, 0.80],
                "Spesifisitas": [0.93, 0.80, 0.73, 1.00, 0.70, 0.40],
            })
            st.dataframe(th.style.format({"Sensitivity": "{:.2f}", "Spesifisitas": "{:.2f}"}, decimal=","), hide_index=True, width="stretch")

        with st.container(border=True):
            st.markdown("#### Eksperimen 5 seed pada Pipeline B (ViT-S/16): Cross-Entropy biasa vs berbobot")
            seeds = pd.DataFrame({
                "Skenario": ["CE biasa"] * 5 + ["CE berbobot"] * 5,
                "Seed": [42, 43, 44, 45, 46] * 2,
                "AUC CV": [0.780, 0.769, 0.733, 0.713, 0.790, 0.768, 0.758, 0.719, 0.777, 0.774],
                "AUC test": [0.643, 0.660, 0.657, 0.753, 0.690, 0.643, 0.660, 0.770, 0.807, 0.623],
                "Sensitivity": [0.10, 0.10, 0.00, 0.00, 0.20, 0.50, 0.70, 0.40, 0.60, 0.40],
                "Spesifisitas": [0.967, 0.933, 0.967, 1.000, 0.933, 0.767, 0.333, 0.967, 0.867, 0.800],
            })
            metrik = st.segmented_control("Pilih metrik", ["AUC test", "AUC CV", "Sensitivity", "Spesifisitas"], default="Sensitivity", key="seeds_metric_ctrl") or "Sensitivity"
            st.altair_chart(
                alt.Chart(seeds)
                .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.5)
                .encode(
                    x=alt.X("Seed:O", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{metrik}:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Skenario:N", scale=alt.Scale(domain=["CE biasa", "CE berbobot"], range=["#94A3B8", C_OK]), legend=alt.Legend(orient="top", title=None)),
                    tooltip=["Skenario", "Seed", metrik],
                )
                .properties(height=265),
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
            st.altair_chart(
                alt.Chart(tss)
                .mark_bar(color=C_RES, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(x=alt.X("TSS:N", sort=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("% Mutant:Q", scale=alt.Scale(domain=[0, 100])), tooltip=["TSS", "Wild-Type", "Mutant", "Total", "% Mutant"])
                .properties(height=235),
                width="stretch",
            )

    with sub_t[2]:
        with st.container(border=True):
            st.markdown("#### Karakteristik distribusi bobot atensi ABMIL (median, test set)")
            st.dataframe(
                pd.DataFrame({
                    "Metrik": ["Entropi ternormalisasi", "Entropi ternormalisasi", "Massa atensi 5% teratas", "Massa atensi 5% teratas", "Massa atensi 1% teratas", "Massa atensi 1% teratas"],
                    "Pipeline": ["Pipeline B · ViT-S/16", "Pipeline A · ResNet50"] * 3,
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
- **Ukuran sampel kecil:** hanya 10 pasien Mutant pada *independent test set*; rentang CI 95% AUC sekitar ±0,20 dan daya uji rendah.
- **Faktor perancu institusi (*site*):** site `55` memuat 83,3% Mutant, sedangkan `NJ` dan `73` tidak memuat Mutant; *baseline* non-morfologis setara dengan model.
- **ResNet50 satu seed:** ukuran fitur ResNet50 (`47,4 GB`, FP16) melampaui kapasitas memori sehingga eksperimen 5 seed dan *CrossEntropy* berbobot dijalankan pada ViT-S/16 (disepakati bersama dosen pembimbing).
- **Tanpa anotasi ROI tumor manual:** seluruh patch jaringan lolos Otsu diproses tanpa pemisahan area stroma non-neoplastik.
- **Kohort tunggal (TCGA-LUAD):** belum dilakukan validasi eksternal lintas institusi/rumah sakit.
- **Ambang `0,50` & loss tanpa bobot** pada skenario utama cenderung memihak kelas mayoritas (*Wild-Type*).
""")


# ===========================================================================
# REGISTRASI NAVIGASI SIDEBAR KIRI (4 SKENARIO PENGUJIAN RESMI)
# ===========================================================================
pg_dashboard = st.Page(
    page_dashboard,
    title="Dashboard ringkasan",
    icon=":material/dashboard:",
    url_path="dashboard",
    default=True,
    help="Ringkasan eksekutif penelitian dan matriks 4 Skenario Pengujian resmi skripsi.",
)
pg_dataset = st.Page(
    page_dataset,
    title="Dataset TCGA-LUAD",
    icon=":material/database:",
    url_path="dataset",
    help="Distribusi 200 pasien TCGA-LUAD dan statistik 11,58 juta patch.",
)
pg_prediksi = st.Page(
    page_prediksi,
    title="Prediksi data pasien",
    icon=":material/biotech:",
    url_path="prediksi_pasien",
    help="Input data pasien baru & unggah citra H&E untuk memprediksi EGFR Mutant vs Wild-Type.",
)
pg_s1 = st.Page(
    page_skenario_1,
    title="Skenario 1 · Pipeline A (ResNet50)",
    icon=":material/looks_one:",
    url_path="skenario_1_resnet50",
    help="Evaluasi Baseline Pipeline A: ResNet50 + ABMIL (5-Fold CV 160 pasien & Independent Test Set 40 pasien).",
)
pg_s2 = st.Page(
    page_skenario_2,
    title="Skenario 2 · Pipeline B (ViT-S/16)",
    icon=":material/looks_two:",
    url_path="skenario_2_vits16",
    help="Evaluasi Penantang Pipeline B: ViT-S/16 + ABMIL dengan data, fold, dan pelatihan identik Skenario 1.",
)
pg_s3 = st.Page(
    page_skenario_3,
    title="Skenario 3 · Komparatif (A vs B)",
    icon=":material/looks_3:",
    url_path="skenario_3_komparatif",
    help="Perbandingan Komparatif Langsung & Uji Signifikansi Statistik (Δ metrik, DeLong, McNemar).",
)
pg_s4 = st.Page(
    page_skenario_4,
    title="Skenario 4 · Efisiensi",
    icon=":material/looks_4:",
    url_path="skenario_4_efisiensi",
    help="Computational Profiling & Perbandingan Efisiensi Komputasi (Parameter, FLOPs, VRAM, Throughput, Latensi).",
)
pg_analisis = st.Page(
    page_analisis,
    title="Analisis tambahan & batasan",
    icon=":material/science:",
    url_path="analisis_tambahan",
    help="Kalibrasi ambang Youden, 5 seed CE berbobot, baseline non-morfologis TSS, dan keterbatasan.",
)

PAGE_MAP = {"s1": pg_s1, "s2": pg_s2, "s3": pg_s3, "s4": pg_s4}

current_page = st.navigation(
    {
        "Menu Utama": [pg_dashboard, pg_dataset, pg_prediksi],
        "Skenario Pengujian (1–4)": [pg_s1, pg_s2, pg_s3, pg_s4],
        "Evaluasi Tambahan": [pg_analisis],
    },
    position="sidebar",
    expanded=True,
)

# ---------------------------------------------------------------------------
# Panel Sidebar Kiri: 4 Skenario Pengujian Resmi & Uji Cepat Pasien
# ---------------------------------------------------------------------------
with st.sidebar:
    st.html("""
    <div class="sb-brand">
      <p class="sb-brand-title">🔬 EGFR ABMIL Studio</p>
      <p class="sb-brand-sub">Pipeline A (ResNet50) vs Pipeline B (ViT-S/16)</p>
    </div>
    """)

    with st.container(border=True):
        st.markdown("**:material/fact_check: Skenario pengujian skripsi**")
        sb_scen_key = st.selectbox(
            "Pilih skenario (1–4)",
            SCENARIO_KEYS_LIST,
            key="sb_official_scenario",
        )
        sb_scen = OFFICIAL_SCENARIOS[sb_scen_key]
        st.caption(f"**{sb_scen['title']}**\n\n*Target:* {sb_scen['parameter']}")

        open_scen_btn = st.button(
            f"Buka halaman Skenario {sb_scen['no']}",
            type="primary",
            icon=":material/open_in_new:",
            width="stretch",
            key="sb_open_scen_btn",
        )

        if sb_scen["no"] in (1, 2, 3):
            sb_sample_key = st.selectbox(
                "Uji sampel pasien dengan skenario ini",
                SAMPLE_KEYS_LIST,
                key="sb_quick_sample",
            )
            run_scen_patient_btn = st.button(
                "Prediksi sampel pasien",
                icon=":material/biotech:",
                width="stretch",
                key="sb_run_scen_patient_btn",
            )
        else:
            sb_sample_key = SAMPLE_KEYS_LIST[0]
            run_scen_patient_btn = False

    with st.container(border=True):
        st.markdown(":green-badge[:material/check_circle: ABMIL Ready] :blue-badge[:material/palette: Macenko Ref]")
        st.caption(
            f"Riwayat prediksi sesi: **{len(st.session_state['prediction_history'])} pasien**\n\n"
            "Agus Wedi · `230441100034`\nSistem Informasi · UTM"
        )

if open_scen_btn:
    st.switch_page(PAGE_MAP[sb_scen["page_key"]])

if run_scen_patient_btn:
    with st.spinner(f"Menjalankan pipeline Skenario {sb_scen['no']} pada sampel pasien..."):
        run_sample_case_prediction(
            sample_key=sb_sample_key,
            tau_map={"resnet50": 0.500, "vits16": 0.500},
            requested_models=list(sb_scen["models_for_patient"]),
            use_macenko=True,
            scenario_tag=f"Skenario {sb_scen['no']} ({sb_scen['title']})",
        )
    st.switch_page(pg_prediksi)

current_page.run()
