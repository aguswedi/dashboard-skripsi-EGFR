"""Dashboard hasil skripsi: ViT-S/16 vs ResNet50 dalam ABMIL untuk prediksi mutasi EGFR pada WSI LUAD.
Seluruh angka bersumber dari naskah (Bab IV dan Lampiran). Aplikasi ini hanya menampilkan hasil penelitian;
bukan alat diagnosis."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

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
</style>
""", unsafe_allow_html=True)

TITLE = ("Perbandingan ViT-S/16 dan ResNet50 dalam Attention-Based Multiple Instance Learning "
         "untuk Prediksi Mutasi EGFR pada Whole Slide Image Lung Adenocarcinoma")
C_RES, C_VIT = "#d95f02", "#1b6ca8"
DATA = Path(__file__).parent / "data" / "kasus.csv"


@st.cache_data
def load_cases():
    return pd.read_csv(DATA)


def bar(df, x, y, color, title=None, domain=(0, 1), height=300):
    return (alt.Chart(df).mark_bar()
            .encode(x=alt.X(x, title=None), y=alt.Y(y, scale=alt.Scale(domain=list(domain)), title=title),
                    color=alt.Color(color, scale=alt.Scale(range=[C_RES, C_VIT]), legend=alt.Legend(title=None)),
                    xOffset=color, tooltip=list(df.columns))
            .properties(height=height))


st.markdown("""
<div class="hero">
  <h1>Perbandingan ViT-S/16 dan ResNet50 dalam ABMIL</h1>
  <p>Prediksi status mutasi EGFR pada Whole Slide Image H&amp;E Lung Adenocarcinoma (TCGA-LUAD)</p>
  <p>Agus Wedi · NIM 230441100034 · Sistem Informasi, Universitas Trunodjoyo Madura</p>
  <span class="chip">200 pasien</span><span class="chip">11,6 juta patch</span>
  <span class="chip">Backbone beku + ABMIL</span><span class="chip">Hasil penelitian, bukan alat diagnosis</span>
</div>
""", unsafe_allow_html=True)

tab = st.tabs(["Ringkasan", "Dataset", "Hasil utama", "Efisiensi", "Analisis tambahan", "Keterbatasan"])

# ------------------------------------------------------------------ Ringkasan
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

# ------------------------------------------------------------------ Dataset
with tab[1]:
    df = load_cases()
    st.subheader("Distribusi dataset dan pembagian data")
    pv = df.pivot_table(index="subset", columns="label", values="case_id", aggfunc="count", margins=True, margins_name="Total")
    st.dataframe(pv, width='stretch')
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Jumlah patch per pasien**")
        st.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("n_patch:Q", bin=alt.Bin(maxbins=25), title="Jumlah patch"),
            y=alt.Y("count()", title="Jumlah pasien"),
            color=alt.Color("label:N", scale=alt.Scale(range=["#7a7a7a", "#c0392b"]), legend=alt.Legend(title=None))
        ).properties(height=280), width='stretch')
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
    st.dataframe(v.reset_index(drop=True), width='stretch', height=380)
    st.download_button("Unduh daftar case (CSV)", v.to_csv(index=False).encode(), "daftar_case_tcga_luad.csv", "text/csv")

# ------------------------------------------------------------------ Hasil utama
with tab[2]:
    st.subheader("5-fold cross-validation (development set, 160 pasien)")
    cv = pd.DataFrame({"Model": ["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"],
                       "AUC per fold (rerata ± SD)": ["0,724 ± 0,171", "0,785 ± 0,099"],
                       "AUC pooled OOF (CI 95%)": ["0,729 (0,637–0,813)", "0,743 (0,659–0,825)"],
                       "AUPRC OOF (CI 95%)": ["0,524 (0,404–0,673)", "0,446 (0,361–0,603)"],
                       "Recall / Spesifisitas OOF": ["0,25 / 0,96", "0,28 / 0,91"]})
    st.dataframe(cv, hide_index=True, width='stretch')
    st.subheader("Held-out test set (40 pasien: 10 Mutant, 30 Wild-Type; ambang 0,5)")
    te = pd.DataFrame({"Model": ["ResNet50 + ABMIL", "ViT-S/16 + ABMIL"],
                       "Akurasi": [0.750, 0.750], "Recall": [0.200, 0.000], "Spesifisitas": [0.933, 1.000],
                       "Precision": ["0,500", "n/a"], "F1": [0.286, 0.000],
                       "AUC (CI 95%)": ["0,673 (0,483–0,850)", "0,610 (0,400–0,803)"], "AUPRC": [0.382, 0.391],
                       "TP/FN/TN/FP": ["2/8/28/2", "0/10/30/0"]})
    st.dataframe(te.style.format({"Akurasi": "{:.3f}", "Recall": "{:.3f}", "Spesifisitas": "{:.3f}", "F1": "{:.3f}", "AUPRC": "{:.3f}"}, decimal=","), hide_index=True, width='stretch')
    long = te.melt(id_vars="Model", value_vars=["Akurasi", "Recall", "Spesifisitas", "F1"], var_name="Metrik", value_name="Nilai")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("Metrik:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)), xOffset="Model:N", y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", scale=alt.Scale(range=[C_RES, C_VIT]), legend=alt.Legend(title=None)),
        tooltip=["Model", "Metrik", "Nilai"]).properties(height=300), width='stretch')
    st.subheader("Uji statistik antarmodel (Δ = ViT-S/16 − ResNet50)")
    st.dataframe(pd.DataFrame({
        "Perbandingan": ["Δ AUC", "Δ accuracy", "Δ sensitivity", "Δ spesifisitas", "Δ F1"],
        "Selisih (CI 95% bootstrap berpasangan)": ["−0,063 (−0,333; +0,200)", "+0,000 (−0,10; +0,10)",
                                                   "−0,200 (−0,50; +0,00)", "+0,067 (+0,00; +0,17)", "−0,286 (−0,57; +0,00)"],
        "Uji": ["DeLong p = 0,645 (z = −0,461)", "McNemar p = 1,000", "–", "–", "–"]}),
        hide_index=True, width='stretch')
    st.info("Dengan hanya 10 pasien Mutant pada test set, daya uji rendah: p besar tidak berarti kedua model setara.")

# ------------------------------------------------------------------ Efisiensi
with tab[3]:
    st.subheader("Efisiensi komputasi (NVIDIA L4, FP16, batch 128, masukan sintetis)")
    ef = pd.DataFrame({"Metrik": ["Parameter terlatih (juta)", "FLOPs backbone per patch (G)", "Peak VRAM inferensi (GB)",
                                  "Peak VRAM pelatihan (GB)", "Throughput ekstraksi (patch/detik)", "Latensi per WSI (detik)"],
                       "ViT-S/16 + ABMIL": [0.39, 9.20, 0.74, 0.76, 1914, 30.98],
                       "ResNet50 + ABMIL": [1.25, 8.17, 1.84, 1.16, 1440, 39.85],
                       "Selisih": ["−68%", "+12,6%", "−60%", "−34%", "+33%", "−22%"]})
    st.dataframe(ef, hide_index=True, width='stretch')
    pick = st.selectbox("Tampilkan grafik untuk metrik", ef.Metrik)
    r = ef[ef.Metrik == pick].iloc[0]
    g = pd.DataFrame({"Model": ["ResNet50", "ViT-S/16"], "Nilai": [r["ResNet50 + ABMIL"], r["ViT-S/16 + ABMIL"]]})
    st.altair_chart(alt.Chart(g).mark_bar().encode(
        x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)), y="Nilai:Q",
        color=alt.Color("Model:N", scale=alt.Scale(domain=["ResNet50", "ViT-S/16"], range=[C_RES, C_VIT]), legend=None),
        tooltip=["Model", "Nilai"]).properties(height=280), width='stretch')
    st.caption("Pengukuran belum mencakup proses end-to-end pada WSI nyata. Selisih parameter berasal dari lapisan proyeksi.")

# ------------------------------------------------------------------ Analisis tambahan
with tab[4]:
    st.subheader("Pengaruh ambang keputusan (test set)")
    th = pd.DataFrame({"Model": ["ResNet50"] * 3 + ["ViT-S/16"] * 3,
                       "Ambang": ["0,5 (utama)", "0,271 (Youden)", "0,254 (Sens. OOF ≥ 0,80)",
                                  "0,5 (utama)", "0,191 (Youden)", "0,106 (Sens. OOF ≥ 0,80)"],
                       "TP/FN/TN/FP": ["2/8/28/2", "4/6/24/6", "4/6/22/8", "0/10/30/0", "3/7/21/9", "8/2/12/18"],
                       "Sensitivity": [0.20, 0.40, 0.40, 0.00, 0.30, 0.80],
                       "Spesifisitas": [0.93, 0.80, 0.73, 1.00, 0.70, 0.40]})
    st.dataframe(th.style.format({"Sensitivity": "{:.2f}", "Spesifisitas": "{:.2f}"}, decimal=","), hide_index=True, width='stretch')
    st.subheader("Lima seed pada ViT-S/16: CE biasa vs CE berbobot")
    seeds = pd.DataFrame({
        "Skenario": ["CE biasa"] * 5 + ["CE berbobot"] * 5, "Seed": [42, 43, 44, 45, 46] * 2,
        "AUC CV": [0.780, 0.769, 0.733, 0.713, 0.790, 0.768, 0.758, 0.719, 0.777, 0.774],
        "AUC test": [0.643, 0.660, 0.657, 0.753, 0.690, 0.643, 0.660, 0.770, 0.807, 0.623],
        "Sensitivity": [0.10, 0.10, 0.00, 0.00, 0.20, 0.50, 0.70, 0.40, 0.60, 0.40],
        "Spesifisitas": [0.967, 0.933, 0.967, 1.000, 0.933, 0.767, 0.333, 0.967, 0.867, 0.800]})
    metrik = st.radio("Metrik", ["AUC test", "AUC CV", "Sensitivity", "Spesifisitas"], horizontal=True)
    st.altair_chart(alt.Chart(seeds).mark_line(point=True).encode(
        x=alt.X("Seed:O", axis=alt.Axis(labelAngle=0)), y=alt.Y(f"{metrik}:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Skenario:N", scale=alt.Scale(range=["#555555", "#2a9d8f"]), legend=alt.Legend(title=None)),
        tooltip=["Skenario", "Seed", metrik]).properties(height=300), width='stretch')
    with st.expander("Tabel per-run dan ringkasan (rerata ± SD)"):
        st.dataframe(seeds, hide_index=True, width='stretch')
        st.dataframe(pd.DataFrame({
            "Metrik": ["AUC CV per fold (dev)", "AUC pooled OOF (dev)", "AUC test", "AUPRC test", "Accuracy test",
                       "Sensitivity test", "Spesifisitas test"],
            "CE biasa": ["0,757 ± 0,033", "0,699 ± 0,046", "0,681 ± 0,044", "0,452 ± 0,042", "0,740 ± 0,014", "0,080 ± 0,084", "0,960 ± 0,028"],
            "CE berbobot": ["0,759 ± 0,024", "0,690 ± 0,039", "0,701 ± 0,082", "0,570 ± 0,144", "0,690 ± 0,159", "0,520 ± 0,130", "0,747 ± 0,243"],
            "Selisih (p berpasangan)": ["–", "–", "+0,020 (p = 0,543)", "–", "−0,050 (p = 0,508)", "+0,440 (p = 0,004)", "−0,213 (p = 0,105)"]}),
            hide_index=True, width='stretch')
    st.subheader("Baseline non-morfologis (regresi logistik satu prediktor)")
    st.dataframe(pd.DataFrame({"Baseline": ["Jumlah patch", "Site asal jaringan (TSS)"],
                               "AUC CV (rerata ± SD)": ["0,706 ± 0,121", "0,599 ± 0,118"],
                               "AUC test": ["0,677", "0,700"], "Prediktor": ["log(1 + n patch)", "TSS one-hot"]}),
                 hide_index=True, width='stretch')
    tss = pd.DataFrame({"TSS": ["55", "97", "67", "38", "78", "49", "NJ", "73"],
                        "Wild-Type": [2, 10, 1, 1, 22, 18, 9, 7], "Mutant": [10, 7, 3, 3, 3, 3, 0, 0]})
    tss["Total"] = tss["Wild-Type"] + tss["Mutant"]
    tss["% Mutant"] = (tss["Mutant"] / tss["Total"] * 100).round(1)
    st.markdown("**Distribusi label per site (TSS)**")
    st.altair_chart(alt.Chart(tss).mark_bar().encode(
        x=alt.X("TSS:N", sort=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("% Mutant:Q", scale=alt.Scale(domain=[0, 100])),
        tooltip=["TSS", "Wild-Type", "Mutant", "Total", "% Mutant"]).properties(height=260), width='stretch')
    st.dataframe(tss, hide_index=True, width='stretch')
    st.subheader("Karakteristik bobot atensi (median, test set)")
    st.dataframe(pd.DataFrame({
        "Metrik": ["Entropi ternormalisasi", "Entropi ternormalisasi", "Massa atensi 5% teratas", "Massa atensi 5% teratas",
                   "Massa atensi 1% teratas", "Massa atensi 1% teratas"],
        "Model": ["ViT-S/16", "ResNet50"] * 3, "Mutant": [0.559, 0.262, 0.933, 1.000, 0.800, 0.998],
        "Wild-Type": [0.548, 0.296, 0.950, 1.000, 0.837, 0.998], "p (Mann–Whitney)": [0.606, 0.864, 0.408, 0.673, 0.295, 0.839]}),
        hide_index=True, width='stretch')

# ------------------------------------------------------------------ Keterbatasan
with tab[5]:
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
