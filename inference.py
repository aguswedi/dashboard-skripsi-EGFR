"""Modul inferensi end-to-end prediksi status mutasi EGFR (Mutant vs Wild-Type) pada citra H&E LUAD.

Mengikuti pipeline eksperimen skripsi secara eksak:
1. Deteksi jaringan berbasis saturasi HSV + ambang Otsu & pemotongan patch 224x224
2. Filter kualitas patch (fraksi jaringan & ketajaman Laplacian)
3. Normalisasi warna Macenko terhadap parameter referensi TCGA-LUAD (reference_params.npz)
4. Ekstraksi fitur backbone beku:
   - Pipeline A: ResNet50 ImageNet-1K V1 (2048-D)
   - Pipeline B: ViT-S/16 timm augreg_in1k (384-D, token CLS)
5. Proyeksi linier 512-D + Attention-Based Multiple Instance Learning (ABMIL)
"""
from __future__ import annotations

import io
import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).parent
MODELS_DIR = ROOT_DIR / "models"
LOCAL_CACHE_DIR = ROOT_DIR / ".model_cache"

# Gunakan cache lokal di workspace bila tersedia atau bila ~/.cache tidak dapat ditulis
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if LOCAL_CACHE_DIR.exists():
    os.environ.setdefault("TORCH_HOME", str(LOCAL_CACHE_DIR / "torch"))
    os.environ.setdefault("HF_HOME", str(LOCAL_CACHE_DIR / "hf"))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms

PATCH_SIZE = 224
IO_MACENKO = 240.0
ALPHA_MACENKO = 1.0
BETA_MACENKO = 0.15
MIN_TISSUE_PIXELS_MACENKO = 500
IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Ambang keputusan sesuai Bab IV & Analisis Tambahan skripsi
THRESHOLDS: dict[str, dict[str, float]] = {
    "utama": {"resnet50": 0.500, "vits16": 0.500},
    "youden": {"resnet50": 0.271, "vits16": 0.191},
    "sens80": {"resnet50": 0.254, "vits16": 0.106},
}

MODEL_LABELS: dict[str, str] = {
    "resnet50": "Pipeline A · ResNet50 + ABMIL",
    "vits16": "Pipeline B · ViT-S/16 + ABMIL",
}


# ---------------------------------------------------------------------------
# Arsitektur Proyeksi + ABMIL (cocok 100% dengan state_dict final_model.pt)
# ---------------------------------------------------------------------------
class FeatureProjection(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int = 512, dropout: float = 0.25) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, proj_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.linear(x))


class ABMILHead(nn.Module):
    def __init__(self, proj_dim: int = 512, attn_dim: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(proj_dim, attn_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(attn_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.attention(h).squeeze(-1)
        attn = torch.softmax(scores, dim=0)
        bag_repr = (attn.unsqueeze(-1) * h).sum(dim=0)
        logits = self.classifier(bag_repr)
        return logits, attn


class MILModel(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int = 512, attn_dim: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.projection = FeatureProjection(in_dim=in_dim, proj_dim=proj_dim, dropout=dropout)
        self.abmil = ABMILHead(proj_dim=proj_dim, attn_dim=attn_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.abmil(self.projection(x))


# ---------------------------------------------------------------------------
# Pemuat Model & Referensi Macenko
# ---------------------------------------------------------------------------
def load_macenko_reference() -> dict[str, Any]:
    ref_npz = np.load(MODELS_DIR / "reference_params.npz")
    ref_png_path = MODELS_DIR / "reference.png"
    ref_rgb = None
    if ref_png_path.exists():
        bgr = cv2.imread(str(ref_png_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            ref_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return {
        "HE": ref_npz["HE"].astype(np.float64),
        "maxC": ref_npz["maxC"].astype(np.float64),
        "ref_rgb": ref_rgb,
    }


def load_abmil_checkpoint(model_key: str) -> MILModel:
    ckpt_map = {
        "resnet50": (MODELS_DIR / "resnet50_abmil.pt", 2048),
        "vits16": (MODELS_DIR / "vits16_abmil.pt", 384),
    }
    if model_key not in ckpt_map:
        raise ValueError(f"Model tidak dikenal: {model_key}")
    ckpt_path, default_dim = ckpt_map[model_key]
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    in_dim = int(ck.get("in_dim", default_dim))
    dropout = float(ck.get("cfg", {}).get("dropout", 0.25))
    model = MILModel(in_dim=in_dim, proj_dim=512, attn_dim=256, dropout=dropout)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def load_backbone(model_key: str) -> tuple[nn.Module, transforms.Compose]:
    if model_key == "resnet50":
        backbone = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1
        )
        backbone.fc = nn.Identity()
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    elif model_key == "vits16":
        import timm

        backbone = timm.create_model(
            "vit_small_patch16_224.augreg_in1k", pretrained=True, num_classes=0
        )
        mean = tuple(backbone.pretrained_cfg.get("mean", (0.5, 0.5, 0.5)))
        std = tuple(backbone.pretrained_cfg.get("std", (0.5, 0.5, 0.5)))
    else:
        raise ValueError(f"Backbone tidak dikenal: {model_key}")

    tfm = transforms.Compose(
        [
            transforms.Resize((PATCH_SIZE, PATCH_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    backbone.eval()
    return backbone, tfm


# ---------------------------------------------------------------------------
# Prapemrosesan Citra: Otsu Tissue Detection, Patching 224x224, & Macenko
# ---------------------------------------------------------------------------
def compute_otsu_tissue_mask(rgb: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Deteksi area jaringan menggunakan saturasi HSV + Gaussian blur + Otsu."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    otsu_t, binary = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_t < 8:
        otsu_t = 20.0
        binary = ((sat > otsu_t).astype(np.uint8)) * 255

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)

    overlay = rgb.copy()
    area = mask_u8 > 0
    if np.any(area):
        green = np.zeros_like(rgb)
        green[:, :, 1] = 255
        overlay[area] = (0.68 * overlay[area] + 0.32 * green[area]).astype(np.uint8)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 220, 0), 2)

    return mask_u8 > 0, float(otsu_t), overlay


def patch_tissue_fraction(rgb: np.ndarray, sat_threshold: float = 20.0) -> float:
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    sat = cv2.GaussianBlur(sat, (5, 5), 0)
    return float(np.mean(sat > sat_threshold))


def patch_blur_score(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _to_od(pix: np.ndarray) -> np.ndarray:
    return -np.log((pix.astype(np.float64) + 1.0) / IO_MACENKO)


def macenko_fit(pix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    od = _to_od(pix)
    od_hat = od[~np.any(od < BETA_MACENKO, axis=1)]
    if od_hat.shape[0] < MIN_TISSUE_PIXELS_MACENKO:
        raise ValueError(f"Piksel jaringan terlalu sedikit ({od_hat.shape[0]})")
    _, eigvecs = np.linalg.eigh(np.cov(od_hat.T))
    plane = eigvecs[:, 1:3]
    proj = od_hat @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, [ALPHA_MACENKO, 100.0 - ALPHA_MACENKO])
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    he = np.stack([v1, v2], axis=1) if v1[0] > v2[0] else np.stack([v2, v1], axis=1)
    conc = np.linalg.pinv(he) @ od.T
    max_c = np.percentile(conc, 99, axis=1)
    if not (np.all(np.isfinite(he)) and np.all(np.isfinite(max_c)) and np.all(max_c > 1e-6)):
        raise ValueError("Estimasi matriks stain tidak valid")
    return he, max_c


def macenko_transform(
    rgb: np.ndarray,
    he_ref: np.ndarray,
    maxc_ref: np.ndarray,
    he: np.ndarray,
    maxc: np.ndarray,
) -> np.ndarray:
    h, w, _ = rgb.shape
    od = _to_od(rgb.reshape(-1, 3))
    conc = np.linalg.pinv(he) @ od.T
    scale = maxc / maxc_ref
    if not np.all(np.isfinite(scale)) or np.any(scale < 1e-6):
        raise ValueError("Skala konsentrasi stain tidak valid")
    out = IO_MACENKO * np.exp(-(he_ref @ (conc / scale[:, None])))
    return np.clip(out, 0, 255).T.reshape(h, w, 3).astype(np.uint8)


@dataclass
class PatchItem:
    name: str
    source_image: str
    raw_rgb: np.ndarray
    norm_rgb: np.ndarray
    tissue_fraction: float
    blur_score: float
    macenko_mode: str
    grid_coord: tuple[int, int] | None = None  # (x, y) jika berasal dari pemotongan gambar besar


@dataclass
class PreprocessResult:
    patches: list[PatchItem]
    total_candidates: int
    rejected_tissue: int
    rejected_blur: int
    used_fallback_keep: bool
    roi_previews: list[dict[str, Any]]  # info gambar besar + overlay Otsu


def decode_uploaded_images(uploaded_files: list[tuple[str, bytes]]) -> list[tuple[str, np.ndarray]]:
    """Membaca daftar (nama_file, bytes) gambar atau arsip .zip berisi gambar patch."""
    decoded: list[tuple[str, np.ndarray]] = []
    for fname, raw_bytes in uploaded_files:
        suffix = Path(fname).suffix.lower()
        if suffix == ".zip":
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                members = sorted(
                    m
                    for m in zf.namelist()
                    if Path(m).suffix.lower() in IMG_EXTENSIONS
                    and not Path(m).name.startswith(".")
                )
                for m in members:
                    try:
                        img = Image.open(io.BytesIO(zf.read(m))).convert("RGB")
                        decoded.append((Path(m).name, np.array(img)))
                    except Exception:
                        continue
        elif suffix in IMG_EXTENSIONS:
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            decoded.append((Path(fname).name, np.array(img)))
    return decoded


def preprocess_images(
    images: list[tuple[str, np.ndarray]],
    use_macenko: bool = True,
    min_tissue: float = 0.70,
    blur_threshold: float = 100.0,
    max_patches: int = 512,
) -> PreprocessResult:
    """Memotong gambar besar ke grid 224x224, memfilter kualitas jaringan, dan menormalisasi Macenko."""
    candidates: list[dict[str, Any]] = []
    roi_previews: list[dict[str, Any]] = []
    total_candidates = 0
    rej_tissue = 0
    rej_blur = 0

    for fname, rgb in images:
        h, w, _ = rgb.shape
        if h >= PATCH_SIZE * 2 and w >= PATCH_SIZE * 2:
            # Gambar potongan WSI / ROI besar -> Otsu tissue detection + grid 224x224
            mask, otsu_t, overlay = compute_otsu_tissue_mask(rgb)
            roi_previews.append(
                {
                    "name": fname,
                    "rgb": rgb,
                    "overlay": overlay,
                    "width": w,
                    "height": h,
                    "otsu_threshold": otsu_t,
                    "tissue_fraction": float(np.mean(mask)),
                }
            )
            sat_t = max(min(otsu_t, 60.0), 12.0)
            tile_records = []
            for y in range(0, h - PATCH_SIZE + 1, PATCH_SIZE):
                for x in range(0, w - PATCH_SIZE + 1, PATCH_SIZE):
                    total_candidates += 1
                    tile = rgb[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                    tf = patch_tissue_fraction(tile, sat_t)
                    bs = patch_blur_score(tile)
                    tile_records.append((tile, tf, bs, (x, y)))

            kept_for_this_roi = 0
            for tile, tf, bs, (x, y) in tile_records:
                if tf < min_tissue:
                    rej_tissue += 1
                    continue
                if bs < blur_threshold:
                    rej_blur += 1
                    continue
                kept_for_this_roi += 1
                candidates.append(
                    {
                        "name": f"{Path(fname).stem}_x{x}_y{y}.png",
                        "source_image": fname,
                        "raw_rgb": tile,
                        "tf": tf,
                        "bs": bs,
                        "coord": (x, y),
                    }
                )
        else:
            # Gambar patch individual -> resize ke 224x224 bila belum 224x224
            total_candidates += 1
            if (h, w) != (PATCH_SIZE, PATCH_SIZE):
                tile = cv2.resize(rgb, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_CUBIC)
            else:
                tile = rgb
            tf = patch_tissue_fraction(tile, 20.0)
            bs = patch_blur_score(tile)
            candidates.append(
                {
                    "name": fname,
                    "source_image": fname,
                    "raw_rgb": tile,
                    "tf": tf,
                    "bs": bs,
                    "coord": None,
                }
            )

    used_fallback = False
    if not candidates and images:
        # Fallback ramah pengguna bila gambar ROI tidak lolos ambang ketat: ambil patch dengan jaringan tertinggi
        used_fallback = True
        fallback_list = []
        for fname, rgb in images:
            h, w, _ = rgb.shape
            if h >= PATCH_SIZE * 2 and w >= PATCH_SIZE * 2:
                for y in range(0, h - PATCH_SIZE + 1, PATCH_SIZE):
                    for x in range(0, w - PATCH_SIZE + 1, PATCH_SIZE):
                        tile = rgb[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                        fallback_list.append((fname, tile, patch_tissue_fraction(tile, 15.0), patch_blur_score(tile), (x, y)))
            else:
                tile = cv2.resize(rgb, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_CUBIC)
                fallback_list.append((fname, tile, patch_tissue_fraction(tile, 15.0), patch_blur_score(tile), None))
        fallback_list.sort(key=lambda item: (item[2], item[3]), reverse=True)
        for idx, (fname, tile, tf, bs, coord) in enumerate(fallback_list[: min(16, len(fallback_list))], start=1):
            candidates.append(
                {
                    "name": f"{Path(fname).stem}_fallback_{idx:02d}.png" if coord else fname,
                    "source_image": fname,
                    "raw_rgb": tile,
                    "tf": tf,
                    "bs": bs,
                    "coord": coord,
                }
            )

    if len(candidates) > max_patches:
        # Subsampling terurut merata bila jumlah patch melebihi batas interaktif
        idxs = np.linspace(0, len(candidates) - 1, max_patches, dtype=int)
        candidates = [candidates[i] for i in idxs]

    # Normalisasi warna Macenko
    ref = load_macenko_reference()
    he_ref, maxc_ref = ref["HE"], ref["maxC"]
    pooled_fit: tuple[np.ndarray, np.ndarray] | None = None
    pooled_attempted = False

    def get_pooled_fit() -> tuple[np.ndarray, np.ndarray]:
        nonlocal pooled_fit, pooled_attempted
        if not pooled_attempted:
            pooled_attempted = True
            sample_pix = np.concatenate(
                [c["raw_rgb"].reshape(-1, 3) for c in candidates[: min(30, len(candidates))]],
                axis=0,
            )
            if len(sample_pix) > 1_500_000:
                rng = np.random.default_rng(42)
                sample_pix = sample_pix[rng.choice(len(sample_pix), 1_500_000, replace=False)]
            pooled_fit = macenko_fit(sample_pix)
        if pooled_fit is None:
            raise ValueError("Estimasi stain gabungan gagal")
        return pooled_fit

    patches_out: list[PatchItem] = []
    for c in candidates:
        raw = c["raw_rgb"]
        if not use_macenko:
            norm = raw
            mode = "tanpa_macenko"
        else:
            try:
                he, mc = macenko_fit(raw.reshape(-1, 3))
                norm = macenko_transform(raw, he_ref, maxc_ref, he, mc)
                mode = "patch"
            except Exception:
                try:
                    he, mc = get_pooled_fit()
                    norm = macenko_transform(raw, he_ref, maxc_ref, he, mc)
                    mode = "slide_fallback"
                except Exception:
                    norm = raw
                    mode = "asli_fallback"

        patches_out.append(
            PatchItem(
                name=c["name"],
                source_image=c["source_image"],
                raw_rgb=raw,
                norm_rgb=norm,
                tissue_fraction=c["tf"],
                blur_score=c["bs"],
                macenko_mode=mode,
                grid_coord=c["coord"],
            )
        )

    return PreprocessResult(
        patches=patches_out,
        total_candidates=total_candidates,
        rejected_tissue=rej_tissue,
        rejected_blur=rej_blur,
        used_fallback_keep=used_fallback,
        roi_previews=roi_previews,
    )


# ---------------------------------------------------------------------------
# Ekstraksi Fitur Backbone + Inferensi ABMIL
# ---------------------------------------------------------------------------
def extract_patch_features(
    patches_rgb: list[np.ndarray],
    backbone: nn.Module,
    tfm: transforms.Compose,
    batch_size: int = 32,
) -> np.ndarray:
    tensors = [tfm(Image.fromarray(rgb)) for rgb in patches_rgb]
    n = len(tensors)
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch = torch.stack(tensors[start : start + batch_size])
            feats = backbone(batch).float().cpu().numpy()
            chunks.append(feats)
    return np.concatenate(chunks, axis=0)


def compute_attention_stats(attn: np.ndarray) -> dict[str, float]:
    n = len(attn)
    if n <= 1:
        return {"entropy_norm": 0.0, "top5_pct_mass": 1.0, "top1_pct_mass": 1.0}
    a = np.clip(attn.astype(np.float64), 1e-12, 1.0)
    a = a / a.sum()
    entropy_norm = float(-np.sum(a * np.log(a)) / np.log(n))
    sorted_a = np.sort(a)[::-1]
    k5 = max(1, int(np.ceil(0.05 * n)))
    k1 = max(1, int(np.ceil(0.01 * n)))
    return {
        "entropy_norm": entropy_norm,
        "top5_pct_mass": float(sorted_a[:k5].sum()),
        "top1_pct_mass": float(sorted_a[:k1].sum()),
    }


def predict_from_features(
    features: np.ndarray,
    abmil_model: MILModel,
    threshold: float = 0.5,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    if x.ndim == 1:
        x = x.unsqueeze(0)
    with torch.inference_mode():
        logits, attn = abmil_model(x)
        probs = torch.softmax(logits, dim=0).cpu().numpy()
        attn_np = attn.float().cpu().numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    prob_mutant = float(probs[1])
    prob_wildtype = float(probs[0])
    pred_label = "Mutant" if prob_mutant >= threshold else "Wild-Type"
    stats = compute_attention_stats(attn_np)
    return {
        "prob_mutant": prob_mutant,
        "prob_wildtype": prob_wildtype,
        "threshold": threshold,
        "pred_label": pred_label,
        "pred_int": int(prob_mutant >= threshold),
        "attention": attn_np,
        "n_patches": int(x.shape[0]),
        "feature_dim": int(x.shape[1]),
        "abmil_ms": elapsed_ms,
        **stats,
    }


def build_roi_attention_heatmap(
    roi_rgb: np.ndarray,
    patches: list[PatchItem],
    attention: np.ndarray,
    roi_name: str,
) -> np.ndarray | None:
    """Membuat peta panas (heatmap) spasial bobot atensi ABMIL di atas gambar ROI."""
    matching = [
        (p.grid_coord, float(a))
        for p, a in zip(patches, attention)
        if p.source_image == roi_name and p.grid_coord is not None
    ]
    if len(matching) < 2:
        return None
    h, w, _ = roi_rgb.shape
    heat = np.zeros((h, w), dtype=np.float32)
    vals = np.array([v for _, v in matching], dtype=np.float32)
    vmin, vmax = float(vals.min()), float(vals.max())
    denom = max(vmax - vmin, 1e-9)
    for coord, val in matching:
        if coord is None:
            continue
        x, y = coord
        norm_v = (val - vmin) / denom if vmax > vmin + 1e-9 else 0.5
        heat[y : y + PATCH_SIZE, x : x + PATCH_SIZE] = norm_v

    heat_u8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
    cmap_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    active = heat > 0
    blended = roi_rgb.copy()
    blended[active] = (0.55 * roi_rgb[active] + 0.45 * cmap_rgb[active]).astype(np.uint8)
    return blended


def load_feature_file(fname: str, raw_bytes: bytes) -> dict[str, Any]:
    """Memuat bag fitur ekstraksi (.h5, .npz, atau .npy) untuk prediksi langsung ABMIL."""
    suffix = Path(fname).suffix.lower()
    patch_names: list[str] | None = None
    backbone_attr = ""

    if suffix in {".h5", ".hdf5"}:
        import h5py

        with h5py.File(io.BytesIO(raw_bytes), "r") as h:
            if "features" not in h:
                raise ValueError("File HDF5 tidak memiliki dataset 'features'.")
            feats = np.asarray(h["features"][:], dtype=np.float32)
            if "patch_names" in h:
                raw_names = h["patch_names"][:]
                patch_names = [
                    n.decode("utf-8", errors="replace") if isinstance(n, (bytes, np.bytes_)) else str(n)
                    for n in raw_names
                ]
            backbone_attr = str(h.attrs.get("backbone", ""))
    elif suffix == ".npz":
        z = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        key = "features" if "features" in z else ("feats" if "feats" in z else list(z.keys())[0])
        feats = np.asarray(z[key], dtype=np.float32)
    elif suffix == ".npy":
        feats = np.asarray(np.load(io.BytesIO(raw_bytes), allow_pickle=False), dtype=np.float32)
    else:
        raise ValueError(f"Format file fitur tidak didukung: {suffix}")

    if feats.ndim == 1:
        feats = feats[None, :]
    if feats.ndim != 2 or feats.shape[1] not in (384, 2048):
        raise ValueError(
            f"Dimensi fitur harus (N, 384) untuk ViT-S/16 atau (N, 2048) untuk ResNet50; ditemukan {feats.shape}."
        )
    detected_model = "vits16" if feats.shape[1] == 384 else "resnet50"
    if patch_names is None:
        patch_names = [f"patch_{i + 1:05d}" for i in range(feats.shape[0])]
    return {
        "features": feats,
        "patch_names": patch_names,
        "detected_model": detected_model,
        "backbone_attr": backbone_attr,
    }
