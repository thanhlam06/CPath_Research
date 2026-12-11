"""
GIAI DOAN 4: Deep Comparison (Raw vs Reinhard vs Macenko vs Vahadane)
- Branch 1: Visual Forensics (Diff maps, 40x crops, H vs E scatter, Otsu & Nuclei masks)
- Branch 2: Embedding Alignment (ResNet50 on 30 paired Scanner A vs Scanner B patches, PCA)
- Branch 3: Hard-Region Stress Tests (>70% Lumen, 50% Faint OD, 10% Artifact propagation)
"""

import os
import time
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu
from sklearn.decomposition import PCA

import torch
import torch.nn as nn
from torchvision import models, transforms

from cpath_stain_utils import (
    rgb_to_od, od_to_rgb, reinhard_normalize,
    macenko_normalize, macenko_separate, macenko_basis,
    vahadane_normalize, vahadane_separate, vahadane_basis
)

FIG_DIR = "/home/antigravity/CPath_Research/experiments/vahadane_2016/figures/stage4"
os.makedirs(FIG_DIR, exist_ok=True)

# Load real H&E images
src1 = np.array(Image.open("/tmp/vahadane_repo/SNMF stain separation and color normalization/images/source1.png").convert("RGB"))
tgt1 = np.array(Image.open("/tmp/vahadane_repo/SNMF stain separation and color normalization/images/target1.png").convert("RGB"))
wsi = np.array(Image.open("/tmp/vahadane_repo/Fast stain separation and color normalization/images/source.tiff").convert("RGB"))

# Precompute target bases once for fair per-patch timing in Branch 2 & 3
W_mac_t = macenko_basis(tgt1)
_, H_mac_t = macenko_separate(tgt1, W_mac_t)
H_mac_t_rm = np.percentile(H_mac_t, 99, axis=1)

W_vah_t, H_vah_t = vahadane_separate(tgt1, lam=0.1, use_l1=True)
H_vah_t_rm = np.percentile(H_vah_t, 99, axis=1)

def norm_with_method(patch, target, method):
    if method == "Raw":
        return patch.copy()
    elif method == "Reinhard":
        return reinhard_normalize(patch, target)
    elif method == "Macenko":
        W_s, H_s = macenko_separate(patch)
        H_s_rm = np.percentile(H_s, 99, axis=1)
        H_s_norm = (H_s / (H_s_rm[:, None] + 1e-8)) * H_mac_t_rm[:, None]
        return od_to_rgb(W_mac_t @ H_s_norm, patch.shape)
    elif method == "Vahadane":
        W_s, H_s = vahadane_separate(patch, lam=0.1, use_l1=True)
        H_s_rm = np.percentile(H_s, 99, axis=1)
        H_s_norm = (H_s / (H_s_rm[:, None] + 1e-8)) * H_vah_t_rm[:, None]
        return od_to_rgb(W_vah_t @ H_s_norm, patch.shape)
    raise ValueError(method)

METHODS = ["Raw", "Reinhard", "Macenko", "Vahadane"]

# ==============================================================================
# BRANCH 1: Visual Forensics & Morphological Preprocessing Impact
# ==============================================================================
print("=================================================================")
print("NHANH 1: VISUAL FORENSICS & TIEN XU LY HINH THAI (source1.png)")
print("=================================================================")

imgs_b1 = {m: norm_with_method(src1, tgt1, m) for m in METHODS}

# 1.1 Amplified Difference Maps
diff_vah_mac = np.clip(np.abs(imgs_b1["Vahadane"].astype(int) - imgs_b1["Macenko"].astype(int)).mean(axis=2) * 5, 0, 255).astype(np.uint8)
diff_vah_rei = np.clip(np.abs(imgs_b1["Vahadane"].astype(int) - imgs_b1["Reinhard"].astype(int)).mean(axis=2) * 5, 0, 255).astype(np.uint8)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
im0 = axes[0].imshow(diff_vah_mac, cmap="inferno", vmin=0, vmax=255)
axes[0].set_title("|Vahadane - Macenko| * 5"); axes[0].axis("off")
plt.colorbar(im0, ax=axes[0], fraction=0.046)
im1 = axes[1].imshow(diff_vah_rei, cmap="inferno", vmin=0, vmax=255)
axes[1].set_title("|Vahadane - Reinhard| * 5"); axes[1].axis("off")
plt.colorbar(im1, ax=axes[1], fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "branch1_diff_maps.png"), dpi=150)
plt.close()

# 1.2 Auto-crop 2 regions of 128x128: (a) dense nuclei boundary, (b) lumen boundary
H_im, W_im, _ = src1.shape
best_nuc_score, nuc_xy = -1, (0, 0)
best_lum_score, lum_xy = -1, (0, 0)
lumen_gt = np.all(src1 > 220, axis=2)
# Purple nuclei proxy: low R & G, relatively higher B, dark overall
gray_src = cv2.cvtColor(src1, cv2.COLOR_RGB2GRAY)
edges = cv2.Canny(gray_src, 50, 150) > 0

for y in range(0, H_im - 128, 32):
    for x in range(0, W_im - 128, 32):
        patch_l = lumen_gt[y:y+128, x:x+128].mean()
        patch_e = edges[y:y+128, x:x+128].mean()
        patch_dark = (gray_src[y:y+128, x:x+128] < 110).mean()
        # Dense nuclei boundary: high dark nuclei + high edges + low lumen
        n_score = patch_dark * 2.0 + patch_e - patch_l
        if n_score > best_nuc_score:
            best_nuc_score, nuc_xy = n_score, (y, x)
        # Lumen boundary: ~40-60% lumen + edges
        l_score = (1.0 - abs(patch_l - 0.5) * 2.0) + patch_e * 2.0
        if 0.35 <= patch_l <= 0.65 and l_score > best_lum_score:
            best_lum_score, lum_xy = l_score, (y, x)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for col, m in enumerate(METHODS):
    yn, xn = nuc_xy
    yl, xl = lum_xy
    axes[0, col].imshow(imgs_b1[m][yn:yn+128, xn:xn+128])
    axes[0, col].set_title(f"{m}\n(Bien nhan 128x128)"); axes[0, col].axis("off")
    axes[1, col].imshow(imgs_b1[m][yl:yl+128, xl:xl+128])
    axes[1, col].set_title(f"{m}\n(Vien lumen 128x128)"); axes[1, col].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "branch1_zoom_crops.png"), dpi=150)
plt.close()

# 1.3 2D Joint Density / Scatter of H vs E (Macenko vs Vahadane)
_, H_mac_b1 = macenko_separate(src1)
_, H_vah_b1 = vahadane_separate(src1, lam=0.1, use_l1=True)
idx_sc = np.random.default_rng(7).choice(H_mac_b1.shape[1], size=15000, replace=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hexbin(H_mac_b1[0, idx_sc], H_mac_b1[1, idx_sc], gridsize=45, cmap="viridis", mincnt=1, bins="log")
axes[0].axhline(0, color="red", linestyle="--", linewidth=1); axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
axes[0].set_title(f"Macenko (SVD): H vs E\n(H<0 or E<0: {np.mean((H_mac_b1[0]<0)|(H_mac_b1[1]<0))*100:.2f}%)")
axes[0].set_xlabel("H density"); axes[0].set_ylabel("E density")

axes[1].hexbin(H_vah_b1[0, idx_sc], H_vah_b1[1, idx_sc], gridsize=45, cmap="viridis", mincnt=1, bins="log")
axes[1].axhline(0, color="red", linestyle="--", linewidth=1); axes[1].axvline(0, color="red", linestyle="--", linewidth=1)
axes[1].set_title(f"Vahadane (SNMF): H vs E\n(Sparsity H=0 or E=0: {np.mean((H_vah_b1[0]==0)|(H_vah_b1[1]==0))*100:.2f}%)")
axes[1].set_xlabel("H density"); axes[1].set_ylabel("E density")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "branch1_he_joint_density.png"), dpi=150)
plt.close()

# 1.4 Otsu Tissue Masking & Simple Nuclei Mask (H-channel thresholding)
def compute_masks(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    # Tissue = dark / non-white; invert gray so tissue is bright for Otsu
    inv = 255 - gray
    t_otsu = threshold_otsu(inv)
    tissue_mask = inv > t_otsu

    # Nuclei mask via H-channel OD (Red OD is strongly absorbed by Hematoxylin, or simple SNMF/Macenko H)
    # Use fixed standard OD projection for nuclei proxy or Otsu on Red OD inside tissue
    od_r = -np.log(np.clip(img_rgb[:, :, 0].astype(float), 1.0, 255.0) / 255.0)
    t_nuc = threshold_otsu(od_r[tissue_mask]) if tissue_mask.sum() > 0 else 0.5
    nuclei_mask = (od_r > t_nuc) & tissue_mask
    return tissue_mask, nuclei_mask

def iou_dice(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = inter / (union + 1e-8)
    dice = (2.0 * inter) / (pred.sum() + gt.sum() + 1e-8)
    return iou, dice

gt_tissue, gt_nuclei = compute_masks(imgs_b1["Raw"])
lumen_fp_rates = {}

fig, axes = plt.subplots(2, 4, figsize=(15, 7))
print(f"{'Method':10s} | {'Lumen FP Rate':13s} | {'Tissue IoU':10s} | {'Tissue Dice':11s} | {'Nuclei IoU':10s} | {'Nuclei Dice':11s}")
print("-" * 78)
for col, m in enumerate(METHODS):
    t_m, n_m = compute_masks(imgs_b1[m])
    # False positive lumen rate: % of true white lumen pixels (R,G,B>220 in Raw) classified as tissue
    fp_lumen = np.logical_and(t_m, lumen_gt).sum() / (lumen_gt.sum() + 1e-8) * 100.0
    lumen_fp_rates[m] = fp_lumen
    t_iou, t_dice = iou_dice(t_m, gt_tissue)
    n_iou, n_dice = iou_dice(n_m, gt_nuclei)
    print(f"{m:10s} | {fp_lumen:12.2f}% | {t_iou:10.4f} | {t_dice:11.4f} | {n_iou:10.4f} | {n_dice:11.4f}")

    axes[0, col].imshow(t_m, cmap="gray"); axes[0, col].set_title(f"{m} Tissue Mask\nLumen FP={fp_lumen:.2f}%"); axes[0, col].axis("off")
    axes[1, col].imshow(n_m, cmap="magma"); axes[1, col].set_title(f"{m} Nuclei Mask\nDice={n_dice:.3f}"); axes[1, col].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "branch1_morphological_masks.png"), dpi=150)
plt.close()

# ==============================================================================
# BRANCH 2: Embedding Alignment (ResNet50 pretrained, Scanner A vs Scanner B)
# ==============================================================================
print("\n=================================================================")
print("NHANH 2: EMBEDDING ALIGNMENT (ResNet50, N=30 paired patches)")
print("=================================================================")

# Select 30 diverse 224x224 non-overlapping patches from source.tiff (1663x1663)
candidates = []
for y in range(0, wsi.shape[0] - 224, 224):
    for x in range(0, wsi.shape[1] - 224, 224):
        p = wsi[y:y+224, x:x+224]
        lum_frac = np.all(p > 220, axis=2).mean()
        if lum_frac < 0.90:  # keep tissue-bearing patches (including lumen-rich ones)
            candidates.append((lum_frac, p))
candidates.sort(key=lambda z: z[0])
# Pick 30 evenly spaced across the lumen/density spectrum
idxs = np.linspace(0, len(candidates) - 1, 30, dtype=int)
patches_A = [candidates[i][1] for i in idxs]

# Simulate Scanner B (Hamamatsu-like shift: warmer Eosin, shifted H angle, gamma=1.15, exposure=0.92)
def simulate_scanner_B(patch_rgb):
    V = rgb_to_od(patch_rgb)
    # Apply linear color matrix shift in OD space + gamma/exposure
    M_shift = np.array([
        [0.92, 0.14, 0.04],
        [0.08, 1.08, 0.05],
        [0.10, 0.06, 0.88]
    ])
    V_b = M_shift @ V
    rgb_b = od_to_rgb(V_b, patch_rgb.shape)
    # Gamma + exposure
    arr = (rgb_b.astype(np.float32) / 255.0) ** 1.12 * 0.94
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

patches_B = [simulate_scanner_B(p) for p in patches_A]

# Load pretrained ResNet50
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
resnet.fc = nn.Identity()
resnet.eval().to(device)

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_embeddings(patch_list):
    batch = torch.stack([preprocess(p) for p in patch_list]).to(device)
    with torch.no_grad():
        feats = resnet(batch).cpu().numpy()
    feats /= (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    return feats

def cosine_dist(a, b):
    return 1.0 - np.sum(a * b, axis=-1)

runtimes_per_patch = {}
intra_dists = {}
inter_dists = {}
align_ratios = {}
embs_store = {}

print(f"{'Method':10s} | {'Runtime/patch':14s} | {'d_intra (↓)':12s} | {'d_inter':10s} | {'Align Ratio (↑)':15s}")
print("-" * 72)

for m in METHODS:
    t0 = time.perf_counter()
    norm_A = [norm_with_method(p, tgt1, m) for p in patches_A]
    norm_B = [norm_with_method(p, tgt1, m) for p in patches_B]
    dt = (time.perf_counter() - t0) / (2 * len(patches_A))
    runtimes_per_patch[m] = dt

    emb_A = get_embeddings(norm_A)
    emb_B = get_embeddings(norm_B)
    embs_store[m] = (emb_A, emb_B)

    d_intra = float(np.mean(cosine_dist(emb_A, emb_B)))
    # Inter-patch cosine distance among distinct patches in Scanner A
    sim_mat = emb_A @ emb_A.T
    mask_off = ~np.eye(len(emb_A), dtype=bool)
    d_inter = float(np.mean(1.0 - sim_mat[mask_off]))
    ratio = d_inter / (d_intra + 1e-12)

    intra_dists[m] = d_intra
    inter_dists[m] = d_inter
    align_ratios[m] = ratio
    print(f"{m:10s} | {dt*1000:10.2f} ms  | {d_intra:12.4f} | {d_inter:10.4f} | {ratio:15.2f}")

# PCA 2D Visualization
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
for col, m in enumerate(METHODS):
    eA, eB = embs_store[m]
    both = np.vstack([eA, eB])
    coords = PCA(n_components=2, random_state=42).fit_transform(both)
    cA, cB = coords[:30], coords[30:]
    for i in range(30):
        axes[col].plot([cA[i, 0], cB[i, 0]], [cA[i, 1], cB[i, 1]], color="gray", alpha=0.45, linewidth=1)
    axes[col].scatter(cA[:, 0], cA[:, 1], c="royalblue", s=28, label="Scanner A")
    axes[col].scatter(cB[:, 0], cB[:, 1], c="darkorange", marker="^", s=28, label="Scanner B")
    axes[col].set_title(f"{m}\nd_intra={intra_dists[m]:.4f} | Ratio={align_ratios[m]:.2f}")
    axes[col].legend(fontsize=8)
    axes[col].grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "branch2_pca_alignment.png"), dpi=150)
plt.close()

# ==============================================================================
# BRANCH 3: Hard-Region Stress Tests (>70% Lumen, Faint OD, 10% Artifact)
# ==============================================================================
print("\n=================================================================")
print("NHANH 3: STRESS-TEST TREN VUNG MO KHO & NHIEU NHIEU")
print("=================================================================")

# Pick a clean tissue-rich 224x224 reference patch from source.tiff
ref_patch = candidates[5][1]  # dense balanced tissue

# Scenario 1: >75% white lumen + 25% tissue
s1_clean = ref_patch.copy()
s1_lumen = np.full((224, 224, 3), 253, dtype=np.uint8)
s1_lumen[:112, :112] = ref_patch[:112, :112]  # 25% tissue, 75% white lumen

# Scenario 2: Faint / Over-exposed (50% OD reduction)
V_ref = rgb_to_od(ref_patch)
s2_faint = od_to_rgb(0.5 * V_ref, ref_patch.shape)

# Scenario 3: 10% Artifact (dark tissue fold + green marker pen on top 22 rows ~ 9.8%)
s3_art = ref_patch.copy()
s3_art[:11, :, :] = [12, 12, 12]       # dark fold
s3_art[11:22, :, :] = [15, 180, 60]    # green marker pen
clean_region_mask = np.ones((224, 224), dtype=bool)
clean_region_mask[:22, :] = False

scenarios = [
    ("1_Lumen_gt70pct", ref_patch, s1_lumen),
    ("2_Faint_50pctOD", ref_patch, s2_faint),
    ("3_Artifact_10pct", ref_patch, s3_art),
]

drift_summary = {m: [] for m in METHODS}
fig, axes = plt.subplots(3, 5, figsize=(16, 9))

for row, (sname, p_clean, p_hard) in enumerate(scenarios):
    print(f"\n--- {sname} ---")
    axes[row, 0].imshow(p_hard); axes[row, 0].set_title(f"{sname}\n(Input)"); axes[row, 0].axis("off")
    for col, m in enumerate(METHODS):
        n_clean = norm_with_method(p_clean, tgt1, m)
        n_hard = norm_with_method(p_hard, tgt1, m)
        e_clean = get_embeddings([n_clean])[0]
        e_hard = get_embeddings([n_hard])[0]
        drift = float(cosine_dist(e_clean, e_hard))
        drift_summary[m].append(drift)

        # Clean-region pixel MAE (for Scenario 3 especially, shows error propagation!)
        if sname == "3_Artifact_10pct":
            prop_mae = np.abs(n_hard[clean_region_mask].astype(float) - n_clean[clean_region_mask].astype(float)).mean()
            extra = f" | CleanRegionMAE={prop_mae:.2f}"
        elif sname == "1_Lumen_gt70pct":
            lum_bg = n_hard[120:, 120:].mean(axis=(0, 1))
            lum_err = np.linalg.norm(lum_bg - 255.0)
            extra = f" | LumenDist={lum_err:.2f}"
        else:
            contrast_std = cv2.cvtColor(n_hard, cv2.COLOR_RGB2GRAY).std()
            extra = f" | ContrastStd={contrast_std:.2f}"

        print(f"  {m:10s} | Embedding Drift={drift:.4f}{extra}")
        axes[row, col + 1].imshow(n_hard)
        axes[row, col + 1].set_title(f"{m}\nDrift={drift:.4f}"); axes[row, col + 1].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "branch3_hard_stress_tests.png"), dpi=150)
plt.close()

# ==============================================================================
# FINAL SUMMARY TABLE
# ==============================================================================
print("\n=================================================================")
print("BANG TONG HOP CUOI CUNG (STAGE 4 SUMMARY)")
print("=================================================================")
print(f"{'Method':10s} | {'Runtime/patch':13s} | {'Lumen FP':9s} | {'d_intra (↓)':11s} | {'AlignRatio (↑)':14s} | {'Avg Hard Drift (↓)':18s}")
print("-" * 88)
for m in METHODS:
    avg_drift = float(np.mean(drift_summary[m]))
    print(f"{m:10s} | {runtimes_per_patch[m]*1000:10.2f} ms | {lumen_fp_rates[m]:7.2f}%  | {intra_dists[m]:11.4f} | {align_ratios[m]:14.2f} | {avg_drift:18.4f}")
