"""
GIAI DOAN 2: Real H&E Data & Milestone Evaluation (Mốc 1 -> Mốc 4)
"""

import os
import time
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from scipy.stats import pearsonr

from cpath_stain_utils import (
    rgb_to_od, od_to_rgb, reinhard_normalize,
    macenko_normalize, macenko_separate,
    vahadane_normalize, vahadane_separate, vahadane_basis,
    vahadane_wsi_fast, rRMSE, angular_error_deg
)

FIG_DIR = "/home/antigravity/CPath_Research/experiments/vahadane_2016/figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Load real H&E source1 & target1 from Vahadane repo
src1 = np.array(Image.open("/tmp/vahadane_repo/SNMF stain separation and color normalization/images/source1.png").convert("RGB"))
tgt1 = np.array(Image.open("/tmp/vahadane_repo/SNMF stain separation and color normalization/images/target1.png").convert("RGB"))

print(f"Loaded source1: {src1.shape}, target1: {tgt1.shape}")

# Run Reinhard, Macenko, Vahadane
out_rein = reinhard_normalize(src1, tgt1)
out_mac, W_mac_s, W_mac_t, H_mac_s = macenko_normalize(src1, tgt1)
out_vah, W_vah_s, W_vah_t, H_vah_s = vahadane_normalize(src1, tgt1, lam=0.1)

# --- MOC 1: Stain Basis W (3D OD plot + angular diff + rRMSE) ---
print("\n=== MOC 1: STAIN BASIS W ===")
print("W_macenko (source1):\n", np.round(W_mac_s, 4))
print("W_vahadane (source1):\n", np.round(W_vah_s, 4))
ang_H = angular_error_deg(W_mac_s[:, 0], W_vah_s[:, 0])
ang_E = angular_error_deg(W_mac_s[:, 1], W_vah_s[:, 1])
rrmse_W = rRMSE(W_mac_s, W_vah_s)
print(f"Goc lech H (SVD vs SNMF): {ang_H:.2f} deg | Goc lech E (SVD vs SNMF): {ang_E:.2f} deg | rRMSE(W_svd, W_snmf): {rrmse_W:.4f}")

fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(111, projection="3d")
V_s = rgb_to_od(src1)
idx = np.random.default_rng(0).choice(V_s.shape[1], size=2000, replace=False)
ax.scatter(V_s[0, idx], V_s[1, idx], V_s[2, idx], s=2, alpha=0.15, c="gray", label="OD pixels")
for j, (name, c) in enumerate([("H", "navy"), ("E", "crimson")]):
    ax.quiver(0, 0, 0, W_mac_s[0, j], W_mac_s[1, j], W_mac_s[2, j], length=1.8, color=c, linestyle="--", linewidth=2, label=f"SVD {name}")
    ax.quiver(0, 0, 0, W_vah_s[0, j], W_vah_s[1, j], W_vah_s[2, j], length=1.8, color=c, linewidth=3, label=f"SNMF {name}")
ax.set_xlabel("OD Red"); ax.set_ylabel("OD Green"); ax.set_zlabel("OD Blue")
ax.set_title("Moc 1: Stain Basis W trong khong gian OD 3D")
ax.legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "stage2_moc1_3d_basis.png"), dpi=150)
plt.close()

# --- MOC 2: Stain Density Map H ---
print("\n=== MOC 2: STAIN DENSITY MAP H ===")
neg_mac_pct = np.mean(H_mac_s < 0) * 100
zero_vah_pct = np.mean(H_vah_s == 0) * 100
r_H, _ = pearsonr(H_mac_s[0], H_vah_s[0])
r_E, _ = pearsonr(H_mac_s[1], H_vah_s[1])
# Cross-channel correlation between H and E (lower = cleaner separation, less leakage)
cross_mac, _ = pearsonr(np.maximum(H_mac_s[0], 0), np.maximum(H_mac_s[1], 0))
cross_vah, _ = pearsonr(H_vah_s[0], H_vah_s[1])
print(f"Macenko H<0 ratio: {neg_mac_pct:.2f}% | Vahadane H==0 (sparsity): {zero_vah_pct:.2f}%")
print(f"Pearson(H_mac, H_vah): H-ch={r_H:.4f}, E-ch={r_E:.4f}")
print(f"Cross-channel corr(H, E): Macenko={cross_mac:.4f}, Vahadane={cross_vah:.4f}")

# Reconstruct pure H-only and E-only RGB images for visual check
h_img_mac = od_to_rgb(np.outer(W_mac_s[:, 0], np.maximum(H_mac_s[0], 0)), src1.shape)
e_img_mac = od_to_rgb(np.outer(W_mac_s[:, 1], np.maximum(H_mac_s[1], 0)), src1.shape)
h_img_vah = od_to_rgb(np.outer(W_vah_s[:, 0], H_vah_s[0]), src1.shape)
e_img_vah = od_to_rgb(np.outer(W_vah_s[:, 1], H_vah_s[1]), src1.shape)

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes[0, 0].imshow(src1); axes[0, 0].set_title("Source H&E")
axes[0, 1].imshow(h_img_mac); axes[0, 1].set_title("Macenko H-channel")
axes[0, 2].imshow(e_img_mac); axes[0, 2].set_title("Macenko E-channel")
axes[1, 0].imshow(tgt1); axes[1, 0].set_title("Target H&E")
axes[1, 1].imshow(h_img_vah); axes[1, 1].set_title("Vahadane SNMF H-channel")
axes[1, 2].imshow(e_img_vah); axes[1, 2].set_title("Vahadane SNMF E-channel")
for a in axes.ravel(): a.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "stage2_moc2_stain_separation.png"), dpi=150)
plt.close()

# --- MOC 3: Normalized Image SPCN & Lumen Preservation ---
print("\n=== MOC 3: ANH CHUAN HOA SPCN & LUMEN CHECK ===")
# Define lumen mask on source1: bright white pixels (R,G,B > 220)
lumen_mask = np.all(src1 > 220, axis=2)
lumen_ratio = np.mean(lumen_mask) * 100
print(f"Ti le lumen tren source1: {lumen_ratio:.2f}%")
for name, img in [("Source", src1), ("Reinhard", out_rein), ("Macenko", out_mac), ("Vahadane_SPCN", out_vah)]:
    lum_rgb = img[lumen_mask].mean(axis=0)
    lum_dist = np.linalg.norm(lum_rgb - np.array([255, 255, 255]))
    s_val = ssim(src1, img, channel_axis=2, data_range=255)
    p_val = np.mean([pearsonr(src1[:, :, c].ravel(), img[:, :, c].ravel())[0] for c in range(3)])
    # Grayscale/structure correlation (luminance)
    g_src = cv2.cvtColor(src1, cv2.COLOR_RGB2GRAY).astype(float)
    g_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)
    ssim_gray = ssim(g_src, g_img, data_range=255)
    print(f"{name:14s} | Lumen Mean RGB={np.round(lum_rgb,1)} (dist to 255={lum_dist:.2f}) | SSIM_RGB={s_val:.4f} | SSIM_Gray={ssim_gray:.4f} | Pearson={p_val:.4f}")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for col, (title, im) in enumerate([("Source", src1), ("Reinhard", out_rein), ("Macenko", out_mac), ("Vahadane SPCN", out_vah)]):
    axes[0, col].imshow(im); axes[0, col].set_title(title); axes[0, col].axis("off")
    for c, col_c in enumerate(["r", "g", "b"]):
        axes[1, col].hist(im[:, :, c].ravel(), bins=64, range=(0, 255), alpha=0.5, color=col_c, density=True)
    axes[1, col].set_title(f"{title} RGB Hist")
    axes[1, col].set_xlim(0, 255)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "stage2_moc3_normalization_hist.png"), dpi=150)
plt.close()

# --- MOC 4: WSI Acceleration Scheme on source.tiff (1663 x 1663) ---
print("\n=== MOC 4: TANG TOC WSI (source.tiff 1663x1663) ===")
wsi = np.array(Image.open("/tmp/vahadane_repo/Fast stain separation and color normalization/images/source.tiff").convert("RGB"))
print(f"WSI shape: {wsi.shape} ({wsi.shape[0]*wsi.shape[1]:,} pixels)")

t0 = time.perf_counter()
W_slow = vahadane_basis(wsi, r=2, lam=0.1, n_iter=35, max_samples=None)  # Full WSI pixels!
_, H_slow = vahadane_separate(wsi, W=W_slow, lam=0.1, use_l1=True)
t_slow = time.perf_counter() - t0

t0 = time.perf_counter()
W_fast, H_fast, n_samp, n_kept = vahadane_wsi_fast(wsi, grid_n=6, patch_size=250, lum_thresh=0.90, lam=0.1)
t_fast = time.perf_counter() - t0

w_rrmse_wsi = rRMSE(W_fast, W_slow)
ang_wsi_H = angular_error_deg(W_fast[:, 0], W_slow[:, 0])
ang_wsi_E = angular_error_deg(W_fast[:, 1], W_slow[:, 1])
speedup = t_slow / t_fast

print(f"Direct Full-WSI SNMF : time = {t_slow:.2f}s")
print(f"Fast 6x6 Grid + Pinv : time = {t_fast:.2f}s (sampled {n_samp}, kept {n_kept} non-white patches)")
print(f"Speedup              : {speedup:.2f}x")
print(f"rRMSE(W_fast, W_slow): {w_rrmse_wsi:.4f} | Angle diff: H={ang_wsi_H:.2f} deg, E={ang_wsi_E:.2f} deg")
