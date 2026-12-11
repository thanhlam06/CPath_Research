"""
GIAI DOAN 3: Empirical Stress-Tests (4 Failure Modes of Vahadane 2016)
"""

import os
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data
from skimage.metrics import structural_similarity as ssim

from cpath_stain_utils import (
    rgb_to_od, od_to_rgb, vahadane_basis, vahadane_separate,
    vahadane_wsi_fast, rRMSE, angular_error_deg
)

FIG_DIR = "/home/antigravity/CPath_Research/experiments/vahadane_2016/figures"
os.makedirs(FIG_DIR, exist_ok=True)

src1 = np.array(Image.open("/tmp/vahadane_repo/SNMF stain separation and color normalization/images/source1.png").convert("RGB"))
V_src1 = rgb_to_od(src1)

# ==============================================================================
# STRESS TEST 1: Sensitivity to sparsity parameter lambda
# ==============================================================================
print("=== STRESS TEST 1: NHAY CAM VOI LAMBDA ===")
lambdas = [0.001, 0.01, 0.1, 0.5, 1.0]
W_ref, H_ref = vahadane_separate(src1, lam=0.1, use_l1=True)

fig, axes = plt.subplots(2, len(lambdas), figsize=(16, 6.5))
for i, lam in enumerate(lambdas):
    W_l, H_l = vahadane_separate(src1, lam=lam, use_l1=True)
    rec_err = np.linalg.norm(V_src1 - W_l @ H_l) / np.linalg.norm(V_src1)
    sp_H = np.mean(H_l[0] == 0) * 100
    sp_E = np.mean(H_l[1] == 0) * 100
    e_rm = np.percentile(H_l[1], 99)
    h_rm = np.percentile(H_l[0], 99)
    w_err = rRMSE(W_l, W_ref)
    rec_rgb = od_to_rgb(W_l @ H_l, src1.shape)
    ssim_rec = ssim(src1, rec_rgb, channel_axis=2, data_range=255)
    print(f"lam={lam:<5} | rRMSE(W)={w_err:.4f} | RelRecErr={rec_err:.4f} | SSIM_rec={ssim_rec:.4f} | Zero(H)={sp_H:5.1f}% | Zero(E)={sp_E:5.1f}% | H_RM={h_rm:.3f} | E_RM={e_rm:.3f}")

    e_only = od_to_rgb(np.outer(W_l[:, 1], H_l[1]), src1.shape)
    axes[0, i].imshow(rec_rgb); axes[0, i].set_title(f"lam={lam}\nSSIM={ssim_rec:.3f}"); axes[0, i].axis("off")
    axes[1, i].imshow(e_only); axes[1, i].set_title(f"E-ch (Zero={sp_E:.1f}%)"); axes[1, i].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "stage3_test1_lambda_sweep.png"), dpi=150)
plt.close()

# ==============================================================================
# STRESS TEST 2: Tissue-imbalanced patches
# ==============================================================================
print("\n=== STRESS TEST 2: PATCH MAT CAN BANG MO ===")
# Construct 3 patches from source1 / synthetic extreme imbalance:
# (a) Balanced patch (center of source1)
h_im, w_im, _ = src1.shape
p_bal = src1[h_im//4:3*h_im//4, w_im//4:3*w_im//4]
# (b) Mostly white (>96% white lumen + tiny 4% tissue corner)
p_white = np.full((256, 256, 3), 252, dtype=np.uint8)
p_white[:50, :50] = src1[100:150, 100:150]
# (c) Dense nuclei-only patch (select darkest purple pixels from source1)
od_norm = np.linalg.norm(V_src1, axis=0)
# Nuclei have high OD and high R-to-G/B ratio (low R, low G, higher B)
flat_rgb = src1.reshape(-1, 3)
nuclei_idx = np.argsort(flat_rgb[:, 0].astype(float) + flat_rgb[:, 1].astype(float))[:256*256]
p_nuclei = flat_rgb[nuclei_idx].reshape(256, 256, 3)

W_bal = vahadane_basis(p_bal, lam=0.1)
for name, p in [("Balanced", p_bal), ("96%_White_4%_Tissue", p_white), ("100%_Dense_Nuclei", p_nuclei)]:
    Wp = vahadane_basis(p, lam=0.1)
    err_w = rRMSE(Wp, W_bal)
    ang_h = angular_error_deg(Wp[:, 0], W_bal[:, 0])
    ang_e = angular_error_deg(Wp[:, 1], W_bal[:, 1])
    print(f"{name:22s} | rRMSE(W, W_bal)={err_w:.4f} | Angle_H={ang_h:5.2f} deg | Angle_E={ang_e:5.2f} deg")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (t, p) in zip(axes, [("Balanced", p_bal), ("96% White + 4% Tissue", p_white), ("100% Dense Nuclei", p_nuclei)]):
    ax.imshow(p); ax.set_title(t); ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "stage3_test2_imbalanced_patches.png"), dpi=150)
plt.close()

# ==============================================================================
# STRESS TEST 3: Artifacts (Marker pen & Tissue fold) breakdown %
# ==============================================================================
print("\n=== STRESS TEST 3: NHIEU NGOAI LAI (MARKER PEN & TISSUE FOLD) ===")
wsi = np.array(Image.open("/tmp/vahadane_repo/Fast stain separation and color normalization/images/source.tiff").convert("RGB"))
W_clean, H_clean, _, _ = vahadane_wsi_fast(wsi, grid_n=6, patch_size=250, lum_thresh=0.90, lam=0.1)
H_clean_rm = np.percentile(H_clean, 99, axis=1)

ratios = [0.0, 0.05, 0.15, 0.30, 0.45, 0.55]
rng = np.random.default_rng(123)
rrmse_list, hrm_err_list = [], []

for p_art in ratios:
    wsi_art = wsi.copy()
    if p_art > 0:
        # Inject bright green/blue marker pen on top rows + dark tissue fold
        n_rows = int(wsi.shape[0] * p_art)
        half_r = n_rows // 2
        # Green/cyan marker pen
        wsi_art[:half_r, :, 0] = 15
        wsi_art[:half_r, :, 1] = 180
        wsi_art[:half_r, :, 2] = 60
        # Dark tissue fold (near black)
        wsi_art[half_r:n_rows, :, :] = 12

    W_art, H_art, _, _ = vahadane_wsi_fast(wsi_art, grid_n=6, patch_size=250, lum_thresh=0.90, lam=0.1)
    H_art_rm = np.percentile(H_art, 99, axis=1)
    w_err = rRMSE(W_art, W_clean)
    rm_err = np.linalg.norm(H_art_rm - H_clean_rm) / np.linalg.norm(H_clean_rm)
    rrmse_list.append(w_err)
    hrm_err_list.append(rm_err)
    print(f"Artifact={int(p_art*100):2d}% | rRMSE(W_art, W_clean)={w_err:.4f} | RelErr(H_RM)={rm_err:.4f} | H_RM={np.round(H_art_rm,3)}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot([int(x*100) for x in ratios], rrmse_list, "o-", linewidth=2, color="navy")
ax[0].set_xlabel("Ti le nhieu Artifact (%)"); ax[0].set_ylabel("rRMSE(W_art, W_clean)")
ax[0].set_title("Do ben cua Element-wise Median (W_WSI)"); ax[0].grid(True, alpha=0.3)

ax[1].plot([int(x*100) for x in ratios], hrm_err_list, "s-", linewidth=2, color="crimson")
ax[1].set_xlabel("Ti le nhieu Artifact (%)"); ax[1].set_ylabel("Relative Error cua H^RM (99%)")
ax[1].set_title("Do ben cua Phan vi 99% (H^RM)"); ax[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "stage3_test3_artifact_breakdown.png"), dpi=150)
plt.close()

# ==============================================================================
# STRESS TEST 4: Beer-Lambert violation on IHC-DAB (Hematoxylin + DAB)
# ==============================================================================
print("\n=== STRESS TEST 4: VI PHAM BEER-LAMBERT TREN IHC-DAB ===")
ihc = data.immunohistochemistry()  # (512, 512, 3) uint8
V_ihc = rgb_to_od(ihc)
W_ihc, H_ihc = vahadane_separate(ihc, lam=0.1, use_l1=True)
# Also evaluate with r=2 on H&E (source1) for direct comparison
rel_err_he = np.linalg.norm(V_src1 - W_ref @ H_ref) / np.linalg.norm(V_src1)
rel_err_ihc = np.linalg.norm(V_ihc - W_ihc @ H_ihc) / np.linalg.norm(V_ihc)

# Check residual on dark DAB regions (brown pixels: R > B + 20, dark G/B)
dab_mask = ((ihc[:, :, 0].astype(int) - ihc[:, :, 2].astype(int)) > 25) & (ihc[:, :, 2] < 150)
dab_mask_flat = dab_mask.reshape(-1)
res_ihc = np.linalg.norm(V_ihc - W_ihc @ H_ihc, axis=0)
res_he = np.linalg.norm(V_src1 - W_ref @ H_ref, axis=0)

print(f"H&E (source1) RelRecErr = {rel_err_he:.4f} | Mean pixel OD residual = {res_he.mean():.4f} | 99% residual = {np.percentile(res_he,99):.4f}")
print(f"IHC (H&DAB)   RelRecErr = {rel_err_ihc:.4f} | Mean pixel OD residual = {res_ihc.mean():.4f} | 99% residual = {np.percentile(res_ihc,99):.4f}")
print(f"IHC dark DAB region ({np.mean(dab_mask_flat)*100:.1f}% pixels) Mean OD residual = {res_ihc[dab_mask_flat].mean():.4f}")

ihc_rec = od_to_rgb(W_ihc @ H_ihc, ihc.shape)
ssim_ihc = ssim(ihc, ihc_rec, channel_axis=2, data_range=255)
ssim_he = ssim(src1, od_to_rgb(W_ref @ H_ref, src1.shape), channel_axis=2, data_range=255)
print(f"Reconstruction SSIM: H&E={ssim_he:.4f} vs IHC-DAB={ssim_ihc:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(ihc); axes[0].set_title("Original IHC (H+DAB)"); axes[0].axis("off")
axes[1].imshow(ihc_rec); axes[1].set_title(f"SNMF (r=2) Recon\nSSIM={ssim_ihc:.3f}"); axes[1].axis("off")
im_res = axes[2].imshow(res_ihc.reshape(ihc.shape[:2]), cmap="hot")
axes[2].set_title(f"OD Residual ||V-WH||_2\nRelErr={rel_err_ihc:.3f}"); axes[2].axis("off")
plt.colorbar(im_res, ax=axes[2], fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "stage3_test4_ihc_dab_violation.png"), dpi=150)
plt.close()
