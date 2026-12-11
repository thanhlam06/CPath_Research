"""
GIAI DOAN 1: Toy Matrix Walkthrough (Vahadane et al., IEEE TMI 2016)
I in R^{3 x 4} (RGB x 4 representative pixels):
  [1] Deep purple nucleus (H-dominant)
  [2] Pink cytoplasm / stroma (E-dominant)
  [3] Overlap / stain leakage region (H + E)
  [4] White lumen background
"""

import numpy as np
from sklearn.decomposition import DictionaryLearning
from sklearn.linear_model import LassoLars

np.set_printoptions(precision=4, suppress=True, linewidth=120)

# 1. Initialize Toy H&E image I in R^{3 x 4}
I = np.array([
    [ 45, 225, 115, 253],  # R
    [ 22, 145,  65, 252],  # G
    [105, 195, 145, 254],  # B
], dtype=np.float64)

print("=== 1. MA TRAN ANH RGB GIA LAP I (3 x 4) ===")
print("Cot: [1: Nhan tim] [2: Mo dem hong] [3: Giao thoa/leakage] [4: Nen trang lumen]")
print(I)

# 2a. Beer-Lambert transform: V = -ln(I / 255)
I0 = 255.0
V = -np.log(np.clip(I, 1e-6, I0) / I0)
print("\n=== 2a. BEER-LAMBERT OPTICAL DENSITY V = -ln(I / 255) ===")
print(V)
print("Chuan L2 tung cot cua V:", np.linalg.norm(V, axis=0))

# 2b. Macenko-style SVD on V (rank 2)
U_svd, S_svd, Vt_svd = np.linalg.svd(V, full_matrices=False)
U2 = U_svd[:, :2]
# Ensure majority positive direction per SVD convention
for j in range(2):
    if np.sum(U2[:, j]) < 0:
        U2[:, j] = -U2[:, j]
        Vt_svd[j, :] = -Vt_svd[j, :]
# Project V onto U2 plane to find extreme angles (Macenko 2009)
proj = U2.T @ V
# Use only non-white pixels (norm > 0.15)
mask_nonwhite = np.linalg.norm(V, axis=0) > 0.15
angles = np.arctan2(proj[1, mask_nonwhite], proj[0, mask_nonwhite])
# Macenko (2009) uses alpha=1%..99% quantiles on the U2 plane; on 3 non-white pixels,
# even a slight 15% inward quantile or raw SVD rank-2 factors produces negative values.
# Let's show BOTH raw SVD rank-2 (U2 * S2, Vt2) and Macenko with alpha=10% quantile:
phi_min, phi_max = np.percentile(angles, [10, 90])
v1 = U2 @ np.array([np.cos(phi_min), np.sin(phi_min)])
v2 = U2 @ np.array([np.cos(phi_max), np.sin(phi_max)])
# Sort H (higher Red OD: v[0]) first, E (lower Red OD) second
if v1[0] >= v2[0]:
    W_svd = np.column_stack([v1, v2])
else:
    W_svd = np.column_stack([v2, v1])
W_svd = W_svd / np.linalg.norm(W_svd, axis=0, keepdims=True)
H_svd = np.linalg.pinv(W_svd) @ V

print("\n=== 2b-1. PHAN RA MACENKO (SVD, quantile 10%-90%) ===")
print("W_svd (3 x 2) [Cot 0: H, Cot 1: E]:")
print(W_svd)
print("H_svd = W_svd^+ @ V (2 x 4):")
print(H_svd)
neg_positions = np.argwhere(H_svd < -1e-6)
print("Vi tri phan tu AM trong H_svd (hang, cot):", neg_positions.tolist())
print("Gia tri am cu the:", [round(float(H_svd[r, c]), 4) for r, c in neg_positions])
print("Sai so tai tao SVD ||V - W_svd @ H_svd||_F:", np.linalg.norm(V - W_svd @ H_svd))

# 2b-2. Vahadane SNMF: min_{W>=0, H>=0} 0.5*||V - WH||_F^2 + lam * ||H||_1, ||W[:,j]||_2 = 1
def snmf_solve(V, r=2, lam=0.1, n_iter=80):
    norms = np.linalg.norm(V, axis=0)
    valid = np.where(norms > 0.15)[0]
    W = V[:, valid[:r]].copy()
    W = np.maximum(W, 1e-6)
    W /= np.linalg.norm(W, axis=0, keepdims=True)
    H = np.zeros((r, V.shape[1]))
    n_pix = V.shape[1]

    for _ in range(n_iter):
        # Step 1: Sparse Coding for H (LARS-LASSO with non-negativity)
        for p in range(n_pix):
            reg = LassoLars(alpha=lam / V.shape[0], positive=True, fit_intercept=False)
            reg.fit(W, V[:, p])
            H[:, p] = reg.coef_

        # Step 2: Dictionary Learning for W (Block-Coordinate Descent with warm start)
        HHt = H @ H.T
        VHt = V @ H.T
        for _ in range(10):
            for j in range(r):
                if HHt[j, j] > 1e-12:
                    grad_col = VHt[:, j] - (W @ HHt[:, j] - W[:, j] * HHt[j, j])
                    W[:, j] = np.maximum(grad_col / HHt[j, j], 1e-8)
                    W[:, j] /= np.linalg.norm(W[:, j])

    # Sort columns: H has higher Red OD (W[0,0] >= W[0,1])
    if W[0, 0] < W[0, 1]:
        W = W[:, [1, 0]]
        H = H[[1, 0], :]
    return W, H

W_snmf, H_snmf = snmf_solve(V, r=2, lam=0.1, n_iter=80)
print("\n=== 2b-2. PHAN RA VAHADANE (SNMF, lambda=0.1) ===")
print("W_snmf (3 x 2) [Cot 0: H, Cot 1: E]:")
print(W_snmf)
print("H_snmf (2 x 4):")
print(H_snmf)
print("So phan tu am trong W_snmf, H_snmf:", np.sum(W_snmf < 0), np.sum(H_snmf < 0))
print("So phan tu = 0 (sparsity) trong H_snmf:", np.sum(H_snmf == 0), f"({np.mean(H_snmf == 0)*100:.1f}%)")
print("Sai so tai tao SNMF ||V - W_snmf @ H_snmf||_F:", np.linalg.norm(V - W_snmf @ H_snmf))

# 2c. SPCN with simulated target W_t and target H_t_RM
W_t = np.array([
    [0.62, 0.25],  # H (more bluish-purple), E (warmer pink-red)
    [0.72, 0.88],
    [0.31, 0.40],
], dtype=np.float64)
W_t /= np.linalg.norm(W_t, axis=0, keepdims=True)
H_t_RM = np.array([1.80, 1.20])  # Simulated target 99th percentile stain density

H_s_RM = np.percentile(H_snmf, 99, axis=1)
H_s_norm = (H_snmf / H_s_RM[:, None]) * H_t_RM[:, None]
V_s_norm = W_t @ H_s_norm
I_s_norm = np.clip(np.round(I0 * np.exp(-V_s_norm)), 0, 255).astype(int)

print("\n=== 2c. CHUAN HOA MAU SPCN ===")
print("W_t (Target basis, 3 x 2):")
print(W_t)
print("H_s^RM (phan vi 99% cua H_snmf):", H_s_RM)
print("H_t^RM (gia lap dich):", H_t_RM)
print("H_s^norm (2 x 4):")
print(H_s_norm)
print("V_s^norm (3 x 4):")
print(V_s_norm)
print("I_s^norm (RGB sau chuan hoa, 3 x 4):")
print(I_s_norm)
