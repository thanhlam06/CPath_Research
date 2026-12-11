"""
Reusable stain separation & color normalization utilities:
- Reinhard (2001)
- Macenko (2009, SVD)
- Vahadane (2016, SNMF + SPCN + Smart Patch-Based WSI Acceleration)
"""

import time
import numpy as np
import cv2
from sklearn.linear_model import LassoLars


def rgb_to_od(img_rgb, I0=255.0):
    img = np.clip(img_rgb.astype(np.float64), 1.0, I0)
    od = -np.log(img / I0)
    return od.reshape(-1, 3).T  # (3, N)


def od_to_rgb(V, shape, I0=255.0):
    rgb = I0 * np.exp(-np.clip(V, 0.0, 10.0))
    rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return rgb.T.reshape(shape)


def get_tissue_mask(img_rgb, lum_thresh=0.85):
    # Luminosity in LAB or HSV/grayscale: Vahadane uses Lab L/100 > 0.9 or gray/255 > 0.9
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.float64) / 255.0
    return (L <= lum_thresh).reshape(-1)


def sort_he_columns(W):
    """Sort W (3 x 2) so col 0 = Hematoxylin (higher Red OD / lower Blue-to-Red), col 1 = Eosin."""
    # In Vahadane Wfast.m: sort by blue channel (W[2,:]), or H has higher Red OD (W[0,:])
    if W.shape[1] == 2 and W[0, 0] < W[0, 1]:
        return W[:, [1, 0]]
    return W


def reinhard_normalize(source_rgb, target_rgb):
    src_lab = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    tgt_lab = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    out = np.zeros_like(src_lab)
    for c in range(3):
        s_mean, s_std = src_lab[:, :, c].mean(), src_lab[:, :, c].std() + 1e-8
        t_mean, t_std = tgt_lab[:, :, c].mean(), tgt_lab[:, :, c].std() + 1e-8
        out[:, :, c] = (src_lab[:, :, c] - s_mean) * (t_std / s_std) + t_mean
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)


def macenko_basis(img_rgb, beta=0.15, alpha=1.0):
    V = rgb_to_od(img_rgb)
    mask = np.all(V > beta, axis=0)
    V_t = V[:, mask]
    if V_t.shape[1] < 10:
        V_t = V
    # SVD on covariance / V_t
    U, _, _ = np.linalg.svd(V_t, full_matrices=False)
    U2 = U[:, :2]
    for j in range(2):
        if np.sum(U2[:, j]) < 0:
            U2[:, j] = -U2[:, j]
    proj = U2.T @ V_t
    phi = np.arctan2(proj[1], proj[0])
    min_phi = np.percentile(phi, alpha)
    max_phi = np.percentile(phi, 100.0 - alpha)
    v1 = U2 @ np.array([np.cos(min_phi), np.sin(min_phi)])
    v2 = U2 @ np.array([np.cos(max_phi), np.sin(max_phi)])
    W = np.column_stack([v1, v2])
    W /= np.linalg.norm(W, axis=0, keepdims=True) + 1e-12
    return sort_he_columns(W)


def macenko_separate(img_rgb, W=None):
    if W is None:
        W = macenko_basis(img_rgb)
    V = rgb_to_od(img_rgb)
    H = np.linalg.pinv(W) @ V  # Note: can have negative entries!
    return W, H


def macenko_normalize(source_rgb, target_rgb):
    W_s, H_s = macenko_separate(source_rgb)
    W_t = macenko_basis(target_rgb)
    _, H_t = macenko_separate(target_rgb, W_t)
    H_s_rm = np.percentile(H_s, 99, axis=1)
    H_t_rm = np.percentile(H_t, 99, axis=1)
    H_s_norm = (H_s / (H_s_rm[:, None] + 1e-8)) * H_t_rm[:, None]
    V_norm = W_t @ H_s_norm
    return od_to_rgb(V_norm, source_rgb.shape), W_s, W_t, H_s


def _solve_H_fista_l1(V, W, lam=0.1, n_iter=40):
    """Fast vectorized non-negative L1 sparse coding: min_{H>=0} 0.5||V - WH||_F^2 + lam||H||_1."""
    WtW = W.T @ W
    WtV = W.T @ V
    L = np.linalg.norm(WtW, ord=2) + 1e-8
    inv_L = 1.0 / L
    H = np.zeros((W.shape[1], V.shape[1]), dtype=np.float64)
    Y = H.copy()
    t = 1.0
    thresh = lam * inv_L
    for _ in range(n_iter):
        grad = WtW @ Y - WtV
        H_next = np.maximum(Y - inv_L * grad - thresh, 0.0)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        Y = H_next + ((t - 1.0) / t_next) * (H_next - H)
        H = H_next
        t = t_next
    return H


def vahadane_basis(img_rgb, r=2, lam=0.1, n_iter=35, max_samples=10000, seed=42):
    """Estimate W via SNMF (alternating L1 sparse coding + non-negative BCD dictionary update)."""
    V_full = rgb_to_od(img_rgb)
    mask = get_tissue_mask(img_rgb, lum_thresh=0.85)
    V_t = V_full[:, mask]
    if V_t.shape[1] < 20:
        V_t = V_full
    if max_samples is not None and V_t.shape[1] > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(V_t.shape[1], size=max_samples, replace=False)
        V_sub = V_t[:, idx]
    else:
        V_sub = V_t

    # Initialize W using Macenko or random tissue pixels for reproducibility
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(V_sub, axis=0)
    hi = np.where(norms > np.percentile(norms, 25))[0]
    if len(hi) >= r:
        init_idx = rng.choice(hi, size=r, replace=False)
        W = np.maximum(V_sub[:, init_idx].copy(), 1e-6)
    else:
        W = np.ones((3, r))
    W /= np.linalg.norm(W, axis=0, keepdims=True)

    for _ in range(n_iter):
        H = _solve_H_fista_l1(V_sub, W, lam=lam, n_iter=30)
        HHt = H @ H.T
        VHt = V_sub @ H.T
        for _ in range(8):
            for j in range(r):
                if HHt[j, j] > 1e-12:
                    col = VHt[:, j] - (W @ HHt[:, j] - W[:, j] * HHt[j, j])
                    W[:, j] = np.maximum(col / HHt[j, j], 1e-8)
                    W[:, j] /= np.linalg.norm(W[:, j])

    if r == 2:
        W = sort_he_columns(W)
    return W


def vahadane_separate(img_rgb, W=None, lam=0.1, use_l1=True):
    if W is None:
        W = vahadane_basis(img_rgb, lam=lam)
    V = rgb_to_od(img_rgb)
    if use_l1:
        H = _solve_H_fista_l1(V, W, lam=lam, n_iter=40)
    else:
        H = np.maximum(np.linalg.pinv(W) @ V, 0.0)
    return W, H


def vahadane_normalize(source_rgb, target_rgb, lam=0.1):
    W_s, H_s = vahadane_separate(source_rgb, lam=lam, use_l1=True)
    W_t, H_t = vahadane_separate(target_rgb, lam=lam, use_l1=True)
    H_s_rm = np.percentile(H_s, 99, axis=1)
    H_t_rm = np.percentile(H_t, 99, axis=1)
    H_s_norm = (H_s / (H_s_rm[:, None] + 1e-8)) * H_t_rm[:, None]
    V_norm = W_t @ H_s_norm
    return od_to_rgb(V_norm, source_rgb.shape), W_s, W_t, H_s


def vahadane_wsi_fast(img_rgb, grid_n=6, patch_size=250, lum_thresh=0.90, lam=0.1):
    """Vahadane Sec III-C: 6x6 grid sampling, discard whitespace (lum > 0.9),
    patch-wise SNMF, element-wise median for W_WSI, Moore-Penrose pinv for H."""
    h, w, _ = img_rgb.shape
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float64) / 255.0
    ys = np.linspace(patch_size // 2, max(patch_size // 2, h - patch_size // 2 - 1), grid_n, dtype=int)
    xs = np.linspace(patch_size // 2, max(patch_size // 2, w - patch_size // 2 - 1), grid_n, dtype=int)
    W_list = []
    n_sampled = 0
    n_kept = 0
    half = patch_size // 2
    for cy in ys:
        for cx in xs:
            n_sampled += 1
            y0, y1 = max(0, cy - half), min(h, cy + half)
            x0, x1 = max(0, cx - half), min(w, cx + half)
            mean_lum = lab[y0:y1, x0:x1].mean()
            if mean_lum > lum_thresh:
                continue
            n_kept += 1
            patch = img_rgb[y0:y1, x0:x1]
            Wp = vahadane_basis(patch, r=2, lam=lam, n_iter=30, max_samples=3000)
            W_list.append(Wp)
    if not W_list:
        W_wsi = vahadane_basis(img_rgb, r=2, lam=lam, max_samples=5000)
    else:
        W_med = np.median(np.stack(W_list, axis=0), axis=0)
        W_med /= np.linalg.norm(W_med, axis=0, keepdims=True) + 1e-12
        W_wsi = sort_he_columns(W_med)
    V = rgb_to_od(img_rgb)
    H_wsi = np.linalg.pinv(W_wsi) @ V
    return W_wsi, H_wsi, n_sampled, n_kept


def rRMSE(W_est, W_ref):
    return np.linalg.norm(W_est - W_ref, "fro") / (np.linalg.norm(W_ref, "fro") + 1e-12)


def angular_error_deg(v1, v2):
    cos = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))
