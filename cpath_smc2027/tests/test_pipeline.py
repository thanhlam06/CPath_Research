"""Unit & integration tests for cpath_smc2027 (Frozen Phikon-v2 + Gated ABMIL)."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from create_splits import create_splits
from dataset import WSIFeatureDataset, sync_features_to_cache
from extract_phikonv2 import compute_otsu_tissue_mask, is_valid_h5, save_h5_atomic
from metrics import compute_all_metrics, compute_aurc_and_qwk_at_coverage, compute_ece
from models.abmil import GatedABMIL


def test_gated_abmil_shapes_and_attention_sum():
    torch.manual_seed(42)
    model = GatedABMIL(input_dim=1024, hidden_dim=256, attention_dim=128, dropout=0.25, num_classes=6)
    x = torch.randn(37, 1024, requires_grad=True)
    logits, attn = model(x)

    assert logits.shape == (1, 6)
    assert attn.shape == (1, 37)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(attn).all()
    assert torch.all(attn >= 0)
    assert torch.isclose(attn.sum(), torch.tensor(1.0), atol=1e-5)

    loss = logits.sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_metrics_ece_aurc_qwk_exact():
    # Perfect predictions with high confidence -> QWK=1.0, Macro-F1=1.0, AURC=0.0, low ECE
    y_true = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
    logits = np.full((10, 6), -10.0)
    for i, y in enumerate(y_true):
        logits[i, y] = 10.0
    m = compute_all_metrics(y_true, logits, ece_bins=15, coverage_target=0.80)
    assert m["qwk"] == pytest.approx(1.0, abs=1e-6)
    assert m["macro_f1"] == pytest.approx(1.0, abs=1e-6)
    assert m["ece"] == pytest.approx(0.0, abs=1e-4)
    assert m["aurc"] == pytest.approx(0.0, abs=1e-6)
    assert m["qwk_at_80"] == pytest.approx(1.0, abs=1e-6)

    # AURC ordering check: confident correct samples + uncertain wrong samples
    # should have strictly lower AURC than confident wrong + uncertain correct.
    probs_good = np.array([
        [0.95, 0.05],  # correct, conf 0.95
        [0.90, 0.10],  # correct, conf 0.90
        [0.55, 0.45],  # wrong,   conf 0.55
        [0.52, 0.48],  # wrong,   conf 0.52
    ])
    probs_bad = np.array([
        [0.55, 0.45],  # correct, conf 0.55
        [0.52, 0.48],  # correct, conf 0.52
        [0.95, 0.05],  # wrong,   conf 0.95
        [0.90, 0.10],  # wrong,   conf 0.90
    ])
    y_bin = np.array([0, 0, 1, 1])
    aurc_good, _ = compute_aurc_and_qwk_at_coverage(y_bin, probs_good, coverage_target=0.80)
    aurc_bad, _ = compute_aurc_and_qwk_at_coverage(y_bin, probs_bad, coverage_target=0.80)
    assert aurc_good < aurc_bad

    # ECE check: all wrong with conf=0.90 -> ECE == 0.90
    ece_wrong = compute_ece(np.array([1, 1]), np.array([[0.90, 0.10], [0.90, 0.10]]), n_bins=15)
    assert ece_wrong == pytest.approx(0.90, abs=1e-6)


def test_create_splits_zero_patient_overlap_and_leakage_detection(tmp_path: Path):
    rows = []
    # 30 ID patients (60 slides, 2 slides per patient, balanced across ISUP 0..5)
    for p in range(30):
        lbl = p % 6
        for s in range(2):
            rows.append({
                "slide_id": f"id_s_{p}_{s}",
                "patient_id": f"P_ID_{p:02d}",
                "label": lbl,
                "center": "karolinska",
            })
    # 12 OOD patients
    for p in range(12):
        rows.append({
            "slide_id": f"ood_s_{p}",
            "patient_id": f"P_OOD_{p:02d}",
            "label": p % 6,
            "center": "radboud",
        })
    meta_csv = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(meta_csv, index=False)

    splits_dir = tmp_path / "splits"
    summary = create_splits(meta_csv, splits_dir, ood_center="radboud", n_splits=5, seed=42)
    assert summary["patient_overlap_verified_zero"] is True
    assert summary["id_patients"] == 30
    assert summary["ood_patients"] == 12

    # Inject intentional patient leakage between ID and OOD -> must raise AssertionError
    rows.append({
        "slide_id": "leaked_slide",
        "patient_id": "P_ID_00",
        "label": 0,
        "center": "radboud",
    })
    leaked_csv = tmp_path / "metadata_leaked.csv"
    pd.DataFrame(rows).to_csv(leaked_csv, index=False)
    with pytest.raises(AssertionError, match="DATA LEAKAGE"):
        create_splits(leaked_csv, tmp_path / "splits_leaked", ood_center="radboud", n_splits=5)


def test_h5_atomic_and_ssd_cache_dataset(tmp_path: Path):
    src_feats = tmp_path / "drive_features"
    cache_dir = tmp_path / "ssd_cache"

    feats = np.random.randn(12, 1024).astype(np.float16)
    coords = np.arange(24, dtype=np.int32).reshape(12, 2)
    h5_file = src_feats / "slide_01.h5"
    save_h5_atomic(h5_file, feats, coords)
    assert is_valid_h5(h5_file, expected_dim=1024)

    # Sync to SSD cache
    sync_features_to_cache(["slide_01"], src_feats, cache_dir)
    assert (cache_dir / "slide_01.h5").exists()

    split_csv = tmp_path / "split.csv"
    pd.DataFrame([
        {"slide_id": "slide_01", "patient_id": "P1", "label": 3, "center": "karolinska"}
    ]).to_csv(split_csv, index=False)

    ds = WSIFeatureDataset(split_csv, cache_dir=cache_dir)
    f_t, c_t, lbl_t, sid = ds[0]
    assert f_t.shape == (12, 1024) and f_t.dtype == torch.float32
    assert c_t.shape == (12, 2) and c_t.dtype == torch.int32
    assert int(lbl_t.item()) == 3
    assert sid == "slide_01"


def test_otsu_tissue_mask_separates_white_background():
    img = np.full((128, 128, 3), 250, dtype=np.uint8)
    # Purple H&E-like tissue square in center
    img[32:96, 32:96] = [140, 60, 160]
    mask = compute_otsu_tissue_mask(img)
    assert mask[64, 64]
    assert not mask[5, 5]
