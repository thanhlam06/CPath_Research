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


def test_sicapv2_coord_parser_and_isup_mapping(tmp_path: Path):
    from extract_phikonv2 import parse_coords_from_filename
    from prepare_dataset import gleason_to_isup, patch_grades_to_isup, prepare_panda_local

    x, y = parse_coords_from_filename(
        Path("16B0001851_Block_Region_1_0_0_xini_6803_yini_59786.jpg"), fallback_idx=0
    )
    assert (x, y) == (6803, 59786)

    assert gleason_to_isup(0, 0) == 0
    assert gleason_to_isup(3, 3) == 1
    assert gleason_to_isup(3, 4) == 2
    assert gleason_to_isup(4, 3) == 3
    assert gleason_to_isup(4, 4) == 4
    assert gleason_to_isup(3, 5) == 4
    assert gleason_to_isup(4, 5) == 5
    assert gleason_to_isup(5, 5) == 5

    assert patch_grades_to_isup(["NC", "NC"]) == 0
    assert patch_grades_to_isup(["NC", "G3", "G3", "G4"]) == 2  # 3+4 -> ISUP 2
    assert patch_grades_to_isup(["G4", "G4", "G3"]) == 3        # 4+3 -> ISUP 3

    panda_csv = tmp_path / "train.csv"
    pd.DataFrame([
        {"image_id": "s1", "data_provider": "karolinska", "isup_grade": 2},
        {"image_id": "s2", "data_provider": "radboud", "isup_grade": 4},
    ]).to_csv(panda_csv, index=False)
    out_meta = tmp_path / "metadata_panda.csv"
    prepare_panda_local(panda_csv, out_meta)
    df = pd.read_csv(out_meta)
    assert list(df.columns) == ["slide_id", "patient_id", "label", "center"]
    assert df["center"].tolist() == ["karolinska", "radboud"]


def test_diagnostics_temperature_scaling_and_class_weights(tmp_path: Path):
    from metrics import (
        compute_all_metrics_from_probs,
        compute_per_class_diagnostics,
        fit_temperature,
        softmax_np,
    )
    from train import compute_class_weights

    # Overconfident logits (50% accuracy at ~99.9% confidence) -> T > 1 reduces both NLL and ECE
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    logits = np.full((10, 6), -5.0)
    for i, y in enumerate(y_true):
        logits[i, y] = 5.0
    for i in range(5):
        logits[i, (y_true[i] + 1) % 6] = 6.0  # 5 overconfident errors

    raw_probs = softmax_np(logits)
    raw_nll = float(-np.mean(np.log(np.clip(raw_probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))))
    raw_ece = compute_ece(y_true, raw_probs, n_bins=15)

    temp = fit_temperature(logits, y_true)
    assert temp > 1.0
    cal_probs = softmax_np(logits / temp)
    cal_nll = float(-np.mean(np.log(np.clip(cal_probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))))
    cal_m = compute_all_metrics_from_probs(y_true, cal_probs, ece_bins=15)
    assert cal_nll < raw_nll
    assert cal_m["ece"] < raw_ece

    diag = compute_per_class_diagnostics(y_true, np.argmax(cal_probs, axis=1), num_classes=6)
    assert len(diag["confusion_matrix"]) == 6
    assert diag["per_class_support"]["0"] == 4
    assert diag["per_class_support"]["5"] == 0

    csv_p = tmp_path / "train_imbalanced.csv"
    pd.DataFrame({
        "slide_id": [f"s{i}" for i in range(10)],
        "patient_id": [f"p{i}" for i in range(10)],
        "label": [0] * 7 + [1] * 2 + [2] * 1,
        "center": ["c"] * 10,
    }).to_csv(csv_p, index=False)

    assert compute_class_weights(csv_p, 6, "none") is None
    w_bal = compute_class_weights(csv_p, 6, "balanced")
    w_sqrt = compute_class_weights(csv_p, 6, "sqrt_balanced")
    assert w_bal is not None and w_sqrt is not None
    assert w_bal[2] > w_bal[1] > w_bal[0]
    assert w_sqrt[2] > w_sqrt[1] > w_sqrt[0]
    # sqrt_balanced should be less extreme than full balanced
    assert (w_sqrt[2] / w_sqrt[0]) < (w_bal[2] / w_bal[0])


def test_panda2000_stratified_sharding_and_ordinal_emd_loss(tmp_path: Path):
    from extract_phikonv2 import select_shard
    from prepare_dataset import prepare_panda_local
    from train import CEWithEMDLoss

    # 1. Stratified max_per_center sampling
    rows = []
    for c in ["karolinska", "radboud"]:
        for i in range(60):
            rows.append({"image_id": f"{c}_{i}", "data_provider": c, "isup_grade": i % 6})
    panda_csv = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(panda_csv, index=False)

    out_meta = tmp_path / "meta_sub.csv"
    prepare_panda_local(panda_csv, out_meta, max_per_center=18, seed=42)
    df = pd.read_csv(out_meta)
    assert len(df) == 36
    assert (df["center"] == "karolinska").sum() == 18
    assert (df["center"] == "radboud").sum() == 18
    # Every ISUP grade 0..5 should have exactly 3 slides per center
    for c in ["karolinska", "radboud"]:
        counts = df[df["center"] == c]["label"].value_counts().to_dict()
        assert all(counts[g] == 3 for g in range(6))

    # 2. Disjoint sharding covers all slide IDs exactly once
    all_ids = [f"s_{i}" for i in range(25)]
    s0 = select_shard(all_ids, shard_idx=0, num_shards=3)
    s1 = select_shard(all_ids, shard_idx=1, num_shards=3)
    s2 = select_shard(all_ids, shard_idx=2, num_shards=3)
    assert set(s0).isdisjoint(s1) and set(s1).isdisjoint(s2) and set(s0).isdisjoint(s2)
    assert sorted(s0 + s1 + s2) == sorted(all_ids)

    # 3. Ordinal CEWithEMDLoss penalizes far-off grade jump (4 -> 1) strictly more than adjacent (4 -> 3)
    loss_fn = CEWithEMDLoss(ordinal_weight=1.0)
    target = torch.tensor([4], dtype=torch.long)
    logits_near = torch.tensor([[-5.0, -5.0, -5.0, 5.0, -5.0, -5.0]])  # predicts ISUP 3 (dist=1)
    logits_far = torch.tensor([[-5.0, 5.0, -5.0, -5.0, -5.0, -5.0]])   # predicts ISUP 1 (dist=3)
    l_near = loss_fn(logits_near, target)
    l_far = loss_fn(logits_far, target)
    assert torch.isfinite(l_near) and torch.isfinite(l_far)
    assert l_far.item() > l_near.item() + 1.0


def test_unpack_downloaded_slide_raw_and_zip(tmp_path: Path):
    import zipfile
    from extract_phikonv2 import unpack_downloaded_slide

    # Case 1: raw .tiff file
    d1 = tmp_path / "raw_case"
    d1.mkdir()
    f1 = d1 / "slide_a.tiff"
    f1.write_bytes(b"fake_tiff")
    assert unpack_downloaded_slide(d1, "slide_a", ext=".tiff") == f1

    # Case 2: zipped .tiff.zip file -> unpacked and .zip removed
    d2 = tmp_path / "zip_case"
    d2.mkdir()
    z2 = d2 / "slide_b.tiff.zip"
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("slide_b.tiff", b"fake_tiff_from_zip")
    out2 = unpack_downloaded_slide(d2, "slide_b", ext=".tiff")
    assert out2.exists() and out2.name == "slide_b.tiff"
    assert not z2.exists()



