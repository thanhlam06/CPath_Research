"""Leakage-free OOD + StratifiedGroupKFold (5-fold) splitting by patient_id.

Requirements:
    - Metadata CSV must contain: slide_id, patient_id, label (ISUP 0-5), center.
    - Separates designated OOD center as a fixed OOD Test Set (or supports an official
      test split column for single-center datasets like SICAPv2).
    - Applies StratifiedGroupKFold(n_splits=5) grouped strictly by patient_id on ID data.
    - Explicitly asserts ZERO patient_id overlap across train, val, and OOD test sets.
    - Saves split CSVs and summary JSON to data/splits/.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional, Set

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

REQUIRED_COLUMNS = {"slide_id", "patient_id", "label", "center"}


def resolve_path(base: Path, path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else base / p


def verify_zero_patient_overlap(
    train_patients: Set[str],
    val_patients: Set[str],
    ood_patients: Set[str],
    fold_idx: int,
) -> None:
    """Explicit leakage assertions across train, val, and OOD test sets."""
    tv_overlap = train_patients.intersection(val_patients)
    to_overlap = train_patients.intersection(ood_patients)
    vo_overlap = val_patients.intersection(ood_patients)

    assert len(tv_overlap) == 0, (
        f"DATA LEAKAGE in fold {fold_idx}: {len(tv_overlap)} patient_id(s) overlap "
        f"between train and val: {sorted(tv_overlap)[:5]}"
    )
    assert len(to_overlap) == 0, (
        f"DATA LEAKAGE in fold {fold_idx}: {len(to_overlap)} patient_id(s) overlap "
        f"between train and OOD test: {sorted(to_overlap)[:5]}"
    )
    assert len(vo_overlap) == 0, (
        f"DATA LEAKAGE in fold {fold_idx}: {len(vo_overlap)} patient_id(s) overlap "
        f"between val and OOD test: {sorted(vo_overlap)[:5]}"
    )


def create_splits(
    metadata_csv: Path,
    splits_dir: Path,
    ood_center: Optional[str] = "radboud",
    n_splits: int = 5,
    seed: int = 42,
    official_split_col: Optional[str] = None,
    official_test_value: str = "test",
    features_dir: Optional[Path] = None,
) -> Dict:
    """Create leakage-free OOD test split and 5-fold StratifiedGroupKFold ID splits."""
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    df = pd.read_csv(metadata_csv)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Metadata CSV is missing required columns {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.copy()
    df["slide_id"] = df["slide_id"].astype(str).str.strip()
    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["center"] = df["center"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)

    # Optionally filter to slides with extracted .h5 features if requested
    if features_dir is not None and features_dir.exists():
        available_ids = {p.stem for p in features_dir.glob("*.h5")}
        if available_ids:
            before = len(df)
            df = df[df["slide_id"].isin(available_ids)].reset_index(drop=True)
            print(
                f"[create_splits] Filtered metadata to available .h5 features: "
                f"{len(df)}/{before} slides kept."
            )

    if df["slide_id"].duplicated().any():
        dups = df[df["slide_id"].duplicated()]["slide_id"].tolist()[:5]
        raise ValueError(f"Duplicate slide_id entries found in metadata: {dups}")

    # Separate OOD / Test set
    if official_split_col is not None:
        if official_split_col not in df.columns:
            raise ValueError(
                f"official_split_col='{official_split_col}' not found in metadata columns."
            )
        is_ood = (
            df[official_split_col].astype(str).str.strip().str.lower()
            == str(official_test_value).strip().lower()
        )
        split_mode = f"official_col:{official_split_col}=={official_test_value}"
    else:
        if not ood_center:
            raise ValueError("Either ood_center or official_split_col must be specified.")
        is_ood = df["center"].str.lower() == ood_center.strip().lower()
        split_mode = f"ood_center:{ood_center}"

    ood_df = df[is_ood].reset_index(drop=True)
    id_df = df[~is_ood].reset_index(drop=True)

    if len(ood_df) == 0:
        raise ValueError(
            f"OOD test set is empty for {split_mode}. "
            f"Available centers: {sorted(df['center'].unique().tolist())}"
        )
    if len(id_df) == 0:
        raise ValueError(f"In-distribution dataset is empty after excluding {split_mode}.")

    id_patients = set(id_df["patient_id"].unique())
    ood_patients = set(ood_df["patient_id"].unique())
    assert len(id_patients.intersection(ood_patients)) == 0, (
        "DATA LEAKAGE: patient_id appears in both ID pool and OOD test set! "
        f"Overlap: {sorted(id_patients.intersection(ood_patients))[:5]}"
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    ood_path = splits_dir / "ood_test.csv"
    ood_df.to_csv(ood_path, index=False)

    # StratifiedGroupKFold strictly grouped by patient_id
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_stats = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        sgkf.split(id_df, id_df["label"], groups=id_df["patient_id"])
    ):
        train_df = id_df.iloc[train_idx].reset_index(drop=True)
        val_df = id_df.iloc[val_idx].reset_index(drop=True)

        train_patients = set(train_df["patient_id"].unique())
        val_patients = set(val_df["patient_id"].unique())

        # Mandatory explicit leakage verification
        verify_zero_patient_overlap(train_patients, val_patients, ood_patients, fold_idx)

        train_df.to_csv(splits_dir / f"fold_{fold_idx}_train.csv", index=False)
        val_df.to_csv(splits_dir / f"fold_{fold_idx}_val.csv", index=False)

        fold_stats.append(
            {
                "fold": fold_idx,
                "train_slides": int(len(train_df)),
                "train_patients": int(len(train_patients)),
                "val_slides": int(len(val_df)),
                "val_patients": int(len(val_patients)),
                "train_label_counts": {
                    str(k): int(v) for k, v in train_df["label"].value_counts().sort_index().items()
                },
                "val_label_counts": {
                    str(k): int(v) for k, v in val_df["label"].value_counts().sort_index().items()
                },
            }
        )

    summary = {
        "split_mode": split_mode,
        "n_splits": n_splits,
        "seed": seed,
        "total_slides": int(len(df)),
        "total_patients": int(df["patient_id"].nunique()),
        "id_slides": int(len(id_df)),
        "id_patients": int(len(id_patients)),
        "ood_slides": int(len(ood_df)),
        "ood_patients": int(len(ood_patients)),
        "patient_overlap_verified_zero": True,
        "ood_label_counts": {
            str(k): int(v) for k, v in ood_df["label"].value_counts().sort_index().items()
        },
        "folds": fold_stats,
    }

    tmp_json = splits_dir / "split_summary.json.tmp"
    final_json = splits_dir / "split_summary.json"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp_json, final_json)

    print(
        f"[create_splits] SUCCESS — 0 patient overlap verified across all {n_splits} folds "
        f"and OOD test set ({split_mode})."
    )
    print(
        f"  ID:  {summary['id_slides']} slides / {summary['id_patients']} patients\n"
        f"  OOD: {summary['ood_slides']} slides / {summary['ood_patients']} patients\n"
        f"  Saved splits to: {splits_dir}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free OOD + 5-fold patient splits.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline_phikonv2.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--metadata-csv", type=str, default=None, help="Override metadata CSV path.")
    parser.add_argument("--splits-dir", type=str, default=None, help="Override output splits dir.")
    parser.add_argument("--ood-center", type=str, default=None, help="Override OOD center name.")
    parser.add_argument(
        "--filter-existing-features",
        action="store_true",
        help="Restrict splits to slide_ids that already have extracted .h5 files.",
    )
    parser.add_argument("--features-dir", type=str, default=None, help="Override features dir.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    storage_root = Path(cfg["paths"]["storage_root"])
    metadata_csv = (
        Path(args.metadata_csv)
        if args.metadata_csv
        else resolve_path(storage_root, cfg["paths"]["metadata_csv"])
    )
    splits_dir = (
        Path(args.splits_dir)
        if args.splits_dir
        else resolve_path(storage_root, cfg["paths"]["splits_dir"])
    )
    features_dir = None
    if args.filter_existing_features:
        features_dir = (
            Path(args.features_dir)
            if args.features_dir
            else resolve_path(storage_root, cfg["paths"]["features_dir"])
        )

    split_cfg = cfg["splitting"]
    ood_center = args.ood_center if args.ood_center is not None else split_cfg.get("ood_center")

    create_splits(
        metadata_csv=metadata_csv,
        splits_dir=splits_dir,
        ood_center=ood_center,
        n_splits=int(split_cfg.get("n_splits", 5)),
        seed=int(split_cfg.get("seed", 42)),
        official_split_col=split_cfg.get("official_split_col"),
        official_test_value=str(split_cfg.get("official_test_value", "test")),
        features_dir=features_dir,
    )


if __name__ == "__main__":
    main()
