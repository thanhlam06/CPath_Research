"""Automated Dataset Downloader & Standardized Metadata Builder (SICAPv2 / PANDA).

Supports 3 modes:
    1. `sicapv2_hf` (default, 0-config, no API key):
       Downloads `chehablab/SICAPv2` from Hugging Face onto local fast SSD, exports
       per-slide patch folders `<raw_data_dir>/<slide_id>/<image_id>.jpg`, derives
       clinical slide-level ISUP Grade Group (0-5) from patch Gleason grades, and
       assigns a leakage-free patient-level 20% holdout `split` (`trainval` vs `test`).
    2. `sicapv2_local`:
       Reads an unzipped official Mendeley SICAPv2 folder (`images/`, `wsi_labels.xlsx`,
       `partition/Test/Test.xlsx`), creates per-slide symlink directories under
       `<raw_data_dir>/<slide_id>/`, and generates standardized `metadata.csv`.
    3. `panda_local`:
       Reads PANDA `train.csv` (`image_id`, `data_provider`, `isup_grade`) and raw
       `.tiff` directory, generating standardized `metadata.csv` with `center`
       (`karolinska` / `radboud`) for OOD evaluation.

Output CSV schema (strictly compatible with `create_splits.py` and `extract_phikonv2.py`):
    slide_id, patient_id, label (int 0..5), center, split (optional: trainval/test)
"""

from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm


def gleason_to_isup(primary: int, secondary: int) -> int:
    """Convert clinical Gleason primary + secondary pattern (0, 3, 4, 5) to ISUP Grade Group (0-5)."""
    p, s = int(primary), int(secondary)
    if p == 0 and s == 0:
        return 0
    if p == 0:
        p = s
    if s == 0:
        s = p
    score = p + s
    if score <= 6:
        return 1
    if score == 7:
        return 2 if p == 3 else 3
    if score == 8:
        return 4
    return 5  # score 9 or 10


def patch_grades_to_isup(grades: Iterable[str]) -> int:
    """Derive slide-level ISUP (0-5) from a slide's patch-level Gleason labels (NC, G3, G4, G5)."""
    grade_map = {"G3": 3, "G4": 4, "G5": 5, "3": 3, "4": 4, "5": 5}
    cancer_patterns = []
    for g in grades:
        g_str = str(g).strip().upper()
        if g_str in grade_map:
            cancer_patterns.append(grade_map[g_str])
    if not cancer_patterns:
        return 0
    counts = Counter(cancer_patterns).most_common()
    primary = counts[0][0]
    secondary = counts[1][0] if len(counts) >= 2 else primary
    return gleason_to_isup(primary, secondary)


def assign_patient_holdout_split(df: pd.DataFrame, test_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Assign 20% of patients (stratified by label, grouped by patient_id) to 'test'."""
    df = df.copy().reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=test_folds, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(df, df["label"], groups=df["patient_id"]))
    df["split"] = "trainval"
    df.loc[test_idx, "split"] = "test"

    tr_p = set(df[df["split"] == "trainval"]["patient_id"])
    te_p = set(df[df["split"] == "test"]["patient_id"])
    assert len(tr_p & te_p) == 0, "Patient overlap in holdout split!"
    return df


def prepare_sicapv2_hf(
    raw_data_dir: Path,
    metadata_csv: Path,
    hf_repo: str = "chehablab/SICAPv2",
    seed: int = 42,
) -> Path:
    """Download chehablab/SICAPv2 from Hugging Face and materialize per-slide patch folders."""
    from datasets import load_dataset

    raw_data_dir.mkdir(parents=True, exist_ok=True)
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)

    if metadata_csv.exists():
        existing = pd.read_csv(metadata_csv)
        if len(existing) > 0 and {"slide_id", "patient_id", "label", "center"}.issubset(existing.columns):
            sample_dir = raw_data_dir / str(existing["slide_id"].iloc[0])
            if sample_dir.is_dir() and any(sample_dir.iterdir()):
                print(
                    f"[prepare_dataset] SICAPv2 already prepared ({len(existing)} slides) at "
                    f"{raw_data_dir} & {metadata_csv}. Skipping download."
                )
                return metadata_csv

    print(f"[prepare_dataset] Downloading {hf_repo} from Hugging Face...")
    ds = load_dataset(hf_repo, split="train")
    print(f"[prepare_dataset] Loaded {len(ds)} patches. Exporting per-slide folders to {raw_data_dir}...")

    slide_patients: dict[str, str] = {}
    slide_grades: dict[str, list[str]] = {}

    for row in tqdm(ds, desc="Exporting SICAPv2 patches"):
        sid = str(row["slide_id"]).strip()
        pid = str(row["patient_id"]).strip()
        img_id = str(row["image_id"]).strip()
        grade = str(row["grade"]).strip()
        img = row["image"]

        slide_patients[sid] = pid
        slide_grades.setdefault(sid, []).append(grade)

        slide_dir = raw_data_dir / sid
        slide_dir.mkdir(parents=True, exist_ok=True)
        out_img = slide_dir / f"{img_id}.jpg"
        if not out_img.exists():
            img.convert("RGB").save(out_img, format="JPEG", quality=95)

    records = []
    for sid in sorted(slide_patients.keys()):
        records.append(
            {
                "slide_id": sid,
                "patient_id": slide_patients[sid],
                "label": patch_grades_to_isup(slide_grades[sid]),
                "center": "sicapv2",
                "n_patches": len(slide_grades[sid]),
            }
        )

    meta_df = pd.DataFrame(records)
    meta_df = assign_patient_holdout_split(meta_df, test_folds=5, seed=seed)

    tmp_csv = metadata_csv.with_suffix(".csv.tmp")
    meta_df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, metadata_csv)

    print(
        f"[prepare_dataset] SICAPv2 ready: {len(meta_df)} slides, "
        f"{meta_df['patient_id'].nunique()} patients | "
        f"split counts={meta_df['split'].value_counts().to_dict()} | "
        f"ISUP counts={meta_df['label'].value_counts().sort_index().to_dict()}"
    )
    return metadata_csv


def prepare_sicapv2_local(
    sicap_root: Path,
    raw_data_dir: Path,
    metadata_csv: Path,
    seed: int = 42,
) -> Path:
    """Prepare official unzipped Mendeley SICAPv2 folder (`images/`, `wsi_labels.xlsx`)."""
    images_dir = sicap_root / "images"
    wsi_xlsx = sicap_root / "wsi_labels.xlsx"
    if not images_dir.is_dir() or not wsi_xlsx.exists():
        raise FileNotFoundError(
            f"Expected 'images/' and 'wsi_labels.xlsx' inside {sicap_root}"
        )

    wsi_df = pd.read_excel(wsi_xlsx)
    # Normalize flexible column names across SICAPv2 v1/v2
    col_map = {c.lower().strip(): c for c in wsi_df.columns}
    sid_col = col_map.get("slide_id") or col_map.get("slide") or list(wsi_df.columns)[0]
    p_col = col_map.get("gleason_primary") or col_map.get("primary") or list(wsi_df.columns)[1]
    s_col = col_map.get("gleason_secondary") or col_map.get("secondary") or list(wsi_df.columns)[2]
    pat_col = col_map.get("patient_id") or col_map.get("patient")

    # Determine official test slide IDs if partition/Test/Test.xlsx exists
    test_slides: set[str] = set()
    test_xlsx = sicap_root / "partition" / "Test" / "Test.xlsx"
    if test_xlsx.exists():
        tdf = pd.read_excel(test_xlsx)
        img_col = tdf.columns[0]
        for name in tdf[img_col].astype(str):
            m = re.match(r"^([^_]+)_Block", name)
            if m:
                test_slides.add(m.group(1))

    # Group image files by slide prefix via symlinks in raw_data_dir/<slide_id>/
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    patch_counts: Counter[str] = Counter()
    for p in images_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        sid = p.stem.split("_Block")[0]
        sdir = raw_data_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        link = sdir / p.name
        if not link.exists():
            os.symlink(p.resolve(), link)
        patch_counts[sid] += 1

    records = []
    for _, row in wsi_df.iterrows():
        sid = str(row[sid_col]).strip()
        if patch_counts[sid] == 0:
            continue
        pid = str(row[pat_col]).strip() if pat_col else sid
        isup = gleason_to_isup(int(row[p_col]), int(row[s_col]))
        records.append(
            {
                "slide_id": sid,
                "patient_id": pid,
                "label": isup,
                "center": "sicapv2",
                "split": "test" if sid in test_slides else "trainval",
            }
        )

    meta_df = pd.DataFrame(records)
    if not test_slides:
        meta_df = assign_patient_holdout_split(meta_df, test_folds=5, seed=seed)

    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = metadata_csv.with_suffix(".csv.tmp")
    meta_df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, metadata_csv)
    print(f"[prepare_dataset] Prepared local SICAPv2 metadata ({len(meta_df)} slides) -> {metadata_csv}")
    return metadata_csv


def prepare_panda_local(
    panda_csv: Path,
    metadata_csv: Path,
    max_per_center: Optional[int] = None,
    seed: int = 42,
) -> Path:
    """Convert official Kaggle PANDA train.csv into standardized metadata.csv.

    If `max_per_center` is set (e.g. 1000 for PANDA-2000), performs stratified
    sampling by ISUP `label` within each `center` so both ID and OOD pools keep
    realistic class proportions.
    """
    df = pd.read_csv(panda_csv)
    required = {"image_id", "data_provider", "isup_grade"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"PANDA CSV missing columns {missing}. Found: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "slide_id": df["image_id"].astype(str).str.strip(),
            # PANDA public release has 1 biopsy per image_id (no shared patient column)
            "patient_id": (
                df["patient_id"].astype(str).str.strip()
                if "patient_id" in df.columns
                else df["image_id"].astype(str).str.strip()
            ),
            "label": df["isup_grade"].astype(int),
            "center": df["data_provider"].astype(str).str.strip().str.lower(),
        }
    )

    if max_per_center is not None and max_per_center > 0:
        from sklearn.model_selection import StratifiedShuffleSplit

        sampled_parts = []
        for center_name, grp in out.groupby("center", sort=True):
            if len(grp) <= max_per_center:
                sampled_parts.append(grp)
                continue
            sss = StratifiedShuffleSplit(
                n_splits=1, train_size=max_per_center, random_state=seed
            )
            idx, _ = next(sss.split(grp, grp["label"]))
            sampled_parts.append(grp.iloc[idx])
        out = pd.concat(sampled_parts, ignore_index=True)

    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = metadata_csv.with_suffix(".csv.tmp")
    out.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, metadata_csv)
    print(
        f"[prepare_dataset] Prepared PANDA metadata ({len(out)} slides, "
        f"centers={out['center'].value_counts().to_dict()}) -> {metadata_csv}"
    )
    return metadata_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/prepare SICAPv2 or PANDA dataset.")
    parser.add_argument(
        "--dataset",
        choices=["sicapv2_hf", "sicapv2_local", "panda_local"],
        default="sicapv2_hf",
    )
    parser.add_argument("--raw-data-dir", type=str, required=True)
    parser.add_argument("--metadata-csv", type=str, required=True)
    parser.add_argument("--source-path", type=str, default=None, help="Local SICAPv2 root or PANDA train.csv")
    parser.add_argument(
        "--max-per-center",
        type=int,
        default=None,
        help="Optional stratified cap per center for PANDA (e.g. 1000 for PANDA-2000).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dataset == "sicapv2_hf":
        prepare_sicapv2_hf(Path(args.raw_data_dir), Path(args.metadata_csv), seed=args.seed)
    elif args.dataset == "sicapv2_local":
        if not args.source_path:
            raise ValueError("--source-path is required for sicapv2_local")
        prepare_sicapv2_local(Path(args.source_path), Path(args.raw_data_dir), Path(args.metadata_csv), seed=args.seed)
    elif args.dataset == "panda_local":
        if not args.source_path:
            raise ValueError("--source-path (PANDA train.csv) is required for panda_local")
        prepare_panda_local(
            Path(args.source_path),
            Path(args.metadata_csv),
            max_per_center=args.max_per_center,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
