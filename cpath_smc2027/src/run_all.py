"""One-command end-to-end runner for the Frozen Phikon-v2 + Gated ABMIL baseline.

Execution Order (strictly follows Verification Protocol):
    1. Optional dataset download & metadata generation (`prepare_dataset.py`).
    2. Dry-Run extraction (`extract_phikonv2.py --limit 5`) verifying shapes & zero NaNs.
    3. Leakage-free splitting (`create_splits.py`, asserting 0 patient_id overlap).
    4. Full resumable extraction (`extract_phikonv2.py`, CUDA AMP float16).
    5. 1-epoch smoke test (`train.py --smoke-test`) verifying SSD cache sync & GPU memory.
    6. Full 5-fold StratifiedGroupKFold training + ID Val & OOD/Test evaluation (`train.py`).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def run_step(title: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 72}\n[RUN_ALL] {title}\nCMD: {' '.join(cmd)}\n{'=' * 72}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated 1-command runner for cpath_smc2027 baseline.")
    parser.add_argument("--config", type=str, default="configs/baseline_phikonv2.yaml")
    parser.add_argument(
        "--dataset",
        choices=["none", "sicapv2_hf", "sicapv2_local", "panda_local"],
        default="none",
        help="Optionally auto-download/prepare dataset before running pipeline.",
    )
    parser.add_argument("--source-path", type=str, default=None, help="Source path for local SICAPv2/PANDA.")
    parser.add_argument("--skip-dry-run", action="store_true", help="Skip 5-slide dry-run & 1-epoch smoke test.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epochs override.")
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    py = sys.executable

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    storage_root = Path(cfg["paths"]["storage_root"])
    raw_dir = Path(cfg["paths"]["raw_data_dir"])
    if not raw_dir.is_absolute():
        raw_dir = storage_root / raw_dir
    meta_csv = Path(cfg["paths"]["metadata_csv"])
    if not meta_csv.is_absolute():
        meta_csv = storage_root / meta_csv

    # Step 0: Automated Dataset Preparation
    if args.dataset != "none":
        cmd = [
            py, str(src_dir / "prepare_dataset.py"),
            "--dataset", args.dataset,
            "--raw-data-dir", str(raw_dir),
            "--metadata-csv", str(meta_csv),
        ]
        if args.source_path:
            cmd += ["--source-path", args.source_path]
        run_step(f"Step 0: Prepare Dataset ({args.dataset})", cmd)

    # Step 1: Dry-Run Feature Extraction (--limit 5)
    if not args.skip_dry_run:
        run_step(
            "Step 1: Dry-Run Feature Extraction (owkin/phikon-v2, --limit 5)",
            [py, str(src_dir / "extract_phikonv2.py"), "--config", args.config, "--limit", "5"],
        )

    # Step 2: Leakage-Free Splits (0 patient overlap assert)
    run_step(
        "Step 2: Create Leakage-Free Splits (StratifiedGroupKFold + OOD/Test)",
        [py, str(src_dir / "create_splits.py"), "--config", args.config],
    )

    # Step 3: Full Resumable Feature Extraction
    run_step(
        "Step 3: Full Resumable Feature Extraction (owkin/phikon-v2, float16)",
        [py, str(src_dir / "extract_phikonv2.py"), "--config", args.config],
    )

    # Step 4: 1-Epoch Smoke Test
    if not args.skip_dry_run:
        run_step(
            "Step 4: 1-Epoch Smoke Test (SSD Cache Sync + GPU AMP + Zero NaNs)",
            [py, str(src_dir / "train.py"), "--config", args.config, "--smoke-test"],
        )

    # Step 5: Full 5-Fold Training & OOD/Test Evaluation
    train_cmd = [py, str(src_dir / "train.py"), "--config", args.config]
    if args.epochs is not None:
        train_cmd += ["--epochs", str(args.epochs)]
    run_step("Step 5: Full 5-Fold Gated ABMIL Training & Evaluation", train_cmd)

    print("\n[RUN_ALL] PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
