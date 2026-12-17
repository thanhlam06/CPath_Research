# `cpath_smc2027` — Frozen Phikon-v2 + Gated ABMIL Baseline

Reproducible Whole-Slide Image (WSI) classification baseline (**Frozen `owkin/phikon-v2` + Gated ABMIL**) for IEEE SMC 2027.

## Directory Structure
```text
cpath_smc2027/
├── configs/baseline_phikonv2.yaml
├── data/
│   ├── splits/
│   └── features_phikonv2/
├── src/
│   ├── prepare_dataset.py
│   ├── extract_phikonv2.py
│   ├── create_splits.py
│   ├── dataset.py
│   ├── models/abmil.py
│   ├── metrics.py
│   ├── train.py
│   └── run_all.py
├── notebooks/
│   └── run_baseline_colab.ipynb
├── tests/test_pipeline.py
└── outputs/baseline_abmil/
```

## Quickstart (1-Click Google Colab GPU / Local GPU)

- **1-Click Colab GPU (`Runtime → Run all`):** Mở trực tiếp `notebooks/run_baseline_colab.ipynb` trong Google Colab (từ Google Drive `CPath_Research/cpath_smc2027/notebooks/`), chọn GPU (`T4 / L4 / A100`), giữ nguyên mặc định `DATASET_MODE = "sicapv2_hf"` (hoặc chuyển sang `sicapv2_local` / `panda_local` / `custom`) và nhấn **`Runtime → Run all`**.
- **1-Command CLI (Local GPU):**
  ```bash
  pip install -r requirements.txt
  python src/run_all.py --config configs/baseline_phikonv2.yaml --dataset sicapv2_hf
  ```

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure paths** in `configs/baseline_phikonv2.yaml`:
   - `paths.storage_root`: e.g. `/content/drive/MyDrive/cpath_smc2027`
   - `paths.raw_data_dir`: path to raw WSIs (`.svs`/`.tiff`/`.ndpi`) or pre-tiled patch folders (e.g., SICAPv2)
   - `paths.metadata_csv`: CSV containing `slide_id`, `patient_id`, `label` (ISUP 0–5), `center`
   - `splitting.ood_center`: OOD center name (e.g., `radboud` or `sicapv2`); for single-center datasets with an official test column, set `splitting.official_split_col` instead.

3. **Dry-Run Verification (Protocol Step 1):**
   ```bash
   # Extract features for 5 slides (verifies owkin/phikon-v2, shapes (N, 1024) float16, zero NaNs)
   python src/extract_phikonv2.py --config configs/baseline_phikonv2.yaml --limit 5

   # Create leakage-free splits (explicit assert: 0 patient_id overlap)
   python src/create_splits.py --config configs/baseline_phikonv2.yaml

   # 1-epoch smoke test on Fold 0
   python src/train.py --config configs/baseline_phikonv2.yaml --smoke-test
   ```

4. **Full Execution (Protocol Step 2):**
   ```bash
   # Resumable full extraction (skips already completed .h5 files)
   python src/extract_phikonv2.py --config configs/baseline_phikonv2.yaml

   # 5-fold StratifiedGroupKFold training + ID Val & OOD Test evaluation
   python src/train.py --config configs/baseline_phikonv2.yaml
   ```

5. **Unit Tests:**
   ```bash
   pytest -v tests/test_pipeline.py
   ```
