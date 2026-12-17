"""Training & Evaluation Loop for Frozen Phikon-v2 + Gated ABMIL baseline.

Technical Specifications:
    - Optimizer: AdamW (lr=1e-4, weight_decay=1e-4), CosineAnnealingLR, CrossEntropyLoss.
    - Batch size = 1 WSI with gradient accumulation = 8, fixed random seed = 42.
    - CUDA AMP (`torch.amp.autocast('cuda', dtype=torch.float16)`) with safe CPU fallback.
    - 20-30 epochs with early stopping on validation QWK.
    - Atomic checkpoint saving (write to `.tmp` then `os.replace`) to `outputs/baseline_abmil/`.
    - Copies `.h5` features from storage root (Drive) to local fast SSD cache before epochs.
    - Logs all 4 mandatory metrics (QWK, Macro-F1, ECE, AURC + QWK@80% coverage) on both
      ID Validation (5-fold Mean ± Std) and OOD Test.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

# Support running either as `python src/train.py` or `python -m src.train`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import WSIFeatureDataset, sync_features_to_cache, wsi_collate_fn
from metrics import compute_all_metrics
from models.abmil import GatedABMIL


def resolve_path(base: Path, path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else base / p


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint_atomic(payload: dict, target_path: Path) -> None:
    """Atomically persist checkpoint: write to .tmp then os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def verify_fold_no_leakage(train_csv: Path, val_csv: Path, ood_csv: Path, fold: int) -> None:
    """Defense-in-depth check ensuring 0 patient overlap before training starts."""
    tr = set(pd.read_csv(train_csv)["patient_id"].astype(str).str.strip())
    va = set(pd.read_csv(val_csv)["patient_id"].astype(str).str.strip())
    oo = set(pd.read_csv(ood_csv)["patient_id"].astype(str).str.strip())
    assert len(tr & va) == 0, f"Patient leakage train/val in fold {fold}"
    assert len(tr & oo) == 0, f"Patient leakage train/ood in fold {fold}"
    assert len(va & oo) == 0, f"Patient leakage val/ood in fold {fold}"


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    ece_bins: int = 15,
    coverage_target: float = 0.80,
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray, List[str]]:
    """Evaluate model over a WSI DataLoader and compute all mandatory metrics."""
    model.eval()
    total_loss = 0.0
    all_logits: List[np.ndarray] = []
    all_labels: List[int] = []
    all_sids: List[str] = []

    amp_enabled = use_amp and (device.type == "cuda")
    with torch.inference_mode():
        for features, _coords, label, slide_id in loader:
            features = features.to(device, non_blocking=amp_enabled)
            label_t = label.unsqueeze(0).to(device, non_blocking=amp_enabled)

            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, _attn = model(features)
                    loss = criterion(logits, label_t)
            else:
                logits, _attn = model(features)
                loss = criterion(logits, label_t)

            if not torch.isfinite(loss) or not torch.isfinite(logits).all():
                raise RuntimeError(f"NaN/Inf detected during evaluation on slide {slide_id}")

            total_loss += float(loss.item())
            all_logits.append(logits.detach().cpu().float().numpy())
            all_labels.append(int(label.item()))
            all_sids.append(slide_id)

    avg_loss = total_loss / max(1, len(loader))
    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.array(all_labels, dtype=np.int64)
    metrics = compute_all_metrics(
        y_true=labels_arr,
        logits=logits_arr,
        ece_bins=ece_bins,
        coverage_target=coverage_target,
    )
    return avg_loss, metrics, logits_arr, labels_arr, all_sids


def train_one_fold(
    fold: int,
    train_csv: Path,
    val_csv: Path,
    ood_csv: Path,
    cache_dir: Path,
    outputs_dir: Path,
    cfg: dict,
    device: torch.device,
    epochs_override: Optional[int] = None,
) -> Dict:
    """Train Gated ABMIL for one fold with early stopping on validation QWK."""
    verify_fold_no_leakage(train_csv, val_csv, ood_csv, fold)

    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]

    seed = int(train_cfg.get("seed", 42)) + fold
    set_seed(seed)

    train_ds = WSIFeatureDataset(train_csv, cache_dir=cache_dir)
    val_ds = WSIFeatureDataset(val_csv, cache_dir=cache_dir)
    ood_ds = WSIFeatureDataset(ood_csv, cache_dir=cache_dir)

    num_workers = int(train_cfg.get("num_workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=wsi_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=wsi_collate_fn,
    )
    ood_loader = DataLoader(
        ood_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=wsi_collate_fn,
    )

    model = GatedABMIL(
        input_dim=int(model_cfg.get("input_dim", 1024)),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        attention_dim=int(model_cfg.get("attention_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.25)),
        num_classes=int(model_cfg.get("num_classes", 6)),
    ).to(device)

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 30))
    patience = int(train_cfg.get("early_stopping_patience", 7))
    lr = float(train_cfg.get("lr", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 8)))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    use_amp = bool(train_cfg.get("use_amp", True))
    amp_enabled = use_amp and (device.type == "cuda")

    ece_bins = int(eval_cfg.get("ece_bins", 15))
    coverage_target = float(eval_cfg.get("coverage_target", 0.80))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_qwk = -float("inf")
    best_val_loss = float("inf")
    best_epoch = -1
    no_improve = 0
    ckpt_path = outputs_dir / f"fold_{fold}_best.pt"
    history = []

    print(
        f"\n--- Fold {fold} | train={len(train_ds)} val={len(val_ds)} ood={len(ood_ds)} "
        f"| epochs={epochs} grad_accum={grad_accum} amp={amp_enabled} ---"
    )

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps_in_accum = 0

        for step, (features, _coords, label, slide_id) in enumerate(train_loader, start=1):
            features = features.to(device, non_blocking=amp_enabled)
            label_t = label.unsqueeze(0).to(device, non_blocking=amp_enabled)

            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, _attn = model(features)
                    loss = criterion(logits, label_t)
            else:
                logits, _attn = model(features)
                loss = criterion(logits, label_t)

            if not torch.isfinite(loss) or not torch.isfinite(logits).all():
                raise RuntimeError(
                    f"NaN/Inf loss encountered in fold {fold} epoch {epoch} slide {slide_id}"
                )

            running_loss += float(loss.item())
            scaled_loss = loss / grad_accum
            if amp_enabled:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            steps_in_accum += 1

            is_last = step == len(train_loader)
            if steps_in_accum == grad_accum or is_last:
                if amp_enabled:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps_in_accum = 0

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))

        val_loss, val_metrics, _val_logits, _val_labels, _val_sids = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
            use_amp=use_amp,
            ece_bins=ece_bins,
            coverage_target=coverage_target,
        )
        ep_time = time.perf_counter() - t_ep

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_sec": ep_time,
        }
        history.append(record)

        print(
            f"  [Fold {fold} | Ep {epoch:02d}/{epochs:02d}] "
            f"tr_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"QWK={val_metrics['qwk']:.4f} F1={val_metrics['macro_f1']:.4f} "
            f"ECE={val_metrics['ece']:.4f} AURC={val_metrics['aurc']:.4f} "
            f"QWK@80={val_metrics['qwk_at_80']:.4f} ({ep_time:.2f}s)"
        )

        # Save best checkpoint atomically based on validation QWK (tie-break by lower val_loss)
        is_better = (val_metrics["qwk"] > best_qwk + 1e-6) or (
            abs(val_metrics["qwk"] - best_qwk) <= 1e-6 and val_loss < best_val_loss
        )
        if is_better:
            best_qwk = val_metrics["qwk"]
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            save_checkpoint_atomic(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "val_loss": val_loss,
                    "model_config": model_cfg,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"  [Fold {fold}] Early stopping at epoch {epoch} "
                    f"(best val QWK={best_qwk:.4f} @ epoch {best_epoch})."
                )
                break

    # Load best checkpoint and evaluate on both ID Val and OOD Test
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    _, id_val_metrics, id_val_logits, id_val_labels, _ = evaluate_model(
        model, val_loader, criterion, device, use_amp=use_amp, ece_bins=ece_bins, coverage_target=coverage_target
    )
    _, ood_metrics, ood_logits, ood_labels, ood_sids = evaluate_model(
        model, ood_loader, criterion, device, use_amp=use_amp, ece_bins=ece_bins, coverage_target=coverage_target
    )

    # Check for class collapse anomaly
    val_unique_preds = len(np.unique(np.argmax(id_val_logits, axis=1)))
    ood_unique_preds = len(np.unique(np.argmax(ood_logits, axis=1)))
    print(
        f"  [Fold {fold} BEST @ ep {best_epoch}] "
        f"ID Val QWK={id_val_metrics['qwk']:.4f} (pred classes={val_unique_preds}) | "
        f"OOD Test QWK={ood_metrics['qwk']:.4f} (pred classes={ood_unique_preds})"
    )

    return {
        "fold": fold,
        "best_epoch": best_epoch,
        "checkpoint": str(ckpt_path),
        "id_val_metrics": id_val_metrics,
        "ood_test_metrics": ood_metrics,
        "ood_logits": ood_logits,
        "ood_labels": ood_labels,
        "ood_slide_ids": ood_sids,
        "val_unique_pred_classes": int(val_unique_preds),
        "ood_unique_pred_classes": int(ood_unique_preds),
        "history": history,
    }


def collect_dataset_stats(splits_dir: Path, cache_dir: Path, n_splits: int) -> Dict:
    """Gather dataset statistics (slides, patients, average patches/slide)."""
    dfs = [pd.read_csv(splits_dir / "ood_test.csv")]
    for k in range(n_splits):
        p = splits_dir / f"fold_{k}_val.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    all_df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["slide_id"])
    ood_df = pd.read_csv(splits_dir / "ood_test.csv")
    id_df = all_df[~all_df["slide_id"].isin(set(ood_df["slide_id"]))]

    patch_counts = []
    for sid in all_df["slide_id"].astype(str):
        h5_path = cache_dir / f"{sid}.h5"
        if h5_path.exists():
            with h5py.File(h5_path, "r") as f:
                patch_counts.append(int(f["features"].shape[0]))

    return {
        "total_slides": int(len(all_df)),
        "total_patients": int(all_df["patient_id"].nunique()),
        "id_slides": int(len(id_df)),
        "id_patients": int(id_df["patient_id"].nunique()),
        "ood_slides": int(len(ood_df)),
        "ood_patients": int(ood_df["patient_id"].nunique()),
        "avg_patches_per_slide": float(np.mean(patch_counts)) if patch_counts else 0.0,
        "min_patches_per_slide": int(np.min(patch_counts)) if patch_counts else 0,
        "max_patches_per_slide": int(np.max(patch_counts)) if patch_counts else 0,
    }


def summarize_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = ["qwk", "macro_f1", "ece", "aurc", "qwk_at_80", "accuracy"]
    out = {}
    for k in keys:
        vals = [m[k] for m in metrics_list]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def format_markdown_report(stats: Dict, id_summary: Dict, ood_summary: Dict, ood_ens: Dict, anomalies: List[str]) -> str:
    lines = [
        "# Baseline Report: Frozen Phikon-v2 + Gated ABMIL",
        "",
        "## Dataset Statistics",
        f"- **Total Slides / Patients:** {stats['total_slides']} slides / {stats['total_patients']} patients",
        f"- **ID Pool (5-fold CV):** {stats['id_slides']} slides / {stats['id_patients']} patients",
        f"- **OOD Test Set:** {stats['ood_slides']} slides / {stats['ood_patients']} patients",
        f"- **Patches / Slide:** Mean = {stats['avg_patches_per_slide']:.1f} (Min = {stats['min_patches_per_slide']}, Max = {stats['max_patches_per_slide']})",
        "",
        "## Evaluation Results (ID Validation vs. OOD Test)",
        "",
        "| Split | QWK (↑) | Macro-F1 (↑) | ECE (↓) | AURC (↓) | QWK@80% Cov (↑) |",
        "|---|---|---|---|---|---|",
        (
            f"| **ID Val (5-fold Mean ± Std)** | "
            f"{id_summary['qwk']['mean']:.4f} ± {id_summary['qwk']['std']:.4f} | "
            f"{id_summary['macro_f1']['mean']:.4f} ± {id_summary['macro_f1']['std']:.4f} | "
            f"{id_summary['ece']['mean']:.4f} ± {id_summary['ece']['std']:.4f} | "
            f"{id_summary['aurc']['mean']:.4f} ± {id_summary['aurc']['std']:.4f} | "
            f"{id_summary['qwk_at_80']['mean']:.4f} ± {id_summary['qwk_at_80']['std']:.4f} |"
        ),
        (
            f"| **OOD Test (5-fold Mean ± Std)** | "
            f"{ood_summary['qwk']['mean']:.4f} ± {ood_summary['qwk']['std']:.4f} | "
            f"{ood_summary['macro_f1']['mean']:.4f} ± {ood_summary['macro_f1']['std']:.4f} | "
            f"{ood_summary['ece']['mean']:.4f} ± {ood_summary['ece']['std']:.4f} | "
            f"{ood_summary['aurc']['mean']:.4f} ± {ood_summary['aurc']['std']:.4f} | "
            f"{ood_summary['qwk_at_80']['mean']:.4f} ± {ood_summary['qwk_at_80']['std']:.4f} |"
        ),
        (
            f"| **OOD Test (5-fold Logit Ensemble)** | "
            f"{ood_ens['qwk']:.4f} | "
            f"{ood_ens['macro_f1']:.4f} | "
            f"{ood_ens['ece']:.4f} | "
            f"{ood_ens['aurc']:.4f} | "
            f"{ood_ens['qwk_at_80']:.4f} |"
        ),
        "",
        "## Anomalies & Diagnostics",
    ]
    if anomalies:
        for a in anomalies:
            lines.append(f"- {a}")
    else:
        lines.append("- None detected (zero NaNs, zero patient overlap, healthy class diversity).")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Gated ABMIL on Phikon-v2 features.")
    parser.add_argument("--config", type=str, default="configs/baseline_phikonv2.yaml")
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--features-dir", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--outputs-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs (e.g. 1 for smoke test).")
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Subset of fold indices to run (default: all n_splits folds).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 1-epoch smoke test on fold 0 to verify shapes, memory, zero NaNs, and zero leakage.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    storage_root = Path(cfg["paths"]["storage_root"])
    splits_dir = (
        Path(args.splits_dir)
        if args.splits_dir
        else resolve_path(storage_root, cfg["paths"]["splits_dir"])
    )
    features_dir = (
        Path(args.features_dir)
        if args.features_dir
        else resolve_path(storage_root, cfg["paths"]["features_dir"])
    )
    cache_dir = (
        Path(args.cache_dir)
        if args.cache_dir
        else Path(cfg["paths"]["local_cache_dir"])
    )
    outputs_dir = (
        Path(args.outputs_dir)
        if args.outputs_dir
        else resolve_path(storage_root, cfg["paths"]["outputs_dir"])
    )
    outputs_dir.mkdir(parents=True, exist_ok=True)

    n_splits = int(cfg["splitting"].get("n_splits", 5))
    folds_to_run = [0] if args.smoke_test else (args.folds if args.folds is not None else list(range(n_splits)))
    epochs_override = 1 if args.smoke_test else args.epochs

    # Collect all slide_ids across splits and sync from Drive/storage -> Local Fast SSD Cache
    ood_csv = splits_dir / "ood_test.csv"
    all_slide_ids: List[str] = pd.read_csv(ood_csv)["slide_id"].astype(str).tolist()
    for fold in folds_to_run:
        all_slide_ids.extend(pd.read_csv(splits_dir / f"fold_{fold}_train.csv")["slide_id"].astype(str).tolist())
        all_slide_ids.extend(pd.read_csv(splits_dir / f"fold_{fold}_val.csv")["slide_id"].astype(str).tolist())

    sync_features_to_cache(all_slide_ids, source_features_dir=features_dir, cache_dir=cache_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Running on device={device} | folds={folds_to_run} | outputs={outputs_dir}")

    fold_results = []
    for fold in folds_to_run:
        res = train_one_fold(
            fold=fold,
            train_csv=splits_dir / f"fold_{fold}_train.csv",
            val_csv=splits_dir / f"fold_{fold}_val.csv",
            ood_csv=ood_csv,
            cache_dir=cache_dir,
            outputs_dir=outputs_dir,
            cfg=cfg,
            device=device,
            epochs_override=epochs_override,
        )
        fold_results.append(res)

    stats = collect_dataset_stats(splits_dir, cache_dir, n_splits=n_splits)
    id_summary = summarize_metrics([r["id_val_metrics"] for r in fold_results])
    ood_summary = summarize_metrics([r["ood_test_metrics"] for r in fold_results])

    # Ensemble OOD logits across trained folds
    ood_logits_ens = np.mean([r["ood_logits"] for r in fold_results], axis=0)
    ood_labels = fold_results[0]["ood_labels"]
    eval_cfg = cfg["evaluation"]
    ood_ens_metrics = compute_all_metrics(
        y_true=ood_labels,
        logits=ood_logits_ens,
        ece_bins=int(eval_cfg.get("ece_bins", 15)),
        coverage_target=float(eval_cfg.get("coverage_target", 0.80)),
    )

    # Anomaly detection
    anomalies: List[str] = []
    min_val_classes = min(r["val_unique_pred_classes"] for r in fold_results)
    min_ood_classes = min(r["ood_unique_pred_classes"] for r in fold_results)
    if min_val_classes <= 2:
        anomalies.append(f"Potential class collapse on ID Val (min unique predicted classes = {min_val_classes}).")
    if min_ood_classes <= 2:
        anomalies.append(f"Potential class collapse on OOD Test (min unique predicted classes = {min_ood_classes}).")
    if ood_summary["ece"]["mean"] > id_summary["ece"]["mean"] + 0.05:
        anomalies.append(
            f"Elevated calibration error on OOD (ECE={ood_summary['ece']['mean']:.4f} vs ID ECE={id_summary['ece']['mean']:.4f})."
        )
    if device.type != "cuda":
        anomalies.append("Executed on CPU (no CUDA GPU available in this VM); CUDA AMP float16 path activates automatically on GPU.")

    report_md = format_markdown_report(stats, id_summary, ood_summary, ood_ens_metrics, anomalies)
    print("\n" + report_md)

    # Save reports atomically
    md_tmp = outputs_dir / "summary_report.md.tmp"
    md_final = outputs_dir / "summary_report.md"
    md_tmp.write_text(report_md, encoding="utf-8")
    os.replace(md_tmp, md_final)

    json_payload = {
        "device": str(device),
        "smoke_test": bool(args.smoke_test),
        "dataset_stats": stats,
        "id_val_summary": id_summary,
        "ood_test_summary": ood_summary,
        "ood_test_ensemble": ood_ens_metrics,
        "anomalies": anomalies,
        "folds": [
            {
                "fold": r["fold"],
                "best_epoch": r["best_epoch"],
                "checkpoint": r["checkpoint"],
                "id_val_metrics": r["id_val_metrics"],
                "ood_test_metrics": r["ood_test_metrics"],
                "val_unique_pred_classes": r["val_unique_pred_classes"],
                "ood_unique_pred_classes": r["ood_unique_pred_classes"],
            }
            for r in fold_results
        ],
    }
    js_tmp = outputs_dir / "summary_report.json.tmp"
    js_final = outputs_dir / "summary_report.json"
    js_tmp.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    os.replace(js_tmp, js_final)
    print(f"[train] Reports saved atomically to {md_final} and {js_final}")


if __name__ == "__main__":
    main()
