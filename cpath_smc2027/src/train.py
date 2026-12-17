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
from metrics import (
    compute_all_metrics,
    compute_all_metrics_from_probs,
    compute_per_class_diagnostics,
    fit_temperature,
    softmax_np,
)
from models.abmil import GatedABMIL


def compute_class_weights(
    train_csv: Path,
    num_classes: int,
    mode: str = "none",
) -> Optional[torch.Tensor]:
    """Compute per-class loss weights ('none', 'balanced', 'sqrt_balanced') from training labels."""
    mode = (mode or "none").lower()
    if mode == "none":
        return None
    labels = pd.read_csv(train_csv)["label"].astype(int).to_numpy()
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    total = float(len(labels))
    present = counts > 0
    weights = np.ones(num_classes, dtype=np.float64)
    if np.any(present):
        n_present = int(np.sum(present))
        inv_freq = np.zeros(num_classes, dtype=np.float64)
        inv_freq[present] = total / (n_present * counts[present])
        if mode == "balanced":
            weights[present] = inv_freq[present]
        elif mode == "sqrt_balanced":
            weights[present] = np.sqrt(inv_freq[present])
        else:
            raise ValueError(f"Unknown class_weighting mode: {mode}")
        # Normalize so mean weight across present classes is 1.0
        weights[present] = weights[present] / np.mean(weights[present])
    return torch.tensor(weights, dtype=torch.float32)


class CEWithEMDLoss(nn.Module):
    """Cross-Entropy combined with squared Earth Mover's Distance (CDF L2) for ordinal ISUP grading.

    Penalizes large ordinal jumps (e.g., ISUP 4 -> 1) quadratically while keeping
    standard Softmax class probabilities intact for calibration (ECE/Temperature Scaling).
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        ordinal_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
        self.ordinal_weight = float(ordinal_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, target)
        if self.ordinal_weight <= 0.0:
            return ce_loss
        num_classes = logits.shape[-1]
        probs = torch.softmax(logits.float(), dim=-1)
        cdf_pred = torch.cumsum(probs, dim=-1)
        one_hot = torch.nn.functional.one_hot(target, num_classes=num_classes).float()
        cdf_true = torch.cumsum(one_hot, dim=-1)
        # Squared EMD across class thresholds 0..K-2 (last CDF entry is always 1)
        emd_loss = torch.mean(torch.sum((cdf_pred[:, :-1] - cdf_true[:, :-1]) ** 2, dim=-1))
        return ce_loss + self.ordinal_weight * emd_loss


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
    use_temp_scaling = bool(eval_cfg.get("temperature_scaling", True))
    num_classes = int(model_cfg.get("num_classes", 6))

    cw_mode = str(train_cfg.get("class_weighting", "none"))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    loss_type = str(train_cfg.get("loss_type", "ce")).lower()
    ordinal_weight = float(train_cfg.get("ordinal_weight", 0.5))
    class_weights = compute_class_weights(train_csv, num_classes=num_classes, mode=cw_mode)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if loss_type == "ce_emd":
        criterion: nn.Module = CEWithEMDLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
            ordinal_weight=ordinal_weight,
        )
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}. Expected 'ce' or 'ce_emd'.")
    eval_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_qwk = -float("inf")
    best_val_loss = float("inf")
    best_epoch = -1
    no_improve = 0
    ckpt_path = outputs_dir / f"fold_{fold}_best.pt"
    history = []

    print(
        f"\n--- Fold {fold} | train={len(train_ds)} val={len(val_ds)} ood={len(ood_ds)} "
        f"| epochs={epochs} grad_accum={grad_accum} amp={amp_enabled} "
        f"| loss={loss_type} (ord_w={ordinal_weight:.2f}) cw={cw_mode} ls={label_smoothing:.2f} ---"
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
            eval_criterion,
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
        model, val_loader, eval_criterion, device, use_amp=use_amp, ece_bins=ece_bins, coverage_target=coverage_target
    )
    _, ood_metrics, ood_logits, ood_labels, ood_sids = evaluate_model(
        model, ood_loader, eval_criterion, device, use_amp=use_amp, ece_bins=ece_bins, coverage_target=coverage_target
    )

    # Temperature scaling fitted on ID Val logits
    temperature = fit_temperature(id_val_logits, id_val_labels) if use_temp_scaling else 1.0
    id_val_cal_probs = softmax_np(id_val_logits / temperature)
    ood_cal_probs = softmax_np(ood_logits / temperature)
    id_val_cal_metrics = compute_all_metrics_from_probs(
        id_val_labels, id_val_cal_probs, ece_bins=ece_bins, coverage_target=coverage_target
    )
    ood_cal_metrics = compute_all_metrics_from_probs(
        ood_labels, ood_cal_probs, ece_bins=ece_bins, coverage_target=coverage_target
    )

    val_preds = np.argmax(id_val_logits, axis=1)
    ood_preds = np.argmax(ood_logits, axis=1)
    id_val_diag = compute_per_class_diagnostics(id_val_labels, val_preds, num_classes=num_classes)
    ood_diag = compute_per_class_diagnostics(ood_labels, ood_preds, num_classes=num_classes)

    # Check for class collapse anomaly
    val_unique_preds = len(np.unique(val_preds))
    ood_unique_preds = len(np.unique(ood_preds))
    print(
        f"  [Fold {fold} BEST @ ep {best_epoch} | T={temperature:.3f}] "
        f"ID Val QWK={id_val_metrics['qwk']:.4f} ECE={id_val_metrics['ece']:.4f}->{id_val_cal_metrics['ece']:.4f} | "
        f"OOD QWK={ood_metrics['qwk']:.4f} F1={ood_metrics['macro_f1']:.4f} "
        f"ECE={ood_metrics['ece']:.4f}->{ood_cal_metrics['ece']:.4f}"
    )

    return {
        "fold": fold,
        "best_epoch": best_epoch,
        "temperature": float(temperature),
        "checkpoint": str(ckpt_path),
        "id_val_metrics": id_val_metrics,
        "id_val_cal_metrics": id_val_cal_metrics,
        "ood_test_metrics": ood_metrics,
        "ood_cal_metrics": ood_cal_metrics,
        "id_val_diagnostics": id_val_diag,
        "ood_diagnostics": ood_diag,
        "ood_logits": ood_logits,
        "ood_cal_probs": ood_cal_probs,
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


def format_markdown_report(
    stats: Dict,
    id_summary: Dict,
    id_cal_summary: Dict,
    ood_summary: Dict,
    ood_cal_summary: Dict,
    ood_ens: Dict,
    ood_cal_ens: Dict,
    ood_ens_diag: Dict,
    mean_temp: float,
    anomalies: List[str],
) -> str:
    lines = [
        "# Baseline Report: Frozen Phikon-v2 + Gated ABMIL",
        "",
        "## Dataset Statistics",
        f"- **Total Slides / Patients:** {stats['total_slides']} slides / {stats['total_patients']} patients",
        f"- **ID Pool (5-fold CV):** {stats['id_slides']} slides / {stats['id_patients']} patients",
        f"- **OOD Test Set:** {stats['ood_slides']} slides / {stats['ood_patients']} patients",
        f"- **Patches / Slide:** Mean = {stats['avg_patches_per_slide']:.1f} (Min = {stats['min_patches_per_slide']}, Max = {stats['max_patches_per_slide']})",
        f"- **Mean Fitted Temperature (ID Val):** T = {mean_temp:.3f}",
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
            f"| **ID Val Calibrated (Mean ± Std)** | "
            f"{id_cal_summary['qwk']['mean']:.4f} ± {id_cal_summary['qwk']['std']:.4f} | "
            f"{id_cal_summary['macro_f1']['mean']:.4f} ± {id_cal_summary['macro_f1']['std']:.4f} | "
            f"{id_cal_summary['ece']['mean']:.4f} ± {id_cal_summary['ece']['std']:.4f} | "
            f"{id_cal_summary['aurc']['mean']:.4f} ± {id_cal_summary['aurc']['std']:.4f} | "
            f"{id_cal_summary['qwk_at_80']['mean']:.4f} ± {id_cal_summary['qwk_at_80']['std']:.4f} |"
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
            f"| **OOD Test Calibrated (Mean ± Std)** | "
            f"{ood_cal_summary['qwk']['mean']:.4f} ± {ood_cal_summary['qwk']['std']:.4f} | "
            f"{ood_cal_summary['macro_f1']['mean']:.4f} ± {ood_cal_summary['macro_f1']['std']:.4f} | "
            f"{ood_cal_summary['ece']['mean']:.4f} ± {ood_cal_summary['ece']['std']:.4f} | "
            f"{ood_cal_summary['aurc']['mean']:.4f} ± {ood_cal_summary['aurc']['std']:.4f} | "
            f"{ood_cal_summary['qwk_at_80']['mean']:.4f} ± {ood_cal_summary['qwk_at_80']['std']:.4f} |"
        ),
        (
            f"| **OOD Test (5-fold Logit Ensemble)** | "
            f"{ood_ens['qwk']:.4f} | "
            f"{ood_ens['macro_f1']:.4f} | "
            f"{ood_ens['ece']:.4f} | "
            f"{ood_ens['aurc']:.4f} | "
            f"{ood_ens['qwk_at_80']:.4f} |"
        ),
        (
            f"| **OOD Test (5-fold Calibrated Prob Ensemble)** | "
            f"{ood_cal_ens['qwk']:.4f} | "
            f"{ood_cal_ens['macro_f1']:.4f} | "
            f"{ood_cal_ens['ece']:.4f} | "
            f"{ood_cal_ens['aurc']:.4f} | "
            f"{ood_cal_ens['qwk_at_80']:.4f} |"
        ),
        "",
        "## OOD Per-Class Diagnostics (Calibrated Prob Ensemble)",
        "",
        "| Class | Support | F1 |",
        "|---|---|---|",
    ]
    for c in ood_ens_diag["labels"]:
        key = str(c)
        lines.append(
            f"| ISUP {c} | {ood_ens_diag['per_class_support'][key]} | {ood_ens_diag['per_class_f1'][key]:.4f} |"
        )

    lines.extend([
        "",
        "### OOD Confusion Matrix (rows=true, cols=pred)",
        "```text",
        "\n".join(str(row) for row in ood_ens_diag["confusion_matrix"]),
        "```",
        "",
        "## Anomalies & Diagnostics",
    ])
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
    parser.add_argument("--loss-type", type=str, choices=["ce", "ce_emd"], default=None, help="Override loss_type.")
    parser.add_argument("--ordinal-weight", type=float, default=None, help="Override ordinal_weight for ce_emd.")
    parser.add_argument(
        "--class-weighting",
        type=str,
        choices=["none", "balanced", "sqrt_balanced"],
        default=None,
        help="Override class_weighting mode.",
    )
    parser.add_argument("--label-smoothing", type=float, default=None, help="Override label_smoothing.")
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

    if args.loss_type is not None:
        cfg["training"]["loss_type"] = args.loss_type
    if args.ordinal_weight is not None:
        cfg["training"]["ordinal_weight"] = args.ordinal_weight
    if args.class_weighting is not None:
        cfg["training"]["class_weighting"] = args.class_weighting
    if args.label_smoothing is not None:
        cfg["training"]["label_smoothing"] = args.label_smoothing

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
    id_cal_summary = summarize_metrics([r["id_val_cal_metrics"] for r in fold_results])
    ood_summary = summarize_metrics([r["ood_test_metrics"] for r in fold_results])
    ood_cal_summary = summarize_metrics([r["ood_cal_metrics"] for r in fold_results])
    mean_temp = float(np.mean([r["temperature"] for r in fold_results]))

    # Ensemble OOD logits (legacy) & Calibrated Probabilities across trained folds
    ood_logits_ens = np.mean([r["ood_logits"] for r in fold_results], axis=0)
    ood_cal_probs_ens = np.mean([r["ood_cal_probs"] for r in fold_results], axis=0)
    ood_labels = fold_results[0]["ood_labels"]
    eval_cfg = cfg["evaluation"]
    ece_bins = int(eval_cfg.get("ece_bins", 15))
    coverage_target = float(eval_cfg.get("coverage_target", 0.80))
    num_classes = int(cfg["model"].get("num_classes", 6))

    ood_ens_metrics = compute_all_metrics(
        y_true=ood_labels,
        logits=ood_logits_ens,
        ece_bins=ece_bins,
        coverage_target=coverage_target,
    )
    ood_cal_ens_metrics = compute_all_metrics_from_probs(
        y_true=ood_labels,
        probs=ood_cal_probs_ens,
        ece_bins=ece_bins,
        coverage_target=coverage_target,
    )
    ood_ens_diag = compute_per_class_diagnostics(
        y_true=ood_labels,
        y_pred=np.argmax(ood_cal_probs_ens, axis=1),
        num_classes=num_classes,
    )

    # Anomaly detection
    anomalies: List[str] = []
    min_val_classes = min(r["val_unique_pred_classes"] for r in fold_results)
    min_ood_classes = min(r["ood_unique_pred_classes"] for r in fold_results)
    if min_val_classes <= 2:
        anomalies.append(f"Potential class collapse on ID Val (min unique predicted classes = {min_val_classes}).")
    if min_ood_classes <= 2:
        anomalies.append(f"Potential class collapse on OOD Test (min unique predicted classes = {min_ood_classes}).")
    if ood_cal_summary["ece"]["mean"] > id_cal_summary["ece"]["mean"] + 0.05:
        anomalies.append(
            f"Elevated calibration error on OOD (Calibrated ECE={ood_cal_summary['ece']['mean']:.4f} vs ID ECE={id_cal_summary['ece']['mean']:.4f})."
        )
    if device.type != "cuda":
        anomalies.append("Executed on CPU (no CUDA GPU available in this VM); CUDA AMP float16 path activates automatically on GPU.")

    report_md = format_markdown_report(
        stats=stats,
        id_summary=id_summary,
        id_cal_summary=id_cal_summary,
        ood_summary=ood_summary,
        ood_cal_summary=ood_cal_summary,
        ood_ens=ood_ens_metrics,
        ood_cal_ens=ood_cal_ens_metrics,
        ood_ens_diag=ood_ens_diag,
        mean_temp=mean_temp,
        anomalies=anomalies,
    )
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
        "mean_temperature": mean_temp,
        "id_val_summary": id_summary,
        "id_val_cal_summary": id_cal_summary,
        "ood_test_summary": ood_summary,
        "ood_test_cal_summary": ood_cal_summary,
        "ood_test_ensemble": ood_ens_metrics,
        "ood_test_cal_prob_ensemble": ood_cal_ens_metrics,
        "ood_per_class_diagnostics": ood_ens_diag,
        "anomalies": anomalies,
        "folds": [
            {
                "fold": r["fold"],
                "best_epoch": r["best_epoch"],
                "temperature": r["temperature"],
                "checkpoint": r["checkpoint"],
                "id_val_metrics": r["id_val_metrics"],
                "id_val_cal_metrics": r["id_val_cal_metrics"],
                "ood_test_metrics": r["ood_test_metrics"],
                "ood_cal_metrics": r["ood_cal_metrics"],
                "id_val_diagnostics": r["id_val_diagnostics"],
                "ood_diagnostics": r["ood_diagnostics"],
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
