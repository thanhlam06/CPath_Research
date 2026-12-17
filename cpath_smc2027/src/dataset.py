"""Fast Local SSD Cache synchronization and PyTorch WSI Feature Dataset.

Before training starts, call `sync_features_to_cache` to copy `.h5` feature files
from Google Drive / storage root into Local Fast SSD Cache (`/tmp/cpath_cache` or
`/content/cpath_cache`) so PyTorch never reads directly from Drive during epochs.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Iterable, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def sync_features_to_cache(
    slide_ids: Iterable[str],
    source_features_dir: Path | str,
    cache_dir: Path | str,
) -> Path:
    """Copy required .h5 feature files from storage root (Drive) to local fast SSD cache.

    Skips files already cached with matching byte size. Uses atomic temp copy + os.replace.
    """
    src_dir = Path(source_features_dir)
    dst_dir = Path(cache_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    unique_ids = sorted(set(str(s).strip() for s in slide_ids))
    copied = 0
    skipped = 0
    missing = []

    t0 = time.perf_counter()
    for sid in unique_ids:
        src_file = src_dir / f"{sid}.h5"
        dst_file = dst_dir / f"{sid}.h5"
        if not src_file.exists():
            missing.append(sid)
            continue

        if dst_file.exists() and dst_file.stat().st_size == src_file.stat().st_size:
            skipped += 1
            continue

        tmp_file = dst_dir / f"{sid}.h5.tmp"
        shutil.copy2(src_file, tmp_file)
        os.replace(tmp_file, dst_file)
        copied += 1

    elapsed = time.perf_counter() - t0
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} .h5 feature file(s) in {src_dir}: {missing[:10]}"
        )

    print(
        f"[dataset] SSD Cache sync complete -> {dst_dir} | "
        f"copied={copied}, cached_skip={skipped}, total={len(unique_ids)} ({elapsed:.2f}s)"
    )
    return dst_dir


class WSIFeatureDataset(Dataset):
    """PyTorch Dataset reading cached per-slide .h5 embeddings from local SSD.

    Returns:
        features: FloatTensor of shape (N, 1024)
        coords: IntTensor of shape (N, 2)
        label: LongTensor scalar
        slide_id: str
    """

    def __init__(
        self,
        split_csv: Path | str,
        cache_dir: Path | str,
        preload_to_ram: bool = False,
    ) -> None:
        super().__init__()
        self.split_csv = Path(split_csv)
        self.cache_dir = Path(cache_dir)
        self.preload_to_ram = preload_to_ram

        if not self.split_csv.exists():
            raise FileNotFoundError(f"Split CSV not found: {self.split_csv}")

        self.df = pd.read_csv(self.split_csv)
        self.slide_ids = self.df["slide_id"].astype(str).str.strip().tolist()
        self.labels = self.df["label"].astype(int).tolist()
        self.patient_ids = self.df["patient_id"].astype(str).str.strip().tolist()

        # Verify all cached .h5 files exist up front
        for sid in self.slide_ids:
            h5_path = self.cache_dir / f"{sid}.h5"
            if not h5_path.exists():
                raise FileNotFoundError(
                    f"Cached feature file missing: {h5_path}. Run sync_features_to_cache() first."
                )

        self._ram_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.preload_to_ram:
            for sid in self.slide_ids:
                self._ram_cache[sid] = self._load_h5(sid)

    def _load_h5(self, slide_id: str) -> Tuple[torch.Tensor, torch.Tensor]:
        h5_path = self.cache_dir / f"{slide_id}.h5"
        with h5py.File(h5_path, "r") as f:
            feats = np.asarray(f["features"][:], dtype=np.float32)
            coords = np.asarray(f["coords"][:], dtype=np.int32)
        if feats.ndim != 2 or feats.shape[0] == 0:
            raise ValueError(f"Invalid features shape {feats.shape} in {h5_path}")
        if not np.isfinite(feats).all():
            raise ValueError(f"NaN/Inf detected in features of {h5_path}")
        return torch.from_numpy(feats), torch.from_numpy(coords)

    def __len__(self) -> int:
        return len(self.slide_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        slide_id = self.slide_ids[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.preload_to_ram:
            features, coords = self._ram_cache[slide_id]
        else:
            features, coords = self._load_h5(slide_id)
        return features, coords, label, slide_id


def wsi_collate_fn(batch):
    """Collate function for batch_size=1 WSI bags (variable N per slide)."""
    if len(batch) != 1:
        raise ValueError(f"WSI DataLoader expects batch_size=1, received {len(batch)}")
    return batch[0]
