"""Frozen Phikon-v2 (owkin/phikon-v2) patch feature extraction to per-slide HDF5 files.

Technical Specifications:
    - Loads `owkin/phikon-v2` via Hugging Face `transformers` (`AutoImageProcessor`, `AutoModel`)
      in `eval()` mode.
    - Extracts `[CLS]` token embeddings (`D = 1024`) in `float16` for 224x224 non-overlapping
      tissue patches using CUDA AMP (`torch.amp.autocast('cuda', dtype=torch.float16)`).
    - Supports both raw WSIs/images (with Otsu HSV-S tissue filtering) and pre-tiled patch folders.
    - Saves one `.h5` file per slide atomically (`features`: (N, 1024) float16, `coords`: (N, 2) int32).
    - Resumable (skips already completed valid `.h5` files) and supports `--limit N` for dry-runs.
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from scipy.ndimage import binary_fill_holes
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

try:
    import openslide
except ImportError:
    openslide = None

try:
    import tifffile
except ImportError:
    tifffile = None

WSI_EXTENSIONS = (".svs", ".ndpi", ".mrxs", ".scn", ".bif", ".tif", ".tiff", ".png", ".jpg", ".jpeg")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def resolve_path(base: Path, path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else base / p


def is_valid_h5(h5_path: Path, expected_dim: int = 1024) -> bool:
    """Return True if an extracted .h5 file already exists and is structurally valid."""
    if not h5_path.exists() or h5_path.stat().st_size == 0:
        return False
    try:
        with h5py.File(h5_path, "r") as f:
            if "features" not in f or "coords" not in f:
                return False
            f_shape = f["features"].shape
            c_shape = f["coords"].shape
            if len(f_shape) != 2 or f_shape[0] == 0 or f_shape[1] != expected_dim:
                return False
            if len(c_shape) != 2 or c_shape[0] != f_shape[0] or c_shape[1] != 2:
                return False
        return True
    except Exception:
        return False


def compute_otsu_tissue_mask(rgb_thumb: np.ndarray) -> np.ndarray:
    """Compute binary tissue mask on a thumbnail using HSV Saturation + Otsu + morphology."""
    hsv = cv2.cvtColor(rgb_thumb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    if sat.max() == sat.min():
        # Uniform image fallback: treat non-white pixels as tissue
        gray = cv2.cvtColor(rgb_thumb, cv2.COLOR_RGB2GRAY)
        return gray < 235

    blur = cv2.GaussianBlur(sat, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = thresh > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    mask = binary_fill_holes(mask)
    return mask


def locate_slide_source(raw_data_dir: Path, slide_id: str, input_mode: str = "auto") -> Tuple[str, Path]:
    """Locate either a pre-tiled patch directory or a raw WSI/image file for a given slide_id."""
    candidate_dir = raw_data_dir / slide_id
    if input_mode in ("auto", "patches") and candidate_dir.is_dir():
        return "patches", candidate_dir

    # Direct filename match if slide_id already includes extension
    direct_file = raw_data_dir / slide_id
    if input_mode in ("auto", "wsi") and direct_file.is_file():
        return "wsi", direct_file

    # Search known extensions
    if input_mode in ("auto", "wsi"):
        for ext in WSI_EXTENSIONS:
            f = raw_data_dir / f"{slide_id}{ext}"
            if f.is_file():
                return "wsi", f
        # Recursive fallback for nested folders (e.g., center subfolders)
        matches = list(raw_data_dir.rglob(f"{slide_id}.*"))
        for m in matches:
            if m.is_file() and m.suffix.lower() in WSI_EXTENSIONS:
                return "wsi", m

    raise FileNotFoundError(
        f"Could not find WSI file or patch folder for slide_id='{slide_id}' under {raw_data_dir}"
    )


def parse_coords_from_filename(path: Path, fallback_idx: int) -> Tuple[int, int]:
    """Extract (x, y) coordinates from common patch naming patterns or return fallback."""
    stem = path.stem
    # SICAPv2 pattern: ..._xini_6803_yini_59786
    m_sicap = re.search(r"xini_(\d+)_yini_(\d+)", stem, flags=re.IGNORECASE)
    if m_sicap:
        return int(m_sicap.group(1)), int(m_sicap.group(2))
    m = re.search(r"x(\d+)[_\-]y(\d+)", stem, flags=re.IGNORECASE)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.search(r"_(\d+)_(\d+)$", stem)
    if m2:
        return int(m2.group(1)), int(m2.group(2))
    return fallback_idx, 0


class PreTiledPatchDataset(Dataset):
    """Dataset for slides already tiled into individual patch image files."""

    def __init__(
        self,
        patch_dir: Path,
        processor,
        patch_size: int = 224,
        max_patches: Optional[int] = None,
    ) -> None:
        files = sorted(
            [p for p in patch_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        if not files:
            raise ValueError(f"No patch images found in directory: {patch_dir}")
        if max_patches is not None and len(files) > max_patches:
            idx = np.linspace(0, len(files) - 1, max_patches, dtype=int)
            files = [files[i] for i in idx]
        self.files = files
        self.coords = [parse_coords_from_filename(p, i) for i, p in enumerate(self.files)]
        self.processor = processor
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        img = Image.open(self.files[idx]).convert("RGB")
        if img.size != (self.patch_size, self.patch_size):
            img = img.resize((self.patch_size, self.patch_size), Image.BICUBIC)
        pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
        x, y = self.coords[idx]
        return pixel_values, np.array([x, y], dtype=np.int32)


class RawWSIPatchDataset(Dataset):
    """Dataset extracting 224x224 non-overlapping tissue patches from a WSI or large image."""

    def __init__(
        self,
        wsi_path: Path,
        processor,
        patch_size: int = 224,
        level: int = 0,
        tissue_threshold: float = 0.15,
        max_patches: Optional[int] = None,
    ) -> None:
        self.wsi_path = wsi_path
        self.processor = processor
        self.patch_size = patch_size
        self.level = level
        self._use_openslide = False
        self._slide = None
        self._img_array: Optional[np.ndarray] = None

        # Open slide via OpenSlide if available and supported, else tifffile / PIL
        if openslide is not None and wsi_path.suffix.lower() in (".svs", ".ndpi", ".mrxs", ".scn", ".bif", ".tif", ".tiff"):
            try:
                self._slide = openslide.OpenSlide(str(wsi_path))
                self._use_openslide = True
            except Exception:
                self._slide = None
                self._use_openslide = False

        if self._use_openslide:
            assert self._slide is not None
            lvl = min(level, self._slide.level_count - 1)
            self.level = lvl
            self.downsample = float(self._slide.level_downsamples[lvl])
            w, h = self._slide.level_dimensions[lvl]
            thumb_w = min(w, 1024)
            thumb_h = max(1, int(round(h * (thumb_w / w))))
            thumb = np.array(self._slide.get_thumbnail((thumb_w, thumb_h)).convert("RGB"))
        else:
            if tifffile is not None and wsi_path.suffix.lower() in (".tif", ".tiff"):
                with tifffile.TiffFile(str(wsi_path)) as tif:
                    n_pages = len(tif.pages)
                    lvl = min(level, max(0, n_pages - 1))
                    self.level = lvl
                    arr = tif.pages[lvl].asarray()
                if arr.ndim == 2:
                    arr = np.stack([arr] * 3, axis=-1)
                elif arr.shape[-1] > 3:
                    arr = arr[..., :3]
                self._img_array = np.asarray(arr, dtype=np.uint8)
            else:
                self._img_array = np.array(Image.open(wsi_path).convert("RGB"))
            h, w, _ = self._img_array.shape
            self.downsample = 1.0
            thumb_w = min(w, 1024)
            thumb_h = max(1, int(round(h * (thumb_w / w))))
            thumb = cv2.resize(self._img_array, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

        tissue_mask = compute_otsu_tissue_mask(thumb)
        scale_x = thumb.shape[1] / float(w)
        scale_y = thumb.shape[0] / float(h)

        # Tile into non-overlapping 224x224 patches and filter background via Otsu mask
        all_candidates: List[Tuple[float, int, int]] = []
        selected_candidates: List[Tuple[float, int, int]] = []

        for y in range(0, h - patch_size + 1, patch_size):
            ty0 = int(y * scale_y)
            ty1 = max(ty0 + 1, min(tissue_mask.shape[0], int((y + patch_size) * scale_y)))
            for x in range(0, w - patch_size + 1, patch_size):
                tx0 = int(x * scale_x)
                tx1 = max(tx0 + 1, min(tissue_mask.shape[1], int((x + patch_size) * scale_x)))
                frac = float(tissue_mask[ty0:ty1, tx0:tx1].mean())
                lvl0_x = int(round(x * self.downsample))
                lvl0_y = int(round(y * self.downsample))
                all_candidates.append((frac, lvl0_x, lvl0_y))
                if frac >= tissue_threshold:
                    selected_candidates.append((frac, lvl0_x, lvl0_y))

        # Safety fallback for very sparse slides or tiny images < 224px
        if not selected_candidates:
            if all_candidates:
                all_candidates.sort(key=lambda t: t[0], reverse=True)
                selected_coords = [(c[1], c[2]) for c in all_candidates[: max(1, min(8, len(all_candidates)))]]
            else:
                selected_coords = [(0, 0)]
        else:
            if max_patches is not None and len(selected_candidates) > max_patches:
                # Prioritize patches with highest tissue fraction, then preserve spatial order
                selected_candidates.sort(key=lambda t: t[0], reverse=True)
                selected_candidates = selected_candidates[:max_patches]
                selected_candidates.sort(key=lambda t: (t[2], t[1]))
            selected_coords = [(c[1], c[2]) for c in selected_candidates]

        self.coords = selected_coords

    def close(self) -> None:
        if self._slide is not None:
            self._slide.close()
            self._slide = None

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int):
        lvl0_x, lvl0_y = self.coords[idx]
        if self._use_openslide:
            assert self._slide is not None
            region = self._slide.read_region(
                (lvl0_x, lvl0_y), self.level, (self.patch_size, self.patch_size)
            ).convert("RGB")
        else:
            assert self._img_array is not None
            h, w, _ = self._img_array.shape
            y1 = min(h, lvl0_y + self.patch_size)
            x1 = min(w, lvl0_x + self.patch_size)
            crop = self._img_array[lvl0_y:y1, lvl0_x:x1]
            region = Image.fromarray(crop).convert("RGB")
            if region.size != (self.patch_size, self.patch_size):
                region = region.resize((self.patch_size, self.patch_size), Image.BICUBIC)

        pixel_values = self.processor(images=region, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixel_values, np.array([lvl0_x, lvl0_y], dtype=np.int32)


def extract_slide_embeddings(
    model: AutoModel,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
    expected_dim: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run frozen Phikon-v2 forward pass and return float16 [CLS] embeddings + int32 coords."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    feats_list: List[np.ndarray] = []
    coords_list: List[np.ndarray] = []
    use_cuda_amp = device.type == "cuda"

    with torch.inference_mode():
        for pixel_values, batch_coords in loader:
            pixel_values = pixel_values.to(device, non_blocking=use_cuda_amp)
            if use_cuda_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = model(pixel_values=pixel_values)
                    cls_emb = outputs.last_hidden_state[:, 0, :]
            else:
                outputs = model(pixel_values=pixel_values)
                cls_emb = outputs.last_hidden_state[:, 0, :]

            cls_np = cls_emb.detach().cpu().to(torch.float16).numpy()
            if not np.isfinite(cls_np).all():
                raise RuntimeError("NaN or Inf encountered in extracted Phikon-v2 embeddings!")
            feats_list.append(cls_np)
            coords_list.append(batch_coords.numpy().astype(np.int32))

    features = np.concatenate(feats_list, axis=0).astype(np.float16)
    coords = np.concatenate(coords_list, axis=0).astype(np.int32)

    assert features.ndim == 2 and features.shape[1] == expected_dim, (
        f"Expected feature shape (N, {expected_dim}), got {features.shape}"
    )
    assert coords.shape == (features.shape[0], 2), (
        f"Expected coords shape ({features.shape[0]}, 2), got {coords.shape}"
    )
    return features, coords


def save_h5_atomic(h5_path: Path, features: np.ndarray, coords: np.ndarray) -> None:
    """Atomically write features (float16) and coords (int32) to HDF5."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = h5_path.with_suffix(".h5.tmp")
    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("features", data=features.astype(np.float16), dtype=np.float16)
        f.create_dataset("coords", data=coords.astype(np.int32), dtype=np.int32)
    os.replace(tmp_path, h5_path)


def select_shard(slide_ids: List[str], shard_idx: int = 0, num_shards: int = 1) -> List[str]:
    """Deterministically slice slide_ids into `num_shards` disjoint partitions."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must be in [0, {num_shards - 1}], got {shard_idx}")
    if num_shards == 1:
        return slide_ids
    return [sid for i, sid in enumerate(slide_ids) if (i % num_shards) == shard_idx]


def unpack_downloaded_slide(tmp_dir: Path, slide_id: str, ext: str = ".tiff") -> Path:
    """Resolve a downloaded Kaggle slide file (handling raw .tiff or .tiff.zip) in tmp_dir."""
    import zipfile

    raw_file = tmp_dir / f"{slide_id}{ext}"
    zip_file = tmp_dir / f"{slide_id}{ext}.zip"
    if zip_file.exists():
        with zipfile.ZipFile(zip_file, "r") as zf:
            zf.extractall(tmp_dir)
        zip_file.unlink(missing_ok=True)
    if raw_file.exists():
        return raw_file
    # Fallback: check nested path if zip preserved subdirectories (e.g. train_images/<id>.tiff)
    matches = list(tmp_dir.rglob(f"{slide_id}{ext}"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Expected {slide_id}{ext} inside {tmp_dir} after download/unzip")


def download_kaggle_slide(
    competition: str,
    slide_id: str,
    tmp_dir: Path,
    remote_prefix: str = "train_images",
    ext: str = ".tiff",
    max_retries: int = 5,
) -> Path:
    """Download a single WSI slide from a Kaggle competition into tmp_dir (handles zip, 429 backoff & retries)."""
    import subprocess

    slide_tmp = tmp_dir / slide_id
    slide_tmp.mkdir(parents=True, exist_ok=True)
    remote_file = f"{remote_prefix}/{slide_id}{ext}" if remote_prefix else f"{slide_id}{ext}"

    last_err = ""
    for attempt in range(1, max_retries + 1):
        proc = subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                competition,
                "-f",
                remote_file,
                "-p",
                str(slide_tmp),
                "--force",
                "-q",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            try:
                return unpack_downloaded_slide(slide_tmp, slide_id, ext=ext)
            except Exception as unpack_err:
                last_err = f"unpack error: {unpack_err}"
        else:
            last_err = (proc.stderr or proc.stdout or "").strip()

        if "403" in last_err or "Forbidden" in last_err:
            raise RuntimeError(
                f"Kaggle 403 Forbidden for '{competition}'. Please accept the competition rules once at "
                f"https://www.kaggle.com/competitions/{competition}/rules then re-run.\nDetails: {last_err}"
            )

        if attempt < max_retries:
            is_rate_limit = ("429" in last_err) or ("Too Many Requests" in last_err)
            wait_sec = (30.0 * attempt) if is_rate_limit else (5.0 * (2 ** (attempt - 1)))
            print(
                f"  [WARN] Kaggle download retry {attempt}/{max_retries} for {slide_id} "
                f"(waiting {wait_sec:.0f}s): {last_err[:160]}",
                flush=True,
            )
            time.sleep(wait_sec)

    raise RuntimeError(f"Failed to download {remote_file} from Kaggle '{competition}' after {max_retries} attempts: {last_err}")


def run_extraction(
    raw_data_dir: Path,
    metadata_csv: Path,
    output_dir: Path,
    model_name: str = "owkin/phikon-v2",
    patch_size: int = 224,
    wsi_level: int = 0,
    tissue_threshold: float = 0.15,
    batch_size: int = 32,
    num_workers: int = 0,
    input_mode: str = "auto",
    max_patches_per_slide: Optional[int] = None,
    limit: Optional[int] = None,
    shard_idx: int = 0,
    num_shards: int = 1,
    kaggle_competition: Optional[str] = None,
    kaggle_prefix: str = "train_images",
    stream_tmp_dir: Optional[Path] = None,
    prefetch_workers: int = 2,
) -> dict:
    """Extract Phikon-v2 features for all (or `--limit N` / sharded / Kaggle-streamed) slides."""
    from concurrent.futures import ThreadPoolExecutor
    import shutil

    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    df = pd.read_csv(metadata_csv)
    if "slide_id" not in df.columns:
        raise ValueError(f"metadata_csv missing 'slide_id' column. Found: {list(df.columns)}")

    slide_ids = df["slide_id"].astype(str).str.strip().drop_duplicates().tolist()
    slide_ids = select_shard(slide_ids, shard_idx=shard_idx, num_shards=num_shards)
    if limit is not None and limit > 0:
        slide_ids = slide_ids[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    pending = [sid for sid in slide_ids if not is_valid_h5(output_dir / f"{sid}.h5")]
    skipped = len(slide_ids) - len(pending)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stream_note = f" | Stream=kaggle:{kaggle_competition}" if kaggle_competition else ""
    print(
        f"[extract_phikonv2] Model={model_name} | Device={device}{stream_note} | "
        f"Shard={shard_idx}/{num_shards} | Total={len(slide_ids)}, Pending={len(pending)}, Skipped(resumed)={skipped}"
    )

    if not pending:
        print("[extract_phikonv2] All requested slides already extracted. Nothing to do.")
        return {"total": len(slide_ids), "extracted": 0, "skipped": skipped, "device": str(device)}

    t_load = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    model.to(device)
    print(f"[extract_phikonv2] Loaded frozen {model_name} in {time.perf_counter() - t_load:.2f}s")

    extracted_count = 0
    patch_counts: List[int] = []
    t_start = time.perf_counter()
    verbose_each = len(pending) <= 50

    def _process_single_slide(sid: str, mode: str, source_path: Path) -> int:
        if mode == "patches":
            ds = PreTiledPatchDataset(
                patch_dir=source_path,
                processor=processor,
                patch_size=patch_size,
                max_patches=max_patches_per_slide,
            )
            workers_for_ds = num_workers
        else:
            ds = RawWSIPatchDataset(
                wsi_path=source_path,
                processor=processor,
                patch_size=patch_size,
                level=wsi_level,
                tissue_threshold=tissue_threshold,
                max_patches=max_patches_per_slide,
            )
            # OpenSlide handles are not fork-safe across DataLoader workers
            workers_for_ds = 0

        try:
            features, coords = extract_slide_embeddings(
                model=model,
                dataset=ds,
                device=device,
                batch_size=batch_size,
                num_workers=workers_for_ds,
                expected_dim=1024,
            )
        finally:
            if hasattr(ds, "close"):
                ds.close()

        out_h5 = output_dir / f"{sid}.h5"
        save_h5_atomic(out_h5, features, coords)
        return int(features.shape[0])

    if kaggle_competition:
        tmp_root = Path(stream_tmp_dir or "/tmp/panda_stream")
        tmp_root.mkdir(parents=True, exist_ok=True)
        max_inflight = max(1, int(prefetch_workers)) + 1
        with ThreadPoolExecutor(max_workers=max(1, int(prefetch_workers))) as pool:
            inflight = {}
            next_idx = 0
            # Seed prefetch window
            while next_idx < len(pending) and len(inflight) < max_inflight:
                s = pending[next_idx]
                inflight[s] = pool.submit(
                    download_kaggle_slide, kaggle_competition, s, tmp_root, kaggle_prefix
                )
                next_idx += 1

            for sid in tqdm(pending, desc="Streaming & Extracting Phikon-v2"):
                fut = inflight.pop(sid)
                # Keep prefetch queue filled while GPU processes current slide
                while next_idx < len(pending) and len(inflight) < max_inflight:
                    s = pending[next_idx]
                    inflight[s] = pool.submit(
                        download_kaggle_slide, kaggle_competition, s, tmp_root, kaggle_prefix
                    )
                    next_idx += 1

                slide_tmp_dir = tmp_root / sid
                try:
                    wsi_path = fut.result()
                    n_patches = _process_single_slide(sid, "wsi", wsi_path)
                finally:
                    # Immediately delete downloaded .tiff so disk stays < 500 MB
                    shutil.rmtree(slide_tmp_dir, ignore_errors=True)

                extracted_count += 1
                patch_counts.append(n_patches)
                if verbose_each or (extracted_count % 25 == 0):
                    rate = (time.perf_counter() - t_start) / extracted_count
                    print(
                        f"  [OK {extracted_count}/{len(pending)}] {sid}: patches={n_patches}, "
                        f"{rate:.2f}s/slide (cleaned temp .tiff)"
                    )
    else:
        for sid in tqdm(pending, desc="Extracting Phikon-v2"):
            mode, source_path = locate_slide_source(raw_data_dir, sid, input_mode=input_mode)
            n_patches = _process_single_slide(sid, mode, source_path)
            extracted_count += 1
            patch_counts.append(n_patches)
            if verbose_each or (extracted_count % 50 == 0):
                rate = (time.perf_counter() - t_start) / extracted_count
                print(
                    f"  [OK {extracted_count}/{len(pending)}] {sid}: patches={n_patches}, "
                    f"{rate:.2f}s/slide"
                )

    elapsed = time.perf_counter() - t_start
    sec_per_slide = elapsed / max(1, extracted_count)
    gpu_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    print(
        f"[extract_phikonv2] Done! extracted={extracted_count}, skipped={skipped}, "
        f"avg_patches={np.mean(patch_counts):.1f}, elapsed={elapsed:.2f}s ({sec_per_slide:.2f}s/slide), "
        f"peak_gpu_mem={gpu_mem_mb:.1f} MB"
    )
    return {
        "total": len(slide_ids),
        "extracted": extracted_count,
        "skipped": skipped,
        "avg_patches": float(np.mean(patch_counts)) if patch_counts else 0.0,
        "elapsed_sec": elapsed,
        "sec_per_slide": sec_per_slide,
        "peak_gpu_mem_mb": gpu_mem_mb,
        "device": str(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen Phikon-v2 [CLS] patch embeddings.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline_phikonv2.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--raw-data-dir", type=str, default=None, help="Override raw data directory.")
    parser.add_argument("--metadata-csv", type=str, default=None, help="Override metadata CSV path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override features output dir.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override inference batch size.")
    parser.add_argument(
        "--max-patches", type=int, default=None, help="Optional cap on patches per slide."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit extraction to first N slides (dry-run testing).",
    )
    parser.add_argument(
        "--shard-idx",
        type=int,
        default=0,
        help="0-based shard index for multi-session/parallel extraction.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of disjoint shards.",
    )
    parser.add_argument(
        "--kaggle-competition",
        type=str,
        default=None,
        help="Stream slides one-by-one from a Kaggle competition (e.g. prostate-cancer-grade-assessment) and delete temp .tiff after extraction.",
    )
    parser.add_argument(
        "--kaggle-prefix",
        type=str,
        default="train_images",
        help="Remote subfolder prefix inside Kaggle competition (default: train_images).",
    )
    parser.add_argument(
        "--stream-tmp-dir",
        type=str,
        default="/tmp/panda_stream",
        help="Temporary directory for streamed slides (cleaned immediately per slide).",
    )
    parser.add_argument(
        "--prefetch-workers",
        type=int,
        default=2,
        help="Number of background download workers when streaming from Kaggle.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    storage_root = Path(cfg["paths"]["storage_root"])
    raw_data_dir = (
        Path(args.raw_data_dir)
        if args.raw_data_dir
        else resolve_path(storage_root, cfg["paths"]["raw_data_dir"])
    )
    metadata_csv = (
        Path(args.metadata_csv)
        if args.metadata_csv
        else resolve_path(storage_root, cfg["paths"]["metadata_csv"])
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else resolve_path(storage_root, cfg["paths"]["features_dir"])
    )

    ext_cfg = cfg["extraction"]
    run_extraction(
        raw_data_dir=raw_data_dir,
        metadata_csv=metadata_csv,
        output_dir=output_dir,
        model_name=ext_cfg.get("model_name", "owkin/phikon-v2"),
        patch_size=int(ext_cfg.get("patch_size", 224)),
        wsi_level=int(ext_cfg.get("wsi_level", 0)),
        tissue_threshold=float(ext_cfg.get("tissue_threshold", 0.15)),
        batch_size=int(args.batch_size or ext_cfg.get("batch_size", 32)),
        num_workers=int(ext_cfg.get("num_workers", 0)),
        input_mode=str(ext_cfg.get("input_mode", "auto")),
        max_patches_per_slide=(
            args.max_patches
            if args.max_patches is not None
            else ext_cfg.get("max_patches_per_slide")
        ),
        limit=args.limit,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        kaggle_competition=args.kaggle_competition,
        kaggle_prefix=args.kaggle_prefix,
        stream_tmp_dir=Path(args.stream_tmp_dir) if args.stream_tmp_dir else None,
        prefetch_workers=args.prefetch_workers,
    )


if __name__ == "__main__":
    main()
