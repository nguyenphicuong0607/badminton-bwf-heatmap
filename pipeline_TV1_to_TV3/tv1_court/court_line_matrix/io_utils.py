from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_image(path: str | Path) -> np.ndarray:
    """Unicode-safe image loader for Windows paths."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    buf = np.frombuffer(p.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {p}")
    return img


def save_image(path: str | Path, image: np.ndarray, quality: int = 95) -> Path:
    """Unicode-safe image saver for Windows paths."""
    p = Path(path)
    ext = p.suffix.lower() or ".jpg"
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif ext == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)]
    elif ext == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encoded.tobytes())
    return p


def list_dataset_images(image_dir: str | Path) -> list[Path]:
    """List extracted dataset images sorted by name, skipping contact sheets."""
    d = Path(image_dir)
    if not d.is_dir():
        raise NotADirectoryError(f"Image directory not found: {d}")
    return sorted(
        p
        for p in d.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.name.startswith("contact_sheet_")
    )


def build_temporal_median_background(
    images: Sequence[np.ndarray],
    max_frames: int = 25,
) -> np.ndarray:
    """
    Stack up to `max_frames` evenly spaced images into a 4D tensor (K, H, W, 3)
    and compute pixel-wise median along axis 0 to erase moving players.
    """
    if not images:
        raise ValueError("images must be non-empty")
    n = len(images)
    if n <= max_frames:
        picked = list(images)
    else:
        idxs = np.linspace(0, n - 1, max_frames, dtype=int)
        picked = [images[int(i)] for i in idxs]

    ref_shape = picked[0].shape
    for img in picked[1:]:
        if img.shape != ref_shape:
            raise ValueError(f"All frames must have identical shape; got {img.shape} vs {ref_shape}")

    tensor = np.stack(picked, axis=0)  # (K, H, W, 3)
    return np.median(tensor, axis=0).astype(np.uint8)


def build_2pass_clean_background(
    images: Sequence[np.ndarray],
    max_frames: int = 25,
    outlier_diff_thresh: float = 24.0,
) -> np.ndarray:
    """
    2-Pass Pure-NumPy Background Reconstruction (eliminates faint player ghosting for TV2/TV3):
      - Pass 1: Temporal median across K sampled frames -> initial background B1.
      - Pass 2: Reject player/foreground outlier pixels (|F_k - B1| > thresh) per frame and
                recompute the pixel-wise clean average/median over background-consistent frames only,
                falling back to B1 wherever all frames were occluded.
    """
    if not images:
        raise ValueError("images must be non-empty")
    n = len(images)
    if n <= max_frames:
        picked = list(images)
    else:
        idxs = np.linspace(0, n - 1, max_frames, dtype=int)
        picked = [images[int(i)] for i in idxs]

    ref_shape = picked[0].shape
    for img in picked[1:]:
        if img.shape != ref_shape:
            raise ValueError(f"All frames must have identical shape; got {img.shape} vs {ref_shape}")

    tensor = np.stack(picked, axis=0)  # (K, H, W, 3) uint8
    bg_pass1 = np.median(tensor, axis=0).astype(np.float32)  # (H, W, 3)

    if len(picked) < 4:
        return bg_pass1.astype(np.uint8)

    # Pass 2: accumulate only frames consistent with Pass 1 background (removes lingering player ghosts!)
    h, w, _ = ref_shape
    accum = np.zeros((h, w, 3), dtype=np.float32)
    counts = np.zeros((h, w, 1), dtype=np.float32)

    for k in range(len(picked)):
        fr = tensor[k].astype(np.float32)
        mean_diff = np.abs(fr - bg_pass1).mean(axis=-1)
        is_clean = mean_diff <= float(outlier_diff_thresh)
        m3 = is_clean[:, :, None]
        accum += np.where(m3, fr, 0.0)
        counts += m3.astype(np.float32)

    has_clean = counts >= 2.0
    bg_pass2 = np.where(has_clean, accum / np.maximum(counts, 1.0), bg_pass1)
    return np.clip(np.rint(bg_pass2), 0, 255).astype(np.uint8)
