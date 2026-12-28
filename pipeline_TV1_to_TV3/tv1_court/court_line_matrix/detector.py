from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .config import CourtLineConfig
from .features import FEATURE_VERSION, compute_court_interior_mask, extract_feature_matrix
from .hough_matrix import extract_near_court_geometry
from .io_utils import (
    build_2pass_clean_background,
    build_temporal_median_background,
    list_dataset_images,
    load_image,
)
from .mlp_matrix import MatrixMLP
from .models import CourtDetectionResult, TrainingReport


def _stratified_cap(
    X: np.ndarray,
    y: np.ndarray,
    max_total: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep balanced positive/negative samples up to `max_total`."""
    if len(X) <= max_total:
        return X.astype(np.float32, copy=False), y.astype(np.float32, copy=False)
    pos_idx = np.where(y >= 0.5)[0]
    neg_idx = np.where(y < 0.5)[0]
    half = max(1, max_total // 2)
    n_pos = min(len(pos_idx), half)
    n_neg = min(len(neg_idx), max_total - n_pos)
    if n_pos + n_neg < max_total and len(pos_idx) > n_pos:
        n_pos = min(len(pos_idx), max_total - n_neg)
    pick_pos = rng.choice(pos_idx, size=n_pos, replace=False) if n_pos > 0 else np.empty(0, dtype=int)
    pick_neg = rng.choice(neg_idx, size=n_neg, replace=False) if n_neg > 0 else np.empty(0, dtype=int)
    idx = np.concatenate([pick_pos, pick_neg])
    rng.shuffle(idx)
    return X[idx].astype(np.float32), y[idx].astype(np.float32)


class MatrixCourtLineDetector:
    """
    Embeddable matrix-based detector for white court lines on the near half-court.
    Uses NumPy linear algebra and supports single-video, multi-video joint training,
    and incremental training with a compact replay buffer saved inside `.npz`.
    """

    def __init__(self, config: CourtLineConfig | None = None) -> None:
        self.config = config or CourtLineConfig()
        self.mlp = MatrixMLP(in_dim=8, hidden_dim=self.config.hidden_dim, seed=self.config.seed)
        self.background: np.ndarray | None = None
        self.court_interior_mask_roi: np.ndarray | None = None
        self.reference_image_shape: tuple[int, int] | None = None
        self.trained_sources: list[str] = []
        self._replay_X: np.ndarray | None = None
        self._replay_y: np.ndarray | None = None

    def extract_training_samples_from_frames(
        self,
        frames: Sequence[np.ndarray],
        max_pos_samples: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build temporal-median background for one video's frames and auto-sample
        balanced positive (white court line) + negative (floor, borders, players) features.
        Returns (X_samples, y_samples, bg_bgr, interior_mask_roi).
        """
        if not frames:
            raise ValueError("frames must contain at least 1 BGR image")

        bg = build_2pass_clean_background(frames, max_frames=self.config.background_sample_count)
        h_img, w_img = bg.shape[:2]
        x1, y1, x2, y2 = self.config.resolve_roi_box(h_img, w_img)
        bg_roi = bg[y1:y2, x1:x2]
        interior_mask = compute_court_interior_mask(bg_roi)

        feat_bg = extract_feature_matrix(bg_roi, self.config.ridge_dx, self.config.ridge_dy)
        c_min = feat_bg[:, :, 0]
        lum = feat_bg[:, :, 1]
        sat = feat_bg[:, :, 2]
        ridge_cmin = np.maximum(feat_bg[:, :, 4], feat_bg[:, :, 5])
        ridge_lum = feat_bg[:, :, 6]
        ridge_any = np.maximum(ridge_cmin, ridge_lum)

        # Color-agnostic self-labeling directly from THIS court's discovered floor statistics:
        # works on green, blue, wood/parquet, red/clay, purple, and grey floors automatically!
        in_cm = c_min[interior_mask]
        in_lum = lum[interior_mask]
        in_sat = sat[interior_mask]
        floor_cm = float(np.median(in_cm)) if in_cm.size > 0 else 0.35
        floor_lum = float(np.median(in_lum)) if in_lum.size > 0 else 0.55
        floor_sat = float(np.median(in_sat)) if in_sat.size > 0 else 0.40

        cm_thresh = max(0.48, min(0.82, floor_cm + 0.17))
        lum_thresh = max(0.55, min(0.86, floor_lum + 0.13))
        sat_limit = min(0.40, max(0.22, floor_sat + 0.05))

        pos_mask = (
            interior_mask
            & ((c_min > cm_thresh) | (lum > lum_thresh))
            & (sat < sat_limit)
            & (ridge_any > 0.11)
        )
        if int(np.sum(pos_mask)) < 200:
            # Gentle relaxation for low-contrast / dim or light-wood courts
            pos_mask = (
                interior_mask
                & ((c_min > max(0.40, floor_cm + 0.10)) | (lum > max(0.48, floor_lum + 0.08)))
                & (ridge_any > 0.07)
            )
        if int(np.sum(pos_mask)) == 0:
            raise RuntimeError("Could not find white court-line pixels inside ROI during training.")

        neg_bg_mask = (~pos_mask) & (
            (~interior_mask) | (ridge_any < 0.045) | ((c_min < cm_thresh - 0.08) & (lum < lum_thresh - 0.06))
        )

        X_pos_all = feat_bg[pos_mask]
        X_neg_bg_all = feat_bg[neg_bg_mask]

        # Hard negative samples from real moving players across up to 4 frames
        hard_neg_chunks: list[np.ndarray] = []
        if len(frames) >= 2:
            sample_idxs = np.linspace(0, len(frames) - 1, min(4, len(frames)), dtype=int)
            bg_roi_f = bg_roi.astype(np.float32)
            for idx in sample_idxs:
                fr_roi = frames[int(idx)][y1:y2, x1:x2]
                diff = np.abs(fr_roi.astype(np.float32) - bg_roi_f).mean(axis=-1)
                player_mask = (diff > 32.0) & (~pos_mask)
                if int(np.sum(player_mask)) > 50:
                    feat_fr = extract_feature_matrix(
                        fr_roi, self.config.ridge_dx, self.config.ridge_dy
                    )
                    hard_neg_chunks.append(feat_fr[player_mask])

        rng = np.random.default_rng(self.config.seed)
        pos_cap = max_pos_samples if max_pos_samples is not None else self.config.max_pos_samples
        n_pos = min(len(X_pos_all), pos_cap)
        idx_pos = rng.choice(len(X_pos_all), size=n_pos, replace=False)

        n_neg_bg = min(len(X_neg_bg_all), n_pos)
        idx_neg_bg = rng.choice(len(X_neg_bg_all), size=n_neg_bg, replace=False)

        x_parts = [X_pos_all[idx_pos], X_neg_bg_all[idx_neg_bg]]
        n_neg_total = n_neg_bg

        if hard_neg_chunks:
            X_hard = np.vstack(hard_neg_chunks)
            n_hard = min(len(X_hard), max(500, n_pos // 2))
            idx_hard = rng.choice(len(X_hard), size=n_hard, replace=False)
            x_parts.append(X_hard[idx_hard])
            n_neg_total += n_hard

        X_samples = np.vstack(x_parts).astype(np.float32)
        y_samples = np.concatenate(
            [
                np.ones(n_pos, dtype=np.float32),
                np.zeros(n_neg_total, dtype=np.float32),
            ]
        )
        perm = rng.permutation(len(X_samples))
        return X_samples[perm], y_samples[perm], bg, interior_mask

    def _load_sampled_frames(self, image_dir: str | Path) -> list[np.ndarray]:
        paths = list_dataset_images(image_dir)
        if not paths:
            raise ValueError(f"No images found in directory: {image_dir}")
        max_k = self.config.background_sample_count
        if len(paths) > max_k:
            idxs = np.linspace(0, len(paths) - 1, max_k, dtype=int)
            chosen = [paths[int(i)] for i in idxs]
        else:
            chosen = paths
        return [load_image(p) for p in chosen]

    def _update_replay_buffer(
        self,
        X_new: np.ndarray,
        y_new: np.ndarray,
        max_per_source: int = 6000,
        max_total: int = 60000,
    ) -> None:
        rng = np.random.default_rng(self.config.seed + len(self.trained_sources))
        X_add, y_add = _stratified_cap(X_new, y_new, max_total=max_per_source, rng=rng)
        if self._replay_X is None or self._replay_y is None:
            self._replay_X, self._replay_y = X_add, y_add
        else:
            X_cat = np.vstack([self._replay_X, X_add])
            y_cat = np.concatenate([self._replay_y, y_add])
            self._replay_X, self._replay_y = _stratified_cap(X_cat, y_cat, max_total=max_total, rng=rng)

    def fit_from_frames(
        self,
        frames: Sequence[np.ndarray],
        source_name: str = "default",
    ) -> TrainingReport:
        """Train MatrixMLP from scratch on one video's frames."""
        X_train, y_train, bg, interior_mask = self.extract_training_samples_from_frames(frames)
        self.background = bg
        self.reference_image_shape = (bg.shape[0], bg.shape[1])
        self.court_interior_mask_roi = interior_mask

        self.mlp = MatrixMLP(
            in_dim=X_train.shape[1],
            hidden_dim=self.config.hidden_dim,
            seed=self.config.seed,
        )
        metrics = self.mlp.fit(
            X_train,
            y_train,
            learning_rate=self.config.learning_rate,
            epochs=self.config.epochs,
            warm_start=False,
        )

        self.trained_sources = [source_name]
        self._replay_X = None
        self._replay_y = None
        self._update_replay_buffer(X_train, y_train)

        n_pos = int(np.sum(y_train >= 0.5))
        return TrainingReport(
            frames_used=min(len(frames), self.config.background_sample_count),
            num_samples=int(len(X_train)),
            num_positive=n_pos,
            num_negative=int(len(X_train) - n_pos),
            final_loss=metrics["final_loss"],
            train_accuracy=metrics["train_accuracy"],
            epochs=self.config.epochs,
            feature_dim=int(X_train.shape[1]),
            hidden_dim=self.config.hidden_dim,
            sources_trained=list(self.trained_sources),
            is_incremental=False,
        )

    def fit_from_directory(
        self,
        image_dir: str | Path,
        source_name: str | None = None,
    ) -> TrainingReport:
        """Load evenly sampled images from `image_dir` and train from scratch."""
        d = Path(image_dir)
        frames = self._load_sampled_frames(d)
        return self.fit_from_frames(frames, source_name=source_name or d.name)

    def fit_from_directories(self, image_dirs: Sequence[str | Path]) -> TrainingReport:
        """Train a single MatrixMLP jointly across multiple badminton video directories."""
        if not image_dirs:
            raise ValueError("image_dirs must be non-empty")

        x_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        sources: list[str] = []
        total_frames = 0
        per_dir_pos = max(3000, self.config.max_pos_samples // max(1, len(image_dirs)))

        for d_raw in image_dirs:
            d = Path(d_raw)
            frames = self._load_sampled_frames(d)
            X_d, y_d, bg, mask = self.extract_training_samples_from_frames(
                frames, max_pos_samples=per_dir_pos
            )
            x_list.append(X_d)
            y_list.append(y_d)
            sources.append(d.name)
            total_frames += min(len(frames), self.config.background_sample_count)
            self.background = bg
            self.reference_image_shape = (bg.shape[0], bg.shape[1])
            self.court_interior_mask_roi = mask

        X_all = np.vstack(x_list)
        y_all = np.concatenate(y_list)
        rng = np.random.default_rng(self.config.seed)
        perm = rng.permutation(len(X_all))
        X_all, y_all = X_all[perm], y_all[perm]

        self.mlp = MatrixMLP(
            in_dim=X_all.shape[1],
            hidden_dim=self.config.hidden_dim,
            seed=self.config.seed,
        )
        metrics = self.mlp.fit(
            X_all,
            y_all,
            learning_rate=self.config.learning_rate,
            epochs=self.config.epochs,
            warm_start=False,
        )

        self.trained_sources = sources
        self._replay_X = None
        self._replay_y = None
        for X_d, y_d in zip(x_list, y_list):
            self._update_replay_buffer(X_d, y_d)

        n_pos = int(np.sum(y_all >= 0.5))
        return TrainingReport(
            frames_used=total_frames,
            num_samples=int(len(X_all)),
            num_positive=n_pos,
            num_negative=int(len(X_all) - n_pos),
            final_loss=metrics["final_loss"],
            train_accuracy=metrics["train_accuracy"],
            epochs=self.config.epochs,
            feature_dim=int(X_all.shape[1]),
            hidden_dim=self.config.hidden_dim,
            sources_trained=list(self.trained_sources),
            is_incremental=False,
        )

    def continue_training_from_frames(
        self,
        frames: Sequence[np.ndarray],
        source_name: str,
        force: bool = False,
        fine_tune_epochs: int | None = None,
        fine_tune_lr: float | None = None,
    ) -> TrainingReport:
        """
        Incrementally train this existing model on a NEW badminton video without forgetting
        previous arenas: mixes the new video's samples with the stored replay buffer and
        performs exact function-preserving warm-start fine-tuning.
        """
        if not self.mlp.is_fitted:
            return self.fit_from_frames(frames, source_name=source_name)

        if source_name in self.trained_sources and not force:
            return TrainingReport(
                frames_used=0,
                num_samples=0,
                num_positive=0,
                num_negative=0,
                final_loss=0.0,
                train_accuracy=1.0,
                epochs=0,
                feature_dim=self.mlp.in_dim,
                hidden_dim=self.mlp.hidden_dim,
                sources_trained=list(self.trained_sources),
                is_incremental=True,
                skipped_sources=[source_name],
            )

        X_new, y_new, bg, interior_mask = self.extract_training_samples_from_frames(frames)
        self.background = bg
        self.reference_image_shape = (bg.shape[0], bg.shape[1])
        self.court_interior_mask_roi = interior_mask

        # Combine historical replay buffer + new video samples to prevent catastrophic forgetting
        if self._replay_X is not None and self._replay_y is not None and len(self._replay_X) > 0:
            X_comb = np.vstack([self._replay_X, X_new])
            y_comb = np.concatenate([self._replay_y, y_new])
        else:
            X_comb = X_new
            y_comb = y_new

        rng = np.random.default_rng(self.config.seed + len(self.trained_sources) + 1)
        perm = rng.permutation(len(X_comb))
        X_comb, y_comb = X_comb[perm], y_comb[perm]

        epochs = int(fine_tune_epochs) if fine_tune_epochs is not None else max(150, self.config.epochs // 2)
        lr = float(fine_tune_lr) if fine_tune_lr is not None else self.config.learning_rate

        metrics = self.mlp.fit(
            X_comb,
            y_comb,
            learning_rate=lr,
            epochs=epochs,
            warm_start=True,
        )

        if source_name not in self.trained_sources:
            self.trained_sources.append(source_name)
        self._update_replay_buffer(X_new, y_new)

        n_pos = int(np.sum(y_comb >= 0.5))
        return TrainingReport(
            frames_used=min(len(frames), self.config.background_sample_count),
            num_samples=int(len(X_comb)),
            num_positive=n_pos,
            num_negative=int(len(X_comb) - n_pos),
            final_loss=metrics["final_loss"],
            train_accuracy=metrics["train_accuracy"],
            epochs=epochs,
            feature_dim=int(X_comb.shape[1]),
            hidden_dim=self.config.hidden_dim,
            sources_trained=list(self.trained_sources),
            is_incremental=True,
        )

    def continue_training_from_directory(
        self,
        image_dir: str | Path,
        source_name: str | None = None,
        force: bool = False,
        fine_tune_epochs: int | None = None,
    ) -> TrainingReport:
        """Incrementally continue training from one extracted video-frames directory."""
        d = Path(image_dir)
        name = source_name or d.name
        if self.mlp.is_fitted and name in self.trained_sources and not force:
            return TrainingReport(
                frames_used=0,
                num_samples=0,
                num_positive=0,
                num_negative=0,
                final_loss=0.0,
                train_accuracy=1.0,
                epochs=0,
                feature_dim=self.mlp.in_dim,
                hidden_dim=self.mlp.hidden_dim,
                sources_trained=list(self.trained_sources),
                is_incremental=True,
                skipped_sources=[name],
            )
        frames = self._load_sampled_frames(d)
        return self.continue_training_from_frames(
            frames,
            source_name=name,
            force=force,
            fine_tune_epochs=fine_tune_epochs,
        )

    def continue_training_from_root(
        self,
        dataset_root: str | Path,
        force: bool = False,
        fine_tune_epochs: int | None = None,
    ) -> list[tuple[str, TrainingReport]]:
        """
        Scan `dataset_root` (e.g. EXTRACTED_DATA/) for every video subfolder containing images
        and incrementally train on any video not yet recorded in `trained_sources`.
        """
        root = Path(dataset_root)
        if not root.is_dir():
            raise NotADirectoryError(f"Dataset root not found: {root}")

        # If dataset_root directly contains images (not subfolders), train it as a single source
        direct_imgs = list_dataset_images(root)
        if direct_imgs:
            rep = self.continue_training_from_directory(
                root, source_name=root.name, force=force, fine_tune_epochs=fine_tune_epochs
            )
            return [(root.name, rep)]

        reports: list[tuple[str, TrainingReport]] = []
        subdirs = sorted(p for p in root.iterdir() if p.is_dir())
        for sub in subdirs:
            if not list_dataset_images(sub):
                continue
            rep = self.continue_training_from_directory(
                sub, source_name=sub.name, force=force, fine_tune_epochs=fine_tune_epochs
            )
            reports.append((sub.name, rep))
        return reports

    def calibrate_for_video(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        """Compute clean 2-pass background and court interior mask without modifying model weights."""
        bg = build_2pass_clean_background(frames, max_frames=self.config.background_sample_count)
        self.background = bg
        h_img, w_img = bg.shape[:2]
        self.reference_image_shape = (h_img, w_img)
        x1, y1, x2, y2 = self.config.resolve_roi_box(h_img, w_img)
        self.court_interior_mask_roi = compute_court_interior_mask(bg[y1:y2, x1:x2])
        return bg

    def clone(self) -> "MatrixCourtLineDetector":
        """Create an isolated in-memory deep copy so per-video adaptation never mutates the base model."""
        copy_cfg = CourtLineConfig.from_dict(self.config.to_dict())
        dup = MatrixCourtLineDetector(config=copy_cfg)
        if self.mlp.is_fitted:
            dup.mlp.load_state_dict({k: v.copy() for k, v in self.mlp.state_dict().items()})
        dup.trained_sources = list(self.trained_sources)
        if self._replay_X is not None and self._replay_y is not None:
            dup._replay_X = self._replay_X.copy()
            dup._replay_y = self._replay_y.copy()
        if self.court_interior_mask_roi is not None:
            dup.court_interior_mask_roi = self.court_interior_mask_roi.copy()
        dup.reference_image_shape = self.reference_image_shape
        return dup

    def predict_mask(
        self,
        frame_bgr: np.ndarray,
        apply_court_mask: bool = True,
        use_cached_court_mask: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run MatrixMLP inference on the near-court ROI, returning (binary_mask, prob_map)."""
        if not self.mlp.is_fitted:
            raise RuntimeError("Detector is not fitted yet. Call fit_from_directory/frames or load_model.")
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.config.resolve_roi_box(h_img, w_img)
        roi = frame_bgr[y1:y2, x1:x2]
        h_roi, w_roi = roi.shape[:2]

        fmap = extract_feature_matrix(roi, self.config.ridge_dx, self.config.ridge_dy)
        probs = self.mlp.predict_proba(fmap.reshape(-1, fmap.shape[-1])).reshape(h_roi, w_roi)

        if apply_court_mask:
            # For multi-video models, default to dynamic per-frame interior mask so new camera angles work!
            if use_cached_court_mask is None:
                use_cached = len(self.trained_sources) <= 1
            else:
                use_cached = bool(use_cached_court_mask)

            if (
                use_cached
                and self.court_interior_mask_roi is not None
                and self.court_interior_mask_roi.shape == (h_roi, w_roi)
            ):
                probs = probs * self.court_interior_mask_roi.astype(np.float32)
            else:
                local_mask = compute_court_interior_mask(roi)
                probs = probs * local_mask.astype(np.float32)

        mask = probs >= float(self.config.prob_threshold)
        return mask, probs

    def detect(
        self,
        frame_bgr: np.ndarray,
        apply_court_mask: bool = True,
        use_cached_court_mask: bool | None = None,
    ) -> CourtDetectionResult:
        """Detect near half-court white lines, 4 corners, and 3x3 Homography matrix on a single frame."""
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.config.resolve_roi_box(h_img, w_img)

        mask_roi, prob_roi = self.predict_mask(
            frame_bgr,
            apply_court_mask=apply_court_mask,
            use_cached_court_mask=use_cached_court_mask,
        )
        h_lines, v_lines, corners, H_i2c, H_c2i = extract_near_court_geometry(
            mask_roi=mask_roi,
            x_offset=x1,
            y_offset=y1,
            config=self.config,
        )

        return CourtDetectionResult(
            image_shape=(h_img, w_img),
            roi_box=(x1, y1, x2, y2),
            lines=h_lines + v_lines,
            horizontal_lines=h_lines,
            vertical_lines=v_lines,
            corners=corners,
            homography_img_to_court=H_i2c,
            homography_court_to_img=H_c2i,
            line_mask_roi=mask_roi,
            prob_map_roi=prob_roi,
            court_width_doubles_m=self.config.court_width_doubles_m,
            court_width_singles_m=self.config.court_width_singles_m,
            near_service_to_baseline_m=self.config.near_service_to_baseline_m,
            short_service_from_net_m=self.config.short_service_from_net_m,
        )

    def detect_background(self) -> CourtDetectionResult:
        """Run detection directly on the clean temporal-median background court."""
        if self.background is None:
            raise RuntimeError("No background available. Call fit_from_directory/frames first.")
        return self.detect(self.background, apply_court_mask=True, use_cached_court_mask=True)

    def save_model(self, path: str | Path) -> Path:
        """Persist trained matrix weights, replay buffer, trained source list, and config in one .npz."""
        if not self.mlp.is_fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        extra: dict[str, np.ndarray] = {
            "feature_version": np.array(FEATURE_VERSION, dtype=np.int32),
            "config_json": np.array(json.dumps(self.config.to_dict()), dtype=np.str_),
            "trained_sources_json": np.array(json.dumps(self.trained_sources), dtype=np.str_),
        }
        if self._replay_X is not None and self._replay_y is not None:
            extra["replay_X"] = self._replay_X.astype(np.float32)
            extra["replay_y"] = self._replay_y.astype(np.float32)
        if self.court_interior_mask_roi is not None:
            extra["court_interior_mask_roi"] = self.court_interior_mask_roi.astype(np.uint8)
        if self.reference_image_shape is not None:
            extra["reference_image_shape"] = np.array(self.reference_image_shape, dtype=np.int32)
        return self.mlp.save_npz(path, extra=extra)

    @classmethod
    def load_model(cls, path: str | Path) -> "MatrixCourtLineDetector":
        """Load trained pure-NumPy matrix weights (and replay buffer if present) from .npz."""
        mlp, extra = MatrixMLP.load_npz(path)
        ckpt_ver = int(extra["feature_version"].item()) if "feature_version" in extra else 1
        config_dict = json.loads(str(extra["config_json"].item())) if "config_json" in extra else {}
        cfg = CourtLineConfig.from_dict(config_dict)
        det = cls(config=cfg)
        if ckpt_ver != FEATURE_VERSION:
            # Old feature schema detected -> return unfitted detector so auto-training cleanly upgrades it
            return det
        det.mlp = mlp
        if "trained_sources_json" in extra:
            det.trained_sources = list(json.loads(str(extra["trained_sources_json"].item())))
        if "replay_X" in extra and "replay_y" in extra:
            det._replay_X = extra["replay_X"].astype(np.float32)
            det._replay_y = extra["replay_y"].astype(np.float32)
        if "court_interior_mask_roi" in extra:
            det.court_interior_mask_roi = extra["court_interior_mask_roi"].astype(bool)
        if "reference_image_shape" in extra:
            sh = extra["reference_image_shape"]
            det.reference_image_shape = (int(sh[0]), int(sh[1]))
        return det

    @staticmethod
    def draw_overlay(
        frame_bgr: np.ndarray,
        result: CourtDetectionResult,
        show_labels: bool = True,
    ) -> np.ndarray:
        """Draw detected near-court white lines and 4 solved corners on a copy of frame_bgr."""
        vis = frame_bgr.copy()
        x1, y1, x2, y2 = result.roi_box
        cv2.rectangle(vis, (x1, y1), (x2, y2), (180, 180, 180), 1, cv2.LINE_AA)

        h_color = (0, 235, 255)
        v_color = (255, 80, 255)
        c_color = (0, 255, 120)

        for ln in result.lines:
            p1 = (int(round(ln.endpoints[0][0])), int(round(ln.endpoints[0][1])))
            p2 = (int(round(ln.endpoints[1][0])), int(round(ln.endpoints[1][1])))
            if ln.orientation == "horizontal":
                color = h_color
            elif ln.name == "center_line":
                color = c_color
            else:
                color = v_color
            cv2.line(vis, p1, p2, color, 3, cv2.LINE_AA)

            if show_labels:
                if ln.orientation == "horizontal":
                    t_pos = 0.50
                    dx_off, dy_off = -95, -10
                elif "doubles" in ln.name:
                    t_pos = 0.34
                    dx_off = -195 if "left" in ln.name else 12
                    dy_off = -6
                elif "singles" in ln.name:
                    t_pos = 0.68
                    dx_off = 12 if "left" in ln.name else -215
                    dy_off = -6
                else:
                    t_pos = 0.50
                    dx_off, dy_off = 10, -6

                lx = int(round(p1[0] + t_pos * (p2[0] - p1[0]))) + dx_off
                ly = int(round(p1[1] + t_pos * (p2[1] - p1[1]))) + dy_off
                lx = max(10, min(vis.shape[1] - 240, lx))
                ly = max(24, min(vis.shape[0] - 12, ly))
                label = f"{ln.name} ({ln.theta_deg:.1f}d)"
                cv2.putText(
                    vis,
                    label,
                    (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (15, 15, 15),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    vis,
                    label,
                    (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        if result.corners is not None:
            for cname, pt in (
                ("TL", result.corners.top_left),
                ("TR", result.corners.top_right),
                ("BR", result.corners.bottom_right),
                ("BL", result.corners.bottom_left),
            ):
                px, py = int(round(pt[0])), int(round(pt[1]))
                cv2.circle(vis, (px, py), 8, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, (px, py), 10, (255, 255, 255), 2, cv2.LINE_AA)
                if show_labels:
                    cv2.putText(
                        vis,
                        cname,
                        (px + 10, max(20, py - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
        return vis


def train_court_model(
    image_dir: str | Path,
    save_path: str | Path | None = None,
    config: CourtLineConfig | None = None,
) -> tuple[MatrixCourtLineDetector, TrainingReport]:
    """Convenience API: train a pure-matrix near-court line model from extracted frames."""
    detector = MatrixCourtLineDetector(config=config)
    report = detector.fit_from_directory(image_dir)
    if save_path is not None:
        detector.save_model(save_path)
    return detector, report


def continue_train_court_model(
    model_path: str | Path,
    dataset_path: str | Path,
    save_path: str | Path | None = None,
    force: bool = False,
    fine_tune_epochs: int | None = None,
    config: CourtLineConfig | None = None,
) -> tuple[MatrixCourtLineDetector, list[tuple[str, TrainingReport]]]:
    """
    Convenience API: load an existing `.npz` model (or create a new one if missing),
    continue training on a new video folder or root directory of multiple videos,
    and persist the updated weights + replay buffer.
    """
    mpath = Path(model_path)
    if mpath.is_file():
        detector = MatrixCourtLineDetector.load_model(mpath)
        if config is not None:
            detector.config = config
    else:
        detector = MatrixCourtLineDetector(config=config)

    reports = detector.continue_training_from_root(
        dataset_path,
        force=force,
        fine_tune_epochs=fine_tune_epochs,
    )
    out_path = Path(save_path) if save_path is not None else mpath
    if detector.mlp.is_fitted:
        detector.save_model(out_path)
    return detector, reports


def detect_near_court_lines(
    frame_or_path: np.ndarray | str | Path,
    model_or_path: MatrixCourtLineDetector | str | Path,
) -> CourtDetectionResult:
    """Convenience API: run near-court white-line detection on an image array or file path."""
    detector = (
        model_or_path
        if isinstance(model_or_path, MatrixCourtLineDetector)
        else MatrixCourtLineDetector.load_model(model_or_path)
    )
    frame = frame_or_path if isinstance(frame_or_path, np.ndarray) else load_image(frame_or_path)
    return detector.detect(frame)
