from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class CourtLineConfig:
    """Configuration for pure-matrix near half-court white-line detection."""

    # Relative ROI covering the near half-court (below net, down past right baseline corner)
    roi_y_ratio: tuple[float, float] = (0.58, 0.995)
    roi_x_ratio: tuple[float, float] = (0.04, 0.96)

    # Temporal median background sampling
    background_sample_count: int = 25

    # 1D morphological min-ridge offsets (pixels)
    ridge_dx: int = 12
    ridge_dy: int = 10

    # Pure-NumPy 2-layer Matrix MLP hyperparameters
    hidden_dim: int = 16
    learning_rate: float = 0.25
    epochs: int = 300
    max_pos_samples: int = 15000
    seed: int = 42

    # Prediction & Matrix Hough settings
    prob_threshold: float = 0.72
    hough_theta_step_deg: float = 0.5

    max_horizontal_lines: int = 3
    max_vertical_lines: int = 5
    horizontal_angle_range_deg: tuple[float, float] = (80.0, 100.0)
    vertical_exclude_angle_range_deg: tuple[float, float] = (65.0, 115.0)

    nms_rho_horizontal: int = 28
    nms_theta_horizontal_deg: float = 8.0
    nms_rho_vertical: int = 36
    nms_theta_vertical_deg: float = 6.0

    min_hough_votes_horizontal: int = 120
    min_hough_votes_vertical: int = 80
    inlier_dist_px: float = 6.0

    # BWF standard half-court geometry (meters) for SVD Homography
    # Origin (0, 0) = top-left of near service box (short service line x left doubles sideline)
    court_width_doubles_m: float = 6.10
    court_width_singles_m: float = 5.18
    near_service_to_baseline_m: float = 4.72  # 6.70m half-court - 1.98m short service line
    short_service_from_net_m: float = 1.98
    doubles_back_service_offset_m: float = 0.76

    def resolve_roi_box(self, height: int, width: int) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) clamped to image dimensions."""
        y1 = max(0, min(height - 2, int(round(height * self.roi_y_ratio[0]))))
        y2 = max(y1 + 2, min(height, int(round(height * self.roi_y_ratio[1]))))
        x1 = max(0, min(width - 2, int(round(width * self.roi_x_ratio[0]))))
        x2 = max(x1 + 2, min(width, int(round(width * self.roi_x_ratio[1]))))
        return x1, y1, x2, y2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CourtLineConfig":
        normalized = dict(data)
        for key in (
            "roi_y_ratio",
            "roi_x_ratio",
            "horizontal_angle_range_deg",
            "vertical_exclude_angle_range_deg",
        ):
            if key in normalized and isinstance(normalized[key], list):
                normalized[key] = tuple(float(v) for v in normalized[key])
        return cls(**normalized)
