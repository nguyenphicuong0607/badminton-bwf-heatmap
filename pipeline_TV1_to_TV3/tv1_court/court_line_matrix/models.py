from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

CourtMode = Literal["doubles", "singles"]


@dataclass
class DetectedLine:
    """Straight line represented in normalized normal form a*x + b*y + c = 0 (full image coords)."""

    name: str
    orientation: Literal["horizontal", "vertical"]
    rho: float
    theta_rad: float
    theta_deg: float
    a: float
    b: float
    c: float
    votes: int
    inlier_count: int
    endpoints: tuple[tuple[float, float], tuple[float, float]]

    def distance_to_point(self, x: float, y: float) -> float:
        return abs(self.a * x + self.b * y + self.c)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "orientation": self.orientation,
            "rho": round(float(self.rho), 3),
            "theta_deg": round(float(self.theta_deg), 3),
            "equation": {
                "a": round(float(self.a), 6),
                "b": round(float(self.b), 6),
                "c": round(float(self.c), 3),
            },
            "votes": int(self.votes),
            "inlier_count": int(self.inlier_count),
            "endpoints": [
                [round(float(self.endpoints[0][0]), 2), round(float(self.endpoints[0][1]), 2)],
                [round(float(self.endpoints[1][0]), 2), round(float(self.endpoints[1][1]), 2)],
            ],
        }


@dataclass
class CourtCorners:
    """Four corner intersections of the near service-to-baseline rectangle (full image coords)."""

    top_left: tuple[float, float]
    top_right: tuple[float, float]
    bottom_right: tuple[float, float]
    bottom_left: tuple[float, float]

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.top_left, self.top_right, self.bottom_right, self.bottom_left],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "top_left": [round(float(self.top_left[0]), 2), round(float(self.top_left[1]), 2)],
            "top_right": [round(float(self.top_right[0]), 2), round(float(self.top_right[1]), 2)],
            "bottom_right": [
                round(float(self.bottom_right[0]), 2),
                round(float(self.bottom_right[1]), 2),
            ],
            "bottom_left": [
                round(float(self.bottom_left[0]), 2),
                round(float(self.bottom_left[1]), 2),
            ],
        }


@dataclass
class TrainingReport:
    frames_used: int
    num_samples: int
    num_positive: int
    num_negative: int
    final_loss: float
    train_accuracy: float
    epochs: int
    feature_dim: int
    hidden_dim: int
    sources_trained: list[str] | None = None
    is_incremental: bool = False
    skipped_sources: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames_used": self.frames_used,
            "num_samples": self.num_samples,
            "num_positive": self.num_positive,
            "num_negative": self.num_negative,
            "final_loss": round(float(self.final_loss), 6),
            "train_accuracy": round(float(self.train_accuracy), 6),
            "epochs": self.epochs,
            "feature_dim": self.feature_dim,
            "hidden_dim": self.hidden_dim,
            "sources_trained": list(self.sources_trained) if self.sources_trained else [],
            "is_incremental": bool(self.is_incremental),
            "skipped_sources": list(self.skipped_sources) if self.skipped_sources else [],
        }


@dataclass
class CourtDetectionResult:
    """Complete output returned by MatrixCourtLineDetector.detect()."""

    image_shape: tuple[int, int]  # (H, W)
    roi_box: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    lines: list[DetectedLine]
    horizontal_lines: list[DetectedLine]
    vertical_lines: list[DetectedLine]
    corners: CourtCorners | None = None
    homography_img_to_court: np.ndarray | None = None  # 3x3
    homography_court_to_img: np.ndarray | None = None  # 3x3
    line_mask_roi: np.ndarray | None = None
    prob_map_roi: np.ndarray | None = None
    court_width_doubles_m: float = 6.10
    court_width_singles_m: float = 5.18
    near_service_to_baseline_m: float = 4.72
    short_service_from_net_m: float = 1.98

    def get_line(self, name: str) -> DetectedLine | None:
        for line in self.lines:
            if line.name == name:
                return line
        return None

    def pixel_to_court_meters(self, x: float, y: float) -> tuple[float, float] | None:
        """
        Map image pixel (x, y) -> official BWF near half-court coordinates (X_m, Y_m) in meters.
        Origin (0.00, 0.00) = Net line x Left Doubles Sideline.
        X_m in [0.00, 6.10] left -> right; Y_m in [0.00, 6.70] net -> baseline
        (short_service_line = 1.98m, doubles_long_service_line = 5.94m, baseline = 6.70m).
        """
        if self.homography_img_to_court is None:
            return None
        vec = self.homography_img_to_court @ np.array([float(x), float(y), 1.0], dtype=np.float64)
        if abs(vec[2]) < 1e-9:
            return None
        return float(vec[0] / vec[2]), float(vec[1] / vec[2])

    def court_meters_to_pixel(self, x_m: float, y_m: float) -> tuple[float, float] | None:
        """Map official BWF near half-court coordinates (X_m, Y_m) in meters -> image pixel (x, y)."""
        if self.homography_court_to_img is None:
            return None
        vec = self.homography_court_to_img @ np.array([float(x_m), float(y_m), 1.0], dtype=np.float64)
        if abs(vec[2]) < 1e-9:
            return None
        return float(vec[0] / vec[2]), float(vec[1] / vec[2])

    def is_in_near_court(
        self,
        x: float,
        y: float,
        mode: CourtMode = "doubles",
        include_front_service_zone: bool = True,
        margin_m: float = 0.0,
    ) -> bool | None:
        """Check whether an image pixel (e.g., shuttlecock landing / foot) is inside the near half-court."""
        pt_m = self.pixel_to_court_meters(x, y)
        if pt_m is None:
            return None
        xm, ym = pt_m
        if mode == "singles":
            side_inset = 0.5 * (self.court_width_doubles_m - self.court_width_singles_m)
            x_min = side_inset - margin_m
            x_max = (self.court_width_doubles_m - side_inset) + margin_m
        else:
            x_min = -margin_m
            x_max = self.court_width_doubles_m + margin_m

        half_len = self.short_service_from_net_m + self.near_service_to_baseline_m
        y_min = (0.0 if include_front_service_zone else self.short_service_from_net_m) - margin_m
        y_max = half_len + margin_m
        return bool((x_min <= xm <= x_max) and (y_min <= ym <= y_max))

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_shape": {"height": int(self.image_shape[0]), "width": int(self.image_shape[1])},
            "roi_box": {
                "x1": int(self.roi_box[0]),
                "y1": int(self.roi_box[1]),
                "x2": int(self.roi_box[2]),
                "y2": int(self.roi_box[3]),
            },
            "num_lines": len(self.lines),
            "horizontal_count": len(self.horizontal_lines),
            "vertical_count": len(self.vertical_lines),
            "lines": [line.to_dict() for line in self.lines],
            "corners": self.corners.to_dict() if self.corners is not None else None,
            "homography_img_to_court": (
                np.round(self.homography_img_to_court, 8).tolist()
                if self.homography_img_to_court is not None
                else None
            ),
            "homography_court_to_img": (
                np.round(self.homography_court_to_img, 8).tolist()
                if self.homography_court_to_img is not None
                else None
            ),
        }
