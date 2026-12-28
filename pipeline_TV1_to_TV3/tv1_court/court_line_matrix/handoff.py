from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .hough_matrix import project_point_homography
from .io_utils import load_image, save_image
from .models import CourtDetectionResult
from .topdown import TopDownReconstruction
from .validator import GeometryValidationReport


@dataclass
class CourtHandoffPackage:
    """
    Standardized TV1 -> TV2/TV3 handoff object loaded from `*_homography.json`.
    Designed for direct drop-in use inside the group's `run_pipeline.py`.
    """

    json_path: Path
    video_name: str
    video_stem: str
    image_width: int
    image_height: int
    fps: float
    status: str
    calibration_source: str
    is_valid: bool
    confidence: float
    background_image_path: Path
    H_img_to_court: np.ndarray | None
    H_court_to_img: np.ndarray | None
    H_img_to_topdown: np.ndarray | None
    H_topdown_to_img: np.ndarray | None
    court_polygon_image_px: list[list[float]]
    raw_data: dict[str, Any]

    def pixel_to_court_m(self, x: float, y: float) -> tuple[float, float] | None:
        if self.H_img_to_court is None:
            return None
        return project_point_homography(self.H_img_to_court, x, y)

    def court_m_to_pixel(self, x_m: float, y_m: float) -> tuple[float, float] | None:
        if self.H_court_to_img is None:
            return None
        return project_point_homography(self.H_court_to_img, x_m, y_m)

    def is_in_near_court(self, x: float, y: float, mode: str = "doubles", margin_m: float = 0.0) -> bool | None:
        pt = self.pixel_to_court_m(x, y)
        if pt is None:
            return None
        xm, ym = pt
        spec = self.raw_data.get("court_spec_bwf_m", {})
        w_d = float(spec.get("width_doubles", 6.10))
        tram = float(spec.get("side_tramline", 0.46))
        h_len = float(spec.get("half_length", 6.70))
        if mode == "singles":
            return (tram - margin_m <= xm <= w_d - tram + margin_m) and (-margin_m <= ym <= h_len + margin_m)
        return (-margin_m <= xm <= w_d + margin_m) and (-margin_m <= ym <= h_len + margin_m)

    def load_background(self) -> np.ndarray:
        """Load the 2-pass clean court background image for TV2/TV3 foreground/shuttlecock tracking."""
        return load_image(self.background_image_path)


def export_court_handoff(
    output_dir: str | Path,
    video_name: str,
    video_stem: str,
    fps: float,
    bg_2pass_bgr: np.ndarray,
    result: CourtDetectionResult,
    recon: TopDownReconstruction | None,
    validation: GeometryValidationReport,
    calibration_source: str = "auto_matrix",
    extra_copy_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """
    Export the standardized TV1 -> TV2/TV3 handoff artifacts:
      1. `<video_stem>_background.jpg`  (2-pass ghost-free court background image)
      2. `<video_stem>_homography.json` (BWF Homography matrices, validation, 20 keypoints, court polygon)
    Optionally copies both into `extra_copy_dir` (e.g., group shared handoff directory).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    bg_filename = f"{video_stem}_background.jpg"
    json_filename = f"{video_stem}_homography.json"
    bg_path = save_image(out / bg_filename, bg_2pass_bgr, quality=95)

    h_img, w_img = bg_2pass_bgr.shape[:2]
    H_i2c = recon.homography_img_to_court if recon is not None else result.homography_img_to_court
    H_c2i = recon.homography_court_to_img if recon is not None else result.homography_court_to_img
    H_i2t = recon.homography_img_to_topdown if recon is not None else None
    H_t2i = recon.homography_topdown_to_img if recon is not None else None

    court_poly_px: list[list[float]] = []
    if recon is not None:
        for pid in ("NET_LD", "NET_RD", "BL_RD", "BL_LD"):
            kp = recon.get_point(pid)
            if kp is not None:
                court_poly_px.append([round(kp.image_px[0], 2), round(kp.image_px[1], 2)])

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "video_name": video_name,
        "video_stem": video_stem,
        "image_size": {"width": int(w_img), "height": int(h_img)},
        "fps": round(float(fps), 4),
        "status": validation.status,
        "is_valid": bool(validation.is_valid),
        "calibration_source": calibration_source,
        "background_image_path": bg_filename,
        "background_method": "2-pass_temporal_median_outlier_rejected",
        "validation": validation.to_dict(),
        "court_spec_bwf_m": {
            "width_doubles": 6.10,
            "width_singles": 5.18,
            "side_tramline": 0.46,
            "half_length": 6.70,
            "short_service_from_net": 1.98,
            "doubles_long_from_net": 5.94,
            "origin": "net_line x left_doubles_sideline (0.00, 0.00)",
        },
        # Primary explicit keys + standard aliases for seamless TV2/TV3 integration
        "H_img_to_court": np.round(H_i2c, 8).tolist() if H_i2c is not None else None,
        "H_court_to_img": np.round(H_c2i, 8).tolist() if H_c2i is not None else None,
        "H_img_to_topdown": np.round(H_i2t, 8).tolist() if H_i2t is not None else None,
        "H_topdown_to_img": np.round(H_t2i, 8).tolist() if H_t2i is not None else None,
        "homography_matrix": np.round(H_i2c, 8).tolist() if H_i2c is not None else None,
        "inv_homography_matrix": np.round(H_c2i, 8).tolist() if H_c2i is not None else None,
        "corners_image_px": result.corners.to_dict() if result.corners is not None else None,
        "court_polygon_image_px": court_poly_px,
        "keypoints_20": [kp.to_dict() for kp in recon.keypoints] if recon is not None else [],
        "lines": [ln.to_dict() for ln in result.lines],
    }

    json_path = out / json_filename
    json_text = json.dumps(payload, indent=2, ensure_ascii=False)
    json_path.write_text(json_text, encoding="utf-8")

    if extra_copy_dir is not None:
        edir = Path(extra_copy_dir)
        edir.mkdir(parents=True, exist_ok=True)
        save_image(edir / bg_filename, bg_2pass_bgr, quality=95)
        (edir / json_filename).write_text(json_text, encoding="utf-8")

    return json_path, bg_path


def load_court_handoff(json_path: str | Path) -> CourtHandoffPackage:
    """Load `*_homography.json` + resolve sibling 2-pass background image for TV2/TV3."""
    jp = Path(json_path)
    if not jp.is_file():
        raise FileNotFoundError(f"Handoff JSON not found: {jp}")
    data = json.loads(jp.read_text(encoding="utf-8"))

    bg_rel = Path(data["background_image_path"])
    bg_path = bg_rel if bg_rel.is_absolute() else (jp.parent / bg_rel)

    def _mat(key: str) -> np.ndarray | None:
        val = data.get(key)
        return np.asarray(val, dtype=np.float64) if val is not None else None

    return CourtHandoffPackage(
        json_path=jp,
        video_name=str(data.get("video_name", "")),
        video_stem=str(data.get("video_stem", jp.stem.replace("_homography", ""))),
        image_width=int(data["image_size"]["width"]),
        image_height=int(data["image_size"]["height"]),
        fps=float(data.get("fps", 30.0)),
        status=str(data.get("status", "unknown")),
        calibration_source=str(data.get("calibration_source", "unknown")),
        is_valid=bool(data.get("is_valid", False)),
        confidence=float(data.get("validation", {}).get("confidence", 0.0)),
        background_image_path=bg_path,
        H_img_to_court=_mat("H_img_to_court"),
        H_court_to_img=_mat("H_court_to_img"),
        H_img_to_topdown=_mat("H_img_to_topdown"),
        H_topdown_to_img=_mat("H_topdown_to_img"),
        court_polygon_image_px=list(data.get("court_polygon_image_px", [])),
        raw_data=data,
    )
