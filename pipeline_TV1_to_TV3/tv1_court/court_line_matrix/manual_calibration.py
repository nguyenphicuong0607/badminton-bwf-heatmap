from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from .config import CourtLineConfig
from .hough_matrix import compute_homography_svd, project_point_homography
from .models import CourtCorners, CourtDetectionResult, DetectedLine
from .topdown import (
    BWFHalfCourtSpec,
    TopDownReconstruction,
    reconstruct_standard_half_court,
    render_camera_reprojection,
)

_CORNER_PROMPTS = [
    ("1/4: TL", "Click giao VACH GIAO CAU NGAN x BIEN DOI TRAI (0.00m, 1.98m)"),
    ("2/4: TR", "Click giao VACH GIAO CAU NGAN x BIEN DOI PHAI (6.10m, 1.98m)"),
    ("3/4: BR", "Click giao BIEN NGANG CUOI SAN x BIEN DOI PHAI (6.10m, 6.70m)"),
    ("4/4: BL", "Click giao BIEN NGANG CUOI SAN x BIEN DOI TRAI (0.00m, 6.70m)"),
]


def _line_from_two_points(
    name: str,
    orientation: str,
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> DetectedLine:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = max(1e-9, math.hypot(dx, dy))
    # Normal vector perpendicular to segment
    a = -dy / length
    b = dx / length
    c = -(a * p1[0] + b * p1[1])
    theta = math.atan2(b, a) % math.pi
    if math.cos(theta) * a + math.sin(theta) * b < 0.0:
        a, b, c = -a, -b, -c
    rho = -c
    return DetectedLine(
        name=name,
        orientation="horizontal" if orientation == "horizontal" else "vertical",
        rho=rho,
        theta_rad=theta,
        theta_deg=math.degrees(theta),
        a=a,
        b=b,
        c=c,
        votes=0,
        inlier_count=2,
        endpoints=(p1, p2),
    )


def build_calibration_from_4points(
    corners_tl_tr_br_bl: Sequence[tuple[float, float]],
    image_shape: tuple[int, int],
    config: CourtLineConfig | None = None,
    pixels_per_meter: float = 80.0,
    padding_px: int = 95,
) -> tuple[CourtDetectionResult, TopDownReconstruction]:
    """
    Construct a complete CourtDetectionResult + 20-keypoint BWF TopDownReconstruction
    directly from 4 manually clicked (or supplied) outer court corners [TL, TR, BR, BL]:
      TL = short_service_line x left_doubles_sideline  (0.00, 1.98m)
      TR = short_service_line x right_doubles_sideline (6.10, 1.98m)
      BR = baseline x right_doubles_sideline           (6.10, 6.70m)
      BL = baseline x left_doubles_sideline            (0.00, 6.70m)
    """
    if len(corners_tl_tr_br_bl) != 4:
        raise ValueError(f"Expected exactly 4 corners [TL, TR, BR, BL], got {len(corners_tl_tr_br_bl)}")

    cfg = config or CourtLineConfig()
    spec = BWFHalfCourtSpec(
        width_doubles_m=cfg.court_width_doubles_m,
        width_singles_m=cfg.court_width_singles_m,
        side_tramline_m=round(0.5 * (cfg.court_width_doubles_m - cfg.court_width_singles_m), 4),
        half_length_m=round(cfg.short_service_from_net_m + cfg.near_service_to_baseline_m, 4),
        short_service_from_net_m=cfg.short_service_from_net_m,
        doubles_back_service_offset_m=cfg.doubles_back_service_offset_m,
    )

    pts = [(float(p[0]), float(p[1])) for p in corners_tl_tr_br_bl]
    corners = CourtCorners(top_left=pts[0], top_right=pts[1], bottom_right=pts[2], bottom_left=pts[3])

    dst_m = np.array(
        [
            [0.0, spec.short_service_from_net_m],
            [spec.width_doubles_m, spec.short_service_from_net_m],
            [spec.width_doubles_m, spec.half_length_m],
            [0.0, spec.half_length_m],
        ],
        dtype=np.float64,
    )
    H_i2c = compute_homography_svd(corners.as_array(), dst_m)
    H_c2i = np.linalg.inv(H_i2c)
    if abs(H_c2i[2, 2]) > 1e-12:
        H_c2i = H_c2i / H_c2i[2, 2]

    def _proj(xm: float, ym: float) -> tuple[float, float]:
        return project_point_homography(H_c2i, xm, ym)

    # Synthesize all 8 standard near-court white lines from exact BWF projection
    h_lines = [
        _line_from_two_points("short_service_line", "horizontal", _proj(0.0, spec.short_service_from_net_m), _proj(spec.width_doubles_m, spec.short_service_from_net_m)),
        _line_from_two_points("doubles_long_service_line", "horizontal", _proj(0.0, spec.doubles_long_from_net_m), _proj(spec.width_doubles_m, spec.doubles_long_from_net_m)),
        _line_from_two_points("baseline", "horizontal", _proj(0.0, spec.half_length_m), _proj(spec.width_doubles_m, spec.half_length_m)),
    ]
    v_lines = [
        _line_from_two_points("left_doubles_sideline", "vertical", _proj(0.0, 0.0), _proj(0.0, spec.half_length_m)),
        _line_from_two_points("left_singles_sideline", "vertical", _proj(spec.side_tramline_m, 0.0), _proj(spec.side_tramline_m, spec.half_length_m)),
        _line_from_two_points("center_line", "vertical", _proj(spec.center_x_m, spec.short_service_from_net_m), _proj(spec.center_x_m, spec.half_length_m)),
        _line_from_two_points("right_singles_sideline", "vertical", _proj(spec.right_singles_x_m, 0.0), _proj(spec.right_singles_x_m, spec.half_length_m)),
        _line_from_two_points("right_doubles_sideline", "vertical", _proj(spec.width_doubles_m, 0.0), _proj(spec.width_doubles_m, spec.half_length_m)),
    ]

    h_img, w_img = int(image_shape[0]), int(image_shape[1])
    result = CourtDetectionResult(
        image_shape=(h_img, w_img),
        roi_box=cfg.resolve_roi_box(h_img, w_img),
        lines=h_lines + v_lines,
        horizontal_lines=h_lines,
        vertical_lines=v_lines,
        corners=corners,
        homography_img_to_court=H_i2c,
        homography_court_to_img=H_c2i,
        court_width_doubles_m=cfg.court_width_doubles_m,
        court_width_singles_m=cfg.court_width_singles_m,
        near_service_to_baseline_m=cfg.near_service_to_baseline_m,
        short_service_from_net_m=cfg.short_service_from_net_m,
    )
    recon = reconstruct_standard_half_court(
        result, spec=spec, pixels_per_meter=pixels_per_meter, padding_px=padding_px
    )
    return result, recon


def interactive_manual_4point_calibration(
    bg_frame_bgr: np.ndarray,
    config: CourtLineConfig | None = None,
    pixels_per_meter: float = 80.0,
    padding_px: int = 95,
    window_title: str = "Manual Calibration Fallback - Click 4 Court Corners",
) -> tuple[CourtDetectionResult, TopDownReconstruction] | None:
    """
    Interactive fallback UI when automatic court detection fails BWF geometric validation.
    User clicks 4 corners [TL, TR, BR, BL], sees live 20-point BWF wireframe overlay, and presses ENTER.
    Hotkeys: Left-Click add corner | [Z] Undo | [R] Reset | [ENTER/SPACE] Confirm | [ESC/Q] Cancel.
    """
    h_img, w_img = bg_frame_bgr.shape[:2]
    max_w = 1280
    disp_scale = min(1.0, max_w / float(w_img))
    dw = int(round(w_img * disp_scale))
    dh = int(round(h_img * disp_scale))

    clicked: list[tuple[float, float]] = []

    def _on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append((x / disp_scale, y / disp_scale))

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, dw, dh)
    cv2.setMouseCallback(window_title, _on_mouse)

    try:
        while True:
            preview = bg_frame_bgr.copy()
            current_pair = None
            if len(clicked) == 4:
                try:
                    current_pair = build_calibration_from_4points(
                        clicked,
                        (h_img, w_img),
                        config=config,
                        pixels_per_meter=pixels_per_meter,
                        padding_px=padding_px,
                    )
                    preview = render_camera_reprojection(preview, current_pair[1])
                except Exception:
                    current_pair = None

            # Draw clicked corner markers
            for idx, (px, py) in enumerate(clicked):
                ip = (int(round(px)), int(round(py)))
                cv2.circle(preview, ip, 10, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(preview, ip, 13, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(
                    preview,
                    _CORNER_PROMPTS[idx][0],
                    (ip[0] + 14, max(26, ip[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            disp = cv2.resize(preview, (dw, dh), interpolation=cv2.INTER_AREA)
            banner = np.full((46, dw, 3), (24, 28, 34), dtype=np.uint8)
            if len(clicked) < 4:
                step_tag, msg = _CORNER_PROMPTS[len(clicked)]
                text = f"[{step_tag}] {msg}   |   [Z] Undo  [R] Reset  [ESC] Cancel"
                col = (0, 235, 255)
            else:
                text = "[OK] Kiem tra 20 diem BWF tren san -> Bam [ENTER] Xac nhan  |  [Z] Undo  [R] Reset"
                col = (80, 255, 140)
            cv2.putText(banner, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 1, cv2.LINE_AA)
            cv2.imshow(window_title, np.vstack([banner, disp]))

            key = cv2.waitKey(25) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return None
            if key in (ord("z"), ord("Z")) and clicked:
                clicked.pop()
            elif key in (ord("r"), ord("R")):
                clicked.clear()
            elif key in (13, 10, ord(" ")) and len(clicked) == 4 and current_pair is not None:
                return current_pair
            if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyWindow(window_title)
