from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .hough_matrix import compute_homography_svd, intersect_lines, project_point_homography
from .models import CourtDetectionResult, DetectedLine
from .topdown import BWFHalfCourtSpec, TopDownReconstruction


@dataclass
class GeometryValidationReport:
    """Self-verification report checking whether detected court geometry satisfies BWF invariants."""

    is_valid: bool
    status: str  # "ok" | "needs_manual_calibration"
    confidence: float
    mean_reprojection_error_px: float
    max_reprojection_error_px: float
    correspondence_count: int
    checks: dict[str, bool] = field(default_factory=dict)
    bwf_errors_m: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": bool(self.is_valid),
            "status": self.status,
            "confidence": round(float(self.confidence), 4),
            "correspondence_count": int(self.correspondence_count),
            "mean_reprojection_error_px": round(float(self.mean_reprojection_error_px), 3),
            "max_reprojection_error_px": round(float(self.max_reprojection_error_px), 3),
            "bwf_errors_m": {k: round(float(v), 4) for k, v in self.bwf_errors_m.items()},
            "checks": dict(self.checks),
            "reasons": list(self.reasons),
        }


def _signed_quad_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def validate_bwf_geometry(
    result: CourtDetectionResult,
    recon: TopDownReconstruction | None,
    max_mean_reproj_px: float = 6.0,
    max_single_reproj_px: float = 15.0,
    max_depth_err_m: float = 0.40,
    max_width_err_m: float = 0.35,
) -> GeometryValidationReport:
    """
    Strict pure-NumPy BWF geometric self-check.
    Catches misaligned lines, inverted/twisted quads, bad Homography H, and multi-meter drift
    so the pipeline NEVER silently reports OK on a broken court calibration.
    """
    h_img, w_img = result.image_shape
    checks: dict[str, bool] = {}
    bwf_errors_m: dict[str, float] = {}
    reasons: list[str] = []

    # 1. Basic completeness
    has_lines = len(result.horizontal_lines) >= 2 and len(result.vertical_lines) >= 2
    checks["min_lines_detected"] = has_lines
    if not has_lines:
        reasons.append(
            f"Insufficient court lines (H={len(result.horizontal_lines)}, V={len(result.vertical_lines)})"
        )

    has_corners = result.corners is not None and recon is not None
    checks["corners_and_homography"] = has_corners
    if not has_corners:
        reasons.append("Could not solve 4 outer corners or 3x3 Homography matrix")
        return GeometryValidationReport(
            is_valid=False,
            status="needs_manual_calibration",
            confidence=0.0,
            mean_reprojection_error_px=999.0,
            max_reprojection_error_px=999.0,
            correspondence_count=0,
            checks=checks,
            bwf_errors_m=bwf_errors_m,
            reasons=reasons,
        )

    assert result.corners is not None and recon is not None
    spec: BWFHalfCourtSpec = recon.spec
    quad = result.corners.as_array()  # [TL, TR, BR, BL]
    tl, tr, br, bl = quad[0], quad[1], quad[2], quad[3]

    # 2. Quad orientation, convexity & realistic perspective trapezoid check
    left_right_ok = (tl[0] < tr[0]) and (bl[0] < br[0])
    top_bot_ok = (tl[1] < bl[1]) and (tr[1] < br[1])
    top_w = float(tr[0] - tl[0])
    bot_w = float(br[0] - bl[0])
    mid_h = 0.5 * float((bl[1] - tl[1]) + (br[1] - tr[1]))
    area = _signed_quad_area(quad)

    # Check all 4 cross products have same sign (strictly convex!)
    crosses = []
    for i in range(4):
        p0 = quad[i]
        p1 = quad[(i + 1) % 4]
        p2 = quad[(i + 2) % 4]
        crosses.append(float((p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])))
    convex_ok = (all(c > 0 for c in crosses) or all(c < 0 for c in crosses)) and abs(area) > 0.03 * h_img * w_img
    perspective_ok = (bot_w > top_w * 1.02) and (0.20 * w_img <= top_w <= 1.25 * w_img) and (0.25 * w_img <= bot_w <= 1.35 * w_img) and (mid_h >= 0.12 * h_img)

    checks["convex_oriented_quad"] = bool(left_right_ok and top_bot_ok and convex_ok)
    checks["perspective_trapezoid"] = bool(perspective_ok)
    if not checks["convex_oriented_quad"]:
        reasons.append("Detected 4 court corners are not a valid convex oriented quadrilateral")
    if not checks["perspective_trapezoid"]:
        reasons.append(
            f"Trapezoid proportions invalid (top_w={top_w:.0f}px, bot_w={bot_w:.0f}px, h={mid_h:.0f}px)"
        )

    # 3. Multi-point Homography reprojection consistency
    reproj_ok = (
        recon.mean_reprojection_error_px <= max_mean_reproj_px
        and recon.max_reprojection_error_px <= max_single_reproj_px
    )
    checks["reprojection_consistency"] = bool(reproj_ok)
    if not reproj_ok:
        reasons.append(
            f"Reprojection error too high (mean={recon.mean_reprojection_error_px:.2f}px, "
            f"max={recon.max_reprojection_error_px:.2f}px)"
        )

    # 4. Independent 4-corner Homography BWF internal ratio verification!
    #    Project interior lines through H4 (fitted ONLY on the 4 outer corners) so any misplaced
    #    line immediately reveals its true metric error in meters!
    dst_4 = np.array(
        [
            [0.0, spec.short_service_from_net_m],
            [spec.width_doubles_m, spec.short_service_from_net_m],
            [spec.width_doubles_m, spec.half_length_m],
            [0.0, spec.half_length_m],
        ],
        dtype=np.float64,
    )
    try:
        H4 = compute_homography_svd(quad, dst_4)
        h4_valid = bool(np.all(np.isfinite(H4)))
    except Exception:
        H4 = None
        h4_valid = False

    checks["homography_well_conditioned"] = h4_valid
    if not h4_valid:
        reasons.append("4-corner Homography matrix is ill-conditioned or singular")

    lines_by_name: dict[str, DetectedLine] = {ln.name: ln for ln in result.lines}
    ratio_ok = True
    if H4 is not None:
        # 4a. Check doubles_long_service_line maps to Y = 5.94m
        dl = lines_by_name.get("doubles_long_service_line")
        lv = lines_by_name.get("left_doubles_sideline") or result.vertical_lines[0]
        rv = lines_by_name.get("right_doubles_sideline") or result.vertical_lines[-1]
        if dl is not None:
            p_l = intersect_lines(dl, lv)
            p_r = intersect_lines(dl, rv)
            ys_m = []
            for pt in (p_l, p_r):
                if pt is not None:
                    _, ym = project_point_homography(H4, pt[0], pt[1])
                    ys_m.append(ym)
            if ys_m:
                err_dl = abs(float(np.mean(ys_m)) - spec.doubles_long_from_net_m)
                bwf_errors_m["doubles_long_y_err_m"] = err_dl
                if err_dl > max_depth_err_m:
                    ratio_ok = False
                    reasons.append(
                        f"BWF depth ratio mismatch: doubles_long mapped to {np.mean(ys_m):.2f}m "
                        f"(expected {spec.doubles_long_from_net_m:.2f}m, err={err_dl:.2f}m)"
                    )

        # 4b. Check interior vertical lines (left_singles=0.46m, center=3.05m, right_singles=5.64m)
        sh = lines_by_name.get("short_service_line") or result.horizontal_lines[0]
        bl_line = lines_by_name.get("baseline") or result.horizontal_lines[-1]
        expected_v = {
            "left_singles_sideline": spec.side_tramline_m,
            "center_line": spec.center_x_m,
            "right_singles_sideline": spec.right_singles_x_m,
        }
        for vname, exp_x in expected_v.items():
            vln = lines_by_name.get(vname)
            if vln is None:
                continue
            xs_m = []
            for hln in (sh, bl_line):
                pt = intersect_lines(hln, vln)
                if pt is not None:
                    xm, _ = project_point_homography(H4, pt[0], pt[1])
                    xs_m.append(xm)
            if xs_m:
                err_x = abs(float(np.mean(xs_m)) - exp_x)
                bwf_errors_m[f"{vname}_x_err_m"] = err_x
                if err_x > max_width_err_m:
                    ratio_ok = False
                    reasons.append(
                        f"BWF width ratio mismatch: {vname} mapped to {np.mean(xs_m):.2f}m "
                        f"(expected {exp_x:.2f}m, err={err_x:.2f}m)"
                    )

    checks["bwf_metric_ratios"] = bool(ratio_ok)

    # 5. Reconstructed Net-floor line sanity check (Y=0.00m must lie above short_service_line inside frame)
    net_ld = recon.get_point("NET_LD")
    net_rd = recon.get_point("NET_RD")
    net_ok = False
    if net_ld is not None and net_rd is not None:
        nlx, nly = net_ld.image_px
        nrx, nry = net_rd.image_px
        net_w = nrx - nlx
        net_ok = (
            (-0.15 * h_img <= nly < tl[1])
            and (-0.15 * h_img <= nry < tr[1])
            and (0.15 * w_img <= net_w < top_w * 1.02)
        )
    checks["net_floor_projection_sane"] = bool(net_ok)
    if not net_ok:
        reasons.append("Projected BWF net-floor line (Y=0.00m) falls outside expected perspective geometry")

    all_passed = all(checks.values())
    passed_frac = sum(1 for v in checks.values() if v) / max(1, len(checks))
    err_penalty = min(0.35, recon.mean_reprojection_error_px / 20.0)
    max_m_err = max(bwf_errors_m.values()) if bwf_errors_m else 0.0
    ratio_penalty = min(0.45, max_m_err / 1.5)
    confidence = float(np.clip(passed_frac - 0.5 * err_penalty - 0.5 * ratio_penalty, 0.0, 1.0))
    if not all_passed:
        confidence = min(confidence, 0.45)

    return GeometryValidationReport(
        is_valid=all_passed,
        status="ok" if all_passed else "needs_manual_calibration",
        confidence=confidence,
        mean_reprojection_error_px=recon.mean_reprojection_error_px,
        max_reprojection_error_px=recon.max_reprojection_error_px,
        correspondence_count=recon.correspondence_count,
        checks=checks,
        bwf_errors_m=bwf_errors_m,
        reasons=reasons,
    )
