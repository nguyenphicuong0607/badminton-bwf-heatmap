from __future__ import annotations

import math

import numpy as np

from .config import CourtLineConfig
from .models import CourtCorners, DetectedLine


def matrix_hough_accumulator(
    mask: np.ndarray,
    theta_step_deg: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """
    Pure-NumPy Hough transform using ONE matrix product R = P @ G:
      P: (N_pts, 2) pixel coordinates [x, y]
      G: (2, M_theta) trigonometric matrix [[cos(theta)], [sin(theta)]]
    Returns (accumulator, thetas_rad, diag, xs, ys).
    """
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    thetas_deg = np.arange(0.0, 180.0, float(theta_step_deg), dtype=np.float32)
    thetas_rad = np.deg2rad(thetas_deg)
    diag = int(math.ceil(math.hypot(h, w)))
    acc = np.zeros((2 * diag + 1, len(thetas_deg)), dtype=np.int32)

    if len(xs) == 0:
        return acc, thetas_rad, diag, xs.astype(np.float64), ys.astype(np.float64)

    P = np.stack([xs, ys], axis=1).astype(np.float32)  # (N_pts, 2)
    G = np.vstack([np.cos(thetas_rad), np.sin(thetas_rad)])  # (2, M_theta)

    # Single matrix multiplication computes all rho values across all angles
    rhos = np.rint(P @ G).astype(np.int32) + diag
    rhos = np.clip(rhos, 0, 2 * diag)

    for ti in range(len(thetas_deg)):
        np.add.at(acc[:, ti], rhos[:, ti], 1)

    return acc, thetas_rad, diag, xs.astype(np.float64), ys.astype(np.float64)


def refine_line_svd(
    xs: np.ndarray,
    ys: np.ndarray,
    rho_init: float,
    theta_init: float,
    inlier_dist_px: float = 6.0,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """
    Sub-pixel orthogonal Total-Least-Squares line fit via SVD on centered inliers.
    Returns normalized (a, b, c) for a*x + b*y + c = 0 plus inlier (ix, iy).
    """
    a0 = float(math.cos(theta_init))
    b0 = float(math.sin(theta_init))
    c0 = -float(rho_init)

    if len(xs) == 0:
        return a0, b0, c0, xs, ys

    dists = np.abs(a0 * xs + b0 * ys + c0)
    inliers = dists <= float(inlier_dist_px)
    ix = xs[inliers]
    iy = ys[inliers]
    if len(ix) < 10:
        return a0, b0, c0, ix, iy

    pts = np.stack([ix, iy], axis=1)
    mean_pt = pts.mean(axis=0)
    centered = pts - mean_pt

    # Smallest singular vector of centered coordinates is exact orthogonal line normal
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    norm_len = float(np.linalg.norm(normal))
    if norm_len < 1e-12:
        return a0, b0, c0, ix, iy

    a, b = float(normal[0] / norm_len), float(normal[1] / norm_len)
    # Keep normal direction consistent with initial Hough normal
    if a * a0 + b * b0 < 0.0:
        a, b = -a, -b
    c = -(a * float(mean_pt[0]) + b * float(mean_pt[1]))
    return a, b, c, ix, iy


def intersect_lines(line1: DetectedLine, line2: DetectedLine) -> tuple[float, float] | None:
    """Solve 2x2 matrix linear system A @ [x, y]^T = [-c1, -c2]^T via np.linalg.solve."""
    A = np.array([[line1.a, line1.b], [line2.a, line2.b]], dtype=np.float64)
    det = float(np.linalg.det(A))
    if abs(det) < 1e-6:
        return None
    rhs = np.array([-line1.c, -line2.c], dtype=np.float64)
    sol = np.linalg.solve(A, rhs)
    return float(sol[0]), float(sol[1])


def compute_homography_svd(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    Compute 3x3 Homography matrix H mapping src_pts -> dst_pts using pure-NumPy
    Normalized Direct Linear Transform (DLT) solved via SVD (A @ h = 0).
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.shape[0] < 4 or src.shape[1] != 2:
        raise ValueError(f"Expected >= 4 2D correspondences; got {src.shape} and {dst.shape}")

    def _normalize_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = pts.mean(axis=0)
        shifted = pts - mean
        mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
        scale = math.sqrt(2.0) / max(mean_dist, 1e-9)
        T = np.array(
            [
                [scale, 0.0, -scale * mean[0]],
                [0.0, scale, -scale * mean[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        homog = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        normed = (T @ homog.T).T
        return normed[:, :2], T

    src_n, T_src = _normalize_2d(src)
    dst_n, T_dst = _normalize_2d(dst)

    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(rows, dtype=np.float64)

    # IMPORTANT: A has shape (8, 9) for 4 points, so full_matrices=True is required
    # to obtain the 9th right singular vector (the exact null-space solution A @ h = 0).
    _, _, vt = np.linalg.svd(A, full_matrices=True)
    H_norm = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def project_point_homography(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    vec = H @ np.array([float(x), float(y), 1.0], dtype=np.float64)
    if abs(vec[2]) < 1e-12:
        raise ValueError("Point projects to infinity under Homography H")
    return float(vec[0] / vec[2]), float(vec[1] / vec[2])


def _extract_group_peaks(
    acc: np.ndarray,
    thetas_rad: np.ndarray,
    diag: int,
    xs: np.ndarray,
    ys: np.ndarray,
    angle_mask: np.ndarray,
    max_lines: int,
    min_votes: int,
    nms_rho: int,
    nms_theta_deg: float,
    theta_step_deg: float,
    inlier_dist_px: float,
    x_offset: int,
    y_offset: int,
    orientation: str,
) -> list[DetectedLine]:
    work = acc.copy()
    work[:, ~angle_mask] = 0
    nms_theta_bins = max(1, int(round(nms_theta_deg / max(theta_step_deg, 1e-3))))
    n_theta = work.shape[1]

    found: list[DetectedLine] = []
    for _ in range(max_lines):
        idx = int(np.argmax(work))
        rho_idx, theta_idx = divmod(idx, n_theta)
        votes = int(work[rho_idx, theta_idx])
        if votes < min_votes:
            break

        rho_roi = float(rho_idx - diag)
        theta_rad = float(thetas_rad[theta_idx])

        # Refine line on ROI inliers via SVD, then shift to full-image coordinates
        a, b, c_roi, ix, iy = refine_line_svd(xs, ys, rho_roi, theta_rad, inlier_dist_px)
        # Convert a*(x - x_off) + b*(y - y_off) + c_roi = 0  =>  c_full = c_roi - a*x_off - b*y_off
        c_full = c_roi - a * float(x_offset) - b * float(y_offset)
        theta_refined = math.atan2(b, a) % math.pi
        if math.cos(theta_refined) * a + math.sin(theta_refined) * b < 0.0:
            a, b, c_full = -a, -b, -c_full
        rho_full = -c_full

        # Initial endpoints from extreme inlier projection along line direction (-b, a)
        if len(ix) >= 2:
            ix_full = ix + float(x_offset)
            iy_full = iy + float(y_offset)
            proj = (-b) * ix_full + a * iy_full
            p_lo, p_hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99))
            x0, y0 = -a * c_full, -b * c_full
            pt1 = (x0 + (-b) * p_lo, y0 + a * p_lo)
            pt2 = (x0 + (-b) * p_hi, y0 + a * p_hi)
        else:
            x0, y0 = -a * c_full, -b * c_full
            pt1 = (x0 - 400.0 * b, y0 + 400.0 * a)
            pt2 = (x0 + 400.0 * b, y0 - 400.0 * a)

        found.append(
            DetectedLine(
                name=f"{orientation}_{len(found) + 1}",
                orientation="horizontal" if orientation == "horizontal" else "vertical",
                rho=rho_full,
                theta_rad=theta_refined,
                theta_deg=math.degrees(theta_refined),
                a=a,
                b=b,
                c=c_full,
                votes=votes,
                inlier_count=int(len(ix)),
                endpoints=(pt1, pt2),
            )
        )

        # Suppress neighborhood in (rho, theta), with wrap-around for 0 deg <-> 180 deg!
        r_lo = max(0, rho_idx - nms_rho)
        r_hi = min(work.shape[0], rho_idx + nms_rho + 1)
        for dt in range(-nms_theta_bins, nms_theta_bins + 1):
            t_col = theta_idx + dt
            if 0 <= t_col < n_theta:
                work[r_lo:r_hi, t_col] = 0
            else:
                # Angle wraps by 180 deg => rho negates!
                t_wrap = t_col % n_theta
                rho_wrap_idx = int(round((-rho_roi) + diag))
                rw_lo = max(0, rho_wrap_idx - nms_rho)
                rw_hi = min(work.shape[0], rho_wrap_idx + nms_rho + 1)
                work[rw_lo:rw_hi, t_wrap] = 0

    return found


def _eval_y_at_x(line: DetectedLine, x: float) -> float:
    if abs(line.b) < 1e-8:
        return 0.5 * (line.endpoints[0][1] + line.endpoints[1][1])
    return -(line.a * x + line.c) / line.b


def _eval_x_at_y(line: DetectedLine, y: float) -> float:
    if abs(line.a) < 1e-8:
        return 0.5 * (line.endpoints[0][0] + line.endpoints[1][0])
    return -(line.b * y + line.c) / line.a


def extract_near_court_geometry(
    mask_roi: np.ndarray,
    x_offset: int,
    y_offset: int,
    config: CourtLineConfig,
) -> tuple[
    list[DetectedLine],
    list[DetectedLine],
    CourtCorners | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """
    Detect named horizontal & perspective vertical white lines of the near half-court,
    clip them to the court polygon, solve 4 corners (2x2 matrix solve), and compute SVD Homography.
    """
    h_roi, w_roi = mask_roi.shape
    acc, thetas_rad, diag, xs, ys = matrix_hough_accumulator(
        mask_roi, theta_step_deg=config.hough_theta_step_deg
    )
    thetas_deg = np.rad2deg(thetas_rad)

    h_lo, h_hi = config.horizontal_angle_range_deg
    horiz_mask = (thetas_deg >= h_lo) & (thetas_deg <= h_hi)

    v_ex_lo, v_ex_hi = config.vertical_exclude_angle_range_deg
    vert_mask = (thetas_deg <= v_ex_lo) | (thetas_deg >= v_ex_hi)

    h_lines = _extract_group_peaks(
        acc=acc,
        thetas_rad=thetas_rad,
        diag=diag,
        xs=xs,
        ys=ys,
        angle_mask=horiz_mask,
        max_lines=config.max_horizontal_lines,
        min_votes=config.min_hough_votes_horizontal,
        nms_rho=config.nms_rho_horizontal,
        nms_theta_deg=config.nms_theta_horizontal_deg,
        theta_step_deg=config.hough_theta_step_deg,
        inlier_dist_px=config.inlier_dist_px,
        x_offset=x_offset,
        y_offset=y_offset,
        orientation="horizontal",
    )

    v_lines = _extract_group_peaks(
        acc=acc,
        thetas_rad=thetas_rad,
        diag=diag,
        xs=xs,
        ys=ys,
        angle_mask=vert_mask,
        max_lines=config.max_vertical_lines,
        min_votes=config.min_hough_votes_vertical,
        nms_rho=config.nms_rho_vertical,
        nms_theta_deg=config.nms_theta_vertical_deg,
        theta_step_deg=config.hough_theta_step_deg,
        inlier_dist_px=config.inlier_dist_px,
        x_offset=x_offset,
        y_offset=y_offset,
        orientation="vertical",
    )

    # Sort horizontal lines top -> bottom at ROI midpoint x
    mid_x = float(x_offset) + 0.5 * float(w_roi)
    h_lines.sort(key=lambda ln: _eval_y_at_x(ln, mid_x))

    if len(h_lines) == 3:
        h_names = ["short_service_line", "doubles_long_service_line", "baseline"]
    elif len(h_lines) == 2:
        h_names = ["short_service_line", "baseline"]
    else:
        h_names = [f"horizontal_{i + 1}" for i in range(len(h_lines))]
    for ln, name in zip(h_lines, h_names):
        ln.name = name

    # Sort vertical lines left -> right at ROI midpoint y
    mid_y = float(y_offset) + 0.5 * float(h_roi)
    v_lines.sort(key=lambda ln: _eval_x_at_y(ln, mid_y))

    if len(v_lines) == 5:
        v_names = [
            "left_doubles_sideline",
            "left_singles_sideline",
            "center_line",
            "right_singles_sideline",
            "right_doubles_sideline",
        ]
    elif len(v_lines) == 3:
        v_names = ["left_doubles_sideline", "center_line", "right_doubles_sideline"]
    elif len(v_lines) == 2:
        v_names = ["left_doubles_sideline", "right_doubles_sideline"]
    else:
        v_names = [f"vertical_{i + 1}" for i in range(len(v_lines))]
    for ln, name in zip(v_lines, v_names):
        ln.name = name

    # Clip line endpoints cleanly to the court rectangle intersections when available
    corners: CourtCorners | None = None
    H_img_to_court: np.ndarray | None = None
    H_court_to_img: np.ndarray | None = None

    if len(h_lines) >= 2 and len(v_lines) >= 2:
        top_h = h_lines[0]
        bot_h = h_lines[-1]
        left_v = v_lines[0]
        right_v = v_lines[-1]

        # Clip every horizontal line between left_doubles_sideline and right_doubles_sideline
        for ln in h_lines:
            p_l = intersect_lines(ln, left_v)
            p_r = intersect_lines(ln, right_v)
            if p_l is not None and p_r is not None:
                ln.endpoints = (p_l, p_r)

        # Clip every vertical line cleanly: center line starts at short_service_line; sidelines span ROI top -> baseline
        for ln in v_lines:
            p_bot = intersect_lines(ln, bot_h)
            if ln.name == "center_line":
                p_top = intersect_lines(ln, top_h)
            else:
                # Extend sidelines slightly above short_service_line up to top of ROI (toward net)
                y_top = float(y_offset)
                p_top = (_eval_x_at_y(ln, y_top), y_top)
            if p_top is not None and p_bot is not None:
                ln.endpoints = (p_top, p_bot)

        tl = intersect_lines(top_h, left_v)
        tr = intersect_lines(top_h, right_v)
        br = intersect_lines(bot_h, right_v)
        bl = intersect_lines(bot_h, left_v)

        if tl is not None and tr is not None and br is not None and bl is not None:
            corners = CourtCorners(top_left=tl, top_right=tr, bottom_right=br, bottom_left=bl)

            # Build overdetermined multi-point correspondences (up to 15 exact intersections!)
            # using official BWF Half-Court origin (0.00, 0.00) = Net x Left Doubles Sideline:
            #   X in [0.00, 6.10]m, Y in [0.00, 6.70]m (short_service=1.98, doubles_long=5.94, baseline=6.70)
            side_tram = 0.5 * (config.court_width_doubles_m - config.court_width_singles_m)
            half_len = config.short_service_from_net_m + config.near_service_to_baseline_m
            x_bwf = {
                "left_doubles_sideline": 0.0,
                "left_singles_sideline": side_tram,
                "center_line": 0.5 * config.court_width_doubles_m,
                "right_singles_sideline": config.court_width_doubles_m - side_tram,
                "right_doubles_sideline": config.court_width_doubles_m,
            }
            y_bwf = {
                "short_service_line": config.short_service_from_net_m,
                "doubles_long_service_line": half_len - config.doubles_back_service_offset_m,
                "baseline": half_len,
            }

            src_corr: list[tuple[float, float]] = []
            dst_corr: list[tuple[float, float]] = []
            for hl in h_lines:
                if hl.name not in y_bwf:
                    continue
                for vl in v_lines:
                    if vl.name not in x_bwf:
                        continue
                    pt = intersect_lines(hl, vl)
                    if pt is not None:
                        src_corr.append(pt)
                        dst_corr.append((x_bwf[vl.name], y_bwf[hl.name]))

            if len(src_corr) >= 4:
                src_arr = np.asarray(src_corr, dtype=np.float64)
                dst_arr = np.asarray(dst_corr, dtype=np.float64)
            else:
                src_arr = corners.as_array()
                dst_arr = np.array(
                    [
                        [0.0, config.short_service_from_net_m],
                        [config.court_width_doubles_m, config.short_service_from_net_m],
                        [config.court_width_doubles_m, half_len],
                        [0.0, half_len],
                    ],
                    dtype=np.float64,
                )

            try:
                H_img_to_court = compute_homography_svd(src_arr, dst_arr)
                H_court_to_img = np.linalg.inv(H_img_to_court)
                if abs(H_court_to_img[2, 2]) > 1e-12:
                    H_court_to_img = H_court_to_img / H_court_to_img[2, 2]
            except np.linalg.LinAlgError:
                H_img_to_court = None
                H_court_to_img = None

    return h_lines, v_lines, corners, H_img_to_court, H_court_to_img
