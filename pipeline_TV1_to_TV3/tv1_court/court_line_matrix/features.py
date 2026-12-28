from __future__ import annotations

import numpy as np

FEATURE_VERSION = 2


def scale_ridge_offsets(
    roi_h: int,
    roi_w: int,
    base_dx: int = 12,
    base_dy: int = 10,
    ref_w: float = 1766.0,
    ref_h: float = 449.0,
) -> tuple[int, int]:
    """Scale morphological ridge offsets proportionally to ROI resolution (supports 720p/1080p/4K)."""
    dx = max(3, int(round(base_dx * (float(roi_w) / ref_w))))
    dy = max(3, int(round(base_dy * (float(roi_h) / ref_h))))
    return dx, dy


def _dilate_1d_horizontal(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pure-NumPy horizontal binary dilation using cumulative sums (O(H*W))."""
    if radius <= 0:
        return mask.copy()
    _, w = mask.shape
    padded = np.pad(mask.astype(np.int32), ((0, 0), (radius, radius)), mode="constant")
    cs = np.cumsum(padded, axis=1)
    cs = np.pad(cs, ((0, 0), (1, 0)), mode="constant")
    window = 2 * radius + 1
    sums = cs[:, window : window + w] - cs[:, 0:w]
    return sums > 0


def _longest_run_span(row: np.ndarray) -> tuple[int, int] | None:
    """Return (start_x, end_x) inclusive of the longest True run in a 1D boolean array."""
    if not np.any(row):
        return None
    padded = np.concatenate(([False], row, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1
    lengths = ends - starts + 1
    best = int(np.argmax(lengths))
    return int(starts[best]), int(ends[best])


def _fit_robust_edge_line(ys: np.ndarray, xs: np.ndarray, total_h: int) -> np.ndarray:
    """Fit x = m*y + c via pure-NumPy 2-pass trimmed least squares to reject edge noise."""
    A = np.stack([ys.astype(np.float64), np.ones_like(ys, dtype=np.float64)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(A, xs.astype(np.float64), rcond=None)
    pred = A @ coeffs
    resid = np.abs(xs - pred)
    thresh = max(12.0, float(np.percentile(resid, 75)) * 1.5)
    inliers = resid <= thresh
    if int(np.sum(inliers)) >= 10:
        coeffs, _, _, _ = np.linalg.lstsq(A[inliers], xs[inliers].astype(np.float64), rcond=None)
    all_y = np.arange(total_h, dtype=np.float64)
    return coeffs[0] * all_y + coeffs[1]


def estimate_dominant_floor_color(bg_roi: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Pure-NumPy color-agnostic estimation of the dominant court floor BGR color vector
    and its natural Euclidean spread inside the central court region.
    Works for ANY floor surface: green, teal, blue, wood/parquet, red/clay, purple, or grey.
    """
    img = bg_roi.astype(np.float32)
    h, w, _ = img.shape
    y1, y2 = int(round(h * 0.15)), max(int(round(h * 0.85)), int(round(h * 0.15)) + 2)
    x1, x2 = int(round(w * 0.25)), max(int(round(w * 0.75)), int(round(w * 0.25)) + 2)
    center = img[y1:y2, x1:x2].reshape(-1, 3)

    # Exclude bright white court tape pixels (~high min(B,G,R)) and pitch-black occluders
    c_min = center.min(axis=1)
    c_max = center.max(axis=1)
    lum = 0.114 * center[:, 0] + 0.587 * center[:, 1] + 0.299 * center[:, 2]
    sat = (c_max - c_min) / (c_max + 1e-4)
    non_white_non_black = (lum > 35.0) & ~((c_min > 195.0) & (sat < 0.18))
    pool = center[non_white_non_black] if int(np.sum(non_white_non_black)) > 100 else center

    # Quantized 3D color-bin mode (16x16x16 bins in pure NumPy) finds true dominant surface
    # even if shadows or partial borders enter the center patch!
    q = np.clip((pool / 16.0).astype(np.int32), 0, 15)
    bin_ids = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    uniq, counts = np.unique(bin_ids, return_counts=True)
    mode_id = int(uniq[int(np.argmax(counts))])
    mode_bgr = np.array(
        [((mode_id >> 8) & 15) * 16.0 + 8.0, ((mode_id >> 4) & 15) * 16.0 + 8.0, (mode_id & 15) * 16.0 + 8.0],
        dtype=np.float32,
    )

    # Refine dominant floor vector using all center pixels within a 42-unit sphere of the mode
    dists_mode = np.linalg.norm(pool - mode_bgr[None, :], axis=1)
    in_mode = dists_mode <= 42.0
    if int(np.sum(in_mode)) > 50:
        mu_bgr = np.median(pool[in_mode], axis=0).astype(np.float32)
        d_ref = np.linalg.norm(pool[in_mode] - mu_bgr[None, :], axis=1)
        spread = float(np.percentile(d_ref, 90))
    else:
        mu_bgr = np.median(pool, axis=0).astype(np.float32)
        d_ref = np.linalg.norm(pool - mu_bgr[None, :], axis=1)
        spread = float(np.percentile(d_ref, 75))

    return mu_bgr, max(12.0, min(48.0, spread))


def compute_court_interior_mask(
    bg_roi: np.ndarray,
    bridge_radius_px: int | None = None,
    inset_px: int | None = None,
) -> np.ndarray:
    """
    Pure-NumPy color-agnostic extraction of the main badminton court trapezoid mask inside ROI.
    Automatically discovers the court's dominant floor color (green, blue, wood, red, purple, grey),
    bridges across white court lines, keeps the longest contiguous span per row, and fits robust
    trapezoid side edges to eliminate borders, A-boards, neighboring courts, and watermarks.
    """
    img = bg_roi.astype(np.float32)
    h, w, _ = img.shape

    radius = bridge_radius_px if bridge_radius_px is not None else max(8, int(round(22 * w / 1766.0)))
    inset = inset_px if inset_px is not None else max(4, int(round(12 * w / 1766.0)))

    mu_bgr, spread = estimate_dominant_floor_color(bg_roi)

    # Color-distance + chromaticity-direction matching tolerates arena lighting gradients
    # while cleanly rejecting different-colored borders/boards around ANY floor color!
    color_dist = np.linalg.norm(img - mu_bgr[None, None, :], axis=-1)
    dist_thresh = max(38.0, min(72.0, spread * 2.2 + 20.0))

    # Normalized chromaticity cosine similarity prevents dark/shadowed different-colored areas matching
    img_norm = np.linalg.norm(img, axis=-1) + 1e-4
    mu_norm = float(np.linalg.norm(mu_bgr)) + 1e-4
    cos_sim = np.sum(img * mu_bgr[None, None, :], axis=-1) / (img_norm * mu_norm)
    lum = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]

    court_mat = (color_dist <= dist_thresh) & (cos_sim >= 0.945) & (lum >= 35.0)

    # Bridge across white court lines horizontally so the main court forms 1 contiguous span per row
    bridged = _dilate_1d_horizontal(court_mat, radius=radius)

    valid_ys: list[int] = []
    left_xs: list[int] = []
    right_xs: list[int] = []
    min_court_width = max(60, int(w * 0.32))

    for y in range(h):
        span = _longest_run_span(bridged[y])
        if span is None:
            continue
        lx, rx = span
        lx_true = min(w - 1, lx + radius)
        rx_true = max(0, rx - radius)
        if rx_true - lx_true >= min_court_width:
            valid_ys.append(y)
            left_xs.append(lx_true)
            right_xs.append(rx_true)

    if len(valid_ys) < 15:
        # Relaxed fallback if surface has unusually strong specular glare
        relaxed = (color_dist <= dist_thresh * 1.45) & (lum >= 30.0)
        return _dilate_1d_horizontal(relaxed, radius=radius)

    ys_arr = np.array(valid_ys, dtype=np.float64)
    left_fit = _fit_robust_edge_line(ys_arr, np.array(left_xs, dtype=np.float64), h) + inset
    right_fit = _fit_robust_edge_line(ys_arr, np.array(right_xs, dtype=np.float64), h) - inset

    xs_grid = np.arange(w, dtype=np.float64)[None, :]
    return (xs_grid >= left_fit[:, None]) & (xs_grid <= right_fit[:, None])


def extract_feature_matrix(
    img_roi_bgr: np.ndarray,
    ridge_dx: int = 12,
    ridge_dy: int = 10,
    adaptive_scale: bool = True,
) -> np.ndarray:
    """
    Convert BGR ROI (H, W, 3) into a COLOR-AGNOSTIC vectorized (H, W, 8) float32 feature tensor.
    Works identically across green, blue, wood/parquet, red/clay, purple, and grey courts:
      0: c_min = min(B, G, R) / 255          (high on white lines, low on ANY colored court!)
      1: lum   = luminance / 255             (brightness on neutral/grey/dark courts)
      2: sat   = (c_max - c_min) / c_max     (low on neutral white tape, higher on colored mat)
      3: c_min_contrast = c_min - local_avg  (broad contrast vs surrounding floor)
      4: ridge_v_cmin = min(c_min - left, c_min - right)  (thin vertical/slanted white lines)
      5: ridge_h_cmin = min(c_min - up, c_min - down)     (thin horizontal white lines)
      6: ridge_lum    = max(ridge_v_lum, ridge_h_lum)     (thin bright lines on grey/wood courts)
      7: y_norm in [0, 1]                    (vertical perspective position in ROI)
    """
    img = img_roi_bgr.astype(np.float32) / 255.0
    h, w, _ = img.shape

    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    c_min = np.minimum(np.minimum(b, g), r)
    c_max = np.maximum(np.maximum(b, g), r)
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    sat = (c_max - c_min) / (c_max + 1e-4)

    if adaptive_scale:
        dv, dh = scale_ridge_offsets(h, w, base_dx=ridge_dx, base_dy=ridge_dy)
    else:
        dv = max(2, int(ridge_dx))
        dh = max(2, int(ridge_dy))

    # Morphological 1D min-ridge on universal whiteness channel c_min = min(B, G, R)
    cm_pad = np.pad(c_min, ((dh, dh), (dv, dv)), mode="edge")
    cm_l = cm_pad[dh : dh + h, 0:w]
    cm_r = cm_pad[dh : dh + h, 2 * dv : 2 * dv + w]
    cm_u = cm_pad[0:h, dv : dv + w]
    cm_d = cm_pad[2 * dh : 2 * dh + h, dv : dv + w]

    ridge_v_cmin = np.minimum(c_min - cm_l, c_min - cm_r)
    ridge_h_cmin = np.minimum(c_min - cm_u, c_min - cm_d)
    cmin_contrast = c_min - 0.25 * (cm_l + cm_r + cm_u + cm_d)

    # Morphological 1D min-ridge on luminance (ensures strong response on neutral grey/wood floors too)
    lum_pad = np.pad(lum, ((dh, dh), (dv, dv)), mode="edge")
    lum_l = lum_pad[dh : dh + h, 0:w]
    lum_r = lum_pad[dh : dh + h, 2 * dv : 2 * dv + w]
    lum_u = lum_pad[0:h, dv : dv + w]
    lum_d = lum_pad[2 * dh : 2 * dh + h, dv : dv + w]

    ridge_v_lum = np.minimum(lum - lum_l, lum - lum_r)
    ridge_h_lum = np.minimum(lum - lum_u, lum - lum_d)
    ridge_lum = np.maximum(ridge_v_lum, ridge_h_lum)

    y_norm = np.broadcast_to(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (h, w))

    return np.stack(
        [c_min, lum, sat, cmin_contrast, ridge_v_cmin, ridge_h_cmin, ridge_lum, y_norm],
        axis=-1,
    )
