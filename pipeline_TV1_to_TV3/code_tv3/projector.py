r"""
TV3 — Tầng T1: Lọc ứng viên bàn chân từ TV2, Fallback trừ nền B (nâng cấp Vòng 1:
triệt bóng đổ bất biến sắc độ + chọn cụm gần nhất + lấy trung điểm 2 chân khi xoạc rộng)
và chiếu tọa độ ảnh gốc (u, v) -> tọa độ thực mặt sân BWF (X_m, Y_m) bằng MÉT.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from contracts import TV1CourtInput, TV2FrameDetections, TV3Config


def _point_in_polygon(x: float, y: float, poly: np.ndarray) -> bool:
    """Thuật toán Ray-Casting thuần NumPy/Python kiểm tra điểm (x, y) nằm trong đa giác."""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _in_court_roi(x: float, y: float, tv1: TV1CourtInput) -> bool:
    if tv1.court_mask is not None:
        h, w = tv1.court_mask.shape[:2]
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w and 0 <= iy < h:
            return bool(tv1.court_mask[iy, ix] > 0)
        return False
    if tv1.court_polygon_img is not None and len(tv1.court_polygon_img) >= 3:
        return _point_in_polygon(x, y, tv1.court_polygon_img)
    return True


def project_uv_to_meters(H_m: np.ndarray, u: float, v: float) -> tuple[float, float]:
    """Chiếu đồng nhất 1 điểm ảnh (u, v) sang tọa độ thực (X_m, Y_m) bằng mét."""
    p = H_m @ np.array([float(u), float(v), 1.0], dtype=np.float64)
    w = p[2] if abs(p[2]) > 1e-12 else 1e-12
    return float(p[0] / w), float(p[1] / w)


def fallback_foot_from_background(
    frame_bgr: np.ndarray,
    tv1: TV1CourtInput,
    prev_uv: tuple[float, float],
    search_rx: int = 95,
    search_ry_up: int = 120,
    search_ry_down: int = 60,
    diff_thresh: float = 26.0,
    suppress_shadow: bool = True,
) -> tuple[float, float, float] | None:
    """
    Fallback cổ điển khi TV2 rớt điểm ngắn:
    - Bản cũ (suppress_shadow=False): cắt ngưỡng mean(|frame - B|) > diff_thresh trong ô vuông đều.
    - Nâng cấp Vòng 1 (suppress_shadow=True):
        1. Cửa sổ bất đối xứng ôm chân/cẳng chân phía trên prev_uv (tránh dính chữ quảng cáo dưới đáy).
        2. Triệt bóng đổ trên sàn bằng bất biến sắc độ RGB chuẩn hóa + LAB (dC), giữ nguyên váy/quần đen & giày trắng.
        3. Giữ cụm tiền cảnh lớn gần prev_uv nhất (loại nhiễu rìa hộp), và tách trung điểm 2 bàn chân khi VĐV đứng rộng.
    """
    if tv1.background_B is None:
        return None
    h, w = frame_bgr.shape[:2]
    cx, cy = int(round(prev_uv[0])), int(round(prev_uv[1]))

    if not suppress_shadow:
        x0, x1 = max(0, cx - 85), min(w, cx + 85)
        y0, y1 = max(0, cy - 85), min(h, cy + 85)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return None
        diff = np.mean(
            np.abs(frame_bgr[y0:y1, x0:x1].astype(np.float32) - tv1.background_B[y0:y1, x0:x1].astype(np.float32)),
            axis=2,
        )
        fg = diff > 28.0
        if tv1.court_mask is not None:
            fg &= (tv1.court_mask[y0:y1, x0:x1] > 0)
        ys, xs = np.nonzero(fg)
        if len(xs) < 40:
            return None
        y_cut = np.percentile(ys, 85)
        bm = ys >= y_cut
        return (float(x0 + np.median(xs[bm])), float(y0 + np.median(ys[bm])), 0.35)

    import cv2
    x0, x1 = max(0, cx - search_rx), min(w, cx + search_rx)
    y0, y1 = max(0, cy - search_ry_up), min(h, cy + search_ry_down)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None

    pf_u8 = frame_bgr[y0:y1, x0:x1]
    pb_u8 = tv1.background_B[y0:y1, x0:x1]
    pf = pf_u8.astype(np.float32)
    pb = pb_u8.astype(np.float32)

    diff_abs = np.abs(pf - pb)
    diff_max = diff_abs.max(axis=2)
    diff_mean = diff_abs.mean(axis=2)

    f_lab = cv2.cvtColor(pf_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_lab = cv2.cvtColor(pb_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    dL = f_lab[:, :, 0] - b_lab[:, :, 0]
    dC = np.hypot(f_lab[:, :, 1] - b_lab[:, :, 1], f_lab[:, :, 2] - b_lab[:, :, 2])

    f_sum = pf.sum(axis=2, keepdims=True) + 1e-3
    b_sum = pb.sum(axis=2, keepdims=True) + 1e-3
    norm_rgb_diff = np.abs((pf / f_sum) - (pb / b_sum)).sum(axis=2)
    v_ratio = pf.max(axis=2) / (pb.max(axis=2) + 1.0)

    is_shadow = (dL < -7.0) & (v_ratio > 0.38) & (v_ratio < 0.95) & (dC < 10.5) & (norm_rgb_diff < 0.058)
    fg = (
        ((diff_max > diff_thresh) & (diff_mean > 15.0))
        | (dC > 13.5)
        | ((np.abs(dL) > 22.0) & (norm_rgb_diff > 0.05))
    ) & (~is_shadow)

    if tv1.court_mask is not None:
        fg &= (tv1.court_mask[y0:y1, x0:x1] > 0)

    fg_u8 = (fg.astype(np.uint8)) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Nối nhẹ 2 chân cùng người chơi
    fg_joined = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 13)))

    ncc, labels, stats, _ = cv2.connectedComponentsWithStats(fg_joined, connectivity=8)
    local_cx, local_cy = cx - x0, cy - y0
    best_cid, best_score = None, -1.0
    for cid in range(1, ncc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 45:
            continue
        ys_c, xs_c = np.nonzero((labels == cid) & (fg_u8 > 0))
        if len(xs_c) < 30:
            continue
        bx = float(np.median(xs_c))
        by = float(np.percentile(ys_c, 90))
        dist = float(np.hypot(bx - local_cx, by - local_cy))
        sc = area / (1.0 + 0.04 * dist)
        if sc > best_score:
            best_score = sc
            best_cid = cid

    if best_cid is None:
        return None

    m_sel = (labels == best_cid) & (fg_u8 > 0)
    ys, xs = np.nonzero(m_sel)
    y_min, y_max = int(ys.min()), int(ys.max())
    bh = max(1, y_max - y_min)

    # Nếu VĐV đứng rộng (xoạc chân): chia trái/phải lấy trung điểm 2 đế giày
    leg_cut = max(y_min, y_max - max(32, int(0.32 * bh)))
    leg_m = ys >= leg_cut
    lxs, lys = xs[leg_m], ys[leg_m]
    if len(lxs) >= 30 and (lxs.max() - lxs.min()) >= 42:
        x_mid = float(np.median(lxs))
        lm, rm = lxs < x_mid, lxs >= x_mid
        if np.sum(lm) >= 12 and np.sum(rm) >= 12:
            ul, vl = float(np.median(lxs[lm])), float(np.percentile(lys[lm], 90))
            ur, vr = float(np.median(lxs[rm])), float(np.percentile(lys[rm], 90))
            if abs(vl - vr) <= 65.0:
                return (float(x0 + 0.5 * (ul + ur)), float(y0 + 0.5 * (vl + vr)), 0.40)

    y_cut = np.percentile(ys, 86)
    bm = ys >= y_cut
    return (float(x0 + np.median(xs[bm])), float(y0 + np.percentile(ys[bm], 88)), 0.38)


def select_and_project_frame(
    frame_det: TV2FrameDetections,
    H_m: np.ndarray,
    tv1: TV1CourtInput,
    cfg: TV3Config,
    prev_xy_m: tuple[float, float] | None = None,
    prev_uv: tuple[float, float] | None = None,
    frame_bgr: np.ndarray | None = None,
) -> dict:
    """Chọn điểm bàn chân tốt nhất của 1 frame và chiếu sang tọa độ mét (X_m, Y_m)."""
    valid_cands = []
    for (u, v, conf) in frame_det.detections:
        if conf < cfg.min_conf:
            continue
        if not _in_court_roi(u, v, tv1):
            continue
        xm, ym = project_uv_to_meters(H_m, u, v)
        valid_cands.append((xm, ym, conf, u, v))

    if not valid_cands:
        if frame_bgr is not None and prev_uv is not None:
            fb = fallback_foot_from_background(
                frame_bgr, tv1, prev_uv, suppress_shadow=cfg.fallback_suppress_shadow
            )
            if fb is not None:
                fu, fv, fconf = fb
                xm, ym = project_uv_to_meters(H_m, fu, fv)
                return {
                    "X_m": xm, "Y_m": ym, "conf": fconf, "u": fu, "v": fv,
                    "source": "fallback_bg", "is_jumping_flag": frame_det.is_jumping,
                }
        return {
            "X_m": np.nan, "Y_m": np.nan, "conf": 0.0, "u": np.nan, "v": np.nan,
            "source": "missing", "is_jumping_flag": frame_det.is_jumping,
        }

    if len(valid_cands) == 1:
        xm, ym, conf, u, v = valid_cands[0]
        return {"X_m": xm, "Y_m": ym, "conf": conf, "u": u, "v": v, "source": "tv2", "is_jumping_flag": frame_det.is_jumping}

    if len(valid_cands) == 2:
        c0, c1 = valid_cands[0], valid_cands[1]
        if float(np.hypot(c0[0] - c1[0], c0[1] - c1[1])) <= cfg.two_feet_max_dist_m:
            w0, w1 = c0[2], c1[2]
            w_sum = w0 + w1 + 1e-12
            return {
                "X_m": (c0[0] * w0 + c1[0] * w1) / w_sum,
                "Y_m": (c0[1] * w0 + c1[1] * w1) / w_sum,
                "conf": 0.5 * (w0 + w1),
                "u": 0.5 * (c0[3] + c1[3]),
                "v": 0.5 * (c0[4] + c1[4]),
                "source": "tv2_two_feet",
                "is_jumping_flag": frame_det.is_jumping,
            }

    if prev_xy_m is not None:
        px, py = prev_xy_m
        best = min(valid_cands, key=lambda c: np.hypot(c[0] - px, c[1] - py))
        if np.hypot(best[0] - px, best[1] - py) <= cfg.nn_gate_m:
            xm, ym, conf, u, v = best
            return {"X_m": xm, "Y_m": ym, "conf": conf, "u": u, "v": v, "source": "tv2_nn", "is_jumping_flag": frame_det.is_jumping}

    best = max(valid_cands, key=lambda c: c[2])
    xm, ym, conf, u, v = best
    return {"X_m": xm, "Y_m": ym, "conf": conf, "u": u, "v": v, "source": "tv2_maxconf", "is_jumping_flag": frame_det.is_jumping}


def run_projection_sequence(
    tv2_seq: list[TV2FrameDetections],
    tv1: TV1CourtInput,
    cfg: TV3Config,
    frames_bgr: dict[int, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    if not tv2_seq:
        raise ValueError("Danh sách detections từ TV2 đang rỗng.")

    H_m = tv1.get_H_to_meters()
    det_map = {d.frame_id: d for d in tv2_seq}
    min_f, max_f = tv2_seq[0].frame_id, tv2_seq[-1].frame_id
    n = max_f - min_f + 1

    frame_ids = np.arange(min_f, max_f + 1, dtype=np.int64)
    time_s = frame_ids / float(tv1.fps)
    X_m = np.full(n, np.nan, dtype=np.float64)
    Y_m = np.full(n, np.nan, dtype=np.float64)
    U_px = np.full(n, np.nan, dtype=np.float64)
    V_px = np.full(n, np.nan, dtype=np.float64)
    conf = np.zeros(n, dtype=np.float64)
    sources = np.full(n, "missing", dtype=object)
    jump_flags = np.full(n, None, dtype=object)

    prev_xy: tuple[float, float] | None = None
    prev_uv: tuple[float, float] | None = None
    miss_streak = 0
    max_keep_prev = int(round(0.5 * tv1.fps))

    for idx, fid in enumerate(frame_ids):
        fdet = det_map.get(int(fid), TV2FrameDetections(frame_id=int(fid), detections=[]))
        fbgr = frames_bgr.get(int(fid)) if frames_bgr is not None else None
        res = select_and_project_frame(
            frame_det=fdet,
            H_m=H_m,
            tv1=tv1,
            cfg=cfg,
            prev_xy_m=prev_xy if miss_streak <= max_keep_prev else None,
            prev_uv=prev_uv if miss_streak <= 5 else None,
            frame_bgr=fbgr,
        )
        X_m[idx] = res["X_m"]
        Y_m[idx] = res["Y_m"]
        U_px[idx] = res["u"]
        V_px[idx] = res["v"]
        conf[idx] = res["conf"]
        sources[idx] = res["source"]
        jump_flags[idx] = res["is_jumping_flag"]

        if not np.isnan(res["X_m"]):
            prev_xy = (res["X_m"], res["Y_m"])
            prev_uv = (res["u"], res["v"])
            miss_streak = 0
        else:
            miss_streak += 1

    return {
        "frame_id": frame_ids,
        "time_s": time_s,
        "X_m": X_m,
        "Y_m": Y_m,
        "u_px": U_px,
        "v_px": V_px,
        "conf": conf,
        "source": sources,
        "is_jumping_flag": jump_flags,
    }
