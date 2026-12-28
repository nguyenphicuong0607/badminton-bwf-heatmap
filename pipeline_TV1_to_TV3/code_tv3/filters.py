r"""
TV3 — Các tầng lọc hậu kỳ vật lý & toán học 100% bằng NumPy thuần (đã nâng cấp Vòng 2):
  T2. reject_bounds_and_speed_outliers : Lọc ngoài biên + Speed Gating 2 chiều (chống lỗi khóa nhầm neo xấu).
  T3. suppress_jump_smash_parallax     : Sửa lệch thị sai bật nhảy Smash thích nghi góc máy & chống cắt nhầm pha lên lưới.
  T4. interpolate_short_gaps           : Nội suy tuyến tính khoảng rớt điểm ngắn (<= 0.35s).
  T5. kalman_rts_smooth_2d             : Kalman + RTS Smoother zero-lag với ma trận nhiễu đo R(u,v) theo Jacobian H_m & bảo vệ FPS thấp.
  T6. detect_dead_time_mask            : Lọc khoảng chết (nghỉ/nhặt cầu/rời sân/replay) + tự bỏ intro đầu video & chốt mốc 10 phút.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from contracts import TV3Config


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0:
        return []
    padded = np.concatenate([[False], mask, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


# ==============================================================================
# T2: LỌC BIÊN & VẬN TỐC 2 CHIỀU (VÒNG 2A — CHỐNG LỖI KHÓA NHẦM NEO XẤU)
# ==============================================================================

def reject_bounds_and_speed_outliers(
    X_m: np.ndarray,
    Y_m: np.ndarray,
    fps: float,
    cfg: TV3Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loại 2 nhóm ngoại lai:
      (a) Vọt ngoài vùng sân hợp lệ -> gán NaN (không clamp vào biên).
      (b) Bước nhảy phi vật lý (> max_speed_mps):
          - Nếu cfg.use_bidirectional_gating=True (Vòng 2A): kiểm tra đồng thuận cục bộ trước-sau
            trước khi chạy Speed Gating -> xóa ngay điểm rác đầu đoạn sau replay hoặc gai 1-2 frame,
            tránh hoàn toàn lỗi Bad Anchor Lock-in (khóa nhầm neo rác xóa oan 1 giây quỹ đạo thật).
    """
    X = X_m.astype(np.float64).copy()
    Y = Y_m.astype(np.float64).copy()
    n = len(X)
    reasons = np.full(n, "", dtype=object)

    # (a) Lọc biên cứng
    x_lo, x_hi = cfg.valid_x_range
    y_lo, y_hi = cfg.valid_y_range
    oob = (~np.isnan(X)) & ((X < x_lo) | (X > x_hi) | (Y < y_lo) | (Y > y_hi))
    X[oob] = np.nan
    Y[oob] = np.nan
    reasons[oob] = "out_of_bounds"

    dt = 1.0 / float(fps)

    # (b1) Pha đồng thuận cục bộ 2 chiều (chống khóa nhầm neo xấu ở đầu đoạn & gai ngắn)
    if cfg.use_bidirectional_gating and n >= 3:
        win_r = max(2, min(8, int(round(0.25 * fps))))
        bad_local = np.zeros(n, dtype=bool)
        for i in range(n):
            if np.isnan(X[i]):
                continue
            lo = max(0, i - win_r)
            hi = min(n, i + win_r + 1)
            # Thu thập các láng giềng hợp lệ quanh i (không tính chính i)
            nbs = [j for j in range(lo, hi) if j != i and not np.isnan(X[j])]
            if len(nbs) < 2:
                continue
            # Kiểm tra xem bản thân các láng giềng có nhất quán với nhau không (dùng trung vị tọa độ láng giềng)
            med_x = float(np.median([X[j] for j in nbs]))
            med_y = float(np.median([Y[j] for j in nbs]))
            nb_dists = [float(np.hypot(X[j] - med_x, Y[j] - med_y)) for j in nbs]
            # Cần ít nhất 2 láng giềng nằm trong cùng cụm ổn định quanh trung vị
            inlier_nbs = [j for j, d in zip(nbs, nb_dists) if d <= cfg.max_speed_mps * (win_r * dt) + 0.55]
            if len(inlier_nbs) < 2:
                continue
            # Khoảng cách từ i tới điểm đồng thuận gần nhất trong cụm láng giềng
            min_gap_s = min(abs(i - j) * dt for j in inlier_nbs)
            dist_to_med = float(np.hypot(X[i] - med_x, Y[i] - med_y))
            thresh = cfg.max_speed_mps * max(min_gap_s, dt) + 0.55
            if dist_to_med > thresh:
                bad_local[i] = True

        X[bad_local] = np.nan
        Y[bad_local] = np.nan
        reasons[bad_local] = "speed_outlier"

    # (b2) Speed Gating thích nghi theo thời gian trống
    last_idx = -1
    max_anchor_age_frames = int(round(1.0 * fps))
    for i in range(n):
        if np.isnan(X[i]):
            continue
        if last_idx >= 0 and (i - last_idx) <= max_anchor_age_frames:
            gap_s = (i - last_idx) * dt
            dist = float(np.hypot(X[i] - X[last_idx], Y[i] - Y[last_idx]))
            max_allowed = cfg.max_speed_mps * gap_s + 0.45
            if dist > max_allowed:
                X[i] = np.nan
                Y[i] = np.nan
                reasons[i] = "speed_outlier"
                continue
        last_idx = i

    return X, Y, reasons


# ==============================================================================
# T3: SỬA LỆCH PHỐI CẢNH BẬT NHẢY SMASH (VÒNG 2B — THÍCH NGHI GÓC CAMERA)
# ==============================================================================

def _estimate_camera_persp_factor(H_m: np.ndarray | None) -> float:
    """
    Ước lượng độ dốc phối cảnh dọc của camera từ H_m:
    So sánh tỉ lệ (mét dọc / 1 px ảnh) tại gần lưới (Y=1.5m) với cuối sân (Y=5.5m).
    Camera càng thấp -> tỉ số này càng lớn -> cùng chiều cao nhảy z, độ tụt dip_m càng lớn.
    Trả về hệ số điều chỉnh ngưỡng dip an toàn trong [0.80, 1.25].
    """
    if H_m is None:
        return 1.0
    try:
        H_inv = np.linalg.inv(H_m)
        def m_to_uv(xm, ym):
            p = H_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
            return p[0] / p[2], p[1] / p[2]
        _, v_net1 = m_to_uv(3.05, 1.4)
        _, v_net2 = m_to_uv(3.05, 1.6)
        _, v_bas1 = m_to_uv(3.05, 5.4)
        _, v_bas2 = m_to_uv(3.05, 5.6)
        px_per_m_net = abs(v_net2 - v_net1) / 0.2
        px_per_m_bas = abs(v_bas2 - v_bas1) / 0.2
        ratio = px_per_m_bas / max(px_per_m_net, 1e-6)
        # Chuẩn tham chiếu broadcast thông thường: ratio ~ 2.0
        return float(np.clip(ratio / 2.0, 0.80, 1.25))
    except Exception:
        return 1.0


def suppress_jump_smash_parallax(
    X_m: np.ndarray,
    Y_m: np.ndarray,
    fps: float,
    cfg: TV3Config,
    is_jumping_flag: np.ndarray | None = None,
    H_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = X_m.astype(np.float64).copy()
    Y = Y_m.astype(np.float64).copy()
    n = len(X)
    fixed_mask = np.zeros(n, dtype=bool)
    if not cfg.enable_jump_fix or n < 5:
        return X, Y, fixed_mask

    # Nhánh A: Sửa trực tiếp nếu TV2 có cờ is_jumping tường minh
    if is_jumping_flag is not None:
        explicit = np.array([bool(v) for v in is_jumping_flag], dtype=bool)
        for s, e in _contiguous_runs(explicit):
            i1, i2 = s - 1, e
            if i1 >= 0 and i2 < n and not np.isnan(X[i1]) and not np.isnan(X[i2]):
                span = float(i2 - i1)
                for k in range(i1 + 1, i2):
                    a = (k - i1) / span
                    X[k] = X[i1] * (1.0 - a) + X[i2] * a
                    Y[k] = Y[i1] * (1.0 - a) + Y[i2] * a
                    fixed_mask[k] = True

    # Nhánh B: Phát hiện gai chữ V hướng lưới (-Y) thích nghi theo góc camera
    persp_scale = _estimate_camera_persp_factor(H_m) if cfg.jump_camera_adaptive else 1.0
    eff_min_dip = cfg.jump_min_dip_m * persp_scale

    dt = 1.0 / float(fps)
    min_f = max(2, int(round(cfg.jump_min_dur_s * fps)))
    max_f = max(min_f + 2, int(round(cfg.jump_max_dur_s * fps)))
    half_search = max(3, int(round(0.55 * fps)))

    Y_med = Y.copy()
    for i in range(1, n - 1):
        w = Y[i - 1 : i + 2]
        if not np.all(np.isnan(w)):
            Y_med[i] = float(np.nanmedian(w))

    local_mins = []
    for i in range(2, n - 2):
        if np.isnan(Y_med[i]):
            continue
        win = Y_med[max(0, i - 3) : min(n, i + 4)]
        if not np.all(np.isnan(win)) and Y_med[i] <= float(np.nanmin(win)) + 1e-9:
            local_mins.append(i)
    local_mins.sort(key=lambda idx: Y_med[idx])

    for imin in local_mins:
        if fixed_mask[imin] or np.isnan(Y_med[imin]):
            continue
        left_start = max(0, imin - half_search)
        left_slice = Y_med[left_start:imin]
        if len(left_slice) == 0 or np.all(np.isnan(left_slice)):
            continue
        i1 = left_start + int(np.nanargmax(left_slice))

        right_end = min(n, imin + half_search + 1)
        right_slice = Y_med[imin + 1 : right_end]
        if len(right_slice) == 0 or np.all(np.isnan(right_slice)):
            continue
        i2 = imin + 1 + int(np.nanargmax(right_slice))

        if np.isnan(X[i1]) or np.isnan(X[i2]):
            continue
        dur_frames = i2 - i1
        if dur_frames < min_f or dur_frames > max_f:
            continue
        if np.mean(np.isnan(Y[i1 : i2 + 1])) > 0.35:
            continue

        dur_s = dur_frames * dt
        endpoint_dy = abs(Y_med[i2] - Y_med[i1])
        endpoint_dx = abs(X[i2] - X[i1])
        # Chống cắt nhầm pha chạy chéo lên lưới rồi lùi nhanh: bật nhảy có dịch chuyển ngang hẹp
        if endpoint_dy > cfg.jump_max_endpoint_dy_m or endpoint_dx > cfg.jump_max_x_drift_m:
            continue

        alpha_min = (imin - i1) / float(dur_frames)
        y_chord = Y_med[i1] * (1.0 - alpha_min) + Y_med[i2] * alpha_min
        dip_m = float(y_chord - Y_med[imin])
        roundtrip_mps = (2.0 * dip_m) / max(dur_s, 1e-6)

        if dip_m >= eff_min_dip and roundtrip_mps >= cfg.jump_min_roundtrip_mps:
            for k in range(i1 + 1, i2):
                a = (k - i1) / float(dur_frames)
                X[k] = X[i1] * (1.0 - a) + X[i2] * a
                Y[k] = Y[i1] * (1.0 - a) + Y[i2] * a
                fixed_mask[k] = True

    return X, Y, fixed_mask


# ==============================================================================
# T4: NỘI SUY KHOẢNG RỚT ĐIỂM NGẮN
# ==============================================================================

def interpolate_short_gaps(
    X_m: np.ndarray,
    Y_m: np.ndarray,
    fps: float,
    cfg: TV3Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = X_m.astype(np.float64).copy()
    Y = Y_m.astype(np.float64).copy()
    n = len(X)
    interp_mask = np.zeros(n, dtype=bool)
    max_gap_frames = max(1, int(round(cfg.max_interp_gap_s * fps)))

    missing = np.isnan(X) | np.isnan(Y)
    for s, e in _contiguous_runs(missing):
        gap_len = e - s
        if gap_len <= max_gap_frames and s > 0 and e < n:
            x0, y0 = X[s - 1], Y[s - 1]
            x1, y1 = X[e], Y[e]
            span = float(gap_len + 1)
            for k in range(s, e):
                a = (k - s + 1) / span
                X[k] = x0 * (1.0 - a) + x1 * a
                Y[k] = y0 * (1.0 - a) + y1 * a
                interp_mask[k] = True

    return X, Y, interp_mask


# ==============================================================================
# T5: KALMAN + RTS SMOOTHER 2 CHIỀU THÍCH NGHI ĐỘ SÂU Y_m (JACOBIAN H_m) & FPS
# ==============================================================================

def _homography_jacobian_cov(
    H_m: np.ndarray,
    H_m_inv: np.ndarray,
    xm: float,
    ym: float,
    pixel_sigma: float,
    conf: float,
    min_std: float = 0.05,
    max_std: float = 0.65,
) -> np.ndarray:
    """
    Tính ma trận hiệp phương sai sai số đo 2x2 trên mặt sân (mét^2) tại vị trí (xm, ym)
    bằng luật truyền sai số bậc nhất qua Jacobian của phép chiếu Homography H_m:
        R_k = (sigma_px^2 / conf) * J(u, v) @ J(u, v)^T
    -> Tự động phản ánh hiện tượng phối cảnh (gần lưới sai số phóng đại 2-3x so với cuối sân!).
    """
    # Quy ngược (xm, ym) -> (u, v) trên ảnh gốc để tính Jacobian chính xác ngay tại điểm đó
    p_inv = H_m_inv @ np.array([xm, ym, 1.0], dtype=np.float64)
    w_inv = p_inv[2] if abs(p_inv[2]) > 1e-12 else 1e-12
    u, v = p_inv[0] / w_inv, p_inv[1] / w_inv

    p = H_m @ np.array([u, v, 1.0], dtype=np.float64)
    w = p[2] if abs(p[2]) > 1e-12 else 1e-12
    J = np.array([
        [(H_m[0, 0] - xm * H_m[2, 0]) / w, (H_m[0, 1] - xm * H_m[2, 1]) / w],
        [(H_m[1, 0] - ym * H_m[2, 0]) / w, (H_m[1, 1] - ym * H_m[2, 1]) / w],
    ], dtype=np.float64)
    c = max(0.25, float(conf)) if conf > 0 else 0.5
    R = ((pixel_sigma ** 2) / c) * (J @ J.T)
    # Kẹp trị riêng an toàn tránh R quá bé hoặc nổ số học
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.clip(eigvals, min_std ** 2, max_std ** 2)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def _kalman_rts_segment(
    xs: np.ndarray,
    ys: np.ndarray,
    confs: np.ndarray,
    dt: float,
    accel_std: float,
    meas_std: float,
    H_m: np.ndarray | None = None,
    H_m_inv: np.ndarray | None = None,
    depth_adaptive: bool = False,
    pixel_sigma: float = 5.5,
) -> tuple[np.ndarray, np.ndarray]:
    T = len(xs)
    if T <= 2:
        return xs.copy(), ys.copy()

    F = np.array([
        [1.0, 0.0, dt,  0.0],
        [0.0, 1.0, 0.0, dt ],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    q = accel_std ** 2
    dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
    Q = q * np.array([
        [0.25 * dt4, 0.0,        0.5 * dt3, 0.0      ],
        [0.0,        0.25 * dt4, 0.0,       0.5 * dt3],
        [0.5 * dt3,  0.0,        dt2,       0.0      ],
        [0.0,        0.5 * dt3,  0.0,       dt2      ],
    ], dtype=np.float64)

    H_obs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    I4 = np.eye(4, dtype=np.float64)
    base_r = meas_std ** 2
    use_jac = depth_adaptive and (H_m is not None) and (H_m_inv is not None)

    x_filt = np.zeros((T, 4), dtype=np.float64)
    P_filt = np.zeros((T, 4, 4), dtype=np.float64)
    x_pred = np.zeros((T, 4), dtype=np.float64)
    P_pred = np.zeros((T, 4, 4), dtype=np.float64)

    x_cur = np.array([xs[0], ys[0], 0.0, 0.0], dtype=np.float64)
    P_cur = np.diag([base_r, base_r, 4.0, 4.0])
    x_filt[0], P_filt[0] = x_cur, P_cur
    x_pred[0], P_pred[0] = x_cur, P_cur

    for k in range(1, T):
        xp = F @ x_cur
        Pp = F @ P_cur @ F.T + Q
        x_pred[k], P_pred[k] = xp, Pp

        if not (np.isnan(xs[k]) or np.isnan(ys[k])):
            if use_jac:
                R = _homography_jacobian_cov(H_m, H_m_inv, xs[k], ys[k], pixel_sigma, confs[k])
            else:
                c = max(0.25, float(confs[k])) if confs[k] > 0 else 0.5
                R = (base_r / c) * np.eye(2, dtype=np.float64)
            z = np.array([xs[k], ys[k]], dtype=np.float64)
            y_innov = z - H_obs @ xp
            S = H_obs @ Pp @ H_obs.T + R
            K = Pp @ H_obs.T @ np.linalg.inv(S)
            x_cur = xp + K @ y_innov
            IKH = I4 - K @ H_obs
            P_cur = IKH @ Pp @ IKH.T + K @ R @ K.T
        else:
            x_cur, P_cur = xp, Pp

        x_filt[k], P_filt[k] = x_cur, P_cur

    x_smooth = x_filt.copy()
    for k in range(T - 2, -1, -1):
        C = P_filt[k] @ F.T @ np.linalg.inv(P_pred[k + 1] + 1e-9 * I4)
        x_smooth[k] = x_filt[k] + C @ (x_smooth[k + 1] - x_pred[k + 1])

    return x_smooth[:, 0], x_smooth[:, 1]


def kalman_rts_smooth_2d(
    X_m: np.ndarray,
    Y_m: np.ndarray,
    conf: np.ndarray,
    fps: float,
    cfg: TV3Config,
    H_m: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Làm mượt 2 chiều Kalman + RTS zero-lag trên từng đoạn liên tục.
    Vòng 2C: tự bỏ qua nếu fps < cfg.kalman_min_fps (VD: 2 FPS thưa) để không cắt đỉnh đổi hướng.
    """
    X_out = X_m.astype(np.float64).copy()
    Y_out = Y_m.astype(np.float64).copy()
    if not cfg.enable_smoothing or float(fps) < float(cfg.kalman_min_fps):
        return X_out, Y_out

    H_m_inv = np.linalg.inv(H_m) if (H_m is not None and cfg.kalman_depth_adaptive) else None
    dt = 1.0 / float(fps)
    valid = (~np.isnan(X_out)) & (~np.isnan(Y_out))
    for s, e in _contiguous_runs(valid):
        sx, sy = _kalman_rts_segment(
            X_out[s:e], Y_out[s:e], conf[s:e],
            dt=dt,
            accel_std=cfg.kalman_accel_std,
            meas_std=cfg.kalman_meas_std,
            H_m=H_m,
            H_m_inv=H_m_inv,
            depth_adaptive=cfg.kalman_depth_adaptive,
            pixel_sigma=cfg.kalman_pixel_sigma,
        )
        X_out[s:e] = sx
        Y_out[s:e] = sy

    return X_out, Y_out


# ==============================================================================
# T6: LỌC KHOẢNG CHẾT & CHỐT MỐC 10 PHÚT THÔNG MINH (VÒNG 2D — BỎ INTRO ĐẦU VIDEO)
# ==============================================================================

def detect_dead_time_mask(
    X_m: np.ndarray,
    Y_m: np.ndarray,
    time_s: np.ndarray,
    fps: float,
    cfg: TV3Config,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(X_m)
    has_pos = (~np.isnan(X_m)) & (~np.isnan(Y_m))
    reasons = np.full(n, "ok", dtype=object)
    reasons[~has_pos] = "replay_or_missing"

    if not cfg.enable_dead_time_filter:
        is_valid = has_pos.copy()
    else:
        is_active = has_pos.copy()

        # 1. Rời khỏi vùng sân thi đấu kéo dài (lau mồ hôi / đổi cầu / nghỉ giữa set)
        px0, px1 = cfg.play_x_bounds
        py0, py1 = cfg.play_y_bounds
        outside_play = has_pos & ((X_m < px0) | (X_m > px1) | (Y_m < py0) | (Y_m > py1))
        min_out_frames = max(1, int(round(cfg.out_of_play_max_s * fps)))
        for s, e in _contiguous_runs(outside_play):
            if (e - s) >= min_out_frames:
                is_active[s:e] = False
                reasons[s:e] = "off_court_rest"

        # 2. Vận tốc tức thời
        dt = 1.0 / float(fps)
        speed = np.zeros(n, dtype=np.float64)
        for s, e in _contiguous_runs(has_pos):
            if e - s >= 2:
                sp = np.hypot(np.diff(X_m[s:e]), np.diff(Y_m[s:e])) / dt
                speed[s + 1 : e] = sp
                speed[s] = sp[0]

        # 3. Cửa sổ trượt phát hiện đứng yên / chờ phát cầu
        half_w = max(1, int(round(0.5 * cfg.dead_window_s * fps)))
        low_activity = np.zeros(n, dtype=bool)
        for i in range(n):
            if not is_active[i]:
                continue
            lo = max(0, i - half_w)
            hi = min(n, i + half_w + 1)
            sub_valid = is_active[lo:hi]
            if np.mean(sub_valid) < 0.5:
                low_activity[i] = True
                continue
            mean_v = float(np.mean(speed[lo:hi][sub_valid]))
            pos_std = float(np.hypot(np.std(X_m[lo:hi][sub_valid]), np.std(Y_m[lo:hi][sub_valid])))
            if mean_v < cfg.dead_speed_low_mps and pos_std < cfg.dead_pos_std_low_m:
                low_activity[i] = True

        is_active[low_activity] = False
        reasons[low_activity] = "dead_time_idle"

        # 4. Closing 1D giữ split-step ngắn giữa pha cầu
        max_close_frames = max(1, int(round(cfg.rally_close_gap_s * fps)))
        for s, e in _contiguous_runs(~is_active):
            if (e - s) <= max_close_frames and s > 0 and e < n and np.all(has_pos[s:e]):
                is_active[s:e] = True
                reasons[s:e] = "ok"

        # 5. Opening 1D loại mẩu nhiễu ngắn giữa 2 khoảng nghỉ
        min_rally_frames = max(1, int(round(cfg.min_rally_dur_s * fps)))
        for s, e in _contiguous_runs(is_active):
            if (e - s) < min_rally_frames:
                is_active[s:e] = False
                reasons[s:e] = "short_fragment"

        is_valid = is_active

    # 6. Chốt mốc 10 phút thông minh (Vòng 2D: bỏ đoạn intro/trống đầu video nếu skip_leading_intro=True)
    if cfg.target_duration_s is not None and n > 0:
        if cfg.duration_mode == "video_time":
            valid_indices = np.nonzero(is_valid)[0]
            if cfg.skip_leading_intro and len(valid_indices) > 0:
                t0 = float(time_s[valid_indices[0]])
            else:
                t0 = float(time_s[0])
            over = (time_s - t0) > float(cfg.target_duration_s)
            is_valid[over] = False
            reasons[over] = "after_target_duration"
        elif cfg.duration_mode == "active_play":
            cum_active_s = np.cumsum(is_valid.astype(np.float64)) / float(fps)
            over = cum_active_s > float(cfg.target_duration_s)
            is_valid[over] = False
            reasons[over] = "after_target_duration"

    return is_valid, reasons
