r"""
Khâu 1 (TV1) — Cầu nối tự động định vị sân & trích xuất nền sân trống B cho hệ thống nhóm.
Sử dụng lõi MatrixCourtLineDetector (v2 bất biến màu sân, 0% pretrained, 127 KB) + validate_bwf_geometry
của TV1 (Linetracking), kết hợp tách nền 2 lượt lọc cảnh cắt/replay & xuất đồng thời:
  1) `<video_id>_bg.png`                — Ảnh nền sân trống B sạch bóng VĐV & replay cho TV2/TV3
  2) `<video_id>_tv1_handoff.json`      — Chuẩn bàn giao gốc TV1 (gốc Y=0 tại chân lưới, 0..6.70m)
  3) `<video_id>_homography.json`       — Chuẩn tương thích trực tiếp TV2 (`run_heatmap.py`, Y=0..13.40m) & TV3
  4) `check_homography_<video_id>.jpg`  — Ảnh kiểm chứng vẽ ngược vạch sân BWF lên ảnh nền B

Mô hình gốc `models/near_court_matrix.npz` luôn được mở ở chế độ CHỈ ĐỌC (clone trong RAM khi cần auto-adapt),
tuyệt đối không bao giờ bị ghi đè làm hỏng trọng số gốc.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from court_line_matrix import (
    CourtLineConfig,
    MatrixCourtLineDetector,
    build_2pass_clean_background,
    export_court_handoff,
    interactive_manual_4point_calibration,
    project_point_homography,
    reconstruct_standard_half_court,
    render_camera_reprojection,
    save_image,
    validate_bwf_geometry,
)
from court_line_matrix.manual_calibration import build_calibration_from_4points

NET_Y_M = 6.70
COURT_W_M = 6.10
COURT_L_M = 13.40
TRAM_M = 0.46
SHORT_SRV_M = 1.98
LONG_DBL_M = 0.76
BG_FILTER_VERSION = 2


def sample_court_frames_filtering_replays(
    video_path: Path,
    num_samples: int = 90,
    max_keep: int = 30,
) -> tuple[list[np.ndarray], float, tuple[int, int]]:
    """
    Lấy mẫu đều trên toàn video (mặc định 90 khung), tìm đúng cụm camera toàn sân cố định
    bằng ngưỡng khoảng cách L1 tuyệt đối (thay vì mốc phần trăm cố định 45%), nhờ vậy ngay cả
    khi video có tới 70–85% là cảnh cận mặt / quay chậm (replay) thì ảnh nền 2-pass vẫn sạch
    100% không bị trộn khung cắt cảnh.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0:
        frames: list[np.ndarray] = []
        while len(frames) < num_samples:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
    else:
        lo = min(total_frames - 1, int(round(0.02 * total_frames)))
        hi = max(lo + 1, int(round(0.98 * total_frames)))
        idxs = np.linspace(lo, hi, min(num_samples, max(1, hi - lo + 1)), dtype=int)
        frames = []
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
        cap.release()

    if len(frames) < 3:
        raise RuntimeError(f"Chi doc duoc {len(frames)} frame tu video {video_path}")

    # Pass 0: Tìm cụm camera toàn sân cố định lớn nhất bằng khoảng cách L1 tuyệt đối (chống video >50% replay!)
    n = len(frames)
    if n >= 6:
        smalls = np.stack(
            [cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames],
            axis=0,
        )
        flat = smalls.reshape(n, -1)
        D = np.empty((n, n), dtype=np.float32)
        for i in range(n):
            D[i] = np.mean(np.abs(flat - flat[i]), axis=1)

        best_anchor = -1
        best_inliers: np.ndarray | None = None
        used_radius = 14.0
        for radius in (14.0, 18.0, 22.0):
            cand_best = -1
            cand_cnt = -1
            cand_mean = 1e9
            for i in range(n):
                inl = np.where(D[i] <= radius)[0]
                if len(inl) < 3:
                    continue
                # Bỏ qua cụm màn hình tĩnh hoàn toàn (bảng điểm/màn hình đen đứng yên 0 chuyển động)
                non_self = inl[inl != i]
                med_d = float(np.median(D[i, non_self])) if len(non_self) else 0.0
                if med_d < 0.35 and len(inl) < n // 2:
                    continue
                mean_d = float(np.mean(D[i, inl]))
                if (len(inl) > cand_cnt) or (len(inl) == cand_cnt and mean_d < cand_mean):
                    cand_best = i
                    cand_cnt = len(inl)
                    cand_mean = mean_d
            if cand_best >= 0 and cand_cnt >= min(6, max(3, n // 10)):
                best_anchor = cand_best
                best_inliers = np.where(D[best_anchor] <= radius)[0]
                used_radius = radius
                break

        if best_anchor < 0 or best_inliers is None or len(best_inliers) < 3:
            # Fallback an toàn nếu video có ánh sáng dao động mạnh
            k_nb = max(3, min(8, n // 3))
            scores = np.array([float(np.mean(np.partition(D[i], k_nb)[:k_nb])) for i in range(n)])
            best_anchor = int(np.argmin(scores))
            d_anchor = D[best_anchor]
            final_thresh = min(26.0, max(14.0, float(np.partition(d_anchor, k_nb)[k_nb]) * 1.35))
            keep_idx = np.where(d_anchor <= final_thresh)[0]
            if len(keep_idx) < 3:
                keep_idx = np.argsort(d_anchor)[: max(3, min(6, n))]
            med_in = float(np.median(d_anchor[keep_idx]))
        else:
            d_anchor = D[best_anchor]
            non_self = best_inliers[best_inliers != best_anchor]
            med_in = float(np.median(d_anchor[non_self])) if len(non_self) else 0.0
            final_thresh = min(max(18.0, used_radius), max(11.0, med_in * 1.75))
            keep_idx = np.where(d_anchor <= final_thresh)[0]
            if len(keep_idx) < 4:
                keep_idx = best_inliers

        # Chọn rải đều tối đa max_keep khung để VĐV đứng ở nhiều vị trí khác nhau -> xóa bóng người sạch tuyệt đối
        n_clean_total = len(keep_idx)
        if n_clean_total > max_keep:
            pick = np.linspace(0, n_clean_total - 1, max_keep, dtype=int)
            keep_idx = keep_idx[pick]

        print(
            f"    [TV1 BG] Chon {len(keep_idx)}/{n} khung toan san sach (cum tinh {n_clean_total}/{n}, "
            f"L1 <= {final_thresh:.1f}, med={med_in:.1f}) | loai {n - n_clean_total} khung replay/cat canh",
            flush=True,
        )
        clean_frames = [frames[int(i)] for i in keep_idx]
    else:
        clean_frames = frames

    return clean_frames, fps, (w, h)


def _try_detect_and_validate(detector: MatrixCourtLineDetector, bg: np.ndarray):
    res = detector.detect(bg, use_cached_court_mask=True)
    recon = None
    if len(res.horizontal_lines) >= 2 and len(res.vertical_lines) >= 2 and res.corners is not None:
        try:
            recon = reconstruct_standard_half_court(res, pixels_per_meter=100.0, padding_px=50)
        except Exception:
            recon = None
    val = validate_bwf_geometry(res, recon)
    return res, recon, val


def _build_tv2_compat_homography_dict(
    video_id: str,
    bg_path: Path,
    img_w: int,
    img_h: int,
    fps: float,
    H_near_i2c: np.ndarray,
    validation: Any,
    calibration_source: str,
) -> dict[str, Any]:
    """
    Chuyển chính xác ma trận H của TV1 (gốc Y=0 tại chân lưới, nửa sân gần 0..6.70m)
    sang hệ trục toàn sân của TV2 (`run_heatmap.py`: gốc Y=0 cuối sân xa, nửa sân gần 6.70..13.40m)
    bằng phép tịnh tiến thuần túy Y_full = Y_near + 6.70 m (giữ nguyên 100% Jacobian & độ chính xác).
    """
    T_near_to_full = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, NET_Y_M],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_full_i2c = T_near_to_full @ np.asarray(H_near_i2c, dtype=np.float64)
    if abs(H_full_i2c[2, 2]) > 1e-12:
        H_full_i2c = H_full_i2c / H_full_i2c[2, 2]
    H_full_c2i = np.linalg.inv(H_full_i2c)
    if abs(H_full_c2i[2, 2]) > 1e-12:
        H_full_c2i = H_full_c2i / H_full_c2i[2, 2]

    # 6 standard doubles6 points in TV2 full-court coordinates + their exact image projections
    court_pts_6 = [
        [0.0, 0.0],
        [COURT_W_M, 0.0],
        [0.0, NET_Y_M + SHORT_SRV_M],
        [COURT_W_M, NET_Y_M + SHORT_SRV_M],
        [0.0, COURT_L_M],
        [COURT_W_M, COURT_L_M],
    ]
    img_pts_6 = [list(project_point_homography(H_full_c2i, xm, ym)) for xm, ym in court_pts_6]

    def _local_scale(xm: float, ym: float) -> dict[str, float]:
        u0, v0 = project_point_homography(H_full_c2i, xm, ym)
        x1, y1 = project_point_homography(H_full_i2c, u0 + 1.0, v0)
        x2, y2 = project_point_homography(H_full_i2c, u0, v0 + 1.0)
        return {
            "x": round(float(np.hypot(x1 - xm, y1 - ym) * 100.0), 4),
            "y": round(float(np.hypot(x2 - xm, y2 - ym) * 100.0), 4),
        }

    sc_mid = _local_scale(COURT_W_M / 2.0, 10.0)
    sc_base = _local_scale(COURT_W_M / 2.0, COURT_L_M)
    cm_per_px_avg = 0.5 * (sc_mid["x"] + sc_mid["y"])
    est_reproj_cm_mean = float(validation.mean_reprojection_error_px) * cm_per_px_avg
    est_reproj_cm_max = float(validation.max_reprojection_error_px) * cm_per_px_avg

    return {
        "video_id": video_id,
        "bg_path": str(bg_path),
        "img_w": int(img_w),
        "img_h": int(img_h),
        "fps": round(float(fps), 4),
        "preset": "tv1_auto_matrix_v2",
        "calibration_source": calibration_source,
        "tv1_validation": validation.to_dict(),
        "court_dims_m": {
            "width_doubles": COURT_W_M,
            "length": COURT_L_M,
            "tramline": TRAM_M,
            "width_singles": round(COURT_W_M - 2 * TRAM_M, 2),
            "net_y": NET_Y_M,
            "short_service_from_net": SHORT_SRV_M,
            "doubles_long_from_baseline": LONG_DBL_M,
        },
        "image_points_px": [[round(float(x), 2), round(float(y), 2)] for x, y in img_pts_6],
        "court_points_m": court_pts_6,
        "H_img_to_court": H_full_i2c.tolist(),
        "H_court_to_img": H_full_c2i.tolist(),
        "reproj_err_cm_dlt": {
            "mean": round(est_reproj_cm_mean, 4),
            "max": round(est_reproj_cm_max, 4),
        },
        "reproj_err_px_dlt": {
            "mean": round(float(validation.mean_reprojection_error_px), 4),
            "max": round(float(validation.max_reprojection_error_px), 4),
        },
        "cm_per_px_near_mid": sc_mid,
        "cm_per_px_near_base": sc_base,
    }


def _line_x_at_y(ln: Any, y: float) -> float:
    th = float(np.deg2rad(ln.theta_deg))
    c, s = float(np.cos(th)), float(np.sin(th))
    if abs(c) < 1e-6:
        return 0.0
    return (float(ln.rho) - y * s) / c


def _fit_horizontal_line_endpoints(
    resp: np.ndarray,
    y_center: int,
    ld: Any,
    rd: Any,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Tinh chỉnh nhẹ độ nghiêng vạch ngang quanh y_center để bám chính xác cả camera hơi nghiêng."""
    h_img, w_img = resp.shape[:2]
    x_l = _line_x_at_y(ld, float(y_center))
    x_r = _line_x_at_y(rd, float(y_center))
    xs_fit: list[float] = []
    ys_fit: list[float] = []
    y_lo = max(0, y_center - 5)
    y_hi = min(h_img, y_center + 6)
    x_lo = max(0, int(round(min(x_l, x_r) + 12)))
    x_hi = min(w_img - 1, int(round(max(x_l, x_r) - 12)))
    if x_hi > x_lo + 40 and y_hi > y_lo:
        strip = resp[y_lo:y_hi, x_lo:x_hi]
        col_max = strip.max(axis=0)
        thr = max(4.0, float(np.percentile(col_max, 55)))
        for ci in range(0, x_hi - x_lo, 4):
            if col_max[ci] >= thr:
                sub_y = int(np.argmax(strip[:, ci])) + y_lo
                xs_fit.append(float(x_lo + ci))
                ys_fit.append(float(sub_y))
    if len(xs_fit) >= 12:
        xs_arr = np.asarray(xs_fit, dtype=np.float64)
        ys_arr = np.asarray(ys_fit, dtype=np.float64)
        # Loại điểm nhiễu bằng trung vị (IRLS 2 vòng) để tránh logo HSBC ở giữa kéo lệch đường
        m, b = 0.0, float(np.median(ys_arr))
        for _ in range(2):
            resid = np.abs(ys_arr - (m * xs_arr + b))
            inl = resid <= max(2.0, float(np.median(resid)) * 2.0)
            if int(inl.sum()) >= 8:
                m, b = np.polyfit(xs_arr[inl], ys_arr[inl], 1)
        if abs(m) <= 0.06:  # Chỉ nhận độ nghiêng hợp lý <= ~3.4 độ
            yl = float(m * x_l + b)
            yr = float(m * x_r + b)
            return (_line_x_at_y(ld, yl), yl), (_line_x_at_y(rd, yr), yr)
    return (x_l, float(y_center)), (x_r, float(y_center))


def _refine_by_bwf_cross_ratio(
    work_bgr: np.ndarray,
    det: MatrixCourtLineDetector,
    res_raw: Any,
    scale_x: float,
    scale_y: float,
    native_shape: tuple[int, int],
):
    """
    Tinh chỉnh tự động 3 vạch ngang (short_service=1.98m, doubles_long=5.94m, baseline=6.70m)
    bằng tỉ số kép phối cảnh chuẩn BWF (0% pretrained, không cần bấm tay) khi góc máy thấp
    hoặc có logo lớn khiến TV1 bắt nhầm vạch giao cầu sân xa.
    """
    ld = res_raw.get_line("left_doubles_sideline") if hasattr(res_raw, "get_line") else None
    rd = res_raw.get_line("right_doubles_sideline") if hasattr(res_raw, "get_line") else None
    if ld is None or rd is None:
        return None

    h_img, w_img = work_bgr.shape[:2]
    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    w_h = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, k_v)
    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    white_w = np.clip((L - 120.0) / 80.0, 0.0, 1.0) * np.clip((185.0 - hsv[:, :, 1].astype(np.float32)) / 145.0, 0.2, 1.0)
    resp = w_h * white_w

    profile = np.zeros(h_img, dtype=np.float32)
    for y in range(int(h_img * 0.34), h_img - 2):
        x1 = int(round(max(0, min(w_img - 1, _line_x_at_y(ld, float(y))))))
        x2 = int(round(max(0, min(w_img - 1, _line_x_at_y(rd, float(y))))))
        if x2 - x1 > int(w_img * 0.12):
            row = resp[y, x1:x2]
            profile[y] = float(np.percentile(row, 45)) + 0.5 * float(np.mean(row > 8.0)) * 20.0

    peaks: list[tuple[int, float]] = []
    for y in range(int(h_img * 0.36), h_img - 3):
        if profile[y] > 3.5 and profile[y] == float(np.max(profile[max(0, y - 8) : min(h_img, y + 9)])):
            peaks.append((y, float(profile[y])))
    peaks.sort(key=lambda t: t[1], reverse=True)
    cand_ys = set(p[0] for p in peaks[:12])
    for hl in getattr(res_raw, "horizontal_lines", []):
        hy = int(round(float(hl.rho)))
        if int(h_img * 0.36) <= hy < h_img - 3:
            cand_ys.add(hy)
    top_ys = sorted(cand_ys)
    if len(top_ys) < 3:
        return None

    # Kiểm tra chéo với vạch giữa sân (nếu TV1 đã bắt được) để loại tuyệt đối các tổ hợp giả
    center_ln = res_raw.get_line("center_line") if hasattr(res_raw, "get_line") else None

    best: tuple[float, int, int, int, float] | None = None
    for i in range(len(top_ys)):
        for j in range(i + 1, len(top_ys)):
            for k in range(j + 1, len(top_ys)):
                ys, yd, yb = top_ys[i], top_ys[j], top_ys[k]
                if yb - ys < int(h_img * 0.18) or yb - yd < int(h_img * 0.025) or yd - ys < int(h_img * 0.10):
                    continue
                pts_img = np.array(
                    [
                        [_line_x_at_y(ld, float(ys)), float(ys)],
                        [_line_x_at_y(rd, float(ys)), float(ys)],
                        [_line_x_at_y(rd, float(yb)), float(yb)],
                        [_line_x_at_y(ld, float(yb)), float(yb)],
                    ],
                    dtype=np.float32,
                )
                if pts_img[1, 0] - pts_img[0, 0] < 80 or pts_img[2, 0] - pts_img[3, 0] <= pts_img[1, 0] - pts_img[0, 0]:
                    continue
                pts_crt = np.array([[0.0, 1.98], [6.10, 1.98], [6.10, 6.70], [0.0, 6.70]], dtype=np.float32)
                H_i2c = cv2.getPerspectiveTransform(pts_img, pts_crt)
                mx = 0.5 * (_line_x_at_y(ld, float(yd)) + _line_x_at_y(rd, float(yd)))
                p_d = H_i2c @ np.array([mx, float(yd), 1.0])
                if abs(float(p_d[2])) < 1e-8:
                    continue
                y_d_m = float(p_d[1] / p_d[2])
                err_d = abs(y_d_m - 5.94)
                if err_d > 0.12:
                    continue
                try:
                    H_c2i = np.linalg.inv(H_i2c)
                except np.linalg.LinAlgError:
                    continue
                p_net = H_c2i @ np.array([3.05, 0.0, 1.0])
                if abs(float(p_net[2])) < 1e-8:
                    continue
                y_net_px = float(p_net[1] / p_net[2])
                if not (h_img * 0.22 < y_net_px < ys - 20):
                    continue
                if center_ln is not None:
                    cx = _line_x_at_y(center_ln, float(yd))
                    p_c = H_i2c @ np.array([cx, float(yd), 1.0])
                    if abs(float(p_c[0] / p_c[2]) - 3.05) > 0.18:
                        continue
                score = float(profile[ys] + profile[yd] + profile[yb]) - err_d * 140.0
                if best is None or score > best[0]:
                    best = (score, ys, yd, yb, err_d)

    if best is None:
        return None

    _, ys, yd, yb, err_d = best
    tl_w, tr_w = _fit_horizontal_line_endpoints(resp, ys, ld, rd)
    bl_w, br_w = _fit_horizontal_line_endpoints(resp, yb, ld, rd)
    corners_native = [
        (tl_w[0] / scale_x, tl_w[1] / scale_y),
        (tr_w[0] / scale_x, tr_w[1] / scale_y),
        (br_w[0] / scale_x, br_w[1] / scale_y),
        (bl_w[0] / scale_x, bl_w[1] / scale_y),
    ]
    res_new, recon_new = build_calibration_from_4points(
        corners_native,
        image_shape=native_shape,
        config=det.config,
        pixels_per_meter=100.0,
        padding_px=50,
    )
    val_new = validate_bwf_geometry(res_new, recon_new)
    if val_new.is_valid:
        print(
            f"    [TV1 BWF-CROSS-RATIO OK] Tu dong khop lai 3 vach ngang chuan BWF "
            f"(ys={ys}, yd={yd}, yb={yb}, sai so vach doi={err_d*100:.1f}cm) -> KHONG can bam tay!",
            flush=True,
        )
        return res_new, recon_new, val_new
    return None


def _scale_detection_to_native(
    res_up: Any,
    det: MatrixCourtLineDetector,
    scale_x: float,
    scale_y: float,
    native_shape: tuple[int, int],
):
    """Quy đổi kết quả dò sân từ ảnh phóng đại 720p về đúng hệ tọa độ độ phân giải gốc."""
    if res_up.corners is None:
        return None
    corners_native = [
        (res_up.corners.top_left[0] / scale_x, res_up.corners.top_left[1] / scale_y),
        (res_up.corners.top_right[0] / scale_x, res_up.corners.top_right[1] / scale_y),
        (res_up.corners.bottom_right[0] / scale_x, res_up.corners.bottom_right[1] / scale_y),
        (res_up.corners.bottom_left[0] / scale_x, res_up.corners.bottom_left[1] / scale_y),
    ]
    res_nat, recon_nat = build_calibration_from_4points(
        corners_native,
        image_shape=native_shape,
        config=det.config,
        pixels_per_meter=100.0,
        padding_px=50,
    )
    return res_nat, recon_nat, validate_bwf_geometry(res_nat, recon_nat)


def run_tv1_auto_calibration(
    video_path: str | Path,
    video_id: str,
    out_dir: str | Path,
    model_path: str | Path | None = None,
    allow_manual_fallback: bool = True,
    adapt_epochs: int = 180,
) -> dict[str, Any]:
    """
    Chạy trọn vẹn Khâu 1 (TV1) trực tiếp từ 1 video `.mp4` bất kỳ:
      Video -> Lọc replay & tách nền 2-pass B -> MatrixCourtLineDetector v2 (base -> auto-adapt clone
      -> manual 4-point fallback nếu cần) -> Xuất đủ bg.png, tv1_handoff.json, homography.json & ảnh kiểm chứng.
    """
    t0 = time.perf_counter()
    vpath = Path(video_path)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    mpath = Path(model_path) if model_path else (REPO_ROOT / "models" / "near_court_matrix.npz")

    print(f">>> [STAGE TV1] Dang trich nen san trong B (2-pass loc replay) tu {vpath.name}...", flush=True)
    clean_frames, fps, (img_w, img_h) = sample_court_frames_filtering_replays(vpath, num_samples=90, max_keep=30)
    bg = build_2pass_clean_background(clean_frames, max_frames=30)

    bg_png_path = odir / f"{video_id}_bg.png"
    save_image(bg_png_path, bg)

    # Load frozen TV1 base model (READ-ONLY clone per video -> NEVER overwrites base .npz!)
    if mpath.is_file():
        base_det = MatrixCourtLineDetector.load_model(mpath)
        det = base_det.clone()
    else:
        det = MatrixCourtLineDetector(CourtLineConfig())

    # Chuẩn hóa ảnh về bề rộng 1280px khi video quá nhỏ (<1000px: 360p/480p) hoặc quá lớn (>1600px: 1080p/4K)
    # để bộ lọc Hough/MLP và tỉ số kép BWF luôn chạy ở cùng tỷ lệ chuẩn 720p, rồi quy đổi về đúng cỡ gốc.
    if img_w < 1000 or img_w > 1600:
        scale_up = 1280.0 / float(img_w)
        work_w = 1280
        work_h = int(round(img_h * scale_up))
        scale_x = work_w / float(img_w)
        scale_y = work_h / float(img_h)
        interp = cv2.INTER_CUBIC if scale_up > 1.0 else cv2.INTER_AREA
        work_bg = cv2.resize(bg, (work_w, work_h), interpolation=interp)
        work_frames = [cv2.resize(fr, (work_w, work_h), interpolation=interp) for fr in clean_frames]
        print(f"    [TV1] Chuan hoa anh do vach ({img_w}x{img_h} -> {work_w}x{work_h}) de khop ty le chuan 720p.", flush=True)
    else:
        scale_x = 1.0
        scale_y = 1.0
        work_bg = bg
        work_frames = clean_frames

    det.background = work_bg
    det.court_interior_mask_roi = None
    det.calibrate_for_video([work_bg])

    print(f">>> [STAGE TV1] Dang tu dong do vach san BWF (MatrixMLP v2 + Matrix Hough)...", flush=True)
    calibration_source = "tv1_auto_base_model"
    res_w, recon_w, validation = _try_detect_and_validate(det, work_bg)
    res, recon = res_w, recon_w

    if validation.is_valid and (scale_x != 1.0 or scale_y != 1.0):
        scaled = _scale_detection_to_native(res_w, det, scale_x, scale_y, (img_h, img_w))
        if scaled is not None:
            res, recon, validation = scaled

    # Bước tự động 2: Nếu vạch ngang bị bắt nhầm (VD vạch giao cầu sân xa trên logo HSBC),
    # tự giải lại bằng tỉ số kép phối cảnh chuẩn BWF (1.98m / 5.94m / 6.70m) -> 0% bấm tay!
    if not validation.is_valid:
        refined = _refine_by_bwf_cross_ratio(work_bg, det, res_w, scale_x, scale_y, (img_h, img_w))
        if refined is not None:
            res, recon, validation = refined
            calibration_source = "tv1_auto_bwf_cross_ratio"

    if not validation.is_valid:
        print(
            f"    [TV1] Base model chua dat cong hinh hoc BWF ({validation.reasons[:2]}) -> "
            f"tu dong thich nghi ban sao trong RAM ({adapt_epochs} epochs, KHONG ghi de model goc)...",
            flush=True,
        )
        det.continue_training_from_frames(work_frames, source_name=video_id, force=True, fine_tune_epochs=adapt_epochs)
        res_ad_w, recon_ad_w, val_ad = _try_detect_and_validate(det, work_bg)
        res_ad, recon_ad = res_ad_w, recon_ad_w
        if val_ad.is_valid and (scale_x != 1.0 or scale_y != 1.0):
            scaled = _scale_detection_to_native(res_ad_w, det, scale_x, scale_y, (img_h, img_w))
            if scaled is not None:
                res_ad, recon_ad, val_ad = scaled
        if not val_ad.is_valid:
            refined_ad = _refine_by_bwf_cross_ratio(work_bg, det, res_ad_w, scale_x, scale_y, (img_h, img_w))
            if refined_ad is not None:
                res_ad, recon_ad, val_ad = refined_ad
                calibration_source = "tv1_auto_adapted_cross_ratio"
        if val_ad.is_valid or val_ad.confidence > validation.confidence:
            res, recon, validation = res_ad, recon_ad, val_ad
            if calibration_source == "tv1_auto_base_model":
                calibration_source = "tv1_auto_in_memory_adapted"

    if not validation.is_valid and allow_manual_fallback:
        print("    [TV1] Tu dong chua dat cong BWF -> bat cua so cham tay du phong 4 goc san...", flush=True)
        pair = interactive_manual_4point_calibration(
            bg,
            config=det.config,
            pixels_per_meter=100.0,
            padding_px=50,
            window_title=f"TV1 Fallback ({video_id}) - Bam 4 goc nua san gan",
        )
        if pair is not None:
            res, recon = pair
            validation = validate_bwf_geometry(res, recon)
            calibration_source = "tv1_manual_4point_fallback"

    if not validation.is_valid or res.homography_img_to_court is None:
        raise RuntimeError(
            f"[TV1 FAIL] Khong hieu chuan duoc san cho '{video_id}'. Ly do: {validation.reasons}"
        )

    # 1. Export TV1 native handoff (origin at Net: Y = 0..6.70m)
    tv1_json_path, _ = export_court_handoff(
        output_dir=odir,
        video_name=vpath.name,
        video_stem=f"{video_id}_tv1_native",
        fps=fps,
        bg_2pass_bgr=bg,
        result=res,
        recon=recon,
        validation=validation,
        calibration_source=calibration_source,
    )

    # 2. Export TV2/TV3-compatible homography JSON (Y_full = 0..13.40m, reproj_err_cm_dlt included)
    H_near = recon.homography_img_to_court if recon is not None else res.homography_img_to_court
    compat_dict = _build_tv2_compat_homography_dict(
        video_id=video_id,
        bg_path=bg_png_path,
        img_w=img_w,
        img_h=img_h,
        fps=fps,
        H_near_i2c=H_near,
        validation=validation,
        calibration_source=calibration_source,
    )
    compat_dict["bg_filter_version"] = BG_FILTER_VERSION
    compat_dict["source_video_name"] = vpath.name
    compat_dict["source_video_size"] = int(vpath.stat().st_size) if vpath.is_file() else 0
    homog_json_path = odir / f"{video_id}_homography.json"
    homog_json_path.write_text(json.dumps(compat_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Visual verification overlay
    check_img_path = odir / f"check_homography_{video_id}.jpg"
    if recon is not None:
        vis = render_camera_reprojection(bg, recon)
    else:
        vis = det.draw_overlay(bg, res)
    font_sc = max(0.38, min(0.72, img_w / 1780.0))
    cv2.putText(
        vis,
        f"TV1 ({calibration_source}) | conf={validation.confidence:.2f} | reproj={validation.mean_reprojection_error_px:.2f}px (~{compat_dict['reproj_err_cm_dlt']['mean']:.2f}cm)",
        (12, max(22, int(img_h * 0.055))),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_sc,
        (0, 255, 255),
        max(1, int(round(font_sc * 2.6))),
        cv2.LINE_AA,
    )
    save_image(check_img_path, vis, quality=92)

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"<<< [STAGE TV1 OK] {video_id} ({img_w}x{img_h} @ {fps:.1f}fps) | nguon={calibration_source} | "
        f"conf={validation.confidence:.2f} | reproj={validation.mean_reprojection_error_px:.2f}px "
        f"(~{compat_dict['reproj_err_cm_dlt']['mean']:.2f}cm) | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "video_id": video_id,
        "bg_path": str(bg_png_path),
        "homography_path": str(homog_json_path),
        "tv1_native_handoff_path": str(tv1_json_path),
        "check_image_path": str(check_img_path),
        "calibration_source": calibration_source,
        "confidence": float(validation.confidence),
        "reproj_err_px": float(validation.mean_reprojection_error_px),
        "reproj_err_cm": float(compat_dict["reproj_err_cm_dlt"]["mean"]),
        "runtime_s": elapsed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="TV1 Auto-Calibration: tu dong tach nen B & tinh Homography BWF tu video .mp4")
    ap.add_argument("--video", required=True, help="Duong dan video .mp4")
    ap.add_argument("--video-id", required=True, help="Ten tran (VD: match4_friend)")
    ap.add_argument("--out-dir", default="", help="Thu muc luu ket qua TV1 (mac dinh: data/calibration)")
    ap.add_argument("--model", default="", help="Duong dan model near_court_matrix.npz")
    ap.add_argument("--no-manual-fallback", action="store_true", help="Tat cua so bam tay du phong")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "data" / "calibration")
    info = run_tv1_auto_calibration(
        video_path=args.video,
        video_id=args.video_id,
        out_dir=out_dir,
        model_path=args.model or None,
        allow_manual_fallback=not args.no_manual_fallback,
    )
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
