r"""
TV3 — Pipeline tổng hợp 6 tầng & CLI chạy 1 lệnh trên MỌI video bất kỳ (Vòng 3).

Hỗ trợ trực tiếp cả CSV lẫn JSON của TV1 và TV2, tự kiểm tra an toàn đầu vào,
nạp cấu hình khóa cứng tv3_locked_config.json, xuất trajectory.csv chuẩn TV4
và tùy chọn vẽ ảnh xem nhanh quỹ đạo + Heatmap sơ bộ.

Ví dụ chạy 1 lệnh (CSV TV1 + CSV TV2):
    py "code TV3\pipeline.py" --tv1-csv tv1_courts.csv --tv2-csv tv2_pred.csv --match-id match2_asia2019 ^
        --video data/match2_asia2019.mp4 --config-json outputs/code_tv3/tv3_locked_config.json ^
        --out-csv outputs/code_tv3/trajectory.csv --out-preview outputs/code_tv3/preview.jpg

Hoặc chạy với JSON:
    py "code TV3\pipeline.py" --tv1-json court_config.json --tv2-json tv2_detections.json --out-csv trajectory.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from contracts import (
    TV1CourtInput,
    TV2FrameDetections,
    TV3Config,
    is_tv2_github_coords_csv,
    load_tv1_from_csv,
    load_tv1_from_json,
    load_tv2_coords_all_csv,
    load_tv2_detections_json,
    load_tv2_from_csv,
    load_tv3_config_json,
    save_tv3_csv,
    validate_and_align_inputs,
)
from projector import run_projection_sequence
from filters import (
    reject_bounds_and_speed_outliers,
    suppress_jump_smash_parallax,
    interpolate_short_gaps,
    kalman_rts_smooth_2d,
    detect_dead_time_mask,
)


def render_quick_preview(arrays: dict[str, np.ndarray], stats: dict[str, Any], out_img_path: str) -> None:
    """Vẽ ảnh kiểm tra nhanh 2 khung: (Trái) Heatmap 2D BWF & (Phải) Quỹ đạo Y_m(t) sau lọc TV3."""
    import cv2
    W, H = 1120, 480
    canvas = np.full((H, W, 3), (22, 25, 32), dtype=np.uint8)

    # Khung trái: Heatmap BWF 6.10m x 6.70m
    x0, y0, cw, ch = 25, 48, 360, 405
    cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + ch), (68, 108, 62), -1)
    cv2.putText(canvas, f"Heatmap 2D BWF (is_valid=1: {stats['valid_ratio_pct']}%)",
                (x0, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 238, 245), 2, cv2.LINE_AA)
    pad = 22
    sx, sy = (cw - 2 * pad) / 6.10, (ch - 2 * pad) / 6.70
    def cp(xm, ym): return (int(round(x0 + pad + xm * sx)), int(round(y0 + pad + ym * sy)))

    valid = arrays["is_valid"] & (~np.isnan(arrays["X_clean"]))
    hm = np.zeros((ch, cw), dtype=np.float32)
    for xm, ym in zip(arrays["X_clean"][valid], arrays["Y_clean"][valid]):
        px, py = cp(xm, ym)
        lx, ly = px - x0, py - y0
        if 0 <= lx < cw and 0 <= ly < ch:
            hm[ly, lx] += 1.0
    hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=18, sigmaY=18)
    if hm.max() > 0:
        hm_col = cv2.applyColorMap(np.uint8(np.clip(hm / hm.max() * 255, 0, 255)), cv2.COLORMAP_JET)
        alpha = np.clip((hm / hm.max()) ** 0.65 * 0.78, 0.0, 0.78)[..., None]
        roi = canvas[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)
        canvas[y0 : y0 + ch, x0 : x0 + cw] = np.clip(roi * (1 - alpha) + hm_col * alpha, 0, 255).astype(np.uint8)

    cv2.rectangle(canvas, cp(0, 0), cp(6.10, 6.70), (255, 255, 255), 2)
    cv2.line(canvas, cp(0.46, 0), cp(0.46, 6.70), (225, 225, 225), 1)
    cv2.line(canvas, cp(5.64, 0), cp(5.64, 6.70), (225, 225, 225), 1)
    cv2.line(canvas, cp(0, 1.98), cp(6.10, 1.98), (255, 255, 255), 2)
    cv2.line(canvas, cp(0, 5.94), cp(6.10, 5.94), (225, 225, 225), 1)
    cv2.line(canvas, cp(3.05, 1.98), cp(3.05, 6.70), (225, 225, 225), 1)

    # Khung phải: Chuỗi Y_m(t) (60 giây đầu hoặc toàn bộ nếu ngắn hơn)
    gx0, gy0, gw, gh = 420, 48, 675, 405
    cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (45, 50, 62), 1)
    t_arr = arrays["time_s"]
    win_n = len(t_arr)
    if win_n > 0 and (t_arr[-1] - t_arr[0]) > 60.0:
        win_n = int(np.searchsorted(t_arr, t_arr[0] + 60.0))
    cv2.putText(canvas, "Quy dao Y_m(t) (Do=Tho H.p | Xanh=Full TV3 is_valid=1)",
                (gx0, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 238, 245), 2, cv2.LINE_AA)

    def mt(i): return int(gx0 + (i / max(1, win_n - 1)) * gw)
    def my(ym): return int(gy0 + (np.clip(ym, -0.3, 7.6) + 0.3) / 7.9 * gh)
    for ym, txt in [(0.0, "0m"), (1.98, "2.0m"), (6.70, "6.7m")]:
        py = my(ym)
        cv2.line(canvas, (gx0, py), (gx0 + gw, py), (65, 70, 82), 1)
        cv2.putText(canvas, txt, (gx0 + 4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 175, 185), 1)

    def draw_curve(vals, color, thick, mask=None):
        prev = None
        for i in range(win_n):
            ok = (not np.isnan(vals[i])) and (mask is None or bool(mask[i]))
            if ok:
                pt = (mt(i), my(vals[i]))
                if prev is not None:
                    cv2.line(canvas, prev, pt, color, thick, cv2.LINE_AA)
                prev = pt
            else:
                prev = None

    draw_curve(arrays["Y_raw"], (75, 75, 235), 1)
    draw_curve(arrays["Y_clean"], (80, 235, 115), 2, arrays["is_valid"])

    os.makedirs(os.path.dirname(os.path.abspath(out_img_path)), exist_ok=True)
    cv2.imwrite(out_img_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def run_task3_pipeline(
    tv1: TV1CourtInput,
    tv2_seq: list[TV2FrameDetections],
    cfg: TV3Config | None = None,
    tv2_frame_size: tuple[int, int] | None = None,
    video_path: str | None = None,
    frames_bgr: dict[int, np.ndarray] | None = None,
    frame_stride: int = 1,
    out_csv_path: str | None = None,
    out_stats_path: str | None = None,
    out_preview_path: str | None = None,
) -> dict[str, Any]:
    """Chạy trọn bộ cổng kiểm tra đầu vào + 6 tầng xử lý hậu kỳ TV3."""
    t_start = time.perf_counter()
    if cfg is None:
        cfg = TV3Config()

    # Bước 0 (Vòng 1): Kiểm tra hợp lệ H, bổ sung fps từ video nếu thiếu, tự scale lệch frame_size
    tv1, tv2_seq, val_report = validate_and_align_inputs(
        tv1=tv1, tv2_seq=tv2_seq, tv2_frame_size=tv2_frame_size, video_path=video_path
    )
    fps = float(tv1.fps)
    H_m = tv1.get_H_to_meters()

    # Tầng 1: Chọn ứng viên TV2 + Chiếu H_m -> mét
    proj = run_projection_sequence(tv2_seq, tv1, cfg, frames_bgr=frames_bgr)
    frame_ids = proj["frame_id"]
    time_s = proj["time_s"]
    X_raw, Y_raw = proj["X_m"], proj["Y_m"]
    conf = proj["conf"]
    sources = proj["source"]
    jump_flags = proj["is_jumping_flag"]

    # Tầng 2: Lọc biên & vận tốc 2 chiều (chống khóa nhầm neo xấu)
    X_b, Y_b, outlier_reasons = reject_bounds_and_speed_outliers(X_raw, Y_raw, fps, cfg)

    # Tầng 3: Sửa lệch phối cảnh bật nhảy Smash (thích nghi góc camera từ H_m)
    X_j, Y_j, jump_fixed_mask = suppress_jump_smash_parallax(
        X_b, Y_b, fps, cfg, is_jumping_flag=jump_flags, H_m=H_m
    )

    # Tầng 4: Nội suy khoảng rớt điểm ngắn (<= 0.35s)
    X_i, Y_i, interp_mask = interpolate_short_gaps(X_j, Y_j, fps, cfg)

    conf_adj = conf.copy()
    conf_adj[interp_mask] = 0.40
    conf_adj[jump_fixed_mask] = 0.65

    # Tầng 5: Kalman + RTS 2 chiều (R thích nghi theo độ sâu sân qua Jacobian H_m & bảo vệ FPS thấp)
    X_s, Y_s = kalman_rts_smooth_2d(X_i, Y_i, conf_adj, fps, cfg, H_m=H_m)

    # Tầng 6: Lọc giờ chết (tự bỏ intro đầu video; giữ trọn video trừ khi bật target_duration_s)
    is_valid, dead_reasons = detect_dead_time_mask(X_s, Y_s, time_s, fps, cfg)

    n = len(frame_ids)
    rows: list[dict[str, Any]] = []
    for k in range(n):
        if not is_valid[k]:
            reason = str(dead_reasons[k])
            if reason == "replay_or_missing" and outlier_reasons[k]:
                reason = str(outlier_reasons[k])
        else:
            if jump_fixed_mask[k]:
                reason = "jump_fix"
            elif interp_mask[k]:
                reason = "interpolated"
            elif sources[k] == "fallback_bg":
                reason = "fallback_bg"
            else:
                reason = "ok"
        rows.append({
            "frame_id": int(frame_ids[k]),
            "time_s": float(time_s[k]),
            "X_m": float(X_s[k]) if not np.isnan(X_s[k]) else np.nan,
            "Y_m": float(Y_s[k]) if not np.isnan(Y_s[k]) else np.nan,
            "is_valid": 1 if is_valid[k] else 0,
            "reason": reason,
        })

    elapsed = time.perf_counter() - t_start
    valid_count = int(np.sum(is_valid))
    stats = {
        "total_frames": n,
        "fps": fps,
        "video_duration_s": round(n / fps, 2),
        "valid_frames": valid_count,
        "valid_ratio_pct": round(100.0 * valid_count / max(1, n), 2),
        "active_play_duration_s": round(valid_count / fps, 2),
        "outliers_rejected": int(np.sum(outlier_reasons != "")),
        "jump_smash_frames_fixed": int(np.sum(jump_fixed_mask)),
        "short_gap_frames_interpolated": int(np.sum(interp_mask)),
        "kalman_applied": bool(cfg.enable_smoothing and fps >= cfg.kalman_min_fps),
        "validation": val_report,
        "processing_time_s": round(elapsed, 4),
        "processing_fps": round(n / max(elapsed, 1e-6), 1),
    }

    arrays = {
        "frame_id": frame_ids,
        "time_s": time_s,
        "X_raw": X_raw,
        "Y_raw": Y_raw,
        "X_clean": X_s,
        "Y_clean": Y_s,
        "is_valid": is_valid,
        "jump_fixed": jump_fixed_mask,
        "interpolated": interp_mask,
    }

    if out_csv_path is not None:
        save_tv3_csv(
            out_csv_path,
            rows,
            include_reason=True,
            y_origin_offset_m=tv1.y_origin_offset_m,
            frame_stride=frame_stride,
        )
    if out_stats_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out_stats_path)), exist_ok=True)
        with open(out_stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
    if out_preview_path is not None:
        render_quick_preview(arrays, stats, out_preview_path)

    return {"rows": rows, "stats": stats, "arrays": arrays}


def main():
    parser = argparse.ArgumentParser(description="TV3 — Chạy 1 lệnh cho mọi video bất kỳ (hỗ trợ cả CSV, JSON & GitHub TV2)")
    g1 = parser.add_mutually_exclusive_group(required=True)
    g1.add_argument("--tv1-json", help="File court_config.json từ TV1 hoặc *_homography.json từ GitHub TV2")
    g1.add_argument("--tv1-csv", help="File tv1_courts.csv từ TV1")

    g2 = parser.add_mutually_exclusive_group(required=True)
    g2.add_argument("--tv2-json", help="File tv2_detections.json từ TV2")
    g2.add_argument("--tv2-csv", help="File CSV 6 cột chuẩn TV2 (cũng tự nhận diện coords_all.csv GitHub)")
    g2.add_argument("--tv2-coords-csv", help="File coords_all.csv (16 cột) xuất từ run_heatmap.py của TV2 trên GitHub")

    parser.add_argument("--match-id", default=None, help="Tên trận (dùng khi đọc CSV gộp nhiều trận)")
    parser.add_argument("--video", default=None, help="File video .mp4 gốc (tự đọc fps dự phòng nếu TV1 thiếu)")
    parser.add_argument("--fps", type=float, default=0.0, help="Ép FPS video gốc thủ công (>0 để ghi đè)")
    parser.add_argument("--frame-step", type=int, default=0, help="Bước nhảy frame của TV2 (0 = tự nhận diện; VD: 15 cho 2 FPS từ 30 FPS)")
    default_cfg = str(Path(__file__).resolve().parent / "tv3_locked_config.json")
    parser.add_argument("--config-json", default=default_cfg if os.path.exists(default_cfg) else None, help="File tv3_locked_config.json đã khóa từ tập Val")
    parser.add_argument("--target-minutes", type=float, default=10.0, help="Thời lượng đánh cầu thực dùng thống kê Heatmap (phút); mặc định 10.0 (600s), truyền 0 để lấy trọn video")
    parser.add_argument("--duration-mode", choices=["active_play", "video_time"], default="active_play")
    parser.add_argument("--out-csv", default="outputs/tv3_run/trajectory_tv3_clean.csv")
    parser.add_argument("--out-stats", default="outputs/tv3_run/trajectory_tv3_stats.json")
    parser.add_argument("--out-preview", default=None, help="Tùy chọn đường dẫn lưu ảnh xem nhanh quỹ đạo & heatmap")
    args = parser.parse_args()

    default_fps = args.fps if args.fps > 0 else 0.0
    if args.tv1_csv:
        tv1 = load_tv1_from_csv(args.tv1_csv, match_id=args.match_id, default_fps=default_fps)
    else:
        tv1 = load_tv1_from_json(args.tv1_json, fps=default_fps)
    if args.fps > 0:
        tv1.fps = args.fps

    tv2_size = None
    out_stride = max(1, int(args.frame_step)) if args.frame_step > 0 else 1
    coords_csv_path = args.tv2_coords_csv
    if coords_csv_path is None and args.tv2_csv and is_tv2_github_coords_csv(args.tv2_csv):
        coords_csv_path = args.tv2_csv

    if coords_csv_path is not None:
        req_stride = int(args.frame_step) if args.frame_step > 0 else None
        tv2_seq, cmeta = load_tv2_coords_all_csv(coords_csv_path, stride=req_stride)
        out_stride = int(cmeta["stride"])
        if args.fps > 0:
            tv1.fps = float(args.fps) / float(max(1, out_stride))
        else:
            tv1.fps = float(cmeta["sample_fps"])
    elif args.tv2_csv:
        tv2_seq, tv2_size = load_tv2_from_csv(args.tv2_csv, match_id=args.match_id, frame_step=out_stride)
        if out_stride > 1 and tv1.fps > 0:
            tv1.fps = tv1.fps / float(out_stride)
    else:
        tv2_seq = load_tv2_detections_json(args.tv2_json)
        if out_stride > 1:
            tv2_seq = [
                TV2FrameDetections(frame_id=d.frame_id // out_stride, detections=d.detections, is_jumping=d.is_jumping)
                for d in tv2_seq
            ]
            if tv1.fps > 0:
                tv1.fps = tv1.fps / float(out_stride)

    cfg = load_tv3_config_json(args.config_json) if args.config_json else TV3Config()
    cfg.target_duration_s = None if args.target_minutes <= 0 else args.target_minutes * 60.0
    cfg.duration_mode = args.duration_mode

    res = run_task3_pipeline(
        tv1=tv1,
        tv2_seq=tv2_seq,
        cfg=cfg,
        tv2_frame_size=tv2_size,
        video_path=args.video,
        frame_stride=out_stride,
        out_csv_path=args.out_csv,
        out_stats_path=args.out_stats,
        out_preview_path=args.out_preview,
    )
    print(json.dumps(res["stats"], indent=2, ensure_ascii=False))
    print(f"[OK] Đã xuất trajectory CSV chuẩn cho TV4: {args.out_csv}")


if __name__ == "__main__":
    main()
