r"""
TV3 — Hợp đồng dữ liệu (TV1, TV2, TV4), bộ đọc JSON/CSV/Data.AI.zip,
và cổng gác an toàn đầu vào (validate_and_align_inputs — Vòng 1).

Hệ tọa độ sân chuẩn BWF dùng chung (đơn vị MÉT):
  - Gốc (0.00, 0.00): Giao đường chân lưới và biên đôi TRÁI.
  - X_m in [0.00, 6.10] m (biên đơn: [0.46, 5.64] m).
  - Y_m in [0.00, 6.70] m (lưới: 0.00 m, vạch giao cầu ngắn: 1.98 m, vạch cuối: 6.70 m).
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Any
import numpy as np


@dataclass
class TV1CourtInput:
    """Đầu vào nhận từ TV1 (Khâu 1 — Định vị sân & Ma trận Homography H)."""
    H: np.ndarray                                # Ma trận 3x3 chiếu ảnh gốc -> sân 2D
    fps: float = 30.0                            # FPS video gốc
    H_outputs_meters: bool = False               # True = H ra thẳng MÉT; False = H ra pixel bản đồ 2D
    scale_px_per_m: float = 100.0                # Dùng khi H_outputs_meters=False
    pad_px: float = 50.0                         # Dùng khi H_outputs_meters=False
    court_mask: np.ndarray | None = None         # Mask nhị phân (H_img, W_img) nửa sân gần
    court_polygon_img: np.ndarray | None = None  # Đa giác (M, 2) vùng nửa sân gần trên ảnh gốc
    background_B: np.ndarray | None = None       # Ảnh nền sân trống B (tùy chọn cho fallback)
    frame_size: tuple[int, int] | None = None    # (width, height)
    y_origin_offset_m: float = 0.0               # 0.0 nếu gốc Y=0 ở lưới; 6.70 nếu gốc Y=0 ở cuối sân xa (chuẩn GitHub TV2)

    def get_H_to_meters(self) -> np.ndarray:
        """Chuẩn hóa về ma trận H_m (3x3) chiếu thẳng (u, v) -> (X_m, Y_m) theo MÉT."""
        H = np.asarray(self.H, dtype=np.float64)
        if self.H_outputs_meters:
            H_m = H.copy()
        else:
            s = 1.0 / float(self.scale_px_per_m)
            p = float(self.pad_px)
            T_px_to_m = np.array([
                [s, 0.0, -p * s],
                [0.0, s, -p * s],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            H_m = T_px_to_m @ H
        if abs(H_m[2, 2]) > 1e-12:
            H_m = H_m / H_m[2, 2]
        return H_m


@dataclass
class TV2FrameDetections:
    """Đầu vào từng frame nhận từ TV2 (Khâu 2 — Phát hiện bàn chân VĐV)."""
    frame_id: int
    detections: list[tuple[float, float, float]] = field(default_factory=list)  # [(x, y, conf), ...]
    is_jumping: bool | None = None


@dataclass
class TV3Config:
    """Siêu tham số hậu kỳ TV3 (tinh chỉnh trên tập Val 20%, khóa cứng vào tv3_locked_config.json khi chấm Test)."""
    # 1. Lọc ứng viên TV2 & Fallback
    min_conf: float = 0.45
    two_feet_max_dist_m: float = 1.80
    nn_gate_m: float = 2.50
    fallback_suppress_shadow: bool = True

    # 2. Lọc biên & vận tốc vật lý (Vòng 2: hỗ trợ chế độ 2 chiều chống khóa neo xấu)
    valid_x_range: tuple[float, float] = (-0.80, 6.90)
    valid_y_range: tuple[float, float] = (-0.30, 7.80)
    max_speed_mps: float = 11.0
    use_bidirectional_gating: bool = True

    # 3. Xử lý bật nhảy Smash (Vòng 2: thích nghi theo độ phóng đại phối cảnh từ H_m)
    enable_jump_fix: bool = True
    jump_min_dur_s: float = 0.16
    jump_max_dur_s: float = 0.85
    jump_min_dip_m: float = 0.65
    jump_min_roundtrip_mps: float = 3.4
    jump_max_endpoint_dy_m: float = 1.35
    jump_max_x_drift_m: float = 1.25  # Tránh cắt nhầm pha chạy chéo lên lưới bỏ nhỏ
    jump_camera_adaptive: bool = True

    # 4. Nội suy khoảng rớt điểm ngắn
    max_interp_gap_s: float = 0.35

    # 5. Kalman + RTS Smoother 2 chiều (Vòng 2: R thích nghi theo độ sâu sân qua Jacobian H_m & bảo vệ FPS thấp)
    enable_smoothing: bool = True
    kalman_accel_std: float = 9.0
    kalman_meas_std: float = 0.14
    kalman_depth_adaptive: bool = True
    kalman_pixel_sigma: float = 5.5   # Sai số pixel danh định dùng truyền qua Jacobian H_m
    kalman_min_fps: float = 8.0       # Tự tắt Kalman nếu FPS quá thấp (< 8 fps) tránh cắt đỉnh đổi hướng

    # 6. Lọc bỏ khoảng chết & chốt cửa sổ thống kê chuẩn 10 phút (600s) theo yêu cầu đề bài
    enable_dead_time_filter: bool = True
    play_x_bounds: tuple[float, float] = (-0.45, 6.55)
    play_y_bounds: tuple[float, float] = (-0.10, 7.35)
    out_of_play_max_s: float = 1.50
    dead_window_s: float = 2.80
    dead_speed_low_mps: float = 0.32
    dead_pos_std_low_m: float = 0.35
    rally_close_gap_s: float = 0.90
    min_rally_dur_s: float = 1.20
    skip_leading_intro: bool = True   # Tự bỏ đoạn intro/trống đầu video trước khi đếm 10 phút
    target_duration_s: float | None = 600.0  # Chuẩn đề bài: gom đúng 10 phút (600s) đánh cầu thực; None = trọn video
    duration_mode: str = "active_play"  # "active_play" (đủ 600s đánh cầu thực) hoặc "video_time" (10p đồng hồ video)


def save_tv3_config_json(cfg: TV3Config, out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    data = asdict(cfg)
    for k in ("valid_x_range", "valid_y_range", "play_x_bounds", "play_y_bounds"):
        data[k] = list(data[k])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_tv3_config_json(json_path: str) -> TV3Config:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    for k in ("valid_x_range", "valid_y_range", "play_x_bounds", "play_y_bounds"):
        if k in raw and isinstance(raw[k], list):
            raw[k] = tuple(float(v) for v in raw[k])
    valid_keys = set(TV3Config.__dataclass_fields__.keys())
    return TV3Config(**{k: v for k, v in raw.items() if k in valid_keys})


def build_court_polygon_from_H_m(H_m: np.ndarray) -> np.ndarray:
    """Chiếu ngược đa giác nửa sân gần (có nới lề nhẹ) từ ma trận H_m (chiếu ra mét)."""
    H_m_inv = np.linalg.inv(H_m)
    padded_m = np.array([
        [-0.65, -0.25],
        [6.10 + 0.65, -0.25],
        [6.10 + 0.65, 6.70 + 0.70],
        [-0.65, 6.70 + 0.70],
    ], dtype=np.float64)
    ones = np.ones((4, 1), dtype=np.float64)
    proj = (H_m_inv @ np.hstack([padded_m, ones]).T).T
    w = np.where(np.abs(proj[:, 2:3]) < 1e-12, 1e-12, proj[:, 2:3])
    return proj[:, :2] / w


def _tv1_from_config_dict(cfg: dict[str, Any], default_fps: float = 30.0) -> TV1CourtInput:
    """
    Hỗ trợ tự động cả 2 định dạng JSON hiệu chuẩn sân:
      1. Chuẩn TV1/Data.AI (`H`, `frame_size`, `H_outputs_meters`, `fps`).
      2. Chuẩn GitHub TV2 (`H_img_to_court`, `img_w`, `img_h`, `court_dims_m.net_y = 6.70`),
         tự động tịnh tiến chính xác trục Y (6.70..13.40 m -> 0.00..6.70 m) giữ nguyên Jacobian.
    """
    if "H_img_to_court" in cfg and "H" not in cfg:
        H_in = np.array(cfg["H_img_to_court"], dtype=np.float64)
        # Định dạng bàn giao gốc TV1 (`handoff.py` của Linetracking v2): gốc (0, 0) đã nằm sẵn tại chân lưới (0..6.70m)
        if "court_spec_bwf_m" in cfg and "court_dims_m" not in cfg:
            img_sz = cfg.get("image_size") or {}
            fw = img_sz.get("width") or cfg.get("img_w")
            fh = img_sz.get("height") or cfg.get("img_h")
            frame_size = (int(fw), int(fh)) if (fw and fh) else None
            fps = float(cfg.get("fps", default_fps))
            poly_raw = cfg.get("court_polygon_image_px")
            poly = np.array(poly_raw, dtype=np.float64) if poly_raw else None
            tv1 = TV1CourtInput(
                H=H_in,
                fps=fps,
                H_outputs_meters=True,
                scale_px_per_m=1.0,
                pad_px=0.0,
                court_polygon_img=poly,
                frame_size=frame_size,
                y_origin_offset_m=0.0,
            )
            if tv1.court_polygon_img is None:
                tv1.court_polygon_img = build_court_polygon_from_H_m(tv1.get_H_to_meters())
            return tv1

        # Định dạng toàn sân TV2 (`*_homography.json`): gốc Y=0 cuối sân xa -> tịnh tiến Y_near = Y_full - 6.70m
        net_y = float(cfg.get("court_dims_m", {}).get("net_y", 6.70))
        T_shift = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, -net_y],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        H_near = T_shift @ H_in
        fw = cfg.get("img_w")
        fh = cfg.get("img_h")
        frame_size = (int(fw), int(fh)) if (fw and fh) else None
        fps = float(cfg.get("fps", default_fps))
        tv1 = TV1CourtInput(
            H=H_near,
            fps=fps,
            H_outputs_meters=True,
            scale_px_per_m=1.0,
            pad_px=0.0,
            frame_size=frame_size,
            y_origin_offset_m=net_y,
        )
        tv1.court_polygon_img = build_court_polygon_from_H_m(tv1.get_H_to_meters())
        return tv1

    poly = np.array(cfg["court_polygon_img"], dtype=np.float64) if "court_polygon_img" in cfg else None
    frame_size = tuple(int(x) for x in cfg["frame_size"]) if "frame_size" in cfg else None
    fps = float(cfg.get("fps", default_fps))
    return TV1CourtInput(
        H=np.array(cfg["H"], dtype=np.float64),
        fps=fps,
        H_outputs_meters=bool(cfg.get("H_outputs_meters", False)),
        scale_px_per_m=float(cfg.get("scale_px_per_m", 100.0)),
        pad_px=float(cfg.get("pad_px", 50.0)),
        court_polygon_img=poly,
        frame_size=frame_size,
        y_origin_offset_m=float(cfg.get("y_origin_offset_m", 0.0)),
    )


def load_tv1_from_json(json_path: str, fps: float = 30.0) -> TV1CourtInput:
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return _tv1_from_config_dict(cfg, default_fps=fps)


def load_tv1_from_csv(csv_path: str, match_id: str | None = None, default_fps: float = 30.0) -> TV1CourtInput:
    """Đọc file tv1_courts.csv theo đúng chuẩn YEU_CAU_CSV_GUI_TV1.md."""
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"File CSV TV1 rỗng: {csv_path}")
    row = rows[0] if match_id is None else next((r for r in rows if r["match_id"].strip() == match_id), None)
    if row is None:
        raise KeyError(f"Không tìm thấy match_id='{match_id}' trong {csv_path}")

    H = np.array([
        [float(row["h00"]), float(row["h01"]), float(row["h02"])],
        [float(row["h10"]), float(row["h11"]), float(row["h12"])],
        [float(row["h20"]), float(row["h21"]), float(row["h22"])],
    ], dtype=np.float64)
    h_out_m = str(row.get("H_outputs_meters", "0")).strip().lower() in ("1", "true", "yes")
    scale = float(row.get("scale_px_per_m") or 100.0)
    pad = float(row.get("pad_px") or 50.0)
    fps = float(row.get("fps") or default_fps)
    fw = int(float(row["frame_w"])) if row.get("frame_w") else None
    fh = int(float(row["frame_h"])) if row.get("frame_h") else None

    tv1 = TV1CourtInput(
        H=H,
        fps=fps,
        H_outputs_meters=h_out_m,
        scale_px_per_m=scale,
        pad_px=pad,
        frame_size=(fw, fh) if (fw and fh) else None,
    )
    tv1.court_polygon_img = build_court_polygon_from_H_m(tv1.get_H_to_meters())
    return tv1


def load_tv2_detections_json(json_path: str) -> list[TV2FrameDetections]:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: list[TV2FrameDetections] = []
    if isinstance(raw, list):
        for item in raw:
            fid = int(item["frame_id"])
            dets = [(float(d[0]), float(d[1]), float(d[2])) for d in item.get("detections", [])]
            out.append(TV2FrameDetections(frame_id=fid, detections=dets, is_jumping=item.get("is_jumping")))
    elif isinstance(raw, dict):
        for k, v in raw.items():
            dets = [(float(d[0]), float(d[1]), float(d[2])) for d in v]
            out.append(TV2FrameDetections(frame_id=int(k), detections=dets))
    else:
        raise ValueError("Format JSON TV2 không hợp lệ (cần list hoặc dict).")
    out.sort(key=lambda item: item.frame_id)
    return out


def _parse_tv2_csv_rows(
    rows: list[dict[str, str]],
    match_id: str | None = None,
    frame_step: int = 1,
    default_conf: float = 0.95,
) -> tuple[list[TV2FrameDetections], tuple[int, int] | None]:
    """Đọc bảng 6 cột chuẩn TV2 (image,orig_w,orig_h,status,near_x,near_y) -> (tv2_seq, tv2_frame_size)."""
    out: list[TV2FrameDetections] = []
    frame_size = None
    for r in rows:
        img_name = r["image"].strip()
        m = re.match(r"^(.+)_f(\d+)\.\w+$", img_name)
        if not m:
            continue
        mid, fid_str = m.group(1), m.group(2)
        if match_id is not None and mid != match_id:
            continue
        if frame_size is None and r.get("orig_w") and r.get("orig_h"):
            frame_size = (int(float(r["orig_w"])), int(float(r["orig_h"])))
        slot_id = int(fid_str) // max(1, int(frame_step))
        status = r.get("status", "ok").strip().lower()
        nx_s = str(r.get("near_x", "")).strip()
        ny_s = str(r.get("near_y", "")).strip()
        dets = [(float(nx_s), float(ny_s), float(default_conf))] if (status == "ok" and nx_s != "" and ny_s != "") else []
        out.append(TV2FrameDetections(frame_id=slot_id, detections=dets))
    out.sort(key=lambda item: item.frame_id)
    return out, frame_size


def load_tv2_from_csv(
    csv_path: str,
    match_id: str | None = None,
    frame_step: int = 1,
    default_conf: float = 0.95,
) -> tuple[list[TV2FrameDetections], tuple[int, int] | None]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return _parse_tv2_csv_rows(rows, match_id=match_id, frame_step=frame_step, default_conf=default_conf)


def is_tv2_github_coords_csv(csv_path: str) -> bool:
    """Kiểm tra nhanh file CSV có phải định dạng coords_all.csv của TV2 trên GitHub không."""
    with open(csv_path, "r", encoding="utf-8") as f:
        header = csv.DictReader(f).fieldnames or []
    return ("frame_idx" in header) and ("foot_px_x" in header) and ("foot_px_y" in header)


def load_tv2_coords_all_csv(
    csv_path: str,
    stride: int | None = None,
    default_conf: float = 0.90,
) -> tuple[list[TV2FrameDetections], dict[str, Any]]:
    """
    Đọc trực tiếp file `coords_all.csv` (16 cột) xuất từ `run_heatmap.py` của TV2 trên GitHub.
    Tự suy luận `stride` và `sample_fps` từ cặp cột (`frame_idx`, `time_sec`),
    giữ tọa độ pixel CNN trên mọi frame không phải camera_cut/scene_overlay/cut_margin
    để TV3 thực hiện đầy đủ 6 tầng lọc vật lý.
    """
    with open(csv_path, "r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))
    if not raw_rows:
        raise ValueError(f"File coords_all.csv rỗng: {csv_path}")

    f_idxs = np.array([int(r["frame_idx"]) for r in raw_rows], dtype=np.int64)
    times = np.array([float(r["time_sec"]) for r in raw_rows], dtype=np.float64)

    if stride is None or stride <= 0:
        df = np.diff(f_idxs)
        pos_df = df[df > 0]
        inferred_stride = int(np.median(pos_df)) if len(pos_df) > 0 else 1
    else:
        inferred_stride = int(stride)

    dt = np.diff(times)
    pos_dt = dt[dt > 1e-6]
    span_slots = float(f_idxs[-1] - f_idxs[0]) / max(1, inferred_stride)
    span_t = float(times[-1] - times[0])
    if span_slots >= 10 and span_t > 0.5:
        sample_fps = round(span_slots / span_t, 3)
    else:
        sample_fps = float(1.0 / np.median(pos_dt)) if len(pos_dt) > 0 else 15.0
    video_fps = sample_fps * inferred_stride

    blocked_scene = {"camera_cut", "scene_overlay", "cut_margin"}
    tv2_seq: list[TV2FrameDetections] = []
    for r in raw_rows:
        slot_id = int(r["frame_idx"]) // max(1, inferred_stride)
        reason = (r.get("reject_reason") or "").strip()
        fx = (r.get("foot_px_x") or "").strip()
        fy = (r.get("foot_px_y") or "").strip()
        if reason in blocked_scene or fx == "" or fy == "":
            dets: list[tuple[float, float, float]] = []
        else:
            dets = [(float(fx), float(fy), float(default_conf))]
        tv2_seq.append(TV2FrameDetections(frame_id=slot_id, detections=dets))

    tv2_seq.sort(key=lambda item: item.frame_id)
    meta = {
        "source_format": "tv2_github_coords_all_csv",
        "stride": inferred_stride,
        "sample_fps": round(sample_fps, 4),
        "video_fps": round(video_fps, 4),
        "total_rows": len(raw_rows),
    }
    return tv2_seq, meta


def list_matches_in_data_ai_zip(zip_path: str) -> list[str]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        return [
            os.path.basename(n).replace("_court_config.json", "")
            for n in sorted(zf.namelist())
            if n.startswith("extra_metadata/") and n.endswith("_court_config.json")
        ]


def load_match_from_data_ai_zip(
    zip_path: str,
    match_id: str,
    split_csv: str = "labels.csv",
    sample_fps: float = 2.0,
    load_bg_and_mask: bool = False,
) -> tuple[TV1CourtInput, list[TV2FrameDetections], dict[str, Any]]:
    """Đọc trực tiếp 1 trận chuẩn TV1 + TV2 từ Data.AI.zip (không cần giải nén)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        cfg = json.loads(zf.read(f"extra_metadata/{match_id}_court_config.json").decode("utf-8"))
        video_fps = float(cfg.get("fps", 30.0))
        frame_step = max(1, int(round(video_fps / float(sample_fps))))
        tv1 = _tv1_from_config_dict(cfg, default_fps=video_fps)
        tv1.fps = float(sample_fps)

        if load_bg_and_mask:
            import cv2
            bg_b = zf.read(f"extra_metadata/{match_id}_background_B.png")
            mk_b = zf.read(f"extra_metadata/{match_id}_court_mask.png")
            tv1.background_B = cv2.imdecode(np.frombuffer(bg_b, np.uint8), cv2.IMREAD_COLOR)
            tv1.court_mask = cv2.imdecode(np.frombuffer(mk_b, np.uint8), cv2.IMREAD_GRAYSCALE)

        rows = list(csv.DictReader(io.StringIO(zf.read(split_csv).decode("utf-8"))))
        tv2_seq, tv2_size = _parse_tv2_csv_rows(rows, match_id=match_id, frame_step=frame_step)
        meta = {
            "match_id": match_id,
            "video_fps": video_fps,
            "sample_fps": float(sample_fps),
            "frame_step": frame_step,
            "split_csv": split_csv,
            "frame_size": tv1.frame_size,
            "tv2_frame_size": tv2_size,
            "src_4pts": cfg.get("src_4pts"),
        }
        return tv1, tv2_seq, meta


def read_video_fps_and_size(video_path: str) -> tuple[float, tuple[int, int]]:
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, (w, h)


def validate_and_align_inputs(
    tv1: TV1CourtInput,
    tv2_seq: list[TV2FrameDetections],
    tv2_frame_size: tuple[int, int] | None = None,
    video_path: str | None = None,
    auto_rescale: bool = True,
) -> tuple[TV1CourtInput, list[TV2FrameDetections], dict[str, Any]]:
    """
    Cổng gác an toàn đầu vào TV1 <-> TV2 (Vòng 1):
      - Kiểm tra ma trận H hợp lệ (3x3, hữu hạn, không suy biến, đúng chiều trái-phải & trên-dưới BWF).
      - Tự đọc fps / frame_size từ file video .mp4 nếu TV1 chưa cung cấp.
      - Tự phát hiện & quy đổi tỉ lệ khi TV1 và TV2 dùng 2 độ phân giải ảnh khác nhau.
      - Tự sinh court_polygon_img từ H_m nếu thiếu.
    """
    warnings_list: list[str] = []
    H = np.asarray(tv1.H, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        raise ValueError(f"Ma trận H không hợp lệ (shape={H.shape} hoặc có NaN/Inf).")
    H_m = tv1.get_H_to_meters()
    det_H = float(np.linalg.det(H_m))
    if abs(det_H) < 1e-12:
        raise ValueError(f"Ma trận H_m suy biến (det={det_H:.3e}).")

    H_m_inv = np.linalg.inv(H_m)
    ref_m = np.array([[0.0, 1.98, 1.0], [6.10, 1.98, 1.0], [6.10, 6.70, 1.0], [0.0, 6.70, 1.0]])
    proj = (H_m_inv @ ref_m.T).T
    corners_uv = proj[:, :2] / np.where(np.abs(proj[:, 2:3]) < 1e-12, 1e-12, proj[:, 2:3])
    if not (corners_uv[0, 0] < corners_uv[1, 0] and corners_uv[3, 0] < corners_uv[2, 0]):
        warnings_list.append("CANH_BAO_DAO_TRAI_PHAI: Thứ tự P1/P2 hoặc P4/P3 bị ngược trái-phải.")
    if not (0.5 * (corners_uv[0, 1] + corners_uv[1, 1]) < 0.5 * (corners_uv[2, 1] + corners_uv[3, 1])):
        warnings_list.append("CANH_BAO_DAO_TREN_DUOI: Vạch ngắn (P1-P2) không nằm phía trên vạch cuối (P3-P4).")

    fps_source = "tv1"
    fps_val = float(tv1.fps)
    tv1_size = tv1.frame_size
    if (fps_val <= 0 or tv1_size is None) and video_path:
        v_fps, v_size = read_video_fps_and_size(video_path)
        if fps_val <= 0:
            fps_val = v_fps
            fps_source = "video_fallback"
            warnings_list.append(f"TV1 thiếu fps -> tự đọc từ video: {fps_val:.3f} fps.")
        if tv1_size is None:
            tv1_size = v_size
            warnings_list.append(f"TV1 thiếu frame_size -> tự đọc từ video: {tv1_size}.")
    if fps_val <= 0:
        raise ValueError("Không xác định được fps (> 0) từ TV1 lẫn video gốc.")

    rescaled = False
    scale_xy = (1.0, 1.0)
    aligned_tv2 = tv2_seq
    if tv1_size is not None and tv2_frame_size is not None:
        w1, h1 = int(tv1_size[0]), int(tv1_size[1])
        w2, h2 = int(tv2_frame_size[0]), int(tv2_frame_size[1])
        if (w1, h1) != (w2, h2):
            sx, sy = w1 / float(w2), h1 / float(h2)
            msg = f"Lệch độ phân giải TV1 ({w1}x{h1}) != TV2 ({w2}x{h2})"
            if not auto_rescale:
                raise ValueError(msg)
            rescaled = True
            scale_xy = (round(sx, 6), round(sy, 6))
            warnings_list.append(f"{msg} -> tự quy đổi tọa độ TV2 theo tỉ lệ ({sx:.4f}, {sy:.4f}).")
            aligned_tv2 = [
                TV2FrameDetections(
                    frame_id=item.frame_id,
                    detections=[(u * sx, v * sy, c) for (u, v, c) in item.detections],
                    is_jumping=item.is_jumping,
                )
                for item in tv2_seq
            ]

    poly = tv1.court_polygon_img
    auto_poly = False
    if poly is None and tv1.court_mask is None:
        poly = build_court_polygon_from_H_m(H_m)
        auto_poly = True

    aligned_tv1 = TV1CourtInput(
        H=H,
        fps=fps_val,
        H_outputs_meters=tv1.H_outputs_meters,
        scale_px_per_m=tv1.scale_px_per_m,
        pad_px=tv1.pad_px,
        court_mask=tv1.court_mask,
        court_polygon_img=poly,
        background_B=tv1.background_B,
        frame_size=tv1_size,
        y_origin_offset_m=tv1.y_origin_offset_m,
    )
    report = {
        "ok": True,
        "fps": fps_val,
        "fps_source": fps_source,
        "tv1_frame_size": list(tv1_size) if tv1_size else None,
        "tv2_frame_size": list(tv2_frame_size) if tv2_frame_size else None,
        "rescaled_tv2": rescaled,
        "scale_xy": list(scale_xy),
        "y_origin_offset_m": float(tv1.y_origin_offset_m),
        "auto_generated_polygon": auto_poly,
        "det_H_m": det_H,
        "warnings": warnings_list,
    }
    return aligned_tv1, aligned_tv2, report


def save_tv3_csv(
    out_csv_path: str,
    rows: list[dict[str, Any]],
    include_reason: bool = True,
    y_origin_offset_m: float = 0.0,
    frame_stride: int = 1,
) -> None:
    """
    Xuất bảng trajectory.csv chuẩn giao tiếp TV3 -> TV4.
    Khi `y_origin_offset_m > 0` (VD: 6.70m từ chuẩn GitHub TV2), tự xuất kèm cột `court_y_m`
    (Y_m + y_origin_offset_m) để tương thích 100% cả hệ tọa độ nửa sân lẫn cả sân BWF.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_csv_path)), exist_ok=True)
    include_full_y = float(y_origin_offset_m) > 1e-6
    fields = ["frame_id", "time_s", "X_m", "Y_m"]
    if include_full_y:
        fields.append("court_y_m")
    fields.append("is_valid")
    if include_reason:
        fields.append("reason")
    stride = max(1, int(frame_stride))
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            xm, ym = r["X_m"], r["Y_m"]
            has_xy = not (np.isnan(xm) or np.isnan(ym))
            row_out = {
                "frame_id": int(r["frame_id"]) * stride,
                "time_s": f"{float(r['time_s']):.4f}",
                "X_m": "" if not has_xy else f"{float(xm):.4f}",
                "Y_m": "" if not has_xy else f"{float(ym):.4f}",
                "is_valid": int(r["is_valid"]),
                "reason": r.get("reason", ""),
            }
            if include_full_y:
                row_out["court_y_m"] = "" if not has_xy else f"{float(ym) + float(y_origin_offset_m):.4f}"
            writer.writerow(row_out)
