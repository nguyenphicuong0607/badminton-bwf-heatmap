r"""
Pipeline tổng hợp đúng ranh giới 3 khâu TV1 -> TV2 -> TV3 (XUẤT FILE CSV SẠCH GỬI TV4):
  [TV1 Tự động dò sân v2] -> [TV2 FootHeatmapCNN (0% pretrained)] -> [TV3 Lọc 6 tầng & Chốt 600s] -> trajectory_tv3_clean.csv

Lưu ý ranh giới nhiệm vụ:
  - Script này KHÔNG vẽ Heatmap (việc vẽ Heatmap 2D & phân tích chiến thuật thuộc nhiệm vụ của TV4).
  - Đầu ra chính gửi sang TV4 nằm trực tiếp tại `outputs/<video_id>/`:
      1) `trajectory_tv3_clean.csv`   (File CSV chính: frame_id, time_s, X_m, Y_m, court_y_m, is_valid, reason)
      2) `trajectory_tv3_stats.json`  (Metadata quá trình lọc của TV3)

Cách chạy 1 lệnh:
    py run_tv1_to_tv3.py --video <duong_dan.mp4>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code_tv3"))
sys.path.insert(0, str(ROOT / "tv1_court"))

from auto_calibrate import BG_FILTER_VERSION, run_tv1_auto_calibration
from contracts import (
    TV3Config,
    load_tv1_from_json,
    load_tv2_coords_all_csv,
    load_tv3_config_json,
)
from pipeline import run_task3_pipeline


def sanitize_video_id(raw: str, max_len: int = 44) -> str:
    """Khử dấu tiếng Việt, ký tự đặc biệt và giới hạn độ dài <= 44 ký tự (tránh lỗi Windows MAX_PATH 260)."""
    orig = (raw or "").strip()
    s = orig.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("._-") or "match_video"
    if len(cleaned) > max_len:
        tag = hashlib.sha1(orig.encode("utf-8", errors="ignore")).hexdigest()[:6]
        cleaned = f"{cleaned[: max_len - 7].rstrip('._-')}_{tag}"
    return cleaned


def _tv1_cache_matches_video(homog_path: Path, bg_path: Path, video_path: Path) -> tuple[bool, str]:
    """Kiểm tra dấu vân tay video & phiên bản lọc nền v2 để không dùng nhầm bg.png cũ."""
    if not homog_path.is_file() or not bg_path.is_file():
        return False, "chưa có file hiệu chuẩn TV1"
    try:
        meta = json.loads(homog_path.read_text(encoding="utf-8"))
    except Exception:
        return False, "file homography.json không đọc được"
    if int(meta.get("bg_filter_version", 1)) < BG_FILTER_VERSION:
        return False, f"cache cũ (bg_filter_version={meta.get('bg_filter_version', 1)} < {BG_FILTER_VERSION})"
    src_name = meta.get("source_video_name")
    src_size = meta.get("source_video_size")
    cur_size = int(video_path.stat().st_size) if video_path.is_file() else -1
    if src_name != video_path.name or src_size != cur_size:
        return False, f"khác video gốc ({src_name}/{src_size} != {video_path.name}/{cur_size})"
    return True, "khớp dấu vân tay video & lọc nền v2"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Chạy tổng hợp TV1 -> TV2 -> TV3 và xuất file CSV sạch bàn giao cho TV4 (không vẽ Heatmap)"
    )
    ap.add_argument("--video", default="", help="Đường dẫn video .mp4 đầu vào (bắt buộc nếu không dùng --from-tv2-csv)")
    ap.add_argument("--video-id", default="", help="Mã trận (bỏ trống sẽ tự lấy theo tên file --video)")
    ap.add_argument("--homography", default="", help="File *_homography.json có sẵn (bỏ trống thì TV1 tự động dò sân)")
    ap.add_argument("--bg", default="", help="Ảnh nền sân trống có sẵn (bỏ trống thì TV1 tự trích 2-pass từ video)")
    ap.add_argument("--force-tv1", action="store_true", help="Ép chạy lại Khâu 1 (TV1 dò sân) dù đã có file hiệu chuẩn")
    ap.add_argument("--no-manual-fallback", action="store_true", help="Tắt cửa sổ bấm tay 4 góc dự phòng khi TV1 tự động báo lỗi")
    ap.add_argument("--from-tv2-csv", action="store_true", help="Bỏ qua TV1+TV2, chỉ chạy lại Khâu TV3 từ coords_all.csv có sẵn")
    ap.add_argument("--tv2-coords-csv", default="", help="Đường dẫn coords_all.csv của TV2 (khi dùng --from-tv2-csv)")
    ap.add_argument("--stride", type=int, default=2, help="Bước nhảy frame TV2 (2 = 15 FPS với video 30 FPS; tự chỉnh cho 50/60 FPS)")
    ap.add_argument("--tv2-end-sec", type=float, default=0.0, help="Tùy chọn dừng TV2 ở giây thứ N (0 = chạy hết video)")
    ap.add_argument(
        "--target-minutes",
        type=float,
        default=10.0,
        help="Thời lượng đánh cầu thực chốt cho TV4 (phút); mặc định 10.0 (600s), truyền 0 để giữ toàn bộ video",
    )
    ap.add_argument(
        "--duration-mode",
        choices=["active_play", "video_time"],
        default="active_play",
        help="active_play = gom đủ 600s đánh cầu thực trong cả video (mặc định); video_time = 10 phút đồng hồ video",
    )
    ap.add_argument("--config-json", default=str(ROOT / "code_tv3" / "tv3_locked_config.json"))
    ap.add_argument("--out-dir", default="", help="Thư mục đầu ra (mặc định: outputs/<video_id>)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if not args.video_id:
        if args.video:
            args.video_id = sanitize_video_id(Path(args.video).stem)
        else:
            raise SystemExit("[LOI] Can truyen --video <file.mp4> (hoac --video-id khi dung --from-tv2-csv).")
    else:
        clean_id = sanitize_video_id(args.video_id)
        if clean_id != args.video_id:
            print(f"    [INFO] Chuan hoa ma tran '{args.video_id}' -> '{clean_id}' (tranh loi duong dan co dau)", flush=True)
            args.video_id = clean_id

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "outputs" / args.video_id)
    tv1_dir = out_dir / "tv1_calibration"
    tv2_dir = out_dir / "tv2_intermediate"
    out_dir.mkdir(parents=True, exist_ok=True)

    homog_path = Path(args.homography) if args.homography else (tv1_dir / f"{args.video_id}_homography.json")
    bg_path = Path(args.bg) if args.bg else (tv1_dir / f"{args.video_id}_bg.png")
    coords_csv = Path(args.tv2_coords_csv) if args.tv2_coords_csv else (tv2_dir / "coords_all.csv")
    tv1_check_img: Path | None = None

    if not args.from_tv2_csv:
        if not args.video:
            raise SystemExit("[LOI] Can truyen --video <file.mp4>.")
        vpath = Path(args.video)
        if not vpath.is_file():
            raise SystemExit(f"[LOI] Khong tim thay file video: {args.video}")

        # Lưu lại đường dẫn video gốc trong manifest.json để TV4 ghép khung ORIGINAL side-by-side
        try:
            (out_dir / "manifest.json").write_text(
                json.dumps({"video_path": str(vpath.resolve())}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

        # KHÂU 1 (TV1): Tự động tách nền 2-pass & dò vạch sân BWF (model gốc luôn mở CHỈ ĐỌC)
        # Chỉ dùng lại cache khi người dùng truyền tay --homography/--bg hoặc khớp vân tay video + bg_filter_version=2
        manual_cal_supplied = bool(args.homography and args.bg)
        cache_ok, cache_reason = (True, "nguoi dung chi dinh truc tiep") if manual_cal_supplied else _tv1_cache_matches_video(homog_path, bg_path, vpath)
        need_tv1 = args.force_tv1 or (not cache_ok)
        if need_tv1 and not args.force_tv1 and homog_path.is_file():
            print(f"    [TV1 AUTO-REFRESH] Tu dong chay lai TV1 do {cache_reason}.", flush=True)
        if need_tv1:
            tv1_info = run_tv1_auto_calibration(
                video_path=args.video,
                video_id=args.video_id,
                out_dir=tv1_dir,
                model_path=ROOT / "models" / "near_court_matrix.npz",
                allow_manual_fallback=not args.no_manual_fallback,
            )
            homog_path = Path(tv1_info["homography_path"])
            bg_path = Path(tv1_info["bg_path"])
            tv1_check_img = Path(tv1_info["check_image_path"])

        # Tự điều chỉnh stride với video 50/60 FPS để giữ nhịp mẫu ~15-17 FPS
        cap_probe = cv2.VideoCapture(str(args.video))
        v_fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 30.0)
        cap_probe.release()
        eff_stride = args.stride
        if args.stride == 2 and v_fps >= 45.0:
            eff_stride = max(2, int(round(v_fps / 16.0)))
            print(
                f"    [INFO] Video {v_fps:.1f} FPS -> tu dieu chinh stride={eff_stride} (~{v_fps/eff_stride:.1f} FPS lay mau)",
                flush=True,
            )

        # KHÂU 2 (TV2): Chạy nguyên bản scripts/run_heatmap.py của TV2 vào thư mục trung gian tv2_intermediate/
        tv2_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_heatmap.py"),
            "--video-id",
            args.video_id,
            "--video",
            str(args.video),
            "--homography",
            str(homog_path),
            "--bg",
            str(bg_path),
            "--ckpt",
            str(ROOT / "models" / "foot_cnn_best.pt"),
            "--stride",
            str(eff_stride),
            "--demo-sec",
            "0",
            "--out-dir",
            str(tv2_dir),
        ]
        if args.tv2_end_sec > 0:
            cmd.extend(["--end-sec", str(args.tv2_end_sec)])
        print(">>> [STAGE TV2] Dang chay FootHeatmapCNN (giu nguyen code TV2)...", flush=True)
        subprocess.run(cmd, check=True)
        coords_csv = tv2_dir / "coords_all.csv"

    if not homog_path.is_file():
        raise SystemExit(f"[LOI] Khong tim thay file Homography TV1: {homog_path}")
    if not coords_csv.is_file():
        raise SystemExit(f"[LOI] Khong tim thay file coords_all.csv cua TV2: {coords_csv}")

    # KHÂU 3 (TV3): Tổng hợp đầu ra TV1 + TV2 -> chiếu mét BWF -> lọc 6 tầng vật lý -> xuất CSV sạch gửi TV4
    win_desc = f"{args.target_minutes:g} phut ({args.duration_mode})" if args.target_minutes > 0 else "tron bo video"
    print(f">>> [STAGE TV3] Dang tong hop TV1 + TV2, loc 6 tang & xuat CSV cho TV4 (cua so: {win_desc})...", flush=True)

    tv1 = load_tv1_from_json(str(homog_path), fps=0.0)
    tv2_seq, cmeta = load_tv2_coords_all_csv(str(coords_csv))
    # Luôn đồng bộ về sample_fps thực của chuỗi coords_all.csv (đã chia theo stride)
    tv1.fps = float(cmeta["sample_fps"])

    cfg = load_tv3_config_json(args.config_json) if Path(args.config_json).exists() else TV3Config()
    cfg.target_duration_s = None if args.target_minutes <= 0 else float(args.target_minutes) * 60.0
    cfg.duration_mode = args.duration_mode

    out_csv = out_dir / "trajectory_tv3_clean.csv"
    out_stats = out_dir / "trajectory_tv3_stats.json"
    res = run_task3_pipeline(
        tv1=tv1,
        tv2_seq=tv2_seq,
        cfg=cfg,
        frame_stride=int(cmeta["stride"]),
        out_csv_path=str(out_csv),
        out_stats_path=str(out_stats),
    )

    st = res["stats"]
    total_s = round(time.perf_counter() - t0, 2)
    print("\n=========== HOAN TAT TV1 -> TV2 -> TV3 (SAN SANG GUI TV4) ===========", flush=True)
    print(f"  Tran dau         : {args.video_id} ({st['video_duration_s']:.1f}s @ {st['fps']:.1f} fps | cua so: {win_desc})")
    print(f"  Du lieu sach TV3 : {st['valid_frames']}/{st['total_frames']} diem hop le ({st['active_play_duration_s']:.1f}s = {st['active_play_duration_s']/60.0:.2f} phut danh cau thuc)")
    if args.target_minutes > 0 and args.duration_mode == "active_play" and st["active_play_duration_s"] + 1.0 < args.target_minutes * 60.0:
        print(f"  [LUU Y] Video chi co {st['active_play_duration_s']:.1f}s danh cau thuc (< {args.target_minutes*60:.0f}s muc tieu) -> da giu tron 100% phan danh cau thuc.")
    print(f"  Loc & lam muot   : {st['outliers_rejected']} outliers | {st['jump_smash_frames_fixed']} Smash fix | {st['short_gap_frames_interpolated']} noi suy")
    print(f"  Thoi gian chay   : {total_s:.2f}s (rieng TV3 mat {st['processing_time_s']:.2f}s - {st['processing_fps']:.0f} FPS)")
    if tv1_check_img is not None:
        print(f"  Anh kiem tra TV1 : {tv1_check_img}")
    print(f"  [GUI TV4] CSV    : {out_csv}")
    print(f"  [GUI TV4] JSON   : {out_stats}")
    print("=====================================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
