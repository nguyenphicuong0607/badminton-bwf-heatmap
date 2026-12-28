import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import MATCHES, TV3_OUTPUTS_DIR, TV4_OUTPUTS_DIR, VIDEOS
from src.metrics_3x3 import COURT_L, SINGLES_MAX, SINGLES_MIN

COURT_W = 6.10
TARGET_SEC = 105.0        # < 2 phút (120s)
OUT_FPS = 15.0
MAX_CUM_SEC = 600.0       # Tích lũy tối đa 10 phút theo yêu cầu TV4
DECAY_TAU_S = 15.0

BG = (71, 115, 76)        # #4c7347 BGR
HUD = (43, 71, 46)
CMAP = LinearSegmentedColormap.from_list(
    "ref",
    [
        (0.00, "#1d5fa7"),
        (0.28, "#1f9eb7"),
        (0.52, "#46c79a"),
        (0.72, "#b5c93b"),
        (0.88, "#d98a2b"),
        (1.00, "#a8382b"),
    ],
)

W, H, HH = 420, 460, 76
yy, xx = np.mgrid[-14:15, -14:15]
K = np.exp(-0.5 * ((xx / 4.2) ** 2 + (yy / 4.6) ** 2))
K /= K.max()


def stamp(g, x, y):
    cx = int(round(x / COURT_W * 119))
    cy = int(round(y / COURT_L * 129))
    x0, x1 = max(0, cx - 14), min(120, cx + 15)
    y0, y1 = max(0, cy - 14), min(130, cy + 15)
    g[y0:y1, x0:x1] += K[14 - (cy - y0) : 14 + (y1 - cy), 14 - (cx - x0) : 14 + (x1 - cx)]


def to_px(xm, ym):
    # Khớp góc nhìn camera: Y=0 (Lưới / NET) ở TRÊN (py=0), Y=6.70 (Cuối sân / Baseline) ở DƯỚI (py=H-1)
    return int(round(xm / COURT_W * (W - 1))), int(round((ym / COURT_L) * (H - 1)))


def draw_court_lines(c):
    cv2.rectangle(c, to_px(0.0, 0.0), to_px(COURT_W, COURT_L), (242, 246, 242), 2)
    cv2.line(c, to_px(SINGLES_MIN, 0.0), to_px(SINGLES_MIN, COURT_L), (242, 246, 242), 1)
    cv2.line(c, to_px(SINGLES_MAX, 0.0), to_px(SINGLES_MAX, COURT_L), (242, 246, 242), 1)
    cv2.line(c, to_px(COURT_W / 2.0, 1.98), to_px(COURT_W / 2.0, COURT_L), (235, 240, 235), 1)
    cv2.line(c, to_px(0.0, 1.98), to_px(COURT_W, 1.98), (235, 240, 235), 1)
    cv2.line(c, to_px(0.0, 5.94), to_px(COURT_W, 5.94), (235, 240, 235), 1)
    # Vạch lưới nổi bật ở cạnh TRÊN (Y=0.0m) khớp góc nhìn camera
    cv2.line(c, to_px(0.0, 0.0), to_px(COURT_W, 0.0), (105, 105, 255), 4)

    x_edges = np.linspace(SINGLES_MIN, SINGLES_MAX, 4)
    y_edges = np.linspace(0.0, COURT_L, 4)
    for xe in x_edges[1:-1]:
        cv2.line(c, to_px(xe, 0.0), to_px(xe, COURT_L), (255, 255, 0), 1)
    for ye in y_edges[1:-1]:
        cv2.line(c, to_px(SINGLES_MIN, ye), to_px(SINGLES_MAX, ye), (255, 255, 0), 1)


def overlay_3x3_pct(c, vals):
    x_edges = np.linspace(SINGLES_MIN, SINGLES_MAX, 4)
    y_edges = np.linspace(0.0, COURT_L, 4)
    for r_i in range(3):
        for c_i in range(3):
            xm = 0.5 * (x_edges[c_i] + x_edges[c_i + 1])
            ym = 0.5 * (y_edges[3 - r_i] + y_edges[2 - r_i])
            px, py = to_px(xm, ym)
            txt = f"{vals[r_i, c_i]:.1f}%"
            cv2.putText(c, txt, (px - 24, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 35, 20), 3)
            cv2.putText(c, txt, (px - 24, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)


def panel(g, lbl, grid_vals=None):
    p = float(g.max())
    n = np.zeros_like(g) if p <= 1e-6 else np.clip((g / p) ** 0.72, 0.0, 1.0)
    rgb = (CMAP(n)[:, :, :3] * 255).astype(np.uint8)
    # Không flip dọc: hàng 0 (Y=0, Lưới) ở cạnh TRÊN, hàng 129 (Y=6.70, Đáy sân) ở cạnh DƯỚI
    hb = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (W, H))
    ni = cv2.resize(n, (W, H))
    a = ((ni >= 0.08).astype(np.float32) * 0.90)[:, :, None]
    c = np.clip(np.full((H, W, 3), BG, np.float32) * (1.0 - a) + hb * a, 0, 255).astype(np.uint8)
    draw_court_lines(c)
    if grid_vals is not None:
        overlay_3x3_pct(c, grid_vals)
    cv2.putText(c, lbl, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(c, "NET", (W - 50, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 175, 255), 2)
    cv2.putText(c, "BASELINE", (W - 88, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 235), 1, cv2.LINE_AA)
    return c


def _resolve_source_video(match: str) -> Path | None:
    repo_root = HERE.parent
    if isinstance(VIDEOS, dict) and match in VIDEOS and VIDEOS[match]:
        p = Path(VIDEOS[match])
        if not p.is_absolute():
            p = (HERE / p).resolve()
        if p.is_file():
            return p

    tv3_dir = Path(TV3_OUTPUTS_DIR) / match
    manifest_path = tv3_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            vp = data.get("video_path") or data.get("source_video")
            if vp:
                cand = Path(vp)
                if not cand.is_absolute():
                    cand = (repo_root / cand).resolve()
                if cand.is_file():
                    return cand
        except Exception:
            pass

    env_dir = os.environ.get("TV4_VIDEO_DIR", "").strip()
    search_dirs = ([Path(env_dir)] if env_dir else []) + [repo_root / "videos", HERE / "videos"]
    for folder in search_dirs:
        if folder.is_dir():
            for ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                cand = folder / f"{match}{ext}"
                if cand.is_file():
                    return cand

    for pattern in ("source.*", "input.*"):
        for cand in tv3_dir.glob(pattern):
            if cand.is_file():
                return cand
    return None


def _fit_letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    canvas = np.full((target_h, target_w, 3), (24, 38, 26), dtype=np.uint8)
    fh, fw = frame.shape[:2]
    if fh <= 0 or fw <= 0:
        return canvas
    scale = min(target_w / fw, target_h / fh)
    nw = max(1, int(round(fw * scale)))
    nh = max(1, int(round(fh * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        cand = imageio_ffmpeg.get_ffmpeg_exe()
        if cand and Path(cand).is_file():
            return cand
    except Exception:
        pass
    return None


def _open_video_writer(raw: Path, out_mp4: Path, size: tuple[int, int]) -> tuple[cv2.VideoWriter, bool]:
    """Ghi file trung gian mp4v để nén chuẩn H.264 (libx264) nhẹ và tương thích điện thoại/web."""
    return cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, size), False


def _draw_status_badge(img: np.ndarray, text: str, is_active: bool) -> None:
    """Vẽ nhãn trạng thái TRACKING / TV3 FILTERED ở góc dưới khung ORIGINAL."""
    h, w = img.shape[:2]
    bg_col = (34, 122, 52) if is_active else (26, 118, 210)  # BGR: xanh lá / cam nổi bật
    border_col = (120, 235, 145) if is_active else (90, 200, 255)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.50
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x0, y0 = 10, h - th - 20
    x1, y1 = min(w - 10, x0 + tw + 18), h - 8
    cv2.rectangle(img, (x0, y0), (x1, y1), bg_col, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), border_col, 1)
    cv2.putText(img, text, (x0 + 9, y1 - 6), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render_match(match: str, timeline: str = "clock_live"):
    csv_path = Path(TV3_OUTPUTS_DIR) / match / "trajectory_tv3_clean.csv"
    if not csv_path.exists():
        print(f"[SKIP] {match}: missing CSV")
        return
    df = pd.read_csv(csv_path)
    df_all = df.dropna(subset=["time_s"]).sort_values("time_s").reset_index(drop=True)
    v = (
        df[df["is_valid"] == 1]
        .dropna(subset=["time_s", "X_m", "Y_m"])
        .sort_values("time_s")
        .reset_index(drop=True)
    )
    if len(v) < 2:
        print(f"[SKIP] {match}: not enough valid rows")
        return

    out_dir = Path(TV4_OUTPUTS_DIR) / match
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "heatmap_video_raw.mp4"
    out_mp4 = out_dir / "heatmap_video.mp4"
    out_h264 = out_dir / "heatmap_video_h264.mp4"

    grid_path = out_dir / "grid_3x3.csv"
    grid_vals = pd.read_csv(grid_path, index_col=0).to_numpy(dtype=float) if grid_path.exists() else None

    ts = v["time_s"].to_numpy()
    xs_raw = v["X_m"].to_numpy(dtype=float)
    ys_raw = v["Y_m"].to_numpy(dtype=float)
    xs = np.clip(xs_raw, 0.0, COURT_W)
    ys = np.clip(ys_raw, 0.0, COURT_L)
    frames = v["frame_id"].to_numpy() if "frame_id" in v.columns else np.arange(len(v))

    all_ts = df_all["time_s"].to_numpy()
    all_valid = df_all["is_valid"].to_numpy() if "is_valid" in df_all.columns else np.ones(len(df_all), dtype=int)
    all_reason = df_all["reason"].astype(str).to_numpy() if "reason" in df_all.columns else np.full(len(df_all), "ok")

    # Ước lượng dt giữa các mẫu hợp lệ (thường ~1/15s) để hiển thị thời lượng đánh thực tích lũy
    dts = np.diff(ts)
    ok_dts = dts[(dts > 0) & (dts <= 0.35)]
    sample_dt = float(np.median(ok_dts)) if len(ok_dts) else (1.0 / 15.0)

    t0, t1 = float(ts[0]), float(ts[-1])
    duration_s = max(t1 - t0, 1.0)
    out_sec = min(TARGET_SEC, max(15.0, duration_s))
    n_frames = int(round(out_sec * OUT_FPS))

    if timeline == "active":
        # Chế độ nén chỉ chạy các pha đánh cầu thực liên tục (0s khựng)
        active_dur_s = max(len(ts) * sample_dt, 1.0)
        out_sec = min(TARGET_SEC, max(15.0, active_dur_s))
        n_frames = int(round(out_sec * OUT_FPS))
        speed_factor = max(1.0, active_dur_s / out_sec)
        idx_schedule = np.linspace(0, len(ts) - 1, n_frames + 1)
    else:
        # Chế độ mặc định (clock_live): ORIGINAL chạy mượt theo đồng hồ trận gốc,
        # gắn nhãn trực quan khi TV3 lọc bỏ replay/giờ nghỉ (không đóng băng khung hình).
        speed_factor = max(1.0, duration_s / out_sec)
        buckets = np.linspace(t0, t1, n_frames + 1)

    video_path = _resolve_source_video(match)
    cap = cv2.VideoCapture(str(video_path)) if video_path is not None else None
    has_video = cap is not None and cap.isOpened()
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0) if has_video else 30.0
    vid_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if has_video else 0

    cols = 3 if has_video else 2
    wr, wrote_direct_h264 = _open_video_writer(raw, out_mp4, (W * cols, H + HH))

    g_c = np.zeros((130, 120), dtype=np.float32)
    g_d = np.zeros((130, 120), dtype=np.float32)
    x_edges_3x3 = np.linspace(SINGLES_MIN, SINGLES_MAX, 4)
    y_edges_3x3 = np.linspace(0.0, COURT_L, 4)
    live_counts = np.zeros((3, 3), dtype=np.int64)
    live_grid_vals = np.zeros((3, 3), dtype=float)

    def _add_cell(xm: float, ym: float) -> None:
        if SINGLES_MIN <= xm <= SINGLES_MAX and 0.0 <= ym <= COURT_L:
            ci = int(np.searchsorted(x_edges_3x3, xm, side="right")) - 1
            yi = int(np.searchsorted(y_edges_3x3, ym, side="right")) - 1
            ci = max(0, min(2, ci))
            yi = max(0, min(2, yi))
            live_counts[2 - yi, ci] += 1

    ptr = 0
    cum_ptr = 0
    prev_t = t0
    last_f_idx = -1
    last_raw_frame: np.ndarray | None = None
    t_wall0 = time.perf_counter()

    step_iter = range(n_frames + 1)
    for step_i in step_iter:
        if timeline == "active":
            target_idx = int(round(idx_schedule[step_i]))
            bt = float(ts[target_idx])
            n_added = 0
            while cum_ptr <= target_idx:
                stamp(g_c, xs[cum_ptr], ys[cum_ptr])
                _add_cell(xs_raw[cum_ptr], ys_raw[cum_ptr])
                cum_ptr += 1
            while ptr <= target_idx:
                stamp(g_d, xs[ptr], ys[ptr])
                ptr += 1
                n_added += 1
            dt_real = max(0.0, n_added * sample_dt)
            g_d *= float(np.exp(-dt_real / DECAY_TAU_S))
            is_active_now = True
            reason_now = "ok"
            f_idx = int(frames[target_idx])
        else:
            bt = float(buckets[step_i])
            prev_ptr = ptr
            while cum_ptr < len(ts) and ts[cum_ptr] <= bt:
                stamp(g_c, xs[cum_ptr], ys[cum_ptr])
                _add_cell(xs_raw[cum_ptr], ys_raw[cum_ptr])
                cum_ptr += 1
            while ptr < len(ts) and ts[ptr] <= bt:
                stamp(g_d, xs[ptr], ys[ptr])
                ptr += 1
            dt_real = max(0.0, bt - prev_t)
            g_d *= float(np.exp(-dt_real / DECAY_TAU_S))
            prev_t = bt

            # Xác định trạng thái tại mốc bt từ CSV đầy đủ của TV3
            pos = int(np.searchsorted(all_ts, bt, side="right")) - 1
            pos = max(0, min(pos, len(all_ts) - 1))
            is_active_now = (ptr > prev_ptr) or (int(all_valid[pos]) == 1)
            reason_now = str(all_reason[pos])

            # Đọc khung hình ORIGINAL chạy mượt theo đúng đồng hồ video gốc (không đóng băng khi replay/nghỉ)
            f_idx = int(round(bt * vid_fps))
            if vid_total_frames > 0:
                f_idx = max(0, min(f_idx, vid_total_frames - 1))

        active_so_far = cum_ptr * sample_dt
        live_grid_vals = (live_counts / float(cum_ptr)) * 100.0 if cum_ptr > 0 else np.zeros((3, 3), dtype=float)
        p_cum = panel(g_c, f"CUMULATIVE ({active_so_far:.0f}s active)", grid_vals=live_grid_vals)
        p_dec = panel(g_d, f"DECAY (tau={DECAY_TAU_S:.0f}s)")
        panels = [p_cum, p_dec]

        if has_video:
            if f_idx != last_f_idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, vf = cap.read()
                if ok and vf is not None:
                    last_raw_frame = _fit_letterbox(vf, W, H)
                last_f_idx = f_idx
            src_panel = last_raw_frame.copy() if last_raw_frame is not None else np.full((H, W, 3), BG, np.uint8)
            cv2.putText(src_panel, "ORIGINAL", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if is_active_now:
                _draw_status_badge(src_panel, "ACTIVE PLAY | TV3 TRACKING", True)
            else:
                lbl = "TV3 FILTERED: IDLE / BREAK" if "idle" in reason_now else "TV3 FILTERED: REPLAY / CUT"
                _draw_status_badge(src_panel, lbl, False)
            panels = [src_panel] + panels

        hud = np.full((HH, W * cols, 3), HUD, np.uint8)
        cv2.putText(
            hud,
            f"{match} | t={bt:.1f}s | active={active_so_far:.1f}s | speed={speed_factor:.1f}x",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            hud,
            "Target: <2m (105s) | BWF 6.10x6.70m | singles 0.46-5.64m | live TV3 filter status",
            (16, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (210, 250, 215),
            1,
        )
        wr.write(np.vstack([hud, np.hstack(panels)]))

    wr.release()
    if cap is not None:
        cap.release()

    ffmpeg_exe = _find_ffmpeg()
    if wrote_direct_h264:
        print("[INFO] Da xuat truc tiep H.264 (avc1).")
    elif ffmpeg_exe is not None:
        try:
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(raw),
                    "-c:v",
                    "libx264",
                    "-crf",
                    "24",
                    "-preset",
                    "medium",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out_h264),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.replace(out_h264, out_mp4)
            if raw.exists():
                raw.unlink()
        except Exception as exc:
            print(f"[WARN] ffmpeg loi ({exc}) -> giu ban mp4 OpenCV truc tiep.")
            os.replace(raw, out_mp4)
    else:
        print("[INFO] May chua cai ffmpeg/imageio-ffmpeg -> xuat thang ban mp4 OpenCV.")
        os.replace(raw, out_mp4)

    if grid_vals is not None and cum_ptr > 0:
        max_diff = float(np.max(np.abs(live_grid_vals - grid_vals)))
        print(f"[CHECK] {match}: live 3x3 final vs grid_3x3.csv max_diff={max_diff:.4f}% (n={cum_ptr}/{len(ts)})")
    elapsed = time.perf_counter() - t_wall0
    print(f"[OK] {match}: {TARGET_SEC:.0f}s @ {OUT_FPS:.0f}fps | speed={speed_factor:.2f}x | render={elapsed:.1f}s -> {out_mp4}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--match-id", default="", help="Chỉ render 1 mã trận cụ thể")
    parser.add_argument(
        "--timeline",
        choices=["clock_live", "active"],
        default="clock_live",
        help="clock_live = ORIGINAL chạy mượt theo đồng hồ + nhãn lọc TV3; active = chỉ tua các pha đánh thực",
    )
    args = parser.parse_args()

    if args.match_id.strip():
        targets = [args.match_id.strip()]
    elif isinstance(MATCHES, (list, tuple)) and MATCHES:
        targets = list(MATCHES)
    else:
        targets = ["match2_asia2019"]

    for m in targets:
        render_match(m, timeline=args.timeline)


if __name__ == "__main__":
    main()