import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MATCHES, TV3_OUTPUTS_DIR, TV4_OUTPUTS_DIR, VIDEOS
from src.metrics_3x3 import COURT_L, SINGLES_MIN, SINGLES_MAX

COURT_W = 6.10
TARGET_MAX_SEC = 115.0  # Giữ < 2 phút theo yêu cầu TV4


def build_gaussian_kernel(sigma_x_cells=8.0, sigma_y_cells=9.0, radius=24):
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    k = np.exp(-0.5 * ((xx / sigma_x_cells) ** 2 + (yy / sigma_y_cells) ** 2))
    return k / max(k.max(), 1e-8)


def stamp_kernel(grid, x_m, y_m, kernel, weight=1.0):
    h, w = grid.shape
    cx = int(np.clip(x_m / COURT_W * (w - 1), 0, w - 1))
    cy = int(np.clip(y_m / COURT_L * (h - 1), 0, h - 1))
    r = kernel.shape[0] // 2

    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)

    kx0, kx1 = r - (cx - x0), r + (x1 - cx)
    ky0, ky1 = r - (cy - y0), r + (y1 - cy)
    grid[y0:y1, x0:x1] += weight * kernel[ky0:ky1, kx0:kx1]


def grid_to_court_bgr(grid, cmap_name="inferno", out_w=420, out_h=460):
    norm = grid / max(float(grid.max()), 1e-6)
    norm = np.clip(norm, 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(norm)
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # Đồng bộ góc nhìn camera: Y=0 (Lưới / NET) ở TRÊN, Y=6.70 (Baseline) ở DƯỚI
    court = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    def to_px(xm, ym):
        px = int(round(xm / COURT_W * (out_w - 1)))
        py = int(round((ym / COURT_L) * (out_h - 1)))
        return px, py

    p_tl, p_tr = to_px(0.0, 0.0), to_px(COURT_W, 0.0)
    p_bl, p_br = to_px(0.0, COURT_L), to_px(COURT_W, COURT_L)
    cv2.rectangle(court, p_tl, p_br, (255, 255, 255), 2)
    cv2.line(court, to_px(SINGLES_MIN, 0.0), to_px(SINGLES_MIN, COURT_L), (255, 255, 255), 1)
    cv2.line(court, to_px(SINGLES_MAX, 0.0), to_px(SINGLES_MAX, COURT_L), (255, 255, 255), 1)
    cv2.line(court, to_px(COURT_W / 2.0, 1.98), to_px(COURT_W / 2.0, COURT_L), (220, 220, 220), 1)
    cv2.line(court, to_px(0.0, 1.98), to_px(COURT_W, 1.98), (220, 220, 220), 1)
    cv2.line(court, to_px(0.0, 5.94), to_px(COURT_W, 5.94), (220, 220, 220), 1)
    cv2.line(court, p_tl, p_tr, (0, 255, 255), 2)  # Chân lưới Y_m = 0 ở trên
    return court


def render_match_video(match: str, speed_factor: float = 8.0, decay_tau_s: float = 12.0, out_fps: float = 15.0):
    csv_path = TV3_OUTPUTS_DIR / match / "trajectory_tv3_clean.csv"
    df = pd.read_csv(csv_path)
    valid = df[df["is_valid"] == 1].dropna(subset=["frame_id", "time_s", "X_m", "Y_m"]).sort_values("time_s").reset_index(drop=True)
    if len(valid) < 2:
        print(f"[SKIP] {match}: not enough valid rows")
        return

    out_dir = TV4_OUTPUTS_DIR / match
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "heatmap_video.mp4"

    # Tự động tăng tốc nếu trận dài để đảm bảo < 2 phút
    duration_s = float(valid["time_s"].iloc[-1] - valid["time_s"].iloc[0])
    eff_speed = max(speed_factor, duration_s / TARGET_MAX_SEC) if duration_s > 0 else speed_factor

    # Gom theo bucket thời gian để xuất đúng out_fps
    dt_step = eff_speed / out_fps
    t_start = float(valid["time_s"].iloc[0])
    t_end = float(valid["time_s"].iloc[-1])
    buckets = np.arange(t_start, t_end + dt_step, dt_step)

    video_path = VIDEOS.get(match) if isinstance(VIDEOS, dict) else None
    cap = cv2.VideoCapture(video_path) if (video_path and Path(video_path).exists()) else None
    has_video = cap is not None and cap.isOpened()

    panel_w, panel_h = 420, 460
    canvas_w = panel_w * 3 if has_video else panel_w * 2
    canvas_h = panel_h + 70

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (canvas_w, canvas_h))

    kernel = build_gaussian_kernel()
    cum_grid = np.zeros((130, 120), dtype=np.float32)
    decay_grid = np.zeros((130, 120), dtype=np.float32)

    times = valid["time_s"].to_numpy()
    xs = valid["X_m"].to_numpy()
    ys = valid["Y_m"].to_numpy()
    frames = valid["frame_id"].to_numpy()

    ptr = 0
    prev_t = t_start
    cum_dist_m = 0.0
    prev_xy = None
    rendered_frames = 0
    t0_wall = time.perf_counter()

    for b_t in buckets:
        while ptr < len(times) and times[ptr] <= b_t:
            xm, ym = float(xs[ptr]), float(ys[ptr])
            stamp_kernel(cum_grid, xm, ym, kernel, weight=1.0)
            stamp_kernel(decay_grid, xm, ym, kernel, weight=1.0)
            if prev_xy is not None:
                step_d = float(np.hypot(xm - prev_xy[0], ym - prev_xy[1]))
                if step_d < 3.0:
                    cum_dist_m += step_d
            prev_xy = (xm, ym)
            ptr += 1

        dt_real = max(0.0, float(b_t - prev_t))
        decay_grid *= float(np.exp(-dt_real / max(decay_tau_s, 0.5)))
        prev_t = float(b_t)

        cum_panel = grid_to_court_bgr(cum_grid, "inferno", panel_w, panel_h)
        dec_panel = grid_to_court_bgr(decay_grid, "magma", panel_w, panel_h)

        # Vẽ chấm vị trí hiện tại trên cả 2 heatmap
        if prev_xy is not None:
            px = int(round(prev_xy[0] / COURT_W * (panel_w - 1)))
            py = int(round((1.0 - prev_xy[1] / COURT_L) * (panel_h - 1)))
            for p in (cum_panel, dec_panel):
                cv2.circle(p, (px, py), 6, (0, 255, 0), -1)
                cv2.circle(p, (px, py), 8, (255, 255, 255), 1)

        panels = [cum_panel, dec_panel]
        if has_video and ptr > 0:
            target_frame = int(frames[min(ptr - 1, len(frames) - 1)])
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ok, vframe = cap.read()
            if ok and vframe is not None:
                v_resized = cv2.resize(vframe, (panel_w, panel_h))
                panels = [v_resized] + panels
            else:
                panels = [np.zeros((panel_h, panel_w, 3), dtype=np.uint8)] + panels

        body = np.hstack(panels)
        hud = np.zeros((70, canvas_w, 3), dtype=np.uint8)
        info = f"{match} | t={b_t:.1f}s | speed={eff_speed:.1f}x | dist={cum_dist_m:.1f}m | tau={decay_tau_s:.0f}s"
        cv2.putText(hud, info, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        labels = ["VIDEO", "CUMULATIVE", "DECAY"] if len(panels) == 3 else ["CUMULATIVE (10m)", f"DECAY (tau={decay_tau_s:.0f}s)"]
        for i, lbl in enumerate(labels):
            cv2.putText(hud, lbl, (16 + i * panel_w, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        full = np.vstack([hud, body])
        writer.write(full)
        rendered_frames += 1

    writer.release()
    if cap is not None:
        cap.release()

    elapsed = time.perf_counter() - t0_wall
    fps_render = rendered_frames / max(elapsed, 1e-6)
    vid_sec = rendered_frames / out_fps
    print(f"[OK] {match} -> {out_path} ({vid_sec:.1f}s, render_fps={fps_render:.1f})")


def main():
    for match in MATCHES:
        render_match_video(match)


if __name__ == "__main__":
    main()