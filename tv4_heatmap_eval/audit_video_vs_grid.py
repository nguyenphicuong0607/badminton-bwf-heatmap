import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, ".")
from config import TV3_OUTPUTS_DIR, TV4_OUTPUTS_DIR
from src.metrics_3x3 import COURT_L, SINGLES_MIN, SINGLES_MAX

COURT_W = 6.10
match = "match2_asia2019"
csv_path = TV3_OUTPUTS_DIR / match / "trajectory_tv3_clean.csv"
grid_path = TV4_OUTPUTS_DIR / match / "grid_3x3.csv"

df = pd.read_csv(csv_path)
v = df[df["is_valid"] == 1].dropna(subset=["time_s", "X_m", "Y_m"]).copy()

out_of_double = int(((v["X_m"] < 0) | (v["X_m"] > COURT_W) | (v["Y_m"] < 0) | (v["Y_m"] > COURT_L)).sum())
out_of_singles_x = int(((v["X_m"] < SINGLES_MIN) | (v["X_m"] > SINGLES_MAX)).sum())
print(f"[BOUNDS] valid={len(v)} | out_double={out_of_double} | out_singles_x={out_of_singles_x}")

# Tính lại phân bố 3x3 trực tiếp từ X_m, Y_m (kẹp trong vùng đơn giống metrics_3x3)
x_s = v["X_m"].clip(SINGLES_MIN, SINGLES_MAX).to_numpy()
y_s = v["Y_m"].clip(0.0, COURT_L).to_numpy()
x_edges = np.linspace(SINGLES_MIN, SINGLES_MAX, 4)
y_edges = np.linspace(0.0, COURT_L, 4)
hist, _, _ = np.histogram2d(x_s, y_s, bins=[x_edges, y_edges])
pct_raw = hist / max(hist.sum(), 1.0) * 100.0
# Đưa về dạng rows: Back (y lớn), Mid, Front (y nhỏ); cols: Left, Center, Right
pct_grid = np.flipud(pct_raw.T)

if grid_path.exists():
    gdf = pd.read_csv(grid_path, index_col=0)
    ref = gdf.to_numpy(dtype=float)
    diff = np.abs(pct_grid - ref)
    print(f"[3x3 CHECK] MAE={diff.mean():.3f}% | MAX_DIFF={diff.max():.3f}%")
    print("Computed 3x3 (%):\n", np.round(pct_grid, 1))
    print("Saved grid_3x3.csv (%):\n", np.round(ref, 1))

# Kiểm tra frame cuối của heatmap_video_v5.mp4 nếu tồn tại
v5 = TV4_OUTPUTS_DIR / match / "heatmap_video_v5.mp4"
if v5.exists():
    cap = cv2.VideoCapture(str(v5))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n_frames - 1))
    ok, frame = cap.read()
    cap.release()
    if ok and frame is not None:
        h, w, _ = frame.shape
        body = frame[70:, :]
        cum_panel = body[:, : w // 2].copy()
        dec_panel = body[:, w // 2 :].copy()
        # Vẽ lưới 3x3 tương đối lên vùng đơn để soi mắt
        pw, ph = cum_panel.shape[1], cum_panel.shape[0]
        for k in range(4):
            xe = int(round((SINGLES_MIN + k * (SINGLES_MAX - SINGLES_MIN) / 3.0) / COURT_W * (pw - 1)))
            ye = int(round(k * ph / 3.0))
            cv2.line(cum_panel, (xe, 0), (xe, ph - 1), (255, 255, 0), 1)
            cv2.line(cum_panel, (0, ye), (pw - 1, ye), (255, 255, 0), 1)
        check_img = np.hstack([cum_panel, dec_panel])
        check_path = TV4_OUTPUTS_DIR / match / "verify_v5_end_grid.png"
        cv2.imwrite(str(check_path), check_img)
        print(f"[SAVED] {check_path} (frames={n_frames})")
