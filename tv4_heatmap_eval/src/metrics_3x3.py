import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import MATCHES, TV3_OUTPUTS_DIR, TV4_OUTPUTS_DIR

COURT_L = 6.70
SINGLES_MIN, SINGLES_MAX = 0.46, 5.64


def compute_grid_3x3(valid_df: pd.DataFrame) -> pd.DataFrame:
    """Tính % thời gian hiện diện trên lưới 3x3 vùng đơn BWF (X_m: 0.46..5.64, Y_m: 0.0..6.70)."""
    x_edges = np.linspace(SINGLES_MIN, SINGLES_MAX, 4)
    y_edges = np.linspace(0.0, COURT_L, 4)

    sub = valid_df.dropna(subset=["X_m", "Y_m"])
    if len(sub) == 0:
        zeros = np.zeros((3, 3), dtype=float)
        return pd.DataFrame(zeros, index=["Back", "Mid", "Front"], columns=["Left", "Center", "Right"])

    hist, _, _ = np.histogram2d(sub["X_m"].to_numpy(), sub["Y_m"].to_numpy(), bins=[x_edges, y_edges])
    pct = (hist / len(sub)) * 100.0
    return pd.DataFrame(
        pct.T[::-1],  # Hàng trên = cuối sân, hàng dưới = lưới
        index=["Back", "Mid", "Front"],
        columns=["Left", "Center", "Right"],
    )


def compute_kinematics(valid_df: pd.DataFrame, stats_json_path: Path | None = None) -> dict:
    """Tính quãng đường, tốc độ và thời lượng ĐÁNH CẦU THỰC (active play) từ bảng tọa độ hợp lệ."""
    d = valid_df.dropna(subset=["time_s", "X_m", "Y_m"]).sort_values("time_s").reset_index(drop=True)
    if len(d) < 2:
        return {
            "valid_rows": int(len(d)),
            "duration_s": 0.0,
            "span_s": 0.0,
            "total_dist_m": 0.0,
            "avg_speed_mps": 0.0,
            "p95_speed_mps": 0.0,
        }

    dt = d["time_s"].diff().to_numpy()
    dist = np.hypot(d["X_m"].diff().to_numpy(), d["Y_m"].diff().to_numpy())
    ok_step = (dt > 0) & (dt <= 0.35)
    speeds = np.where(ok_step, dist / np.where(dt > 0, dt, np.nan), np.nan)
    valid_speeds = speeds[~np.isnan(speeds)]

    # Thời lượng đánh cầu thực: ưu tiên đọc từ trajectory_tv3_stats.json, fallback tổng các bước hợp lệ
    active_dur_s: float | None = None
    if stats_json_path is not None and stats_json_path.is_file():
        try:
            st = json.loads(stats_json_path.read_text(encoding="utf-8"))
            if "active_play_duration_s" in st:
                active_dur_s = float(st["active_play_duration_s"])
        except Exception:
            active_dur_s = None
    if active_dur_s is None:
        pos_dt = dt[ok_step]
        dt_med = float(np.median(pos_dt)) if len(pos_dt) else (1.0 / 15.0)
        active_dur_s = float(len(d) * dt_med)

    return {
        "valid_rows": int(len(d)),
        "duration_s": round(active_dur_s, 2),
        "span_s": round(float(d["time_s"].iloc[-1] - d["time_s"].iloc[0]), 2),
        "total_dist_m": round(float(np.nansum(dist[ok_step])), 2),
        "avg_speed_mps": round(float(np.mean(valid_speeds)), 3) if len(valid_speeds) else 0.0,
        "p95_speed_mps": round(float(np.percentile(valid_speeds, 95)), 3) if len(valid_speeds) else 0.0,
    }


def run_all_matches(
    tv3_outputs_dir: Path = TV3_OUTPUTS_DIR,
    tv4_outputs_dir: Path = TV4_OUTPUTS_DIR,
    match_id: str | None = None,
) -> pd.DataFrame:
    # Luôn tái tạo summary_all_matches.csv đầy đủ cho mọi trận đã có CSV
    matches = sorted([
        p.name for p in tv3_outputs_dir.iterdir()
        if p.is_dir() and (p / "trajectory_tv3_clean.csv").exists()
    ]) if tv3_outputs_dir.exists() else list(MATCHES)

    summary = []
    for match in matches:
        csv_path = tv3_outputs_dir / match / "trajectory_tv3_clean.csv"
        stats_path = tv3_outputs_dir / match / "trajectory_tv3_stats.json"
        df = pd.read_csv(csv_path)
        valid = df[df["is_valid"] == 1]

        out_dir = tv4_outputs_dir / match
        out_dir.mkdir(parents=True, exist_ok=True)

        if not match_id or match == match_id or not (out_dir / "grid_3x3.csv").exists():
            grid_df = compute_grid_3x3(valid)
            grid_df.to_csv(out_dir / "grid_3x3.csv")

        row = {"match": match}
        row.update(compute_kinematics(valid, stats_json_path=stats_path))

        if "reason" in df.columns and len(df) > 0:
            reasons = df["reason"].value_counts(normalize=True)
            row["ok_pct"] = round(float(reasons.get("ok", 0.0) * 100.0), 2)
            row["jump_fix_pct"] = round(float(reasons.get("jump_fix", 0.0) * 100.0), 2)
            row["interp_pct"] = round(float(reasons.get("interpolated", 0.0) * 100.0), 2)

        summary.append(row)

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(tv4_outputs_dir / "summary_all_matches.csv", index=False)
    return summary_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-id", default="", help="Tùy chọn chỉ cập nhật grid_3x3 cho 1 trận")
    args = ap.parse_args()
    df_summary = run_all_matches(match_id=args.match_id.strip() or None)
    print(df_summary.to_string(index=False))
