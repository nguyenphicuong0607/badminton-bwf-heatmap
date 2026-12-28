from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TV4_ROOT = Path(__file__).resolve().parent
if str(TV4_ROOT) not in sys.path:
    sys.path.insert(0, str(TV4_ROOT))

from config import TV3_OUTPUTS_DIR, TV4_OUTPUTS_DIR


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _load_gt(gt_path: Path) -> pd.DataFrame:
    gt = pd.read_csv(gt_path)
    gx = _pick_col(gt, ["gt_X_m", "X_m", "x_m"])
    gy = _pick_col(gt, ["gt_Y_m", "Y_m", "y_m"])
    if not gx or not gy:
        raise ValueError(f"File GT thiếu cột tọa độ mét: {gt_path}")

    out = pd.DataFrame({
        "gt_X_m": pd.to_numeric(gt[gx], errors="coerce"),
        "gt_Y_m": pd.to_numeric(gt[gy], errors="coerce"),
    })
    if "frame_id" in gt.columns:
        out["frame_id"] = pd.to_numeric(gt["frame_id"], errors="coerce")
    if "time_s" in gt.columns:
        out["time_s"] = pd.to_numeric(gt["time_s"], errors="coerce")
    return out.dropna(subset=["gt_X_m", "gt_Y_m"]).reset_index(drop=True)


def _match_predictions(pred_df: pd.DataFrame, gt_df: pd.DataFrame, tol_s: float) -> pd.DataFrame:
    p = pred_df.copy()
    if "is_valid" in p.columns:
        p = p[p["is_valid"] == 1]
    p["X_m"] = pd.to_numeric(p["X_m"], errors="coerce")
    p["Y_m"] = pd.to_numeric(p["Y_m"], errors="coerce")
    if "frame_id" in p.columns:
        p["frame_id"] = pd.to_numeric(p["frame_id"], errors="coerce")
    if "time_s" in p.columns:
        p["time_s"] = pd.to_numeric(p["time_s"], errors="coerce")
    p = p.dropna(subset=["X_m", "Y_m"]).reset_index(drop=True)

    # Ưu tiên khớp theo frame_id nếu cả 2 có
    if "frame_id" in gt_df.columns and "frame_id" in p.columns and gt_df["frame_id"].notna().any():
        g = gt_df.dropna(subset=["frame_id"]).sort_values("frame_id")
        pr = p.dropna(subset=["frame_id"]).sort_values("frame_id")
        merged = pd.merge(g, pr, on="frame_id", how="inner", suffixes=("", "_pred"))
        if not merged.empty:
            return merged

    # Fallback khớp gần nhất theo time_s
    if "time_s" in gt_df.columns and "time_s" in p.columns:
        g = gt_df.dropna(subset=["time_s"]).sort_values("time_s")
        pr = p.dropna(subset=["time_s"]).sort_values("time_s")
        return pd.merge_asof(g, pr, on="time_s", direction="nearest", tolerance=tol_s).dropna(subset=["X_m", "Y_m"])

    raise ValueError("Không có cột chung (frame_id hoặc time_s) để đối chiếu GT và dự đoán.")


def _measure_video_read_fps(video_path: Path | None) -> dict:
    if video_path is None or not video_path.is_file():
        return {"video_exists": False, "read_fps": None, "frames_read": 0, "elapsed_s": None}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"video_exists": True, "read_fps": None, "frames_read": 0, "elapsed_s": None}

    count = 0
    t0 = time.perf_counter()
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    elapsed = max(time.perf_counter() - t0, 1e-6)
    cap.release()
    return {
        "video_exists": True,
        "frames_read": count,
        "elapsed_s": round(elapsed, 3),
        "read_fps": round(count / elapsed, 2),
    }


def evaluate_match(match_id: str, gt_path: Path, tol_s: float = 0.1) -> dict:
    pred_path = Path(TV3_OUTPUTS_DIR) / match_id / "trajectory_tv3_clean.csv"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dự đoán TV3: {pred_path}")

    pred_df = pd.read_csv(pred_path)
    gt_df = _load_gt(gt_path)
    matched = _match_predictions(pred_df, gt_df, tol_s=tol_s)
    if matched.empty:
        raise ValueError(f"Không ghép được cặp mẫu nào giữa GT và TV3 cho '{match_id}'.")

    err_x_cm = (matched["X_m"] - matched["gt_X_m"]).abs().to_numpy() * 100.0
    err_y_cm = (matched["Y_m"] - matched["gt_Y_m"]).abs().to_numpy() * 100.0
    err_xy_cm = np.hypot(
        matched["X_m"].to_numpy() - matched["gt_X_m"].to_numpy(),
        matched["Y_m"].to_numpy() - matched["gt_Y_m"].to_numpy(),
    ) * 100.0

    out_dir = Path(TV4_OUTPUTS_DIR) / match_id
    out_dir.mkdir(parents=True, exist_ok=True)

    detail = matched.copy()
    detail["err_x_cm"] = err_x_cm
    detail["err_y_cm"] = err_y_cm
    detail["err_xy_cm"] = err_xy_cm
    detail.to_csv(out_dir / "eval_matched_errors.csv", index=False)

    video_stats = _measure_video_read_fps(out_dir / "heatmap_video.mp4")

    # Đọc thêm thời gian render nếu có log/meta riêng (tùy chọn)
    tv3_duration_s = None
    if "time_s" in pred_df.columns and len(pred_df) >= 2:
        ts = pd.to_numeric(pred_df["time_s"], errors="coerce").dropna()
        if len(ts) >= 2:
            tv3_duration_s = round(float(ts.iloc[-1] - ts.iloc[0]), 2)

    summary = {
        "match_id": match_id,
        "matched_samples": int(len(matched)),
        "err_xy_mean_cm": round(float(np.mean(err_xy_cm)), 2),
        "err_xy_median_cm": round(float(np.median(err_xy_cm)), 2),
        "err_xy_p95_cm": round(float(np.percentile(err_xy_cm, 95)), 2),
        "err_xy_max_cm": round(float(np.max(err_xy_cm)), 2),
        "err_x_mean_cm": round(float(np.mean(err_x_cm)), 2),
        "err_y_mean_cm": round(float(np.mean(err_y_cm)), 2),
        "tv3_span_s": tv3_duration_s,
        **video_stats,
    }

    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame([summary]).to_csv(out_dir / "eval_metrics.csv", index=False)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Đánh giá sai số (X_m, Y_m) theo cm so với file chấm tay.")
    parser.add_argument("--match-id", required=True, help="Mã trận (VD: match3_sen)")
    parser.add_argument("--gt", required=True, type=Path, help="Đường dẫn file CSV chấm tay")
    parser.add_argument("--tol-s", type=float, default=0.1, help="Dung sai khớp theo time_s (nếu thiếu frame_id)")
    args = parser.parse_args()

    summary = evaluate_match(args.match_id.strip(), args.gt, tol_s=args.tol_s)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())