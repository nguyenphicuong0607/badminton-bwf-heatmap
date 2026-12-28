from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

TV4_DIR = Path(__file__).resolve().parent


def _find_tv4_script(app_file: Path) -> Path | None:
    """Tự dò tv4_heatmap_eval/run_tv4_for_match.py theo vị trí app (không hardcode máy)."""
    search_roots = [app_file.resolve().parent, *app_file.resolve().parents[:4]]
    for root in search_roots:
        candidate = root / "tv4_heatmap_eval" / "run_tv4_for_match.py"
        if candidate.exists():
            return candidate
        sibling = root.parent / "tv4_heatmap_eval" / "run_tv4_for_match.py"
        if sibling.exists():
            return sibling
    return None


def _classify_tv4_error(output_text: str) -> str:
    text = output_text.lower()
    missing_hints = []
    if "no module named" in text or "modulenotfounderror" in text:
        missing_hints.append("Thiếu thư viện/module Python trong môi trường đang chạy app")
    if "ffmpeg" in text and ("not found" in text or "no such file" in text or "winerror 2" in text):
        missing_hints.append("Thiếu ffmpeg hoặc chưa đưa ffmpeg vào PATH")
    if "filenotfounderror" in text and "trajectory_tv3_clean.csv" in text:
        missing_hints.append("Không tìm thấy trajectory_tv3_clean.csv bàn giao từ TV3")
    return " | ".join(missing_hints) if missing_hints else "Lỗi khi thực thi TV4 (xem chi tiết log bên dưới)"


def run_tv4_pipeline_for_match(match_id: str, log_fn=None, timeline: str = "clock_live") -> bool:
    """Chạy trực tiếp đủ 3 bước TV4 cho 1 trận: metrics_3x3 -> render_heatmaps -> make_v5."""
    def emit(msg: str):
        if log_fn:
            log_fn(msg)
        else:
            print(msg, flush=True)

    match_id = (match_id or "").strip()
    if not match_id:
        emit("[TV4][WARN] Bỏ qua: Mã trận (ID) đang trống.")
        return False

    csv_path = TV4_DIR.parent / "pipeline_TV1_to_TV3" / "outputs" / match_id / "trajectory_tv3_clean.csv"
    if not csv_path.exists():
        emit(f"[TV4][ERR] Chưa có file bàn giao TV3: {csv_path}")
        return False

    env = os.environ.copy()
    env["PYTHONPATH"] = str(TV4_DIR)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    steps = [
        ("metrics_3x3", [sys.executable, str(TV4_DIR / "src" / "metrics_3x3.py"), "--match-id", match_id]),
        ("render_heatmaps", [sys.executable, str(TV4_DIR / "src" / "render_heatmaps.py")]),
        ("make_v5", [sys.executable, str(TV4_DIR / "make_v5.py"), "--match-id", match_id, "--timeline", timeline]),
    ]
    for label, cmd in steps:
        emit(f"[TV4] Bước {label} ({match_id})...")
        proc = subprocess.run(
            cmd,
            cwd=str(TV4_DIR),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.stdout:
            emit(proc.stdout.rstrip())
        if proc.returncode != 0:
            combined = "\n".join(p for p in (proc.stdout, proc.stderr) if p).strip()
            emit(f"[TV4][ERR] {label} thất bại (exit={proc.returncode}): {_classify_tv4_error(combined)}")
            if proc.stderr:
                emit(proc.stderr.rstrip())
            return False

    out_video = TV4_DIR / "outputs" / match_id / "heatmap_video.mp4"
    if not out_video.exists() or out_video.stat().st_size == 0:
        emit(f"[TV4][ERR] Thiếu hoặc rỗng video đầu ra: {out_video}")
        return False

    emit(f"[TV4][OK] Hoàn tất '{match_id}' -> {out_video} ({out_video.stat().st_size:,} bytes)")
    return True


def run_tv4_safe(match_id: str, log_fn=None, app_file: Path | None = None, timeout_s: int = 900) -> bool:
    """Gọi TV4 an toàn cho 1 trận; trả về True nếu có heatmap_video.mp4 hợp lệ."""
    return run_tv4_pipeline_for_match(match_id=match_id, log_fn=log_fn)


def trigger_tv4_in_background(match_id: str, log_fn=None, on_done=None, app_file: Path | None = None):
    """Chạy ở luồng nền để không khóa giao diện app TV1->TV3."""
    def worker():
        ok = run_tv4_safe(match_id=match_id, log_fn=log_fn, app_file=app_file)
        if on_done:
            on_done(ok)

    threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy trọn bộ TV4 (3x3 metrics + PNG heatmaps + video) cho 1 trận.")
    parser.add_argument("--match-id", required=True, help="Mã trận (VD: match1_denmark_test)")
    parser.add_argument("--force-side-by-side", action="store_true", help="Tùy chọn giữ tương thích CLI batch")
    parser.add_argument(
        "--timeline",
        choices=["clock_live", "active"],
        default="clock_live",
        help="clock_live = ORIGINAL chạy mượt kèm nhãn lọc TV3; active = nén chỉ chạy pha đánh thực",
    )
    args = parser.parse_args()
    ok = run_tv4_pipeline_for_match(args.match_id, timeline=args.timeline)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
