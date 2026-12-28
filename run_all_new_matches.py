from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TV3_DIR = ROOT / "pipeline_TV1_to_TV3"
TV3_OUT = TV3_DIR / "outputs"
TV4_DIR = ROOT / "tv4_heatmap_eval"
TV4_OUT = TV4_DIR / "outputs"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
VIDEO_SEARCH_DIRS = [
    ROOT / "videos",
    TV3_DIR / "videos",
    TV4_DIR / "videos",
]


def _sanitize_match_id(raw: str, max_len: int = 44) -> str:
    orig = (raw or "").strip()
    s = orig.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("._-") or "match_video"
    if len(cleaned) > max_len:
        tag = hashlib.sha1(orig.encode("utf-8", errors="ignore")).hexdigest()[:6]
        cleaned = f"{cleaned[: max_len - 7].rstrip('._-')}_{tag}"
    return cleaned


def _discover_videos() -> list[Path]:
    found: dict[str, Path] = {}
    for folder in VIDEO_SEARCH_DIRS:
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                found.setdefault(_sanitize_match_id(p.stem), p.resolve())
    return [found[k] for k in sorted(found)]


def _write_manifest(match_id: str, video_path: Path) -> None:
    out_dir = TV3_OUT / match_id
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        rel = os.path.relpath(video_path, ROOT)
    except ValueError:
        rel = str(video_path)
    manifest = {"video_path": rel.replace("\\", "/")}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _sync_tv1_calibration_aliases(match_id: str) -> None:
    """Đồng bộ file *_tv1_native_* sang tên cũ nếu thiếu để tránh lệch tên CLI."""
    cal_dir = TV3_OUT / match_id / "tv1_calibration"
    if not cal_dir.is_dir():
        return

    native_h = cal_dir / f"{match_id}_tv1_native_homography.json"
    legacy_h = cal_dir / f"{match_id}_homography.json"
    if native_h.is_file() and not legacy_h.is_file():
        legacy_h.write_bytes(native_h.read_bytes())
        print(f"[BATCH][CAL] Đã tạo alias {legacy_h.name}")

    native_bg = cal_dir / f"{match_id}_tv1_native_background.jpg"
    legacy_bg = cal_dir / f"{match_id}_bg.png"
    if native_bg.is_file() and not legacy_bg.is_file():
        try:
            import cv2  # type: ignore

            img = cv2.imread(str(native_bg))
            if img is not None:
                cv2.imwrite(str(legacy_bg), img)
                print(f"[BATCH][CAL] Đã convert {native_bg.name} -> {legacy_bg.name}")
                return
        except Exception:
            pass
        legacy_bg.write_bytes(native_bg.read_bytes())
        print(f"[BATCH][CAL] Đã copy {native_bg.name} -> {legacy_bg.name}")


def _needs_tv3(match_id: str, force: bool) -> bool:
    csv_path = TV3_OUT / match_id / "trajectory_tv3_clean.csv"
    return force or not csv_path.is_file()


def _needs_tv4(match_id: str, force: bool) -> bool:
    csv_path = TV3_OUT / match_id / "trajectory_tv3_clean.csv"
    if not csv_path.is_file():
        return False
    out_mp4 = TV4_OUT / match_id / "heatmap_video.mp4"
    if force or not out_mp4.is_file():
        return True
    return csv_path.stat().st_mtime_ns > out_mp4.stat().st_mtime_ns


def _run_cmd(cmd: list[str], cwd: Path, label: str, log_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    print(f"[BATCH] {label}: {' '.join(cmd)}")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"\n=== {label}: {' '.join(cmd)} (exit={proc.returncode}) ===\n")
        if proc.stdout:
            f.write(proc.stdout)
        if proc.stderr:
            f.write(proc.stderr)

    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr.rstrip())
        raise RuntimeError(f"{label} thất bại (exit={proc.returncode}). Xem log: {log_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy TV1-TV3 và TV4 cho mọi video mới.")
    parser.add_argument("--force", action="store_true", help="Chạy lại cả các trận đã có output")
    parser.add_argument("--skip-tv3", action="store_true", help="Chỉ chạy TV4 cho các trận đã có CSV")
    parser.add_argument("--force-sbs", action="store_true", help="Ép ghép side-by-side ở TV4")
    parser.add_argument(
        "--no-match-id-tv3",
        action="store_true",
        help="Bỏ --match-id khi gọi run_tv1_to_tv3.py nếu script không hỗ trợ",
    )
    args = parser.parse_args()

    videos = _discover_videos()
    if not videos:
        print("[BATCH][INFO] Không tìm thấy video nào trong các thư mục videos/.")
        return 0

    tv3_script = TV3_DIR / "run_tv1_to_tv3.py"
    tv4_script = TV4_DIR / "run_tv4_for_match.py"
    metrics_script = TV4_DIR / "src" / "metrics_3x3.py"

    for video_path in videos:
        match_id = _sanitize_match_id(video_path.stem)
        _write_manifest(match_id, video_path)
        _sync_tv1_calibration_aliases(match_id)
        err_log = TV4_OUT / match_id / "batch_error.log"

        try:
            if not args.skip_tv3 and _needs_tv3(match_id, args.force):
                if not tv3_script.is_file():
                    raise FileNotFoundError(f"Thiếu script TV1-TV3: {tv3_script}")
                tv3_cmd = [sys.executable, str(tv3_script), "--video", str(video_path)]
                if not args.no_match_id_tv3:
                    tv3_cmd.extend(["--video-id", match_id])
                if args.force:
                    tv3_cmd.append("--force-tv1")
                _run_cmd(tv3_cmd, cwd=TV3_DIR, label=f"TV1-TV3 ({match_id})", log_path=err_log)
                _sync_tv1_calibration_aliases(match_id)

            if _needs_tv4(match_id, args.force):
                if metrics_script.is_file():
                    _run_cmd(
                        [sys.executable, str(metrics_script), "--match-id", match_id],
                        cwd=TV4_DIR,
                        label=f"Metrics 3x3 ({match_id})",
                        log_path=err_log,
                    )
                tv4_cmd = [sys.executable, str(tv4_script), "--match-id", match_id]
                if args.force_sbs:
                    tv4_cmd.append("--force-side-by-side")
                _run_cmd(tv4_cmd, cwd=TV4_DIR, label=f"TV4 ({match_id})", log_path=err_log)
            else:
                print(f"[BATCH][SKIP] {match_id}: đã có output mới nhất.")
        except Exception as exc:
            print(f"[BATCH][ERR] {exc} (tiếp tục trận kế tiếp)")

    if metrics_script.is_file():
        subprocess.run([sys.executable, str(metrics_script)], cwd=str(TV4_DIR))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())