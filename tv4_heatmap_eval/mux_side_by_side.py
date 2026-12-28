from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def build_side_by_side(
    heatmap_video: Path,
    source_video: Path,
    out_video: Path,
    speed: float = 8.8,
    fps: int = 15,
) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    if not heatmap_video.exists() or not source_video.exists():
        return False

    out_video.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_video.with_name(f"{out_video.stem}_tmp.mp4")

    # Lấy chiều cao video heatmap để scale video gốc khớp chiều cao, đồng bộ tốc độ theo `speed`
    pts_factor = 1.0 / max(speed, 0.1)
    vf = (
        f"[1:v]setpts={pts_factor}*PTS,fps={fps},scale=-2:ih:flags=lanczos,"
        f"drawtext=text='ORIGINAL':x=16:y=16:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6[src];"
        f"[0:v]fps={fps}[hm];"
        f"[src][hm]hstack=inputs=2:shortest=1,format=yuv420p[v]"
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(heatmap_video),
        "-i",
        str(source_video),
        "-filter_complex",
        vf,
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size == 0:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        return False

    tmp_out.replace(out_video)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heatmap", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--speed", type=float, default=8.8)
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()
    return 0 if build_side_by_side(args.heatmap, args.source, args.out, args.speed, args.fps) else 1


if __name__ == "__main__":
    raise SystemExit(main())