r"""
Giao diện người dùng hiện đại — Phần mềm Phân tích Bản đồ nhiệt Cầu lông Đơn.
Thiết kế tối giản, trực quan, dễ thao tác cho buổi báo cáo / trình diễn:
  - Chọn video trận đấu (.mp4) -> bấm "Bắt đầu phân tích"
  - Xem trực tiếp Bản đồ nhiệt 3x3, Tích lũy, 15 giây gần nhất & Khung vạch sân
  - Hiển thị 4 thẻ thông số di chuyển và nút "Xem Video Phân tích" nổi bật
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
import unicodedata
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
TV3_OUTPUTS = ROOT / "outputs"
TV4_DIR = REPO_ROOT / "tv4_heatmap_eval"
TV4_OUTPUTS = TV4_DIR / "outputs"

# Bảng màu giao diện hiện đại (chủ đề sân cầu lông xanh ngọc + nền sáng sạch)
C_BG = "#eef2f6"
C_CARD = "#ffffff"
C_BORDER = "#d8e1eb"
C_HEADER = "#12372a"
C_ACCENT = "#16a34a"
C_ACCENT_HOV = "#15803d"
C_BLUE = "#0284c7"
C_BLUE_HOV = "#0369a1"
C_DANGER = "#dc2626"
C_DANGER_HOV = "#b91c1c"
C_TEXT = "#0f172a"
C_MUTED = "#475569"
C_SUBTLE_BG = "#f8fafc"
C_PILL_BG = "#e2e8f0"
C_KPI_BG = "#f0fdf4"
C_KPI_BORDER = "#bbf7d0"


def sanitize_video_id(stem: str, max_len: int = 44) -> str:
    raw = (stem or "").strip()
    s = raw.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("._-") or "badminton_match"
    if len(cleaned) > max_len:
        tag = hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:6]
        cleaned = f"{cleaned[: max_len - 7].rstrip('._-')}_{tag}"
    return cleaned


def open_path_in_os(path: Path) -> None:
    if not path.exists():
        messagebox.showwarning("Không tìm thấy tệp", f"Đường dẫn chưa tồn tại:\n{path}")
        return
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as exc:
        messagebox.showerror("Lỗi mở tệp", f"Không thể mở:\n{path}\n\nChi tiết: {exc}")


def load_tk_preview_image(img_path: Path, max_w: int, max_h: int) -> tk.PhotoImage | None:
    if not img_path.is_file():
        return None
    try:
        arr = np.frombuffer(img_path.read_bytes(), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        scale = min(max_w / max(1, w), max_h / max(1, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", resized)
        if not ok:
            return None
        return tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))
    except Exception:
        return None


def make_card(parent: tk.Widget, pad_x: int = 14, pad_y: int = 12) -> tk.Frame:
    """Tạo thẻ trắng phẳng có viền mảnh hiện đại."""
    card = tk.Frame(
        parent,
        bg=C_CARD,
        highlightbackground=C_BORDER,
        highlightthickness=1,
        padx=pad_x,
        pady=pad_y,
    )
    return card


class BadmintonHeatmapApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Phân tích Bản đồ nhiệt Cầu lông Đơn")
        self.root.geometry("1140x730")
        self.root.minsize(960, 640)
        self.root.configure(bg=C_BG)

        self.proc: subprocess.Popen[str] | None = None
        self.stop_requested = False
        self.log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.preview_photo: tk.PhotoImage | None = None
        self._resize_job: str | None = None

        self.current_match_id: str = ""
        self.video_var = tk.StringVar(value="")
        self.video_id_var = tk.StringVar(value="")
        self.existing_match_var = tk.StringVar(value="")
        self.window_mode_var = tk.StringVar(value="10min")
        self.timeline_mode_var = tk.StringVar(value="clock_live")
        self.auto_open_video_var = tk.BooleanVar(value=False)

        self.preview_tab_var = tk.StringVar(value="grid_3x3")
        self.status_var = tk.StringVar(value="Sẵn sàng — chọn video trận đấu hoặc xem nhanh kết quả có sẵn.")

        self.kpi_dur_var = tk.StringVar(value="—")
        self.kpi_dist_var = tk.StringVar(value="—")
        self.kpi_spd_var = tk.StringVar(value="—")
        self.kpi_pts_var = tk.StringVar(value="—")

        self.tab_buttons: dict[str, tk.Button] = {}
        self.log_visible = False

        self._build_ui()
        self._refresh_existing_matches(select_first=True)
        self._poll_log_queue()
        self.root.after(150, self._render_preview)

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("vista" if os.name == "nt" else "clam")
        except Exception:
            pass
        style.configure("App.Horizontal.TProgressbar", troughcolor="#e2e8f0", background=C_ACCENT, thickness=6)

        # ---------- Top Header ----------
        header = tk.Frame(self.root, bg=C_HEADER, padx=20, pady=10)
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text="PHÂN TÍCH BẢN ĐỒ NHIỆT CẦU LÔNG ĐƠN",
            font=("Segoe UI", 13, "bold"),
            fg="#ffffff",
            bg=C_HEADER,
        ).pack(anchor=tk.W)
        tk.Label(
            header,
            text="Tự động định vị mặt sân chuẩn BWF  •  Theo dõi vị trí vận động viên  •  Bản đồ nhiệt 3×3 & Video trực quan",
            font=("Segoe UI", 9),
            fg="#bbf7d0",
            bg=C_HEADER,
        ).pack(anchor=tk.W, pady=(1, 0))

        # Thanh nhấn xanh ngọc mảnh dưới header
        tk.Frame(self.root, bg=C_ACCENT, height=3).pack(fill=tk.X)

        # ---------- Main 2-column Workspace ----------
        workspace = tk.Frame(self.root, bg=C_BG, padx=14, pady=12)
        workspace.pack(fill=tk.BOTH, expand=True)
        workspace.columnconfigure(0, weight=44, uniform="col")
        workspace.columnconfigure(1, weight=56, uniform="col")
        workspace.rowconfigure(0, weight=1)

        # ==================== LEFT COLUMN: CONTROLS ====================
        left_col = tk.Frame(workspace, bg=C_BG)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        # Card 1: Input Video & Saved Matches
        c1 = make_card(left_col, pad_x=14, pad_y=10)
        c1.pack(fill=tk.X, pady=(0, 8))

        tk.Label(c1, text="1. Chọn video phân tích", font=("Segoe UI", 10, "bold"), fg=C_TEXT, bg=C_CARD).pack(anchor=tk.W, pady=(0, 6))

        r_vid = tk.Frame(c1, bg=C_CARD)
        r_vid.pack(fill=tk.X, pady=(0, 6))
        self.video_entry = tk.Entry(
            r_vid,
            textvariable=self.video_var,
            font=("Segoe UI", 9),
            bg=C_SUBTLE_BG,
            fg=C_TEXT,
            relief=tk.FLAT,
            bd=0,
            highlightbackground="#cbd5e1",
            highlightcolor=C_ACCENT,
            highlightthickness=1,
        )
        self.video_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5, padx=(0, 8))
        tk.Button(
            r_vid,
            text="Chọn video...",
            command=self._browse_video,
            bg="#e2e8f0",
            fg=C_TEXT,
            activebackground="#cbd5e1",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        r_name = tk.Frame(c1, bg=C_CARD)
        r_name.pack(fill=tk.X, pady=(0, 7))
        tk.Label(r_name, text="Tên lưu trận:", font=("Segoe UI", 9), fg=C_MUTED, bg=C_CARD, width=12, anchor=tk.W).pack(side=tk.LEFT)
        tk.Entry(
            r_name,
            textvariable=self.video_id_var,
            font=("Segoe UI", 9),
            bg=C_SUBTLE_BG,
            fg=C_TEXT,
            relief=tk.FLAT,
            bd=0,
            highlightbackground="#cbd5e1",
            highlightcolor=C_ACCENT,
            highlightthickness=1,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)

        tk.Frame(c1, bg="#e2e8f0", height=1).pack(fill=tk.X, pady=(0, 7))

        r_exist = tk.Frame(c1, bg=C_CARD)
        r_exist.pack(fill=tk.X)
        tk.Label(r_exist, text="Trận có sẵn:", font=("Segoe UI", 9), fg=C_MUTED, bg=C_CARD, width=12, anchor=tk.W).pack(side=tk.LEFT)
        self.match_combo = ttk.Combobox(r_exist, textvariable=self.existing_match_var, state="readonly", font=("Segoe UI", 9))
        self.match_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.match_combo.bind("<<ComboboxSelected>>", self._on_select_existing_match)
        tk.Button(
            r_exist,
            text="Tải lại",
            command=lambda: self._refresh_existing_matches(select_first=False),
            bg="#e2e8f0",
            fg=C_TEXT,
            activebackground="#cbd5e1",
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        # Card 2: Simple Analysis Mode
        c2 = make_card(left_col, pad_x=14, pad_y=10)
        c2.pack(fill=tk.X, pady=(0, 8))

        tk.Label(c2, text="2. Chế độ phân tích", font=("Segoe UI", 10, "bold"), fg=C_TEXT, bg=C_CARD).pack(anchor=tk.W, pady=(0, 5))

        m1 = tk.Frame(c2, bg=C_CARD)
        m1.pack(fill=tk.X, pady=(0, 3))
        tk.Label(m1, text="Thời lượng:", font=("Segoe UI", 9), fg=C_MUTED, bg=C_CARD, width=12, anchor=tk.W).pack(side=tk.LEFT)
        tk.Radiobutton(
            m1,
            text="10 phút đánh thực",
            variable=self.window_mode_var,
            value="10min",
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_CARD,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 14))
        tk.Radiobutton(
            m1,
            text="Toàn bộ video",
            variable=self.window_mode_var,
            value="full",
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_CARD,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)

        m2 = tk.Frame(c2, bg=C_CARD)
        m2.pack(fill=tk.X, pady=(0, 3))
        tk.Label(m2, text="Kiểu video:", font=("Segoe UI", 9), fg=C_MUTED, bg=C_CARD, width=12, anchor=tk.W).pack(side=tk.LEFT)
        tk.Radiobutton(
            m2,
            text="Theo mạch trận gốc",
            variable=self.timeline_mode_var,
            value="clock_live",
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_CARD,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 10))
        tk.Radiobutton(
            m2,
            text="Chỉ ghép pha đánh",
            variable=self.timeline_mode_var,
            value="active",
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_CARD,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            c2,
            text="Tự động mở video sau khi phân tích xong",
            variable=self.auto_open_video_var,
            bg=C_CARD,
            fg=C_MUTED,
            activebackground=C_CARD,
            font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(1, 0))

        # Card 3: Primary Action + Progress + Clean Log
        c3 = make_card(left_col, pad_x=14, pad_y=10)
        c3.pack(fill=tk.BOTH, expand=True)

        btn_row = tk.Frame(c3, bg=C_CARD)
        btn_row.pack(fill=tk.X, pady=(0, 8))

        self.run_btn = tk.Button(
            btn_row,
            text="▶   BẮT ĐẦU PHÂN TÍCH",
            command=self._start_pipeline,
            bg=C_ACCENT,
            fg="#ffffff",
            activebackground=C_ACCENT_HOV,
            activeforeground="#ffffff",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            padx=16,
            pady=8,
            cursor="hand2",
        )
        self.run_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        self.stop_btn = tk.Button(
            btn_row,
            text="■  Dừng",
            command=self._stop_pipeline,
            bg=C_DANGER,
            fg="#ffffff",
            activebackground=C_DANGER_HOV,
            activeforeground="#ffffff",
            disabledforeground="#f8fafc",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=14,
            pady=8,
            state=tk.DISABLED,
        )
        self.stop_btn.pack(side=tk.RIGHT)

        self.progress = ttk.Progressbar(c3, mode="indeterminate", style="App.Horizontal.TProgressbar")
        self.progress.pack(fill=tk.X, pady=(0, 5))

        tk.Label(
            c3,
            textvariable=self.status_var,
            font=("Segoe UI", 9, "bold"),
            fg=C_TEXT,
            bg=C_CARD,
            wraplength=420,
            justify=tk.LEFT,
            anchor=tk.W,
        ).pack(fill=tk.X, pady=(0, 6))

        log_hdr = tk.Frame(c3, bg=C_CARD)
        log_hdr.pack(fill=tk.X, pady=(0, 3))
        tk.Label(log_hdr, text="Tiến trình chi tiết", font=("Segoe UI", 8, "bold"), fg=C_MUTED, bg=C_CARD).pack(side=tk.LEFT)

        self.log_box = scrolledtext.ScrolledText(
            c3,
            wrap=tk.WORD,
            font=("Consolas", 8),
            bg="#0f172a",
            fg="#e2e8f0",
            insertbackground="#e2e8f0",
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=6,
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)

        # ==================== RIGHT COLUMN: HEATMAP STUDIO & VIDEO ====================
        right_card = make_card(workspace, pad_x=16, pad_y=12)
        right_card.grid(row=0, column=1, sticky="nsew")

        # Segmented pill tabs at top
        top_bar = tk.Frame(right_card, bg=C_CARD)
        top_bar.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))
        tk.Label(top_bar, text="Kết quả trực quan", font=("Segoe UI", 10, "bold"), fg=C_TEXT, bg=C_CARD).pack(side=tk.LEFT)

        pill_wrap = tk.Frame(top_bar, bg=C_PILL_BG, padx=3, pady=3)
        pill_wrap.pack(side=tk.RIGHT)
        for key, label in (
            ("grid_3x3", "Lưới 3×3"),
            ("cumulative", "Tích lũy"),
            ("decay", "15s gần nhất"),
            ("tv1_check", "Vạch sân"),
        ):
            b = tk.Button(
                pill_wrap,
                text=label,
                command=lambda k=key: self._select_tab(k),
                font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT,
                padx=9,
                pady=3,
                cursor="hand2",
                bd=0,
            )
            b.pack(side=tk.LEFT, padx=1)
            self.tab_buttons[key] = b
        self._style_tab_buttons()

        # Bottom controls packed FIRST so they never clip
        sub_btns = tk.Frame(right_card, bg=C_CARD)
        sub_btns.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        self.open_img_btn = tk.Button(
            sub_btns,
            text="Phóng to ảnh",
            command=self._open_current_preview_image,
            bg="#e2e8f0",
            fg=C_TEXT,
            activebackground="#cbd5e1",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=6,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self.open_img_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.open_tv4_dir_btn = tk.Button(
            sub_btns,
            text="Mở thư mục kết quả",
            command=self._open_tv4_dir,
            bg="#e2e8f0",
            fg=C_TEXT,
            activebackground="#cbd5e1",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=6,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self.open_tv4_dir_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.summary_csv_btn = tk.Button(
            sub_btns,
            text="Bảng thống kê",
            command=self._open_summary_csv,
            bg="#e2e8f0",
            fg=C_TEXT,
            activebackground="#cbd5e1",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=6,
            cursor="hand2",
        )
        self.summary_csv_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Prominent Play Video CTA button
        self.play_video_btn = tk.Button(
            right_card,
            text="▶   XEM VIDEO PHÂN TÍCH (MP4)",
            command=self._open_video,
            bg=C_BLUE,
            fg="#ffffff",
            activebackground=C_BLUE_HOV,
            activeforeground="#ffffff",
            disabledforeground="#cbd5e1",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            pady=10,
            cursor="hand2",
            state=tk.DISABLED,
        )
        self.play_video_btn.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))

        # 4 clean KPI metric tiles
        kpi_grid = tk.Frame(right_card, bg=C_CARD)
        kpi_grid.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        for idx, (lbl, var) in enumerate(
            [
                ("Đánh cầu thực", self.kpi_dur_var),
                ("Quãng đường", self.kpi_dist_var),
                ("Tốc độ TB", self.kpi_spd_var),
                ("Số điểm sạch", self.kpi_pts_var),
            ]
        ):
            kpi_grid.columnconfigure(idx, weight=1, uniform="kpi")
            tile = tk.Frame(kpi_grid, bg=C_KPI_BG, highlightbackground=C_KPI_BORDER, highlightthickness=1, padx=8, pady=6)
            tile.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 4, 0))
            tk.Label(tile, text=lbl, font=("Segoe UI", 8), fg=C_MUTED, bg=C_KPI_BG).pack(anchor=tk.W)
            tk.Label(tile, textvariable=var, font=("Segoe UI", 11, "bold"), fg="#14532d", bg=C_KPI_BG).pack(anchor=tk.W, pady=(1, 0))

        # Hero Heatmap Preview Canvas
        self.preview_canvas = tk.Label(
            right_card,
            text="Chưa có dữ liệu hiển thị.\nHãy chọn video và bấm 'Bắt đầu phân tích'.",
            bg=C_SUBTLE_BG,
            fg=C_MUTED,
            font=("Segoe UI", 10),
            highlightbackground=C_BORDER,
            highlightthickness=1,
            anchor=tk.CENTER,
        )
        self.preview_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.preview_canvas.bind("<Configure>", lambda _e: self._schedule_preview_resize())

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- Tab styling & match loading ----------
    def _select_tab(self, key: str) -> None:
        self.preview_tab_var.set(key)
        self._style_tab_buttons()
        self._render_preview()

    def _style_tab_buttons(self) -> None:
        cur = self.preview_tab_var.get()
        for k, btn in self.tab_buttons.items():
            if k == cur:
                btn.configure(bg=C_HEADER, fg="#ffffff", activebackground=C_HEADER, activeforeground="#ffffff")
            else:
                btn.configure(bg=C_PILL_BG, fg=C_MUTED, activebackground="#cbd5e1", activeforeground=C_TEXT)

    def _discover_matches(self) -> list[str]:
        found: set[str] = set()
        if TV4_OUTPUTS.is_dir():
            for p in TV4_OUTPUTS.iterdir():
                if p.is_dir() and not p.name.startswith("_"):
                    if (p / "heatmap_grid_3x3.png").is_file() or (p / "heatmap_video.mp4").is_file():
                        found.add(p.name)
        if TV3_OUTPUTS.is_dir():
            for p in TV3_OUTPUTS.iterdir():
                if p.is_dir() and (p / "trajectory_tv3_clean.csv").is_file():
                    found.add(p.name)
        return sorted(found)

    def _refresh_existing_matches(self, select_first: bool = False) -> None:
        matches = self._discover_matches()
        self.match_combo["values"] = matches
        if select_first and matches and not self.current_match_id:
            self.existing_match_var.set(matches[0])
            self._load_match_view(matches[0])
        elif self.current_match_id and self.current_match_id in matches:
            self.existing_match_var.set(self.current_match_id)

    def _on_select_existing_match(self, _evt=None) -> None:
        mid = self.existing_match_var.get().strip()
        if mid:
            self._load_match_view(mid)

    def _get_preview_path(self, match_id: str) -> Path | None:
        if not match_id:
            return None
        tab = self.preview_tab_var.get()
        if tab == "grid_3x3":
            return TV4_OUTPUTS / match_id / "heatmap_grid_3x3.png"
        if tab == "cumulative":
            return TV4_OUTPUTS / match_id / "heatmap_cumulative.png"
        if tab == "decay":
            return TV4_OUTPUTS / match_id / "heatmap_decay_end.png"
        if tab == "tv1_check":
            return TV3_OUTPUTS / match_id / "tv1_calibration" / f"check_homography_{match_id}.jpg"
        return None

    def _load_match_kpis(self, match_id: str) -> None:
        self.kpi_dur_var.set("—")
        self.kpi_dist_var.set("—")
        self.kpi_spd_var.set("—")
        self.kpi_pts_var.set("—")

        summary_csv = TV4_OUTPUTS / "summary_all_matches.csv"
        if summary_csv.is_file():
            try:
                with summary_csv.open("r", encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        if row.get("match") == match_id:
                            dur_s = float(row.get("duration_s") or 0.0)
                            dist_m = float(row.get("total_dist_m") or 0.0)
                            spd = float(row.get("avg_speed_mps") or 0.0)
                            pts = int(float(row.get("valid_rows") or 0))
                            self.kpi_dur_var.set(f"{dur_s:.1f} s")
                            self.kpi_dist_var.set(f"{dist_m:.1f} m")
                            self.kpi_spd_var.set(f"{spd:.2f} m/s")
                            self.kpi_pts_var.set(f"{pts:,}")
                            return
            except Exception:
                pass

        stats_json = TV3_OUTPUTS / match_id / "trajectory_tv3_stats.json"
        if stats_json.is_file():
            try:
                st = json.loads(stats_json.read_text(encoding="utf-8"))
                self.kpi_dur_var.set(f"{float(st.get('active_play_duration_s', 0)):.1f} s")
                self.kpi_pts_var.set(f"{int(st.get('valid_frames', 0)):,}")
            except Exception:
                pass

    def _load_match_view(self, match_id: str) -> None:
        self.current_match_id = match_id
        self._load_match_kpis(match_id)
        self._update_result_buttons()
        self._render_preview()

    def _update_result_buttons(self) -> None:
        mid = self.current_match_id
        vid_path = TV4_OUTPUTS / mid / "heatmap_video.mp4" if mid else None
        has_vid = bool(vid_path and vid_path.is_file())
        has_tv4 = bool(mid and (TV4_OUTPUTS / mid).is_dir())
        p_img = self._get_preview_path(mid)
        has_img = bool(p_img and p_img.is_file())

        self.play_video_btn.configure(state=tk.NORMAL if has_vid else tk.DISABLED)
        if has_vid and vid_path:
            mb = vid_path.stat().st_size / (1024 * 1024)
            self.play_video_btn.configure(text=f"▶   XEM VIDEO PHÂN TÍCH  ({mb:.1f} MB)")
        else:
            self.play_video_btn.configure(text="▶   XEM VIDEO PHÂN TÍCH (MP4)")
        self.open_tv4_dir_btn.configure(state=tk.NORMAL if has_tv4 else tk.DISABLED)
        self.open_img_btn.configure(state=tk.NORMAL if has_img else tk.DISABLED)

    def _schedule_preview_resize(self) -> None:
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(120, self._render_preview)

    def _render_preview(self) -> None:
        self._resize_job = None
        mid = self.current_match_id
        p = self._get_preview_path(mid)
        if not mid or p is None or not p.is_file():
            self.preview_photo = None
            self.preview_canvas.configure(
                image="",
                text="Chưa có ảnh cho chế độ xem này.\nHãy chọn video và bấm 'Bắt đầu phân tích'.",
            )
            self._update_result_buttons()
            return

        cw = max(180, self.preview_canvas.winfo_width() - 16)
        ch = max(160, self.preview_canvas.winfo_height() - 16)
        photo = load_tk_preview_image(p, cw, ch)
        if photo is None:
            self.preview_photo = None
            self.preview_canvas.configure(image="", text=f"Không thể hiển thị ảnh:\n{p.name}")
        else:
            self.preview_photo = photo
            self.preview_canvas.configure(image=photo, text="")
        self._update_result_buttons()

    # ---------- Input & logging ----------
    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn video trận cầu lông đơn",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All files", "*.*")],
        )
        if not path:
            return
        self.video_var.set(path)
        self.video_id_var.set(sanitize_video_id(Path(path).stem))
        self.status_var.set(f"Đã chọn '{Path(path).name}' — bấm 'Bắt đầu phân tích' để chạy.")

    def _append_log(self, text: str) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, text)
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _clear_log(self) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.delete("1.0", tk.END)
        self.log_box.configure(state=tk.DISABLED)

    # ---------- Full 4-stage execution hidden cleanly behind 1 button ----------
    def _start_pipeline(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return

        video_str = self.video_var.get().strip()
        if not video_str:
            messagebox.showwarning("Chưa chọn video", "Vui lòng bấm 'Chọn video...' để chọn tệp video trận đấu.")
            return
        video_path = Path(video_str)
        if not video_path.is_file():
            messagebox.showerror("Không tìm thấy tệp", f"Tệp video không tồn tại:\n{video_path}")
            return

        video_id = sanitize_video_id(self.video_id_var.get() or video_path.stem)
        self.video_id_var.set(video_id)
        self.current_match_id = video_id
        self.stop_requested = False

        out_dir = TV3_OUTPUTS / video_id
        target_min = "10" if self.window_mode_var.get() == "10min" else "0"

        # Luôn bật hiệu chuẩn mới & dự phòng bấm tay 4 góc tự động cho ổn định khi demo
        tv13_cmd = [
            sys.executable,
            str(ROOT / "run_tv1_to_tv3.py"),
            "--video",
            str(video_path),
            "--video-id",
            video_id,
            "--target-minutes",
            target_min,
            "--duration-mode",
            "active_play",
            "--out-dir",
            str(out_dir),
            "--force-tv1",
        ]
        tv4_cmd = [
            sys.executable,
            str(TV4_DIR / "run_tv4_for_match.py"),
            "--match-id",
            video_id,
            "--timeline",
            self.timeline_mode_var.get(),
        ]

        self._clear_log()
        self._append_log(f"Bắt đầu phân tích video: {video_path.name} (mã lưu: {video_id})\n")
        self.status_var.set("Bước 1/4: Đang nhận diện vạch sân chuẩn BWF...")
        self.run_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        for btn in (self.play_video_btn, self.open_tv4_dir_btn, self.open_img_btn):
            btn.configure(state=tk.DISABLED)
        self.progress.start(12)

        threading.Thread(target=self._run_worker, args=(tv13_cmd, tv4_cmd), daemon=True).start()

    def _run_step_process(self, cmd: list[str], cwd: Path, extra_env: dict[str, str] | None = None) -> int:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["MPLBACKEND"] = "Agg"
        if extra_env:
            env.update(extra_env)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.log_queue.put(("log", line))
        return self.proc.wait()

    def _run_worker(self, tv13_cmd: list[str], tv4_cmd: list[str]) -> None:
        try:
            rc = self._run_step_process(tv13_cmd, cwd=ROOT)
            if rc != 0 or self.stop_requested:
                self.log_queue.put(("done", str(rc)))
                return

            self.log_queue.put(("status", "Bước 4/4: Đang vẽ bản đồ nhiệt & xuất video trực quan..."))
            self.log_queue.put(("log", "\n--- Đang tạo bản đồ nhiệt 3x3 và video kết quả ---\n"))
            rc4 = self._run_step_process(tv4_cmd, cwd=TV4_DIR, extra_env={"PYTHONPATH": str(TV4_DIR)})
            self.log_queue.put(("done", str(rc4)))
        except Exception as exc:
            self.log_queue.put(("log", f"\n[LOI] {exc}\n"))
            self.log_queue.put(("done", "-1"))

    def _poll_log_queue(self) -> None:
        try:
            while True:
                kind, payload = self.log_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                    if "[STAGE TV1]" in payload:
                        self.status_var.set("Bước 1/4: Đang tách nền sân trống & dò vạch sân chuẩn BWF...")
                    elif "[STAGE TV2]" in payload:
                        self.status_var.set("Bước 2/4: Đang theo dõi vị trí bàn chân vận động viên...")
                    elif "[STAGE TV3]" in payload:
                        self.status_var.set("Bước 3/4: Đang làm sạch quỹ đạo & lọc thời lượng đánh thực...")
                    elif "Bước make_v5" in payload:
                        self.status_var.set("Bước 4/4: Đang xuất video bản đồ nhiệt (H.264)...")
                elif kind == "status":
                    self.status_var.set(payload)
                elif kind == "done":
                    self._on_finished(int(payload))
        except queue.Empty:
            pass
        self.root.after(80, self._poll_log_queue)

    def _on_finished(self, rc: int) -> None:
        self.progress.stop()
        self.run_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        self.proc = None

        self._refresh_existing_matches(select_first=False)
        if self.current_match_id:
            self.existing_match_var.set(self.current_match_id)
            self._select_tab("grid_3x3")
            self._load_match_view(self.current_match_id)

        if rc == 0 and not self.stop_requested:
            vid = TV4_OUTPUTS / self.current_match_id / "heatmap_video.mp4"
            self.status_var.set(f"Hoàn tất phân tích '{self.current_match_id}' — bấm 'XEM VIDEO PHÂN TÍCH' để xem ngay.")
            if self.auto_open_video_var.get() and vid.is_file():
                open_path_in_os(vid)
        elif self.stop_requested:
            self.status_var.set("Đã dừng phân tích.")
        else:
            self.status_var.set(f"Phân tích gặp lỗi (mã {rc}). Xem chi tiết trong khung tiến trình.")

    def _stop_pipeline(self) -> None:
        self.stop_requested = True
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self._append_log("\n[Đã gửi tín hiệu dừng]\n")
            except Exception:
                pass

    # ---------- Open result actions ----------
    def _open_video(self) -> None:
        if self.current_match_id:
            open_path_in_os(TV4_OUTPUTS / self.current_match_id / "heatmap_video.mp4")

    def _open_current_preview_image(self) -> None:
        p = self._get_preview_path(self.current_match_id)
        if p:
            open_path_in_os(p)

    def _open_tv4_dir(self) -> None:
        if self.current_match_id:
            open_path_in_os(TV4_OUTPUTS / self.current_match_id)

    def _open_summary_csv(self) -> None:
        open_path_in_os(TV4_OUTPUTS / "summary_all_matches.csv")

    def _on_close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("Đang phân tích", "Chương trình đang chạy. Bạn có muốn dừng và thoát không?"):
                return
            self.stop_requested = True
            try:
                self.proc.terminate()
            except Exception:
                pass
        self.root.destroy()


# Giữ tên class cũ để tương thích nếu script khác import
TV1ToTV3LauncherApp = BadmintonHeatmapApp


def main() -> int:
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    BadmintonHeatmapApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
