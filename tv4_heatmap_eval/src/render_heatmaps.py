import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import MATCHES, TV3_OUTPUTS_DIR, TV4_OUTPUTS_DIR
from src.metrics_3x3 import COURT_L, SINGLES_MAX, SINGLES_MIN

COURT_W = 6.10
COURT_BG_HEX = "#4c7347"

COURT_JET_CMAP = LinearSegmentedColormap.from_list(
    "court_jet_ref",
    [
        (0.00, "#1d5fa7"),
        (0.28, "#1f9eb7"),
        (0.52, "#46c79a"),
        (0.72, "#b5c93b"),
        (0.88, "#d98a2b"),
        (1.00, "#a8382b"),
    ],
)


def draw_near_half_court(ax):
    ax.set_facecolor(COURT_BG_HEX)
    ax.plot([0, COURT_W, COURT_W, 0, 0], [0, 0, COURT_L, COURT_L, 0], color="white", lw=2)
    ax.plot([0, COURT_W], [0, 0], color="#ff6b6b", lw=3.2, zorder=5)
    ax.plot([SINGLES_MIN, SINGLES_MIN], [0, COURT_L], color="white", lw=1.2, ls="--")
    ax.plot([SINGLES_MAX, SINGLES_MAX], [0, COURT_L], color="white", lw=1.2, ls="--")
    ax.plot([COURT_W / 2, COURT_W / 2], [1.98, COURT_L], color="white", lw=1.0, ls=":")
    ax.plot([0, COURT_W], [1.98, 1.98], color="white", lw=1.1, alpha=0.9)
    ax.plot([0, COURT_W], [5.94, 5.94], color="white", lw=1.1, alpha=0.9)
    ax.text(
        COURT_W / 2,
        0.18,
        "NET (Y = 0 m)",
        ha="center",
        va="top",
        color="#ffe2e2",
        fontsize=8.5,
        fontweight="bold",
        zorder=6,
    )
    ax.text(
        COURT_W / 2,
        6.32,
        "BASELINE (Y = 6.70 m)",
        ha="center",
        va="center",
        color="#f0f4f0",
        fontsize=7.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#2f4a2c", alpha=0.72, edgecolor="none"),
        zorder=6,
    )
    ax.set_xlim(0, COURT_W)
    ax.set_ylim(COURT_L, 0)  # Lưới (Y=0) ở TRÊN, cuối sân (Y=6.70) ở DƯỚI — khớp góc nhìn camera
    ax.set_aspect("equal")
    ax.set_xlabel("X_m (m)")
    ax.set_ylabel("Y_m from net (m)  (0 = Net top, 6.70 = Baseline bottom)")


def compute_kde_grid(x: np.ndarray, y: np.ndarray, bw: float = 0.15, weights: np.ndarray | None = None):
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy, bw_method=bw, weights=weights)
    gx, gy = np.mgrid[0:COURT_W:120j, 0:COURT_L:130j]
    return kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape).T


def plot_court_heatmap(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    bw: float = 0.15,
    threshold: float = 0.12,
    gamma: float = 0.85,
    max_alpha: float = 0.90,
    weights: np.ndarray | None = None,
):
    draw_near_half_court(ax)
    if len(x) < 10:
        return

    z = compute_kde_grid(x, y, bw=bw, weights=weights)
    peak = float(z.max())
    if peak <= 1e-12:
        return

    norm = np.clip((z / peak) ** gamma, 0.0, 1.0)
    rgba = COURT_JET_CMAP(norm).copy()
    rgba[..., 3] = np.where(norm >= threshold, max_alpha, 0.0)

    ax.imshow(
        rgba,
        origin="lower",
        extent=[0, COURT_W, 0, COURT_L],
        interpolation="bilinear",
        zorder=2,
    )
    ax.set_ylim(COURT_L, 0)  # Giữ cố định Lưới (Y=0) ở TRÊN sau imshow


def main():
    for match in MATCHES:
        csv_path = TV3_OUTPUTS_DIR / match / "trajectory_tv3_clean.csv"
        df = pd.read_csv(csv_path)
        valid = (
            df[df["is_valid"] == 1]
            .dropna(subset=["time_s", "X_m", "Y_m"])
            .sort_values("time_s")
        )

        out_dir = TV4_OUTPUTS_DIR / match
        out_dir.mkdir(parents=True, exist_ok=True)

        x = valid["X_m"].to_numpy()
        y = valid["Y_m"].to_numpy()
        t = valid["time_s"].to_numpy()

        # 1. Cumulative heatmap
        fig, ax = plt.subplots(figsize=(6, 7), dpi=200)
        plot_court_heatmap(ax, x, y, bw=0.15, threshold=0.12, gamma=0.85, max_alpha=0.90)
        ax.set_title(f"Cumulative Heatmap - {match} (N={len(valid)})")
        plt.tight_layout()
        plt.savefig(out_dir / "heatmap_cumulative.png", dpi=200)
        plt.close(fig)

        # 2. Decay snapshot: ưu tiên cửa sổ 15s cuối, nếu quá ít điểm thì dùng trọng số exp toàn trận
        fig, ax = plt.subplots(figsize=(6, 7), dpi=200)
        if len(valid) >= 10:
            tau = 15.0
            win_mask = t >= (t[-1] - tau)
            if int(win_mask.sum()) >= 25:
                xw, yw = x[win_mask], y[win_mask]
                tw = t[win_mask]
                w_exp = np.exp(-(t[-1] - tw) / tau)
                plot_court_heatmap(ax, xw, yw, bw=0.18, threshold=0.12, gamma=0.85, max_alpha=0.90, weights=w_exp)
                ax.set_title(f"Decay Window (last {tau:.0f}s) - {match} (N={len(xw)})")
            else:
                w_exp = np.exp(-(t[-1] - t) / tau)
                plot_court_heatmap(ax, x, y, bw=0.15, threshold=0.12, gamma=0.85, max_alpha=0.90, weights=w_exp)
                ax.set_title(f"Decay Exp (tau={tau:.0f}s) - {match} (N={len(valid)})")
        else:
            draw_near_half_court(ax)
            ax.set_title(f"Decay Heatmap - {match}")
        plt.tight_layout()
        plt.savefig(out_dir / "heatmap_decay_end.png", dpi=200)
        plt.close(fig)

        # 3. 3x3 tactical grid overlay
        grid_path = out_dir / "grid_3x3.csv"
        fig, ax = plt.subplots(figsize=(6, 7), dpi=200)
        plot_court_heatmap(ax, x, y, bw=0.15, threshold=0.12, gamma=0.85, max_alpha=0.72)

        x_edges = np.linspace(SINGLES_MIN, SINGLES_MAX, 4)
        y_edges = np.linspace(0.0, COURT_L, 4)
        for xe in x_edges:
            ax.plot([xe, xe], [0, COURT_L], color="cyan", lw=1.1, ls="-.", zorder=3)
        for ye in y_edges:
            ax.plot([SINGLES_MIN, SINGLES_MAX], [ye, ye], color="cyan", lw=1.1, ls="-.", zorder=3)

        if grid_path.exists():
            gdf = pd.read_csv(grid_path, index_col=0)
            vals = gdf.to_numpy()
            for r_i in range(3):
                for c_i in range(3):
                    cx = 0.5 * (x_edges[c_i] + x_edges[c_i + 1])
                    cy = 0.5 * (y_edges[3 - r_i] + y_edges[2 - r_i])
                    ax.text(
                        cx,
                        cy,
                        f"{vals[r_i, c_i]:.1f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=11,
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="#1f351e", alpha=0.75, edgecolor="none"),
                        zorder=4,
                    )
        ax.set_title(f"3x3 Tactical Grid - {match}")
        plt.tight_layout()
        plt.savefig(out_dir / "heatmap_grid_3x3.png", dpi=200)
        plt.close(fig)

    print("Rendered updated cumulative, decay, and 3x3 grid PNGs.")


if __name__ == "__main__":
    main()