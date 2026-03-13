#!/usr/bin/env python3
"""Build Figure 11: predicted vs actual commitment onset."""

from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = REPO_ROOT / "images"

DATA = [
    ("GPT-2 Small", 12, 9, 10, 8, "Development"),
    ("Gemma-2-2B", 26, 17, 18, 17, "Development"),
    ("Qwen2.5-1.5B", 28, 21, 22, 18, "Development"),
    ("Llama-3.3-70B", 80, 37, 35, 52, "Refinement"),
    ("Qwen2.5-72B", 80, 62, 61, 52, "Refinement"),
    ("Mistral-Nemo-12B", 40, 19, 18, 26, "Held-out"),
    ("DeepSeek-R1-70B", 80, 37, 37, 52, "Held-out"),
]

GEO_COL = "#2166ac"
DEPTH_COL = "#d6604d"
DIAG_COL = "#999999"
GRID_COL = "#eeeeee"

STAGE_CFG = {
    "Development": {"marker": "o", "ms": 95},
    "Refinement": {"marker": "s", "ms": 95},
    "Held-out": {"marker": "*", "ms": 170},
}

LABEL_OFFSETS = {
    "GPT-2 Small": (-1.0, -4.2),
    "Gemma-2-2B": (-1.0, 2.8),
    "Qwen2.5-1.5B": (1.5, 1.8),
    "Llama-3.3-70B": (-2.5, -4.5),
    "Qwen2.5-72B": (1.5, -3.8),
    "Mistral-Nemo-12B": (1.5, -3.8),
    "DeepSeek-R1-70B": (2.0, 1.8),
}

JITTER = {
    "Llama-3.3-70B": -0.6,
    "DeepSeek-R1-70B": 0.6,
}


def build_figure(output_dir: Path = IMAGE_DIR) -> list[Path]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
        }
    )

    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.set_xlim(4, 68)
    ax.set_ylim(4, 68)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID_COL, lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    ax.plot([4, 68], [4, 68], "--", color=DIAG_COL, lw=1.6, alpha=0.85, zorder=2)

    ax.axhspan(50.5, 53.5, color=DEPTH_COL, alpha=0.07, zorder=1)
    ax.annotate(
        "",
        xy=(62, 52),
        xytext=(37, 52),
        arrowprops={"arrowstyle": "<->", "color": DEPTH_COL, "lw": 1.2, "mutation_scale": 10},
        zorder=4,
    )
    ax.text(
        49.5,
        54.4,
        "Depth-fraction predicts L52\nfor all three 70B models",
        color=DEPTH_COL,
        fontsize=8.5,
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": DEPTH_COL, "alpha": 0.9, "lw": 0.8},
    )

    ax.annotate(
        "",
        xy=(36.4, 52),
        xytext=(36.4, 35.8),
        arrowprops={"arrowstyle": "->", "color": DEPTH_COL, "lw": 1.2, "mutation_scale": 9},
        zorder=4,
    )
    ax.annotate(
        "",
        xy=(62.6, 52),
        xytext=(62.6, 60.5),
        arrowprops={"arrowstyle": "->", "color": DEPTH_COL, "lw": 1.2, "mutation_scale": 9},
        zorder=4,
    )
    ax.text(30, 43.5, "up overestimates\n(-15 layers)", color=DEPTH_COL, fontsize=8, ha="center", va="center")
    ax.text(67.5, 56.5, "down underestimates\n(-10 layers)", color=DEPTH_COL, fontsize=8, ha="center", va="center")

    for label, _n_layers, actual, geo, depth_frac, stage in DATA:
        cfg = STAGE_CFG[stage]
        jitter = JITTER.get(label, 0)
        x_value = actual + jitter

        ax.plot(
            [x_value, x_value],
            [min(geo, depth_frac), max(geo, depth_frac)],
            color="#cccccc",
            lw=1.1,
            zorder=3,
            solid_capstyle="round",
        )

        ax.scatter(
            x_value,
            depth_frac,
            marker=cfg["marker"],
            s=cfg["ms"],
            color=DEPTH_COL,
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )
        ax.scatter(
            x_value,
            geo,
            marker=cfg["marker"],
            s=cfg["ms"],
            color=GEO_COL,
            edgecolors="white",
            linewidths=0.8,
            zorder=6,
        )

    for label, _n_layers, actual, geo, _depth_frac, _stage in DATA:
        dx, dy = LABEL_OFFSETS.get(label, (1.5, 1.5))
        jitter = JITTER.get(label, 0)
        ax.annotate(
            label,
            xy=(actual + jitter, geo),
            xytext=(actual + jitter + dx, geo + dy),
            fontsize=8.5,
            color="#333333",
            ha="right" if dx < 0 else "left",
            va="center",
            zorder=7,
        )

    series_handles = [
        mpatches.Patch(color=GEO_COL, label="Geometric predictor (v3)"),
        mpatches.Patch(color=DEPTH_COL, label="Depth-fraction baseline (0.65 x n_layers)"),
        Line2D([0], [0], ls="--", color=DIAG_COL, lw=1.6, label="Perfect prediction (y = x)"),
    ]
    stage_handles = [
        Line2D([0], [0], marker="o", ls="none", color="w", markerfacecolor="#777777", markersize=9, label="Development"),
        Line2D([0], [0], marker="s", ls="none", color="w", markerfacecolor="#777777", markersize=9, label="Refinement"),
        Line2D([0], [0], marker="*", ls="none", color="w", markerfacecolor="#777777", markersize=12, label="Held-out (blind test)"),
    ]

    leg1 = ax.legend(
        handles=series_handles,
        loc="upper left",
        fontsize=9,
        framealpha=0.93,
        edgecolor="#cccccc",
        borderpad=0.9,
    )
    leg2 = ax.legend(
        handles=stage_handles,
        loc="lower right",
        fontsize=9,
        framealpha=0.93,
        edgecolor="#cccccc",
        borderpad=0.9,
        title="Algorithm stage",
        title_fontsize=9,
    )
    ax.add_artist(leg1)

    ax.set_xlabel("Actual commitment onset (layer)", fontsize=12, labelpad=8)
    ax.set_ylabel("Predicted commitment onset (layer)", fontsize=12, labelpad=8)
    ax.set_title(
        "Geometric Predictor vs. Depth-Fraction Baseline\nAcross Seven Decoder-Only LLMs (124M to 72B)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    ticks = [10, 20, 30, 40, 50, 60]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "figure11_predicted_vs_actual.png"
    pdf_path = output_dir / "figure11_predicted_vs_actual.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]


def main() -> None:
    for path in build_figure():
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
