#!/usr/bin/env python3
"""Build Figure 10: LID profiles before commitment."""

from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "small_models"
IMAGE_DIR = REPO_ROOT / "images"


def _load_lid_profiles(data_dir: Path) -> list[dict]:
    gpt2 = pd.read_csv(data_dir / "gpt2_lid_profile.csv")
    gemma = pd.read_csv(data_dir / "gemma2_2b_lid_profile.csv")
    qwen = pd.read_csv(data_dir / "qwen2_1_5b_lid_profile.csv")
    for df in (gpt2, gemma, qwen):
        if "lid_raw" in df.columns and "lid" not in df.columns:
            df.rename(columns={"lid_raw": "lid"}, inplace=True)

    return [
        {
            "label": "GPT-2 Small",
            "sublabel": "124M · 12 layers",
            "df": gpt2,
            "color": "#2166ac",
            "n_layers": 12,
            "anchor": 8,
            "first50": 9,
        },
        {
            "label": "Gemma-2-2B",
            "sublabel": "2B · 26 layers",
            "df": gemma,
            "color": "#1a9641",
            "n_layers": 26,
            "anchor": 16,
            "first50": 17,
        },
        {
            "label": "Qwen2.5-1.5B",
            "sublabel": "1.5B · 28 layers",
            "df": qwen,
            "color": "#d73027",
            "n_layers": 28,
            "anchor": 20,
            "first50": 21,
        },
    ]


def build_figure(
    output_dir: Path = IMAGE_DIR,
    data_dir: Path = DATA_DIR,
) -> list[Path]:
    models = _load_lid_profiles(data_dir)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.patch.set_facecolor("white")

    for ax, model in zip(axes, models):
        df = model["df"]
        df_plot = df[df.layer >= 1].copy()
        layers = df_plot["layer"].values
        lids = df_plot["lid"].values

        anchor = model["anchor"]
        first50 = model["first50"]
        color = model["color"]
        n_layers = model["n_layers"]

        y_min, y_max = lids.min(), lids.max()
        y_pad = (y_max - y_min) * 0.12
        ax_ymin = y_min - y_pad
        ax_ymax = y_max + y_pad * 1.8

        ax.set_facecolor("white")
        ax.grid(True, color="#e8e8e8", lw=0.7, zorder=0)
        ax.set_axisbelow(True)

        late_start = min(int(0.65 * n_layers) + 1, anchor)
        ax.axvspan(
            late_start - 0.5,
            first50 + 0.5,
            color="#fdf6d3",
            alpha=0.75,
            zorder=1,
            label="_nolegend_",
        )

        ax.plot(layers, lids, "-", color=color, lw=2.0, zorder=3)
        ax.axvline(first50, color="#333333", lw=1.4, ls="--", zorder=4, alpha=0.9)

        anchor_lid = df.loc[df.layer == anchor, "lid"].values[0]
        ax.scatter(
            anchor,
            anchor_lid,
            marker="v",
            s=130,
            color=color,
            edgecolors="white",
            linewidths=1.5,
            zorder=6,
        )

        lid_str = f"L{anchor} (LID={anchor_lid:.3f})" if n_layers == 12 else f"L{anchor}"
        y_annot_anchor = y_min + (y_max - y_min) * 0.35
        ax.annotate(
            f"Geometric anchor\n{lid_str}",
            xy=(anchor, anchor_lid),
            xytext=(anchor - (0.18 * n_layers), y_annot_anchor),
            fontsize=8,
            color="#222222",
            ha="right",
            va="center",
            arrowprops={
                "arrowstyle": "->",
                "color": "#777777",
                "lw": 0.9,
                "connectionstyle": "arc3,rad=0.15",
            },
            zorder=7,
        )

        ax.text(
            first50 + 0.25,
            ax_ymax - y_pad * 0.3,
            f"Commitment onset\nL{first50}",
            fontsize=8,
            color="#222222",
            ha="left",
            va="top",
            zorder=7,
        )

        ax.set_xlim(0.5, n_layers + 0.5)
        ax.set_ylim(ax_ymin, ax_ymax)

        step = 2 if n_layers <= 14 else 4
        ax.set_xticks(range(step, n_layers + 1, step))

        ax.set_title(
            f'{model["label"]}\n({model["sublabel"]})',
            fontsize=10,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("Layer", fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel("Intrinsic dimensionality (LID)", fontsize=10)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="v",
            ls="none",
            color="w",
            markerfacecolor="gray",
            markersize=10,
            label="Geometric anchor (v3 trough, used for prediction)",
        ),
        Line2D(
            [0],
            [0],
            ls="--",
            color="#333333",
            lw=1.4,
            label="Commitment onset (first50, causal sweep)",
        ),
        mpatches.Patch(
            color="#fdf6d3",
            edgecolor="#cccccc",
            label="Late pre-commitment zone (last 35% before onset)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.08),
        framealpha=0.95,
        edgecolor="#cccccc",
        borderpad=0.8,
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "figure10_lid_profiles.png"
    pdf_path = output_dir / "figure10_lid_profiles.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]


def main() -> None:
    for path in build_figure():
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
