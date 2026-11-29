"""Plot the IBM Quantum hardware outcomes from the public receipts in docs/results.

    uv run --no-project --python 3.11 --with matplotlib==3.11.2 python scripts/plot_hardware.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HARDWARE = "#7c3aed"
REFERENCE = "#64748b"
BAND = "#e2e8f0"
INK = "#1e293b"
MUTED = "#64748b"


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=10, colors=INK)
    ax.tick_params(axis="x", labelsize=9, colors=MUTED)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


def _interval(ax, y: float, low: float, high: float, centre: float, color: str, filled: bool = True) -> None:
    ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=3)
    ax.plot(centre, y, "o", markersize=8, color=color if filled else "white", markeredgecolor=color,
            markeredgewidth=2, zorder=4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=Path("docs/results"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    run = json.loads((args.results / "hardware-analysis.json").read_text(encoding="utf-8"))
    dry = json.loads((args.results / "hardware-dry-run-analysis.json").read_text(encoding="utf-8"))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.55})

    ratio, dry_ratio = run["excess_variance_ratio"], dry["excess_variance_ratio"]
    fog = ratio["fog_reference"]
    rows = [("Pure fog, simulated", fog["p2_5"], fog["p97_5"], fog["median"], REFERENCE),
            ("Dry run, calibrated\nnoise model", *dry_ratio["interval_95"], dry_ratio["estimate"], REFERENCE),
            ("ibm_kingston", *ratio["interval_95"], ratio["estimate"], HARDWARE)]
    for y, (label, low, high, centre, color) in enumerate(reversed(rows)):
        _interval(left, y, low, high, centre, color)
        right_side = color == HARDWARE
        left.annotate(f"{centre:.2f}", (high if right_side else low, y), xytext=(9 if right_side else -9, 0),
                      textcoords="offset points", va="center", ha="left" if right_side else "right",
                      fontsize=9, color=INK)
    left.axvline(ratio["margin"], color=INK, linestyle=(0, (4, 3)), linewidth=1)
    left.annotate("margin 1.25", (ratio["margin"], len(rows) - 0.45), xytext=(5, 0), textcoords="offset points",
                  fontsize=8.5, color=MUTED, va="center")
    left.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    left.set_xlim(0, 5.2)
    left.set_ylim(-0.6, len(rows) - 0.2)
    left.set_xlabel("Kernel error relative to fog and shot noise (R)", fontsize=9.5, color=INK)
    _style(left, "Kernel level")

    changes, flips = run["prediction_changes"], run["prediction_changes"]["by_correction"]
    ideal, fog_flips = changes["ideal_reference"], changes["fog_reference"]
    right.axvspan(ideal["p2_5"], ideal["p97_5"], color=BAND, zorder=1, linewidth=0)
    right.annotate("noiseless device, 1,000 shots (95% range)", ((ideal["p2_5"] + ideal["p97_5"]) / 2, 2.62),
                   ha="center", fontsize=8.5, color=MUTED)
    _interval(right, 2, fog_flips["p2_5"], fog_flips["p97_5"], fog_flips["median"], REFERENCE)
    right.plot(flips["none"], 1, "o", markersize=8, color="white", markeredgecolor=HARDWARE, markeredgewidth=2, zorder=4)
    right.plot(flips["block_mean"], 0, "o", markersize=8, color=HARDWARE, zorder=4)
    for y, value in ((2, fog_flips["median"]), (1, flips["none"]), (0, flips["block_mean"])):
        right.annotate(f"{value:.0f}", (value, y), xytext=(0, 9), textcoords="offset points", ha="center",
                       fontsize=9, color=INK)
    right.set_yticks([2, 1, 0], ["Fog-and-shots\nreference", "ibm_kingston, raw", "ibm_kingston,\nchain-corrected"])
    right.set_xlim(0, 45)
    right.set_ylim(-0.6, 3.0)
    right.set_xlabel("Predictions that differ from the exact kernel (of 83)", fontsize=9.5, color=INK)
    _style(right, "Decision level")

    fig.text(0.01, -0.06, "Lines are 95% ranges: 2,000 simulated fog devices, 10,000 noiseless devices, and 2,000 "
             "participant bootstraps for the hardware R. Open marker: no correction.", fontsize=8, color=MUTED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(args.output_dir / f"hardware-noise.{suffix}", dpi=200, bbox_inches="tight", facecolor="white",
                    metadata={"Date": None} if suffix == "svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
