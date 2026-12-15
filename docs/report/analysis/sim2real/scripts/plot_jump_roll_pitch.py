"""Plot logged lowstate roll and pitch after jump triggers."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from estimate_jump_height import OUTPUT, ROOT
from plot_jump_foot_force import MAX_GAP_S, WINDOW_S, triggered_lowstate

ANGLES = (
    ("imu_rpy_r", "Roll", "#0072B2"),
    ("imu_rpy_p", "Pitch", "#D55E00"),
)


def angle_segments(low, t0, column, window_s=WINDOW_S):
    """Convert radians to degrees without drawing across gaps or angle wraps."""
    relative = low.t - t0
    inside = relative.between(0, window_s)
    t = relative.loc[inside].to_numpy()
    angle = np.rad2deg(pd.to_numeric(low.loc[inside, column], errors="coerce"))
    y = angle.where(np.isfinite(angle)).to_numpy()
    cuts = np.flatnonzero((np.diff(t) > MAX_GAP_S) | (abs(np.diff(y)) > 180)) + 1
    return list(zip(np.split(t, cuts), np.split(y, cuts))) if len(t) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "deployment_logs")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--confirmed-only",
        action="store_true",
        help="Plot confirmed flights from 0–1 s",
    )
    args = parser.parse_args()
    window_s = 1.0 if args.confirmed_only else WINDOW_S
    output = args.output or OUTPUT / (
        "jump_roll_pitch_confirmed_1s.png"
        if args.confirmed_only
        else "jump_roll_pitch.png"
    )
    panels = [
        (
            title,
            tuple(angle_segments(low, t0, field, window_s) for field, *_ in ANGLES),
            span,
        )
        for title, low, t0, span in triggered_lowstate(args.logs)
        if not args.confirmed_only or span is not None
    ]
    if not panels:
        parser.error(f"No matching triggers found in {args.logs}")
    rows = (len(panels) + 2) // 3
    fig, axes = plt.subplots(
        rows,
        3,
        figsize=(13, 2.05 * rows + 0.7),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, (title, angles, span) in zip(axes.flat, panels):
        if span:
            ax.axvspan(*span, color="#009E73", alpha=0.24, lw=0)
        for segments, (_, _, color) in zip(angles, ANGLES):
            for t, y in segments:
                ax.plot(t, y, color=color, lw=0.9)
        ax.axhline(0, color="0.45", lw=0.7)
        status = "Flight confirmed" if span else "No confirmed flight"
        ax.set(
            title=f"{title}\n{status}",
            xlim=(0, window_s),
            xticks=np.linspace(0, window_s, 6),
            ylim=(-45, 45),
            yticks=[-45, -30, -15, 0, 15, 30, 45],
        )
        ax.title.set_fontsize(9)
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=color, label=label) for _, label, color in ANGLES]
    axes.flat[0].legend(handles=handles, loc="lower right", fontsize=8)
    fig.suptitle("Lowstate IMU roll and pitch · Green shading: confirmed flight")
    fig.supxlabel("Time since trigger (s)")
    fig.supylabel("Angle (°)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Plotted {len(panels)} triggers: {output}")


if __name__ == "__main__":
    main()
