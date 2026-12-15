"""Plot summed foot sensor readings in the first five seconds after each trigger."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estimate_jump_height import GRAVITY, OUTPUT, ROOT, read_log, trigger_events
from replay_flight_height import detect_flights
from replay_inekf import FORCES, clean_packets

URDF = ROOT / "resources/robots/go2/urdf/go2.urdf"
WINDOW_S = 5.0
MAX_GAP_S = 0.05


def model_mass_kg(path):
    return sum(float(node.attrib["value"]) for node in ET.parse(path).iter("mass"))


def force_segments(low, trigger_t, newtons_per_unit):
    """Keep the logged sum as-is and break lines at invalid rows or long gaps."""
    relative_t = low.t - trigger_t
    inside = relative_t.between(0, WINDOW_S)
    t = relative_t.loc[inside].to_numpy()
    forces = low.loc[inside, FORCES].apply(pd.to_numeric, errors="coerce").to_numpy()
    valid = np.isfinite(forces).all(axis=1)
    breaks = np.flatnonzero(np.diff(t) > MAX_GAP_S) + 1
    # NaNs leave missing channels visible as gaps, rather than counting them as zero.
    total = np.where(valid, forces.sum(axis=1) * newtons_per_unit, np.nan)
    return list(zip(np.split(t, breaks), np.split(total, breaks))) if len(t) else []


def triggered_lowstate(logs):
    """Yield each accepted trigger and its flight interval, if confirmed."""
    for path in sorted(logs.rglob("control.csv")):
        control, _ = read_log(path)
        meta = json.loads(path.with_name("meta.json").read_text())
        scale = (meta.get("policy_bundle") or {}).get("scaling", {})
        events = trigger_events(control, float(scale.get("time_since_trigger", 1.0)))
        if not events:
            continue
        low, _ = read_log(path.with_name("lowstate.csv"))
        packets, _, _ = clean_packets(low)
        times = [event["trigger_time"] for event in events]
        for number, (t0, flight) in enumerate(
            zip(times, detect_flights(packets, times)), 1
        ):
            span = (flight.takeoff - t0, flight.landing - t0) if flight else None
            yield f"{path.parent.name} · trigger {number}", low, t0, span


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "deployment_logs")
    parser.add_argument(
        "--output", type=Path, default=OUTPUT / "jump_total_foot_force.png"
    )
    parser.add_argument("--mass-kg", type=float, default=model_mass_kg(URDF))
    parser.add_argument("--newtons-per-unit", type=float, default=1.0)
    args = parser.parse_args()
    if any(
        not np.isfinite(value) or value <= 0
        for value in (args.mass_kg, args.newtons_per_unit)
    ):
        parser.error("Mass and force conversion must be finite and positive")

    panels = [
        (title, force_segments(low, t0, args.newtons_per_unit), span)
        for title, low, t0, span in triggered_lowstate(args.logs)
    ]
    if not panels:
        parser.error(f"No accepted triggers found in {args.logs}")

    weight = args.mass_kg * GRAVITY
    rows = (len(panels) + 2) // 3
    fig, axes = plt.subplots(
        rows,
        3,
        figsize=(13, 2.05 * rows + 0.7),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, (title, segments, flight_span) in zip(axes.flat, panels):
        status = "Flight confirmed" if flight_span else "No confirmed flight"
        if flight_span:
            ax.axvspan(*flight_span, color="#009E73", alpha=0.24, lw=0)
        for t, total in segments:
            ax.plot(t, total, color="#0072B2", lw=0.85)
        if not any(np.isfinite(y).any() for _, y in segments):
            ax.text(
                0.5,
                0.5,
                "No valid foot-force data",
                transform=ax.transAxes,
                ha="center",
            )
        ax.axhline(weight, color="0.25", ls="--", lw=1)
        ax.set(title=f"{title}\n{status}", xlim=(0, WINDOW_S), xticks=range(6))
        ax.title.set_fontsize(9)
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(
        f"Dashed: robot weight {weight:.1f} N · Green shading: confirmed flight\n"
        f"Sensor conversion: {args.newtons_per_unit:g} N per logged unit "
        "(not verified by the logs)"
    )
    fig.supxlabel("Time since trigger (s)")
    fig.supylabel("Sum of four foot readings (N, assumed conversion)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    confirmed = sum(span is not None for _, _, span in panels)
    print(
        f"Plotted {len(panels)} triggers ({confirmed} confirmed flights): {args.output}"
    )


if __name__ == "__main__":
    main()
