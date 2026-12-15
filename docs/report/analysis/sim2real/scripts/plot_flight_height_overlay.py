"""Overlay detected flights and their logged policy height commands."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from estimate_jump_height import ROOT, read_log, trigger_events

FIGURES = Path(__file__).resolve().parents[1] / "figures"
WINDOW = (-0.5, 1)
COMMAND_GROUPS = ("0.55", "0.6", "0.635")
COMMAND_TITLES = ("0.55", "0.6", "0.64")
# Display labels for this comparison, not verified training provenance.
POLICY_STYLES = {
    "5655e766": ("vsim-v0.5", "#0072B2"),
    "8f55d1cf": ("mujoco-v0.5", "#D55E00"),
    "3acdcf41": ("vsim-v0.6", "#009E73"),
}


def window(frame, trigger):
    return frame.loc[(frame.t - trigger).between(*WINDOW)].copy()


def main():
    directory = FIGURES / "flight_height_four_foot"
    flights = pd.read_csv(directory / "event_summary.csv")
    flights = flights.loc[flights.takeoff_t.notna()]
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5.3), sharex=True, sharey=True, layout="constrained"
    )
    panels = dict(zip(COMMAND_GROUPS, axes))
    rows = []
    for run, group in flights.groupby("run", sort=False):
        (path,) = (ROOT / "deployment_logs").rglob(f"{run}/control.csv")
        control, _ = read_log(path)
        meta = json.loads(path.with_name("meta.json").read_text())
        bundle = meta.get("policy_bundle") or {}
        scaling = bundle.get("scaling", {})
        policy = bundle.get("policy_sha256", "unknown")
        policy_label, color = POLICY_STYLES[policy[:8]]
        detected = trigger_events(control, float(scaling.get("time_since_trigger", 1)))
        scale = float(scaling.get("goal_height", 1))
        states = pd.read_csv(directory / f"{run}_state.csv.gz")
        for ev in group.itertuples():
            trigger = ev.trigger_t
            (match,) = [d for d in detected if abs(d["trigger_time"] - trigger) < 1e-6]
            target = match["goal_height_observation"] * scale
            command_group = min(COMMAND_GROUPS, key=lambda x: abs(float(x) - target))
            if abs(float(command_group) - target) > 0.005:
                raise ValueError(f"Unrecognized command {target:.6f} m for {run}")
            height_ax = panels[command_group]
            estimated = window(states, trigger)
            for _, segment in estimated.groupby("segment", sort=False):
                height_ax.plot(
                    segment.t - trigger,
                    segment.position_z,
                    color=color,
                    lw=1,
                    alpha=0.55,
                )
                airborne = segment.loc[
                    segment.t.between(ev.takeoff_t, ev.landing_t, inclusive="left")
                    & segment.phase.eq("flight")
                ]
                height_ax.plot(
                    airborne.t - trigger, airborne.position_z, color=color, lw=2.5
                )
            active = window(control, trigger).query('state == "CUSTOM_CTRL"')
            kp = active.kp * active.kp_mult
            kd = active.kd * active.kd_mult
            rows.append(
                dict(
                    run=run,
                    event=ev.event,
                    trigger_t=trigger,
                    nominal_command_group_m=command_group,
                    command_at_trigger_m=target,
                    estimated_flight_peak_m=ev.peak_height_m,
                    policy_sha256=policy,
                    policy_label=policy_label,
                    effective_kp_min=kp.min(),
                    effective_kp_max=kp.max(),
                    effective_kd_min=kd.min(),
                    effective_kd_max=kd.max(),
                )
            )

    summary = pd.DataFrame(rows)
    for (group, ax), title in zip(panels.items(), COMMAND_TITLES):
        commands = summary.loc[
            summary.nominal_command_group_m.eq(group), "command_at_trigger_m"
        ]
        for command in commands.unique():
            ax.axhline(command, color="0.3", ls="--", lw=1)
        ax.set_title(f"Height command {title} m")
        ax.axvline(0, color="0.35", ls=":", lw=1)
        ax.set_xlim(*WINDOW)
        ax.set_ylim(0.1, 0.7)
        ax.grid(alpha=0.2)
    axes[0].legend(
        handles=[
            Line2D([], [], color=color, lw=2, label=label)
            for label, color in POLICY_STYLES.values()
        ],
        loc="lower left",
    )
    fig.supxlabel("Time from trigger (s)")
    fig.supylabel("Estimated body height (m)")
    fig.savefig(directory / "all_flights_height_overlay.png", dpi=160)
    plt.close(fig)
    summary.to_csv(directory / "all_flights_height_overlay.csv", index=False)


if __name__ == "__main__":
    main()
