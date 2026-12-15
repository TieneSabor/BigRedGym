"""Overlay the first five seconds of estimated height after policy activation."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from estimate_jump_height import ROOT, read_log
from plot_flight_height_overlay import FIGURES, POLICY_STYLES
from replay_inekf import DEFAULTS, Go2Model, replay

WINDOW_S = 5.0
STAND_S = 1.0
STAND_HEIGHT_M = 0.3
STYLES = {
    **POLICY_STYLES,
    "2280a297": ("2280a297", "#CC79A7"),
    "450769a7": ("450769a7", "#987300"),
    "2fe70559": ("2fe70559", "#595959"),
}


def activation_windows(low, control):
    """Yield each custom-mode entry and its first recorded action, if any."""
    action_columns = [f"action_{i}" for i in range(12)]
    actions = control.reindex(columns=["t", "state", *action_columns]).dropna()
    actions = actions.loc[actions.state.eq("CUSTOM_CTRL"), "t"]
    states = low.state
    starts = low.index[states.eq("CUSTOM_CTRL") & states.ne(states.shift())]
    changes = low.index[states.ne(states.shift())]
    for start in starts:
        following = changes[changes > start]
        exit_t = low.at[following[0], "t"] if len(following) else float("inf")
        entry_t = low.at[start, "t"]
        lower = low.at[start - 1, "t"] if start else entry_t
        match = actions.loc[(actions >= lower) & (actions < exit_t)]
        yield (match.iloc[0] if len(match) else entry_t), exit_t, bool(len(match))


def stable_stand(states, t0, exit_t, confirmed):
    """Score sampled height only during the first second of confirmed control."""
    if not confirmed:
        return "mode_only", np.nan
    end = t0 + STAND_S
    if exit_t < end:
        return "mode_ended_early", np.nan
    part = states.loc[states.t.between(t0, end), ["t", "position_z"]]
    part = part.loc[np.isfinite(part.position_z)]
    gaps = np.diff(np.r_[t0, part.t, end])
    minimum = part.position_z.min()
    if minimum <= STAND_HEIGHT_M:
        return "below_threshold", minimum
    if gaps.max() > DEFAULTS["max_gap_s"]:
        return "insufficient_height_coverage", minimum
    return "stable", minimum


def main():
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    directory = FIGURES / "flight_height_four_foot"
    cfg = {**DEFAULTS, "split_contact_augmentation": True}
    model = Go2Model()
    rows = []
    for meta in sorted((ROOT / "deployment_logs").rglob("meta.json")):
        run = meta.parent.name
        policy = json.loads(meta.read_text())["policy_bundle"]["policy_sha256"][:8]
        label, color = STYLES[policy]
        low, _ = read_log(meta.with_name("lowstate.csv"))
        control, _ = read_log(meta.with_name("control.csv"))
        cached = directory / f"{run}_state.csv.gz"
        if cached.exists():
            states = pd.read_csv(cached)
        else:
            # Runs without triggers have no pre-trigger world-Z calibration.
            states, _ = replay(
                low, cfg, model, fixed_world_z_offsets=[], four_foot_restart=True
            )
        for index, (t0, exit_t, confirmed) in enumerate(
            activation_windows(low, control), start=1
        ):
            stand, stand_min = stable_stand(states, t0, exit_t, confirmed)
            trace = states.loc[states.t.between(t0, t0 + WINDOW_S)].copy()
            trace["after_exit"] = trace.t >= exit_t
            for (_, after_exit), part in trace.groupby(
                ["segment", "after_exit"], sort=False
            ):
                ax.plot(
                    part.t - t0,
                    part.position_z,
                    color=color,
                    lw=1.2,
                    ls="-" if confirmed else "--",
                    alpha=0.18 if after_exit else 0.68,
                )
            rows.append(
                dict(
                    run=run,
                    policy=policy,
                    policy_label=label,
                    activation=index,
                    activation_t=t0,
                    recorded_action=confirmed,
                    stable_stand=stand,
                    first_second_min_height_m=stand_min,
                    mode_exit_s=exit_t - t0 if exit_t < float("inf") else None,
                    height_samples=len(trace),
                    min_height_m=trace.position_z.min(),
                    max_height_m=trace.position_z.max(),
                )
            )
    ax.hlines(STAND_HEIGHT_M, 0, STAND_S, color="black", ls=":", lw=1.4, zorder=5)
    ax.set(
        xlim=(0, WINDOW_S),
        ylim=(0.1, 0.7),
        xlabel="Time after activation (s)",
        ylabel="Estimated body height (m)",
        title="First 5 s after policy activation",
    )
    ax.grid(alpha=0.2)
    handles = [
        Line2D([], [], color=color, label=label) for label, color in STYLES.values()
    ]
    ax.legend(handles=handles, ncol=3, loc="upper right")
    fig.text(
        0.5,
        0.02,
        "Dashed: mode entry only (no recorded action) · Faded: after custom mode ends",
        ha="center",
        fontsize=9,
    )
    fig.get_layout_engine().set(rect=(0, 0.045, 1, 0.955))
    fig.savefig(FIGURES / "activation_height_overlay.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(FIGURES / "activation_height_overlay.csv", index=False)


if __name__ == "__main__":
    main()
