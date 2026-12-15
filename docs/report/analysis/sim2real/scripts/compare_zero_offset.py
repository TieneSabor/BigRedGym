"""Branch at last contact and isolate the fixed world-Z offset in prediction."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnose_inekf_updates import UpdateComparison
from estimate_jump_height import ROOT, read_log
from go2_model import Go2Model
from replay_inekf import DEFAULTS, replay, state_record
from replay_rollover_recovery import ANALYSIS, RecoveryGate


def without_offset(elapsed, height, velocity, offset):
    """Exact mean-state difference for constant offset and no corrections."""
    return height + 0.5 * offset * elapsed**2, velocity + offset * elapsed


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run", default="2026-12-07_07-31-43")
    parser.add_argument("--events", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--output", type=Path, default=ANALYSIS / "figures/zero_offset")
    args = parser.parse_args()
    events = pd.read_csv(ANALYSIS / "figures/event_summary.csv").dropna(
        subset=["world_z_bias_m_s2"]
    )
    events = events[events.run == args.run]
    selected = events[events.event.isin(args.events)]
    if len(selected) != len(set(args.events)):
        parser.error("Requested event is missing a calibration")
    (path,) = (ROOT / "deployment_logs").rglob(f"{args.run}/lowstate.csv")
    low, _ = read_log(path)
    sport, _ = read_log(path.with_name("sportmodestate.csv"))
    model = Go2Model()
    cfg = {**DEFAULTS, "split_contact_augmentation": True}
    sport_times = UpdateComparison(sport, model, cfg["match_tolerance_s"]).times
    schedule = events[["anchor_time", "world_z_bias_m_s2"]].drop_duplicates()
    schedule = list(
        schedule.sort_values("anchor_time").itertuples(index=False, name=None)
    )
    rows = []
    start = selected.trigger_time.min()

    def observer(stage, estimator, t, segment, age, imu, contacts):
        if t >= start:
            row = state_record(estimator, model, imu, t, segment, age, contacts)
            rows.append(
                [
                    t,
                    segment,
                    row["contacts"],
                    row["position_z"],
                    row["velocity_z"],
                    stage,
                ]
            )

    replay(
        low,
        cfg,
        model,
        observer=observer,
        recovery=RecoveryGate(sport_times),
        fixed_world_z_offsets=schedule,
    )
    cols = ["t", "segment", "contacts", "height", "velocity", "stage"]
    trace = pd.DataFrame(rows, columns=cols)
    prior = trace[trace.stage == "prediction"].reset_index(drop=True)
    post = trace[trace.stage == "correction"].reset_index(drop=True)
    assert prior.t.equals(post.t)
    post["group"] = (post.contacts.eq(0).diff() | post.segment.diff().ne(0)).cumsum()
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(selected), 2, squeeze=False, figsize=(11, 3.4 * len(selected))
    )
    summary = []
    for ev, (height, velocity) in zip(selected.itertuples(), axes):
        next_sport = sport_times[sport_times >= ev.trigger_time]
        end = next_sport[0] if len(next_sport) else np.inf
        groups = post[
            (post.t >= ev.trigger_time) & (post.t < end) & (post.contacts == 0)
        ]
        gap = max(
            groups.groupby("group"), key=lambda pair: pair[1].t.max() - pair[1].t.min()
        )[1]
        first = gap.index[0] - 1
        if first < 0 or post.loc[first, "contacts"] == 0:
            raise ValueError("No last-contact state for selected gap")
        branch = post.loc[first : gap.index[-1]].copy()
        if branch.segment.nunique() != 1:
            raise ValueError("Selected gap crosses a reset")
        np.testing.assert_allclose(
            gap[["height", "velocity"]],
            prior.loc[gap.index, ["height", "velocity"]],
            atol=1e-12,
            rtol=0,
        )
        t0 = branch.t.iloc[0]
        offset = [b for t, b in schedule if t <= t0][-1]
        if any(t0 < t < branch.t.iloc[-1] for t, _ in schedule):
            raise ValueError("Calibration changed within selected gap")
        branch["elapsed_s"] = branch.t - t0
        branch["zero_height"], branch["zero_velocity"] = without_offset(
            branch.elapsed_s, branch.height, branch.velocity, offset
        )
        branch.to_csv(args.output / f"{args.run}_event{ev.event:02d}.csv", index=False)
        for ax, key, unit in [(height, "height", "m"), (velocity, "velocity", "m/s")]:
            ax.plot(branch.elapsed_s, branch[key], label="Calibrated offset")
            ax.plot(branch.elapsed_s, branch[f"zero_{key}"], label="Zero offset")
            ax.set(
                title=f"Trigger {ev.event}: {key}",
                ylabel=unit,
                xlabel="Seconds since last detected contact",
            )
            ax.grid(alpha=0.2)
            ax.legend()
        summary.append(
            {
                "event": ev.event,
                "start_t": t0,
                "end_t": branch.t.iloc[-1],
                "duration_s": branch.elapsed_s.iloc[-1],
                "offset_m_s2": offset,
                "start_height_m": branch.height.iloc[0],
                "start_velocity_m_s": branch.velocity.iloc[0],
                **{
                    f"end_{key}": branch[key].iloc[-1]
                    for key in ("height", "velocity", "zero_height", "zero_velocity")
                },
            }
        )
    fig.tight_layout()
    fig.savefig(args.output / f"{args.run}.png", dpi=150)
    plt.close(fig)
    frame = pd.DataFrame(summary)
    frame.to_csv(args.output / f"{args.run}_summary.csv", index=False)
    print(frame.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
