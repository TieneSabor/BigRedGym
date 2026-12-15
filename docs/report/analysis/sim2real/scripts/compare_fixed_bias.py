"""Compare learned vs fixed accelerometer bias on calibrated deployment runs."""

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
from replay_inekf import DEFAULTS, replay
from replay_rollover_recovery import ANALYSIS, RecoveryGate, closest_per_sport, phase_at


def compare_run(path, events, output, model):
    run = path.parent.name
    low, _ = read_log(path)
    sport, _ = read_log(path.with_name("sportmodestate.csv"))
    cfg = {**DEFAULTS, "split_contact_augmentation": True}
    schedule = list(
        events[["anchor_time", "world_z_bias_m_s2"]]
        .drop_duplicates()
        .sort_values("anchor_time")
        .itertuples(index=False, name=None)
    )
    states, scores, gates = {}, {}, {}
    columns = [
        "reference_t",
        "t",
        "ref_body_height",
        "pred_height_error",
        "post_height_error",
    ]
    for mode, offsets in (("learned", None), ("fixed", schedule)):
        observer = UpdateComparison(sport, model, cfg["match_tolerance_s"])
        gate = RecoveryGate(observer.times)
        trace, _ = replay(
            low,
            cfg,
            model,
            observer=observer,
            recovery=gate,
            fixed_world_z_offsets=offsets,
        )
        states[mode], gates[mode] = trace, gate
        scores[mode] = closest_per_sport(pd.DataFrame(observer.records)).set_index(
            "reference_index"
        )[columns]
        trace.to_csv(output / f"{run}_{mode}_state.csv.gz", index=False)
    assert gates["fixed"].windows() == gates["learned"].windows()
    assert scores["learned"][["t", "reference_t"]].equals(
        scores["fixed"][["t", "reference_t"]]
    )
    paired = scores["learned"].join(scores["fixed"][columns[-2:]], rsuffix="_fixed")
    paired["phase"] = phase_at(paired.t.to_numpy(), gates["learned"])
    paired["calibration_applied"] = paired.t > schedule[0][0]
    paired.to_csv(output / f"{run}_sport.csv.gz")
    fig, (height, error) = plt.subplots(2, 1, sharex=True, figsize=(12, 6))
    t0 = states["learned"].t.iloc[0]
    for mode, trace in states.items():
        for i, (_, block) in enumerate(trace.groupby("segment")):
            height.plot(
                block.t - t0,
                block.position_z,
                lw=0.9,
                label=mode if i == 0 else None,
                color="C0" if mode == "learned" else "C1",
            )
    height.scatter(paired.reference_t - t0, paired.ref_body_height, s=2, label="Sport")
    for col, label in [
        ("post_height_error", "learned"),
        ("post_height_error_fixed", "fixed"),
    ]:
        error.scatter(paired.reference_t - t0, paired[col], s=2, label=label)
    for ax in (height, error):
        for start, end, did_reset in gates["learned"].windows():
            ax.axvspan(start - t0, end - t0, color="tab:red", alpha=0.12)
            if did_reset:
                ax.axvline(end - t0, color="tab:red", lw=0.9)
        for t in events.trigger_time:
            ax.axvline(t - t0, color="0.4", ls=":", lw=0.8)
        ax.legend()
        ax.grid(alpha=0.2)
    height.set_ylabel("Height (m)")
    error.set_ylabel("EKF − sport (m)")
    error.set_xlabel("Seconds since first EKF initialization")
    fig.suptitle(f"{run}: fixed vs learned bias (dotted lines: triggers)")
    fig.tight_layout()
    fig.savefig(output / f"{run}.png", dpi=140)
    plt.close(fig)
    gaps = []
    for ev in events.itertuples():
        t = ev.trigger_time
        i = np.searchsorted(observer.times, t)
        end = observer.times[i] if i < len(observer.times) else np.inf
        for mode, trace in states.items():
            part = trace[(trace.t >= t) & (trace.t < end)]
            if part.empty:
                continue
            row = part.loc[part.position_z.idxmin()]
            gaps.append(
                dict(
                    run=run,
                    event=ev.event,
                    mode=mode,
                    trigger_t=t,
                    next_sport_t=end if np.isfinite(end) else np.nan,
                    first_height_m=part.position_z.iloc[0],
                    min_height_m=row.position_z,
                    min_t=row.t,
                    velocity_z_at_min_m_s=row.velocity_z,
                )
            )
    print(f"{run}: {len(paired)} common sport samples", flush=True)
    return paired.assign(run=run), gaps


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, default=ANALYSIS / "figures/fixed_bias")
    parser.add_argument("--run")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(ANALYSIS / "figures/event_summary.csv").dropna(
        subset=["world_z_bias_m_s2"]
    )
    model = Go2Model()
    frames, gaps = [], []
    for path in sorted((ROOT / "deployment_logs").rglob("lowstate.csv")):
        run = path.parent.name
        part = events[events.run == run]
        if part.empty or (args.run and run != args.run):
            continue
        frame, intervals = compare_run(path, part, args.output, model)
        frames.append(frame)
        gaps.extend(intervals)
    if not frames:
        parser.error("No matching deployment runs with a saved stationary calibration")
    data = pd.concat(frames)
    rows = []
    for run, subset in [("pooled", data), *data.groupby("run")]:
        for phase, group in [("all", subset), *subset.groupby("phase")]:
            for coverage, scores in [
                ("all", group),
                ("after_calibration", group[group.calibration_applied]),
            ]:
                if scores.empty:
                    continue
                row = dict(run=run, phase=phase, coverage=coverage, samples=len(scores))
                for mode, suffix in [("learned", ""), ("fixed", "_fixed")]:
                    for stage in ("pred", "post"):
                        err = scores[f"{stage}_height_error{suffix}"]
                        row[f"{mode}_{stage}_rmse_m"] = np.sqrt(np.mean(err**2))
                rows.append(row)
    pd.DataFrame(rows).to_csv(args.output / "height_rmse.csv", index=False)
    pd.DataFrame(gaps).to_csv(args.output / "deployment_minima.csv", index=False)


if __name__ == "__main__":
    main()
