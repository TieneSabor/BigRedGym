"""Replay with rollover resets; score height once per valid sport sample."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_rollover_height import ANALYSIS, VARIANTS, gravity_z
from diagnose_inekf_updates import UpdateComparison
from estimate_jump_height import ROOT, read_log
from go2_model import Go2Model
from replay_inekf import DEFAULTS, replay


class RecoveryGate:
    """Reset after sustained inversion, lowstate recovery and fresh sport data."""

    def __init__(self, sport_times):
        self.sport = np.unique(sport_times)
        if len(self.sport):
            breaks = np.r_[True, np.diff(self.sport) > 0.05]
            self.sport_start = np.maximum.accumulate(
                np.where(breaks, self.sport, -np.inf)
            )
        self.inverted_since = None
        self.last_t = None
        self.wait_since = None
        self.waits = []
        self.resets = []

    def __call__(self, t, quat, stationary):
        z = gravity_z(quat[None, :])[0]
        if self.last_t is not None and t - self.last_t > 0.05:
            if (
                self.inverted_since is not None
                and self.last_t - self.inverted_since >= 0.1
            ):
                self.wait_since = self.wait_since or self.last_t
            self.inverted_since = None
        self.last_t = t
        if z > 0:
            if self.inverted_since is None:
                self.inverted_since = t
            return False
        if self.inverted_since is not None and t - self.inverted_since >= 0.1:
            if self.wait_since is None:
                self.wait_since = t
        self.inverted_since = None
        if self.wait_since is None or not stationary or z > -np.cos(np.deg2rad(35)):
            return False
        i = np.searchsorted(self.sport, t, side="right") - 1
        if i < 0 or t - self.sport[i] > 0.05:
            return False
        if self.sport[i] - max(self.wait_since, self.sport_start[i]) < 0.1:
            return False
        self.waits.append((self.wait_since, t, True))
        self.resets.append(t)
        self.wait_since = None
        return True

    def windows(self):
        pending = (
            [] if self.wait_since is None else [(self.wait_since, self.last_t, False)]
        )
        return self.waits + pending


def closest_per_sport(frame):
    indices = frame.match_dt_s.abs().groupby(frame.reference_index).idxmin()
    return frame.loc[indices].sort_values("reference_t").copy()


def phase_at(t, gate):
    phase = np.full(len(t), "before_first_reset", dtype=object)
    for start, end, did_reset in gate.windows():
        waiting = (t >= start) & ((t < end) if did_reset else (t <= end))
        phase[waiting] = "after_rollover_before_reset"
        if did_reset:
            phase[t >= end] = "after_reset"
    return phase


def metrics(frame, run, variant):
    groups = dict(tuple(frame.groupby("phase")))
    groups["all_common_samples"] = frame
    rows = []
    for phase, part in groups.items():
        row = {"run": run, "variant": variant, "phase": phase, "samples": len(part)}
        for source in ("no_reset", "reset"):
            for stage in ("pred", "post"):
                err = part[f"{stage}_height_error_{source}"]
                row[f"{source}_{stage}_rmse_m"] = np.sqrt(np.mean(err**2))
            row[f"{source}_over_1m_samples"] = (
                part[f"post_height_error_{source}"].abs() > 1
            ).sum()
        rows.append(row)
    return rows


def plot(frame, states, gate, run, output):
    t0 = states.t.iloc[0]
    fig, (height, error) = plt.subplots(2, 1, sharex=True, figsize=(12, 6))
    for _, segment in states.groupby("segment"):
        height.plot(segment.t - t0, segment.position_z, color="C1", lw=0.8)
    height.scatter(frame.reference_t - t0, frame.ref_body_height, s=1, label="Sport")
    height.plot([], [], color="C1", label="Reset replay (lowstate only)")
    for source, label in [("no_reset", "No reset"), ("reset", "With reset")]:
        error.scatter(
            frame.reference_t - t0,
            frame[f"post_height_error_{source}"],
            s=1,
            label=label,
        )
    for ax in (height, error):
        for i, (start, end, did_reset) in enumerate(gate.windows()):
            ax.axvspan(
                start - t0,
                end - t0,
                color="gold",
                alpha=0.23,
                label="After rollover, before reset" if i == 0 else None,
            )
            if did_reset:
                ax.axvline(
                    end - t0,
                    ls="--",
                    color="black",
                    lw=0.7,
                    label="EKF reset" if i == 0 else None,
                )
        ax.legend(loc="best", markerscale=4)
        ax.grid(alpha=0.2)
    height.set_ylabel("Height (m)")
    error.set_ylabel("EKF − sport height (m)")
    error.set_xlabel("Seconds since first EKF initialization")
    fig.suptitle(f"{run}: {output.name}")
    fig.tight_layout()
    fig.savefig(output / f"{run}.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--output", type=Path, default=ANALYSIS / "figures/rollover_reset"
    )
    parser.add_argument("--run")
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    model = Go2Model()
    all_metrics, windows, coverage = [], [], []
    source = ANALYSIS / "figures/inekf_updates"
    for path in sorted((ROOT / "deployment_logs").rglob("lowstate.csv")):
        run = path.parent.name
        if args.run and run != args.run:
            continue
        low, _ = read_log(path)
        sport, _ = read_log(path.with_name("sportmodestate.csv"))
        for variant in (args.variant,) if args.variant else VARIANTS:
            output = args.output / variant
            output.mkdir(parents=True, exist_ok=True)
            cfg = {**DEFAULTS, "split_contact_augmentation": variant == VARIANTS[1]}
            observer = UpdateComparison(sport, model, cfg["match_tolerance_s"])
            gate = RecoveryGate(observer.times)
            states, _ = replay(low, cfg, model, observer=observer, recovery=gate)
            cols = ["pred_height_error", "post_height_error"]
            ref_cols = ["reference_index", "reference_t", "ref_body_height", "t", *cols]
            with_reset = closest_per_sport(pd.DataFrame(observer.records))[ref_cols]
            baseline = closest_per_sport(
                pd.read_csv(source / variant / f"{run}_updates.csv.gz")
            )
            frame = with_reset.merge(
                baseline[["reference_index", "t", *cols]],
                on="reference_index",
                suffixes=("_reset", "_no_reset"),
                validate="one_to_one",
            )
            frame["phase"] = phase_at(frame.t_reset.to_numpy(), gate)
            frame.to_csv(output / f"{run}_sport_height.csv.gz", index=False)
            all_metrics.extend(metrics(frame, run, variant))
            if gate.windows():
                plot(frame, states, gate, run, output)
            t0 = states.t.iloc[0]
            windows.extend(
                (run, variant, a, b, a - t0, b - t0, reset)
                for a, b, reset in gate.windows()
            )
            coverage.append((run, variant, len(baseline), len(with_reset), len(frame)))
            print(
                f"{run} / {variant}: {len(gate.resets)} resets, {len(frame)} matched",
                flush=True,
            )
    pd.DataFrame(all_metrics).to_csv(args.output / "height_rmse.csv", index=False)
    pd.DataFrame(
        windows,
        columns=[
            "run",
            "variant",
            "wait_start_t",
            "wait_end_t",
            "wait_start_s",
            "wait_end_s",
            "reset",
        ],
    ).to_csv(args.output / "reset_windows.csv", index=False)
    pd.DataFrame(
        coverage,
        columns=[
            "run",
            "variant",
            "no_reset_samples",
            "reset_samples",
            "common_samples",
        ],
    ).to_csv(args.output / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
