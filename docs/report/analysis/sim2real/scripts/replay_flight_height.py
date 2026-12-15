"""Estimate triggered height only through flight; reset once sport resumes."""

import argparse
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pinocchio as pin

from compare_rollover_height import gravity_z
from diagnose_inekf_updates import UpdateComparison
from estimate_jump_height import ACCEL, QUAT, ROOT, read_log, world_acceleration
from find_stable_pretrigger import stable_windows
from go2_model import Go2Model
from replay_inekf import DEFAULTS, FORCES, clean_packets, replay
from replay_rollover_recovery import ANALYSIS, RecoveryGate


@dataclass(frozen=True)
class Flight:
    takeoff: float
    last_imu: float
    landing: float
    median_specific_force_z: float


def detect_flights(frame, trigger_times, threshold=20):
    """Return at most one distinct, flight-like bout per trigger, offline."""
    times = frame.t.to_numpy()
    off = frame[FORCES].max(axis=1).to_numpy() < threshold
    step = frame.tick.diff().to_numpy()
    breaks = np.r_[True, (np.diff(times) > 0.02) | (np.diff(times) <= 0)]
    breaks |= (step <= 0) | (step > 20)
    starts = np.flatnonzero(off & (breaks | ~np.r_[False, off[:-1]]))
    ends = np.flatnonzero(off & (np.r_[breaks[1:], True] | ~np.r_[off[1:], False]))
    accel = frame[ACCEL].to_numpy()
    force_z = world_acceleration(frame[QUAT].to_numpy(), accel)[:, 2]
    norm = np.linalg.norm(accel, axis=1)
    used = set()
    for trigger in trigger_times:
        for start, end in zip(starts, ends):
            if start in used or not trigger <= times[start] < trigger + 1:
                continue
            # Require observed takeoff and landing, not a gap or truncated log.
            if not start or breaks[start] or end + 1 == len(times) or breaks[end + 1]:
                continue
            span = times[end] - times[start]
            if span < 0.035:
                continue
            trim = min(0.015, span / 5)
            center = slice(
                np.searchsorted(times, times[start] + trim),
                np.searchsorted(times, times[end] - trim, side="right"),
            )
            median_z = float(np.median(force_z[center]))
            if abs(median_z) < 3 and np.median(norm[center]) < 3:
                used.add(start)
                yield Flight(times[start], times[end], times[end + 1], median_z)
                break
        else:
            yield None


class FlightGate:
    def __init__(self, flights, sport_times):
        self.flights = sorted(flights, key=lambda flight: flight.takeoff)
        self.sport = np.unique(sport_times)
        breaks = np.r_[True, np.diff(self.sport) > 0.05] if len(self.sport) else []
        self.sport_start = np.maximum.accumulate(np.where(breaks, self.sport, -np.inf))
        self.index = 0
        self.pending = None
        self.resets = []

    def __call__(self, t, quat, stationary):
        while self.index < len(self.flights):
            flight = self.flights[self.index]
            if t < flight.landing:
                if t >= flight.takeoff:
                    return "flight" if self.pending is None else "waiting"
                break
            self.pending = flight.landing
            self.index += 1
        if self.pending is None:
            return "ekf"
        i = np.searchsorted(self.sport, t, side="right") - 1
        if (
            stationary
            and gravity_z(quat[None, :])[0] <= -np.cos(np.deg2rad(35))
            and i >= 0
            and t - self.sport[i] <= 0.05
            and self.sport[i] - max(self.pending, self.sport_start[i]) >= 0.1
        ):
            self.resets.append(t)
            self.pending = None
            return "ekf"
        return "waiting"


class SportInitializer:
    """Convert the latest causal sport base state to the filter's IMU state."""

    def __init__(self, sport, model, max_age):
        self.times = sport.t.to_numpy()
        self.rpy = sport[["imu_rpy_r", "imu_rpy_p", "imu_rpy_y"]].to_numpy()
        self.positions = sport[["position_x", "position_y", "body_height"]].to_numpy()
        self.velocities = sport[["velocity_x", "velocity_y", "velocity_z"]].to_numpy()
        self.imu_to_base = model.imuMbase.translation.copy()
        self.max_age = max_age

    def __call__(self, t, imu):
        i = np.searchsorted(self.times, t, side="right") - 1
        if i < 0 or t - self.times[i] > self.max_age:
            return None
        rotation = pin.rpy.rpyToMatrix(self.rpy[i])
        position = self.positions[i] - rotation @ self.imu_to_base
        velocity = self.velocities[i] - rotation @ np.cross(imu[:3], self.imu_to_base)
        return rotation, position, velocity, self.times[i]


def four_foot_contact_intervals(packets, threshold, max_gap_s):
    """Return four-foot stance intervals without bridging missing packets."""
    t = packets.t.to_numpy()
    if not len(t):
        return []
    all_on = (packets[FORCES].to_numpy() >= threshold).all(axis=1)
    host_dt = np.diff(t)
    tick_dt = np.diff(packets.tick.to_numpy()) / 1000
    gaps = (host_dt <= 0) | (host_dt > max_gap_s)
    gaps |= (tick_dt <= 0) | (tick_dt > max_gap_s)
    starts = np.flatnonzero(all_on & np.r_[True, gaps | ~all_on[:-1]])
    ends = np.flatnonzero(all_on & np.r_[gaps | ~all_on[1:], True])
    return [
        (t[start], t[end + 1] if end < len(gaps) and not gaps[end] else t[end])
        for start, end in zip(starts, ends)
    ]


def draw_event(
    ax,
    trigger,
    flight,
    states,
    sport,
    reset,
    stable_window=None,
    contact_intervals=(),
    four_foot_restart=False,
):
    lo, hi = trigger - 5, trigger + 5
    if pd.notna(reset):
        hi = max(hi, reset + 2)
    for start, end in contact_intervals:
        left, right = max(start, lo), min(end, hi)
        if left < right:
            ax.axvspan(
                left - trigger, right - trigger, color="#ffeb79", alpha=0.55, zorder=0.1
            )
    if stable_window is not None and stable_window["status"] == "found":
        ax.axvspan(
            stable_window["start_relative_s"],
            stable_window["end_relative_s"],
            color="pink",
            alpha=0.70,
            zorder=0.2,
        )
    styles = {"ekf": ("C0", "-"), "flight": ("C1", "-"), "waiting": ("C1", "--")}
    part = states[states.t.between(lo, hi)]
    for _, segment in part.groupby("segment", sort=False):
        preceding = None
        phase_runs = segment.phase.ne(segment.phase.shift()).cumsum()
        for _, block in segment.groupby(phase_runs, sort=False):
            phase = block.phase.iloc[0]
            if phase in ("flight", "waiting") and preceding is not None:
                block = pd.concat([preceding, block])
            color, linestyle = styles[phase]
            ax.plot(
                block.t - trigger, block.position_z, color=color, ls=linestyle, lw=1
            )
            preceding = block.tail(1)
    part = sport[sport.t.between(lo, hi)]
    ax.scatter(part.t - trigger, part.body_height, s=2, color="C2")
    ax.axvline(0, color="0.3", ls=":", lw=1)
    if flight and not four_foot_restart:
        wait_end = min(reset, hi) if pd.notna(reset) else hi
        ax.axvspan(
            flight.landing - trigger,
            wait_end - trigger,
            color="0.7",
            alpha=0.22,
            zorder=0,
        )
        if pd.notna(reset):
            ax.axvline(reset - trigger, color="0.4", ls="--", lw=1)
    if four_foot_restart and not states.empty:
        starts = states.loc[states.age_s.eq(0), "t"]
        for t in starts[starts.between(lo, hi)]:
            ax.axvline(t - trigger, color="0.4", ls="--", lw=0.75, alpha=0.55)
    ax.set(
        xlim=(lo - trigger, hi - trigger),
        ylim=(0.1, 0.7),
        ylabel="Height (m)",
        xlabel="Time from trigger (s)",
    )
    ax.grid(alpha=0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sport-init", action="store_true")
    mode.add_argument("--four-foot-restart", action="store_true")
    args = parser.parse_args()
    name = "flight_height_sport_init" if args.sport_init else "flight_height"
    if args.four_foot_restart:
        name = "flight_height_four_foot"
    output = ANALYSIS / "figures" / name
    output.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(ANALYSIS / "figures/event_summary.csv")
    # Use the replay's 50 ms gap limit; flight detection keeps its 20 ms limit.
    cfg = {**DEFAULTS, "split_contact_augmentation": True}
    model = Go2Model()
    rows, starts = [], []
    for run, group in events.groupby("run"):
        (path,) = (ROOT / "deployment_logs").rglob(f"{run}/lowstate.csv")
        low, _ = read_log(path)
        sport, _ = read_log(path.with_name("sportmodestate.csv"))
        sport = UpdateComparison(sport, model, cfg["match_tolerance_s"]).reference
        group = group.sort_values("trigger_time")
        packets, _, _ = clean_packets(low)
        flights = list(detect_flights(packets, group.trigger_time))
        contact_intervals = (
            four_foot_contact_intervals(
                packets, cfg["contact_threshold"], cfg["max_gap_s"]
            )
            if args.sport_init or args.four_foot_restart
            else ()
        )
        windows = (
            stable_windows(packets, group.trigger_time)
            if args.sport_init or args.four_foot_restart
            else [None] * len(group)
        )
        gate = FlightGate([f for f in flights if f is not None], sport.t)
        schedule = (
            group[["anchor_time", "world_z_bias_m_s2"]].dropna().drop_duplicates()
        )
        initializer = (
            SportInitializer(sport, model, cfg["match_tolerance_s"])
            if args.sport_init
            else None
        )
        states, _ = replay(
            low,
            cfg,
            model,
            phase_gate=None if args.four_foot_restart else gate,
            recovery=None if args.four_foot_restart else RecoveryGate(sport.t),
            fixed_world_z_offsets=list(schedule.itertuples(index=False, name=None)),
            initializer=initializer,
            four_foot_restart=args.four_foot_restart,
        )
        if args.four_foot_restart:
            for flight in flights:
                if flight is not None:
                    in_flight = states.t.between(flight.takeoff, flight.last_imu)
                    states.loc[in_flight & states.phase.eq("waiting"), "phase"] = (
                        "flight"
                    )
        states.to_csv(output / f"{run}_state.csv.gz", index=False)
        if initializer is not None:
            for state in states.drop_duplicates("segment").itertuples():
                starts.append(
                    dict(
                        run=run,
                        segment=state.segment,
                        t=state.t,
                        sport_t=state.initial_sport_t,
                        sport_age_s=state.t - state.initial_sport_t,
                    )
                )
        fig, axes = plt.subplots(
            len(group), figsize=(10, 2.8 * len(group)), squeeze=False
        )
        for ev, flight, ax, window in zip(
            group.itertuples(), flights, axes[:, 0], windows
        ):
            row = dict(
                run=run,
                event=ev.event,
                trigger_t=ev.trigger_time,
                status="no_flight_detected",
                flight_samples=0,
            )
            reset = np.nan
            if flight:
                reset = next(
                    (
                        t
                        for t in states.drop_duplicates("segment").t
                        if t >= flight.landing
                    ),
                    np.nan,
                )
                part = states[states.t.between(flight.takeoff, flight.last_imu)]
                part = part[part.phase == "flight"]
                row.update(
                    status="estimated" if len(part) else "no_valid_takeoff_state",
                    takeoff_t=flight.takeoff,
                    landing_t=flight.landing,
                    reset_t=reset,
                    flight_samples=len(part),
                    median_specific_force_z=flight.median_specific_force_z,
                )
                if len(part):
                    row.update(
                        peak_height_m=part.position_z.max(),
                        first_flight_height_m=part.position_z.iloc[0],
                        last_flight_height_m=part.position_z.iloc[-1],
                    )
            rows.append(row)
            draw_event(
                ax,
                ev.trigger_time,
                flight,
                states,
                sport,
                reset,
                window,
                contact_intervals,
                four_foot_restart=args.four_foot_restart,
            )
            ax.set_title(f"Trigger {ev.event}: {row['status'].replace('_', ' ')}")
        seed = " (sport-initialized)" if args.sport_init else ""
        if args.four_foot_restart:
            seed = " (four-foot FK restarts)"
        stability_key = (
            "\nLight yellow: four-foot contact · Pink: stable pre-trigger window"
            if args.sport_init or args.four_foot_restart
            else ""
        )
        fig.suptitle(
            f"{run}{seed}\nBlue: EKF · Orange: flight IMU · Dashed orange: other IMU"
            f" · Green: sport{stability_key}"
            + (" · Vertical dashes: FK starts" if args.four_foot_restart else "")
        )
        fig.tight_layout()
        fig.savefig(output / f"{run}.png", dpi=130)
        plt.close(fig)
        print(run, flush=True)
    pd.DataFrame(rows).to_csv(output / "event_summary.csv", index=False)
    if args.sport_init:
        pd.DataFrame(
            starts, columns=["run", "segment", "t", "sport_t", "sport_age_s"]
        ).to_csv(output / "initializations.csv", index=False)


if __name__ == "__main__":
    main()
